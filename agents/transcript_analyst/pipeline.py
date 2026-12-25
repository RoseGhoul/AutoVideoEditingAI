"""End-to-end Phase 2 multi-track transcription pipeline with persistent caching."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from pathlib import Path

from agents.subtitle_verifier.gaming_context import (
    build_gaming_context,
    build_whisper_gaming_prompt,
)
from agents.subtitle_verifier.verifier import reconcile_multipass_segments
from agents.transcript_analyst.transcriber import WhisperTranscriber
from core.config import AppConfig
from preprocessing.pipeline import ingest_media
from schemas.phase1 import MediaAssetManifest
from schemas.phase2 import (
    TrackTranscript,
    TranscriptManifest,
    TranscriptSegment,
)
from schemas.phase4 import VisualIntelligenceManifest

logger = logging.getLogger("ave.transcript.pipeline")


def merge_track_segments(tracks: list[TrackTranscript]) -> list[TranscriptSegment]:
    """Merge per-track segments chronologically and assign deterministic segment IDs (S0001...).

    Disambiguates duplicate speaker labels (e.g., if two separate voice tracks both auto-classified
    as 'mic'/'HOST', the second track is labeled 'SPEAKER_A<track_index>' so simultaneous speech
    never interleaves into one caption).
    """
    seen_labels: dict[str, int] = {}
    all_segments: list[TranscriptSegment] = []
    for track in sorted(tracks, key=lambda t: t.audio_track_index):
        base_label = track.speaker_label or f"SPEAKER_A{track.audio_track_index}"
        count = seen_labels.get(base_label, 0) + 1
        seen_labels[base_label] = count
        eff_label = base_label if count == 1 else f"SPEAKER_A{track.audio_track_index}"
        for seg in track.segments:
            all_segments.append(
                seg.model_copy(update={"speaker_label": eff_label})
                if seg.speaker_label != eff_label
                else seg
            )

    all_segments.sort(key=lambda s: (s.start, s.end, s.track_index))
    indexed: list[TranscriptSegment] = []
    for idx, seg in enumerate(all_segments, start=1):
        indexed.append(seg.model_copy(update={"segment_id": f"S{idx:04d}"}))
    return indexed


def transcript_cache_path(media_cache_dir: Path) -> Path:
    return media_cache_dir / "transcript_manifest.json"


def load_cached_transcript(
    media_cache_dir: Path,
    expected_media_id: str,
    expected_model_size: str,
    expected_language_mode: str,
    expected_vad_enabled: bool,
    expected_track_indices: list[int],
    expected_task: str = "translate",
    expected_passes: int | None = None,
) -> TranscriptManifest | None:
    """Return cached TranscriptManifest only if media ID, model, task, language, VAD, passes, and tracks match."""
    path = transcript_cache_path(media_cache_dir)
    if not path.is_file():
        return None
    try:
        manifest = TranscriptManifest.model_validate_json(path.read_text(encoding="utf-8"))
    except Exception:
        return None

    if (
        manifest.media_id != expected_media_id
        or manifest.model_size != expected_model_size
        or manifest.task != expected_task
        or manifest.language_mode != expected_language_mode
        or manifest.vad_enabled != expected_vad_enabled
        or sorted(manifest.transcribed_track_indices) != sorted(expected_track_indices)
        or (expected_passes is not None and manifest.extraction_passes_count != expected_passes)
    ):
        return None

    return manifest.model_copy(update={"cache_hit": True})


def _load_cached_visual_for_context(media_cache_dir: Path) -> VisualIntelligenceManifest | None:
    vis_path = media_cache_dir / "visual_intelligence_manifest.json"
    if not vis_path.is_file():
        return None
    try:
        return VisualIntelligenceManifest.model_validate_json(vis_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def save_transcript_manifest(manifest: TranscriptManifest) -> Path:
    cache_dir = Path(manifest.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = transcript_cache_path(cache_dir)
    out_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return out_path


def transcribe_media(
    source_path: Path,
    config: AppConfig,
    project_root: Path,
    media_manifest: MediaAssetManifest | None = None,
    model_size: str | None = None,
    device: str | None = None,
    compute_type: str | None = None,
    language: str | None = None,
    task: str | None = None,
    extraction_passes: int | None = None,
    extra_prompt_terms: list[str] | None = None,
    track_indices: list[int] | None = None,
    track_role_overrides: dict[int, str] | None = None,
    force: bool = False,
) -> TranscriptManifest:
    """Run Phase 1 ingestion (cached) + Phase 2 3-pass VAD & faster-whisper extraction + GamingContext reconciliation."""
    manifest_p1 = media_manifest or ingest_media(
        source_path=source_path,
        config=config,
        project_root=project_root,
        track_role_overrides=track_role_overrides,
        force=False,
    )

    if track_indices:
        requested_set = set(track_indices)
        selected_tracks = [
            t for t in manifest_p1.extracted_audio_tracks if t.audio_track_index in requested_set
        ]
        missing = sorted(requested_set - {t.audio_track_index for t in selected_tracks})
        if missing:
            raise ValueError(
                f"Requested audio track index(es) {missing} not found in media "
                f"(available: {[t.audio_track_index for t in manifest_p1.extracted_audio_tracks]})."
            )
    else:
        selected_tracks = [
            t for t in manifest_p1.extracted_audio_tracks if t.enabled_for_transcription
        ]

    selected_indices = sorted(t.audio_track_index for t in selected_tracks)
    eff_model = model_size or config.transcription.model_size
    eff_task = (task or config.transcription.task or "translate").strip().lower()
    eff_language = (language or config.transcription.language or "auto").strip()
    eff_passes = (
        max(1, min(3, int(extraction_passes)))
        if extraction_passes is not None
        else config.transcription.extraction_passes
    )
    eff_vad = config.transcription.vad_filter
    media_cache_dir = Path(manifest_p1.cache_dir)

    if not force:
        cached = load_cached_transcript(
            media_cache_dir=media_cache_dir,
            expected_media_id=manifest_p1.media_id,
            expected_model_size=eff_model,
            expected_language_mode=eff_language,
            expected_vad_enabled=eff_vad,
            expected_track_indices=selected_indices,
            expected_task=eff_task,
            expected_passes=eff_passes,
        )
        if cached is not None:
            logger.info("Transcript cache hit for media_id=%s (passes=%d)", cached.media_id, cached.extraction_passes_count)
            return cached

    warnings: list[str] = []
    if not selected_tracks:
        warnings.append(
            "No audio tracks enabled for transcription (all tracks may be silent or redundant)."
        )

    # Build Gaming Terms Context Profile from filename + cached Phase 4 OCR (if available)
    cached_visual = _load_cached_visual_for_context(media_cache_dir)
    game_profile = build_gaming_context(
        source_path=manifest_p1.source_path,
        visual=cached_visual,
        sample_texts=extra_prompt_terms or [],
    )
    gaming_prompt = build_whisper_gaming_prompt(
        game_profile,
        base_prompt=config.transcription.english_gaming_prompt,
    )
    logger.info(
        "Gaming Context Engine active: pack=%s (%s) | %d prompt terms | passes=%d",
        game_profile.pack_id,
        game_profile.game_title,
        len(game_profile.prompt_terms),
        eff_passes,
    )

    models_dir = config.workspace.models_dir(project_root)
    transcriber = WhisperTranscriber(
        transcription_config=config.transcription,
        models_dir=models_dir,
        model_size=eff_model,
        device=device,
        compute_type=compute_type,
    )

    track_results: list[TrackTranscript] = []
    multipass_reconciled = False
    t_total = time.perf_counter()
    try:
        for track in selected_tracks:
            logger.info(
                "Transcribing audio track A%d (role=%s, model=%s, task=%s, passes=%d)...",
                track.audio_track_index,
                track.role,
                eff_model,
                eff_task,
                eff_passes,
            )
            tr = transcriber.transcribe_track(
                wav_path=Path(track.analysis_wav_path),
                audio_track_index=track.audio_track_index,
                track_role=track.role,
                language=eff_language,
                task=eff_task,
                extra_prompt_terms=extra_prompt_terms,
                custom_prompt=gaming_prompt,
                extraction_passes=eff_passes,
            )
            # Reconcile multi-pass extractions immediately so ALL downstream phases (5-9) get
            # the reconciled, gaming-accurate, inconsistency-free English transcript!
            if len(tr.extraction_passes) >= 2:
                rec_segs, _, win_counts = reconcile_multipass_segments(
                    tr.extraction_passes, game_profile
                )
                rec_words = sum(len(s.words) if s.words else len(s.text.split()) for s in rec_segs)
                tr = tr.model_copy(update={"segments": rec_segs, "word_count": rec_words})
                multipass_reconciled = True
                logger.info(
                    "Reconciled %d passes on A%d -> %d segments (pass winners: %s)",
                    len(tr.extraction_passes),
                    track.audio_track_index,
                    len(rec_segs),
                    win_counts,
                )
            track_results.append(tr)
    finally:
        selection = transcriber.selection
        warnings.extend(transcriber.warnings)
        transcriber.close()

    merged_segments = merge_track_segments(track_results)
    total_words = sum(tr.word_count for tr in track_results)
    total_speech = round(sum(tr.vad.speech_seconds for tr in track_results), 4)
    total_elapsed = round(time.perf_counter() - t_total, 3)

    manifest = TranscriptManifest(
        media_id=manifest_p1.media_id,
        created_at=datetime.now(timezone.utc).isoformat(),
        source_path=manifest_p1.source_path,
        model_size=eff_model,
        compute_type=selection.compute_type,
        requested_device=selection.requested_device,
        resolved_device=selection.resolved_device,
        device_reason=selection.reason,
        task=eff_task,
        language_mode=eff_language,
        extraction_passes_count=eff_passes,
        multipass_reconciled=multipass_reconciled,
        game_context_pack=game_profile.pack_id,
        vad_enabled=eff_vad,
        transcribed_track_indices=selected_indices,
        tracks=track_results,
        merged_segments=merged_segments,
        total_words=total_words,
        total_speech_seconds=total_speech,
        total_elapsed_seconds=total_elapsed,
        cache_dir=str(media_cache_dir.resolve()),
        cache_hit=False,
        warnings=warnings,
    )
    save_transcript_manifest(manifest)
    logger.info("Phase 2 transcript manifest cached: %s", transcript_cache_path(media_cache_dir))
    return manifest
