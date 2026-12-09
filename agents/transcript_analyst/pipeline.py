"""End-to-end Phase 2 multi-track transcription pipeline with persistent caching."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from pathlib import Path

from agents.transcript_analyst.transcriber import WhisperTranscriber
from core.config import AppConfig
from preprocessing.pipeline import ingest_media
from schemas.phase1 import MediaAssetManifest
from schemas.phase2 import (
    TrackTranscript,
    TranscriptManifest,
    TranscriptSegment,
)

logger = logging.getLogger("ave.transcript.pipeline")


def merge_track_segments(tracks: list[TrackTranscript]) -> list[TranscriptSegment]:
    """Merge per-track segments chronologically and assign deterministic segment IDs (S0001...)."""
    all_segments: list[TranscriptSegment] = []
    for track in tracks:
        all_segments.extend(track.segments)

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
) -> TranscriptManifest | None:
    """Return cached TranscriptManifest only if media ID, model, language, VAD, and tracks match."""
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
        or manifest.language_mode != expected_language_mode
        or manifest.vad_enabled != expected_vad_enabled
        or sorted(manifest.transcribed_track_indices) != sorted(expected_track_indices)
    ):
        return None

    return manifest.model_copy(update={"cache_hit": True})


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
    track_indices: list[int] | None = None,
    track_role_overrides: dict[int, str] | None = None,
    force: bool = False,
) -> TranscriptManifest:
    """Run Phase 1 ingestion (cached) + Phase 2 multi-track VAD & faster-whisper transcription."""
    manifest_p1 = media_manifest or ingest_media(
        source_path=source_path,
        config=config,
        project_root=project_root,
        track_role_overrides=track_role_overrides,
        force=False,
    )

    # Select which extracted audio tracks should be transcribed.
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
    eff_language = (language or config.transcription.language or "auto").strip()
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
        )
        if cached is not None:
            logger.info("Transcript cache hit for media_id=%s", cached.media_id)
            return cached

    warnings: list[str] = []
    if not selected_tracks:
        warnings.append(
            "No audio tracks enabled for transcription (all tracks may be silent or redundant)."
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
    t_total = time.perf_counter()
    try:
        for track in selected_tracks:
            logger.info(
                "Transcribing audio track A%d (role=%s, model=%s)...",
                track.audio_track_index,
                track.role,
                eff_model,
            )
            tr = transcriber.transcribe_track(
                wav_path=Path(track.analysis_wav_path),
                audio_track_index=track.audio_track_index,
                track_role=track.role,
                language=eff_language,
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
        language_mode=eff_language,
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
