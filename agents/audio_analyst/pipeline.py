"""End-to-end Phase 3 multi-track audio intelligence pipeline with persistent caching."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from pathlib import Path

from agents.audio_analyst.detector import (
    analyze_track_points,
    build_combined_timeline_and_merge_events,
)
from agents.audio_analyst.features import extract_windowed_features
from agents.transcript_analyst.pipeline import transcript_cache_path
from agents.transcript_analyst.transcriber import role_to_speaker_label
from agents.transcript_analyst.vad import load_mono_float32_wav, run_silero_vad_samples
from core.config import AppConfig
from preprocessing.pipeline import ingest_media
from schemas.phase1 import MediaAssetManifest
from schemas.phase2 import SpeechInterval, TranscriptManifest, TranscriptWord
from schemas.phase3 import (
    AudioIntelligenceManifest,
    TrackAnalysisMode,
    TrackAudioIntelligence,
)

logger = logging.getLogger("ave.audio.pipeline")


def audio_intelligence_cache_path(media_cache_dir: Path) -> Path:
    return media_cache_dir / "audio_intelligence_manifest.json"


def infer_analysis_mode(track_role: str) -> TrackAnalysisMode:
    role = (track_role or "").lower()
    if role in ("mic", "discord_voice"):
        return "voice"
    if role in ("game_audio", "music"):
        return "game"
    return "mixed"


def load_cached_audio_intelligence(
    media_cache_dir: Path,
    expected_media_id: str,
    expected_step_seconds: float,
    expected_track_indices: list[int],
) -> AudioIntelligenceManifest | None:
    path = audio_intelligence_cache_path(media_cache_dir)
    if not path.is_file():
        return None
    try:
        manifest = AudioIntelligenceManifest.model_validate_json(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if (
        manifest.media_id != expected_media_id
        or abs(manifest.timeline_step_seconds - expected_step_seconds) > 1e-6
        or sorted(manifest.analyzed_track_indices) != sorted(expected_track_indices)
    ):
        return None
    return manifest.model_copy(update={"cache_hit": True})


def save_audio_intelligence_manifest(manifest: AudioIntelligenceManifest) -> Path:
    cache_dir = Path(manifest.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = audio_intelligence_cache_path(cache_dir)
    out.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return out


def analyze_audio_intelligence(
    source_path: Path,
    config: AppConfig,
    project_root: Path,
    media_manifest: MediaAssetManifest | None = None,
    transcript_manifest: TranscriptManifest | None = None,
    track_indices: list[int] | None = None,
    track_role_overrides: dict[int, str] | None = None,
    step_seconds: float | None = None,
    force: bool = False,
) -> AudioIntelligenceManifest:
    """Run Phase 3 prosody, vocal baseline, and acoustic event detection across active tracks."""
    manifest_p1 = media_manifest or ingest_media(
        source_path=source_path,
        config=config,
        project_root=project_root,
        track_role_overrides=track_role_overrides,
        force=False,
    )
    media_cache_dir = Path(manifest_p1.cache_dir)

    manifest_p2 = transcript_manifest
    if manifest_p2 is None:
        tx_path = transcript_cache_path(media_cache_dir)
        if tx_path.is_file():
            try:
                manifest_p2 = TranscriptManifest.model_validate_json(
                    tx_path.read_text(encoding="utf-8")
                )
            except Exception:
                manifest_p2 = None

    if track_indices:
        req_set = set(track_indices)
        selected_tracks = [
            t for t in manifest_p1.extracted_audio_tracks if t.audio_track_index in req_set
        ]
        missing = sorted(req_set - {t.audio_track_index for t in selected_tracks})
        if missing:
            raise ValueError(f"Requested audio track index(es) {missing} not found in media.")
    else:
        selected_tracks = [
            t
            for t in manifest_p1.extracted_audio_tracks
            if t.role != "silent_unused" and not t.is_redundant_mix
        ]

    selected_indices = sorted(t.audio_track_index for t in selected_tracks)
    eff_step = step_seconds or config.audio_analysis.timeline_step_seconds

    if not force:
        cached = load_cached_audio_intelligence(
            media_cache_dir=media_cache_dir,
            expected_media_id=manifest_p1.media_id,
            expected_step_seconds=eff_step,
            expected_track_indices=selected_indices,
        )
        if cached is not None:
            logger.info("Audio intelligence cache hit for media_id=%s", cached.media_id)
            return cached

    tx_by_track = {tr.audio_track_index: tr for tr in (manifest_p2.tracks if manifest_p2 else [])}
    warnings: list[str] = []
    if not selected_tracks:
        warnings.append("No active non-redundant audio tracks found for Phase 3 analysis.")

    track_reports: list[TrackAudioIntelligence] = []
    t_total = time.perf_counter()

    for track in selected_tracks:
        t0 = time.perf_counter()
        idx = track.audio_track_index
        mode = infer_analysis_mode(track.role)
        speaker_label = role_to_speaker_label(track.role, idx)
        wav_path = Path(track.analysis_wav_path)

        logger.info(
            "Analyzing audio intelligence for A%d (role=%s, mode=%s)...",
            idx,
            track.role,
            mode,
        )
        samples, sample_rate = load_mono_float32_wav(wav_path)
        duration = round((samples.size / sample_rate) if sample_rate > 0 else 0.0, 4)

        speech_intervals: list[SpeechInterval] | None = None
        words: list[TranscriptWord] = []
        if idx in tx_by_track:
            speech_intervals = tx_by_track[idx].vad.speech_intervals
            for seg in tx_by_track[idx].segments:
                words.extend(seg.words)
        elif mode in ("voice", "mixed"):
            try:
                vad = run_silero_vad_samples(
                    samples=samples,
                    sample_rate=sample_rate,
                    audio_track_index=idx,
                    threshold=config.transcription.vad_threshold,
                    min_speech_duration_ms=config.transcription.vad_min_speech_duration_ms,
                    min_silence_duration_ms=config.transcription.vad_min_silence_duration_ms,
                    speech_pad_ms=config.transcription.vad_speech_pad_ms,
                )
                speech_intervals = vad.speech_intervals
            except Exception as exc:
                warnings.append(f"VAD fallback on track A{idx} failed ({exc}); using energy gating.")
                speech_intervals = None

        raw_points = extract_windowed_features(
            samples=samples,
            sample_rate=sample_rate,
            cfg=config.audio_analysis,
            analysis_mode=mode,
            speech_intervals=speech_intervals,
            words=words,
            step_seconds=eff_step,
        )
        baseline, scored_points, events = analyze_track_points(
            points=raw_points,
            audio_track_index=idx,
            track_role=track.role,
            speaker_label=speaker_label,
            analysis_mode=mode,
            cfg=config.audio_analysis,
            step_seconds=eff_step,
        )

        intensities = [p.emotional_intensity for p in scored_points]
        mean_int = round(sum(intensities) / len(intensities), 4) if intensities else 0.0
        peak_int = round(max(intensities), 4) if intensities else 0.0
        elapsed_track = round(time.perf_counter() - t0, 3)

        track_reports.append(
            TrackAudioIntelligence(
                audio_track_index=idx,
                track_role=track.role,
                speaker_label=speaker_label,
                analysis_mode=mode,
                source_wav_path=str(wav_path.resolve()),
                duration_seconds=duration,
                vocal_baseline=baseline,
                timeline_step_seconds=eff_step,
                timeline=scored_points,
                events=events,
                mean_intensity=mean_int,
                peak_intensity=peak_int,
                elapsed_seconds=elapsed_track,
            )
        )

    combined_timeline, merged_events = build_combined_timeline_and_merge_events(
        tracks=track_reports,
        step_seconds=eff_step,
    )
    total_elapsed = round(time.perf_counter() - t_total, 3)

    manifest = AudioIntelligenceManifest(
        media_id=manifest_p1.media_id,
        created_at=datetime.now(timezone.utc).isoformat(),
        source_path=manifest_p1.source_path,
        timeline_step_seconds=eff_step,
        analyzed_track_indices=selected_indices,
        tracks=track_reports,
        merged_events=merged_events,
        combined_intensity_timeline=combined_timeline,
        total_events=len(merged_events),
        elapsed_seconds=total_elapsed,
        cache_dir=str(media_cache_dir.resolve()),
        cache_hit=False,
        warnings=warnings,
    )
    save_audio_intelligence_manifest(manifest)
    logger.info(
        "Phase 3 audio intelligence cached: %s (%d events)",
        audio_intelligence_cache_path(media_cache_dir),
        len(merged_events),
    )
    return manifest
