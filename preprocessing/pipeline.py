"""End-to-end Phase 1 media ingestion and preprocessing pipeline."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from core.config import AppConfig, check_disk_space
from integrations.ffmpeg.audio_extract import extract_all_audio_tracks
from integrations.ffmpeg.probe import FfmpegError, detect_vfr, probe_media
from integrations.ffmpeg.vfr_conform import choose_standard_cfr_fps, conform_to_cfr
from preprocessing.audio_classifier import classify_extracted_tracks
from preprocessing.media_cache import (
    compute_media_fingerprint,
    get_media_cache_dir,
    load_cached_manifest,
    save_manifest,
)
from schemas.phase1 import MediaAssetManifest, VfrConformResult

logger = logging.getLogger("ave.preprocessing.pipeline")


def ingest_media(
    source_path: Path,
    config: AppConfig,
    project_root: Path,
    track_role_overrides: dict[int, str] | None = None,
    vfr_policy_override: Literal["warn", "conform"] | None = None,
    force: bool = False,
) -> MediaAssetManifest:
    """Ingest a raw video file into a cached, standardized Phase 1 MediaAssetManifest.

    Guarantees non-destructive handling: the original `source_path` is never modified.
    """
    resolved_source = source_path.resolve()
    if not resolved_source.is_file():
        raise FileNotFoundError(f"Source video not found: {resolved_source}")

    ffmpeg_paths = config.ffmpeg.resolved_paths()
    ffmpeg_exe = ffmpeg_paths["ffmpeg_executable"]
    ffprobe_exe = ffmpeg_paths["ffprobe_executable"]
    if ffmpeg_exe is None or not ffmpeg_exe.is_file():
        raise FfmpegError(
            "FFmpeg executable not found. Install FFmpeg (e.g. `winget install Gyan.FFmpeg`) "
            "or configure `ffmpeg.ffmpeg_executable` / `AVE_FFMPEG_EXE`."
        )
    if ffprobe_exe is None or not ffprobe_exe.is_file():
        raise FfmpegError(
            "FFprobe executable not found. Install FFmpeg (includes ffprobe) "
            "or configure `ffmpeg.ffprobe_executable` / `AVE_FFPROBE_EXE`."
        )

    cache_root = config.workspace.cache_dir(project_root)
    cache_root.mkdir(parents=True, exist_ok=True)

    warnings: list[str] = []
    disk = check_disk_space(cache_root, config.workspace.min_free_gb_warning)
    if disk.is_low_space:
        msg = (
            f"Low disk space on {disk.path}: {disk.free_gb:.2f} GB free "
            f"(warning threshold {disk.min_free_gb_warning:.1f} GB)."
        )
        logger.warning(msg)
        warnings.append(msg)

    merged_overrides: dict[int, str] = dict(config.preprocessing.track_role_overrides)
    if track_role_overrides:
        merged_overrides.update(track_role_overrides)

    vfr_policy: Literal["warn", "conform"] = (
        vfr_policy_override or config.preprocessing.vfr_policy
    )

    fingerprint_before = compute_media_fingerprint(
        resolved_source,
        full_hash_max_mb=config.preprocessing.full_hash_max_mb,
    )

    if not force:
        cached = load_cached_manifest(
            cache_root=cache_root,
            expected_fingerprint=fingerprint_before,
            expected_vfr_policy=vfr_policy,
            expected_overrides=merged_overrides,
        )
        if cached is not None:
            logger.info("Cache hit for media_id=%s (%s)", cached.media_id, resolved_source.name)
            return cached

    media_cache_dir = get_media_cache_dir(cache_root, fingerprint_before.media_id)
    audio_dir = media_cache_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Probing media metadata: %s", resolved_source.name)
    container_info, video_meta, audio_streams = probe_media(
        media_path=resolved_source,
        ffprobe_exe=ffprobe_exe,
        timeout_seconds=config.ffmpeg.timeout_seconds,
    )

    logger.info("Checking VFR status (sample=%ss)...", config.preprocessing.vfr_packet_sample_seconds)
    vfr_analysis = detect_vfr(
        media_path=resolved_source,
        video_meta=video_meta,
        ffprobe_exe=ffprobe_exe,
        sample_seconds=config.preprocessing.vfr_packet_sample_seconds,
        header_mismatch_pct=config.preprocessing.vfr_header_mismatch_pct,
        jitter_threshold_pct=config.preprocessing.vfr_jitter_threshold_pct,
        timeout_seconds=config.ffmpeg.timeout_seconds,
    )

    working_video_path = resolved_source
    if vfr_analysis.is_vfr:
        target_fps = choose_standard_cfr_fps(vfr_analysis.avg_fps or video_meta.nominal_fps)
        if vfr_policy == "conform":
            logger.info("VFR detected; creating non-destructive CFR copy at %.3f FPS...", target_fps)
            cfr_path = conform_to_cfr(
                media_path=resolved_source,
                target_fps=target_fps,
                output_path=media_cache_dir / "cfr_conformed.mp4",
                ffmpeg_exe=ffmpeg_exe,
                timeout_seconds=config.ffmpeg.timeout_seconds,
            )
            working_video_path = cfr_path
            vfr_conform = VfrConformResult(
                vfr_detected=True,
                policy=vfr_policy,
                action_taken="conformed_cfr",
                target_fps=target_fps,
                conformed_video_path=str(cfr_path.resolve()),
                warning=None,
            )
        else:
            vfr_warn = (
                f"Variable frame rate detected ({vfr_analysis.reason}). "
                f"DaVinci Resolve timelines may drift on VFR footage; re-run with "
                f"`--vfr-policy conform` to generate a non-destructive {target_fps} FPS CFR copy."
            )
            logger.warning(vfr_warn)
            warnings.append(vfr_warn)
            vfr_conform = VfrConformResult(
                vfr_detected=True,
                policy=vfr_policy,
                action_taken="warn_only",
                target_fps=target_fps,
                conformed_video_path=None,
                warning=vfr_warn,
            )
    else:
        vfr_conform = VfrConformResult(
            vfr_detected=False,
            policy=vfr_policy,
            action_taken="none",
            target_fps=video_meta.nominal_fps,
            conformed_video_path=None,
            warning=None,
        )

    logger.info("Extracting %d embedded audio stream(s) in a single pass...", len(audio_streams))
    extracted_wavs = extract_all_audio_tracks(
        media_path=resolved_source,
        audio_streams=audio_streams,
        output_dir=audio_dir,
        ffmpeg_exe=ffmpeg_exe,
        sample_rate=config.preprocessing.analysis_sample_rate,
        timeout_seconds=config.ffmpeg.timeout_seconds,
    )

    logger.info("Profiling & classifying %d audio track(s)...", len(extracted_wavs))
    extracted_tracks = classify_extracted_tracks(
        audio_streams=audio_streams,
        extracted_wavs=extracted_wavs,
        chunk_seconds=config.preprocessing.audio_chunk_seconds,
        track_role_overrides=merged_overrides,
    )

    fingerprint_after = compute_media_fingerprint(
        resolved_source,
        full_hash_max_mb=config.preprocessing.full_hash_max_mb,
    )
    source_untouched = (
        fingerprint_before.digest == fingerprint_after.digest
        and fingerprint_before.size_bytes == fingerprint_after.size_bytes
    )
    if not source_untouched:
        warnings.append("Source media integrity changed unexpectedly during ingestion!")

    manifest = MediaAssetManifest(
        media_id=fingerprint_before.media_id,
        created_at=datetime.now(timezone.utc).isoformat(),
        source_path=str(resolved_source),
        working_video_path=str(working_video_path.resolve()),
        fingerprint=fingerprint_before,
        container_format=str(container_info.get("format_name") or ""),
        duration_seconds=float(container_info.get("duration_seconds") or video_meta.duration_seconds),
        size_bytes=fingerprint_before.size_bytes,
        bit_rate=container_info.get("bit_rate"),
        video_stream=video_meta,
        audio_streams=audio_streams,
        extracted_audio_tracks=extracted_tracks,
        vfr_analysis=vfr_analysis,
        vfr_conform=vfr_conform,
        cache_dir=str(media_cache_dir.resolve()),
        cache_hit=False,
        source_untouched=source_untouched,
        warnings=warnings,
    )
    save_manifest(manifest)
    logger.info("Phase 1 manifest cached: %s", media_cache_dir / "media_manifest.json")
    return manifest
