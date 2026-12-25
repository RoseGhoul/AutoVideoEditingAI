"""CLI entry point for Auto Video Editing AI (V1.0 — Phases 0–14)."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from agents.audio_analyst.pipeline import analyze_audio_intelligence
from agents.comedy_director.pipeline import run_creative_sfx_pipeline, sync_project_asset_library
from agents.creative_editor.pipeline import run_creative_edit_pipeline
from agents.creative_editor.presets import CREATIVE_PRESETS
from agents.quality_auditor.pipeline import run_quality_audit_pipeline
from agents.story_director.pipeline import direct_story
from agents.subtitle_designer.pipeline import generate_subtitles
from agents.subtitle_designer.styles import SUBTITLE_STYLES
from agents.subtitle_verifier.pipeline import verify_transcript_pipeline
from agents.transcript_analyst.benchmark import benchmark_whisper_hardware
from agents.transcript_analyst.pipeline import transcribe_media
from agents.visual_analyst.pipeline import analyze_visual_intelligence
from core.config import check_disk_space, get_project_root, load_config
from core.edit_planner import run_rough_cut_pipeline
from core.highlight_scorer import run_multimodal_fusion
from core.logging_utils import setup_logging
from core.profile_loader import list_available_profiles
from core.resource_manager import ctranslate2_cuda_available, query_nvidia_gpu
from integrations.davinci.bridge import ResolveBridgeClient, ResolveBridgeError
from integrations.ffmpeg.probe import FfmpegError, get_binary_version
from integrations.llm.providers import probe_ollama
from learning.pipeline import (
    get_feedback_store,
    ingest_edm_diff_feedback,
    record_explicit_feedback,
    train_and_evaluate_personal_profile,
)
from learning.profile_manager import list_personal_profiles
from preprocessing.audio_classifier import VALID_AUDIO_ROLES
from preprocessing.pipeline import ingest_media
from schemas.phase0 import ClipRange


def parse_track_indices_arg(raw: str | None) -> list[int] | None:
    """Parse `--tracks '2,3'` into sorted positive 1-based audio track indices."""
    if not raw or not raw.strip():
        return None
    indices: list[int] = []
    for token in raw.split(","):
        part = token.strip()
        if not part:
            continue
        idx = int(part)
        if idx < 1:
            raise ValueError(f"Track index must be >= 1, got {idx}.")
        if idx not in indices:
            indices.append(idx)
    return sorted(indices) or None


def parse_track_roles_arg(raw: str | None) -> dict[int, str]:
    """Parse `--track-roles '1:full_mix,2:mic,3:game_audio'` into `{track_idx: role}`."""
    if not raw or not raw.strip():
        return {}
    overrides: dict[int, str] = {}
    for token in raw.split(","):
        part = token.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"Invalid track role override '{part}'. Expected 'track_index:role'.")
        idx_s, role_s = part.split(":", 1)
        idx = int(idx_s.strip())
        if idx < 1:
            raise ValueError(f"Track index must be >= 1, got {idx}.")
        role = role_s.strip().lower()
        if role not in VALID_AUDIO_ROLES:
            raise ValueError(
                f"Invalid track role '{role}'. Allowed: {sorted(VALID_AUDIO_ROLES)}"
            )
        overrides[idx] = role
    return overrides


def parse_clip_ranges_arg(raw: str | None) -> list[ClipRange] | None:
    """Parse `--ranges '0:59,120:179,240:299'` into validated ClipRange models."""
    if not raw or not raw.strip():
        return None
    ranges: list[ClipRange] = []
    for idx, token in enumerate(raw.split(","), start=1):
        part = token.strip()
        if ":" not in part:
            raise ValueError(f"Invalid clip range '{part}'. Expected format 'start:end'.")
        start_s, end_s = part.split(":", 1)
        ranges.append(
            ClipRange(
                start_frame=int(start_s.strip()),
                end_frame=int(end_s.strip()),
                label=f"Clip_{idx}",
            )
        )
    if len(ranges) != 3:
        raise ValueError(f"Phase 0 requires exactly 3 clip ranges, got {len(ranges)}.")
    return ranges


def cmd_check_env(args: argparse.Namespace) -> int:
    root = get_project_root()
    config = load_config(project_root=root)
    logger = setup_logging(config, root)

    paths = config.resolve.resolved_paths()
    ffmpeg_paths = config.ffmpeg.resolved_paths()
    workspace_root = config.workspace.resolve_root(root)
    disk = check_disk_space(workspace_root, config.workspace.min_free_gb_warning)

    ffmpeg_summary: dict[str, dict[str, object]] = {}
    for key, val in ffmpeg_paths.items():
        exists = bool(val and val.is_file())
        version = None
        if exists and val is not None:
            try:
                version = get_binary_version(val)
            except FfmpegError as exc:
                version = f"error: {exc}"
        ffmpeg_summary[key] = {
            "path": str(val) if val else None,
            "exists": exists,
            "version": version,
        }

    gpu_info = query_nvidia_gpu()
    ct2_cuda = ctranslate2_cuda_available()
    ollama_status = probe_ollama(config.story_director.ollama_base_url, timeout_seconds=2)

    summary = {
        "project_root": str(root),
        "core_python_version": sys.version.split()[0],
        "core_python_executable": sys.executable,
        "workspace_root": str(workspace_root),
        "disk_space": disk.model_dump(),
        "gpu": gpu_info.model_dump(),
        "ctranslate2_cuda_ready": ct2_cuda,
        "ffmpeg_paths": ffmpeg_summary,
        "resolve_paths": {
            key: {"path": str(val) if val else None, "exists": bool(val and val.exists())}
            for key, val in paths.items()
        },
        "story_director": {
            "configured_provider": config.story_director.provider,
            "ollama": ollama_status.model_dump(),
        },
        "data_egress_mode": config.privacy.data_egress_mode,
        "live_resolve": None,
    }

    if disk.is_low_space:
        logger.warning(
            "Low disk space on %s: %.2f GB free (warning threshold %.1f GB).",
            disk.path,
            disk.free_gb,
            disk.min_free_gb_warning,
        )

    if args.live_resolve:
        client = ResolveBridgeClient(config, root)
        try:
            ping = client.ping()
            summary["live_resolve"] = ping.model_dump()
        except ResolveBridgeError as exc:
            summary["live_resolve"] = {"connected": False, "error": str(exc)}

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print("=== Auto Video Editing AI — Environment Check ===")
        print(f"Core Python   : {summary['core_python_version']} ({summary['core_python_executable']})")
        print(f"Workspace     : {summary['workspace_root']}")
        print(
            f"Disk Free     : {disk.free_gb} GB / {disk.total_gb} GB"
            + (" [LOW SPACE WARNING]" if disk.is_low_space else "")
        )
        if gpu_info.available:
            print(
                f"GPU           : {gpu_info.name} ({gpu_info.free_vram_mb} MiB free / "
                f"{gpu_info.total_vram_mb} MiB total, CTranslate2 CUDA={'OK' if ct2_cuda else 'NO'}, "
                f"ResolveOpen={gpu_info.resolve_running})"
            )
        else:
            print(f"GPU           : Not detected (CTranslate2 CUDA={'OK' if ct2_cuda else 'NO'})")
        print("FFmpeg Tools  :")
        for key, info in summary["ffmpeg_paths"].items():
            status = "OK" if info["exists"] else "MISSING"
            ver = f" ({info['version']})" if info.get("version") else ""
            print(f"  - {key:18s}: [{status}] {info['path']}{ver}")
        print("Resolve Paths :")
        for key, info in summary["resolve_paths"].items():
            status = "OK" if info["exists"] else "MISSING"
            print(f"  - {key:18s}: [{status}] {info['path']}")
        if ollama_status.running:
            models_str = ", ".join(ollama_status.models[:5]) if ollama_status.models else "none pulled yet"
            print(
                f"Local Ollama  : RUNNING ({ollama_status.base_url}) | models=[{models_str}]"
            )
        else:
            print(
                f"Local Ollama  : NOT RUNNING ({ollama_status.base_url}) — "
                f"Story Director defaults cleanly to '{config.story_director.provider}'"
            )
        print(f"Privacy Mode  : {config.privacy.data_egress_mode}")
        if args.live_resolve and summary["live_resolve"]:
            live = summary["live_resolve"]
            if live.get("connected"):
                print(
                    f"Live Resolve  : CONNECTED — {live.get('product_name')} "
                    f"{live.get('version_string')} (page={live.get('current_page')}, "
                    f"bridge Python={live.get('bridge_python_version')})"
                )
            else:
                print(f"Live Resolve  : NOT CONNECTED — {live.get('error')}")

    if args.live_resolve and not (summary["live_resolve"] or {}).get("connected"):
        return 1
    return 0


def cmd_phase0_demo(args: argparse.Namespace) -> int:
    root = get_project_root()
    config = load_config(project_root=root)
    logger = setup_logging(config, root)

    video_path = Path(args.video)
    if not video_path.is_absolute():
        video_path = (root / video_path).resolve()

    if not video_path.is_file():
        logger.error("Sample video not found: %s", video_path)
        return 2

    try:
        ranges = parse_clip_ranges_arg(args.ranges)
    except ValueError as exc:
        logger.error("Invalid --ranges argument: %s", exc)
        return 2

    client = ResolveBridgeClient(config, root)
    logger.info("Running Phase 0 isolated Resolve prototype on: %s", video_path)
    try:
        report = client.run_phase0_demo(
            source_media_path=video_path,
            clip_ranges=ranges,
            validate_fcpxml=not args.skip_fcpxml,
        )
    except (ResolveBridgeError, FileNotFoundError) as exc:
        logger.error("Phase 0 prototype failed: %s", exc)
        return 1

    exports_dir = config.workspace.exports_dir(root)
    exports_dir.mkdir(parents=True, exist_ok=True)
    report_path = (
        Path(args.save_report).resolve()
        if args.save_report
        else exports_dir / f"phase0_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    print("=== Phase 0 Prototype Result ===")
    print(f"Success               : {report.success}")
    print(f"Resolve               : {report.resolve_info.product_name} {report.resolve_info.version_string}")
    print(f"Isolated Project      : {report.project_name}")
    print(f"Timeline              : {report.timeline_name}")
    print(
        f"Audio Tracks Detected : {report.audio_inspection.track_count} "
        f"(embedded channels={report.audio_inspection.embedded_audio_channels}, "
        f"multitrack={report.audio_inspection.is_multitrack})"
    )
    if report.sync_validation:
        sv = report.sync_validation
        print(f"Placed Video Clips    : {sv.observed_video_clips}/{sv.expected_video_clips}")
        print(
            f"Timeline Duration     : {sv.observed_timeline_duration_frames} frames "
            f"(expected {sv.expected_total_frames}, match={sv.duration_matches_expected})"
        )
        print(f"A/V Sync Aligned      : {sv.av_aligned_all_clips} (audio items/track={sv.audio_items_per_track})")
        if sv.discrepancies:
            print(f"Discrepancies         : {sv.discrepancies}")
    if report.interchange_validation and report.interchange_validation.attempted:
        iv = report.interchange_validation
        print(
            f"FCPXML 1.10 Import    : success={iv.success} "
            f"(video_items={iv.video_item_count}, audio_tracks={iv.audio_track_count}, error={iv.error})"
        )
    print(f"Original Untouched    : {report.source_media_untouched}")
    print(f"Report Saved          : {report_path}")
    if report.error:
        print(f"Error                 : {report.error}")

    return 0 if report.success else 1


def cmd_ingest(args: argparse.Namespace) -> int:
    root = get_project_root()
    config = load_config(project_root=root)
    logger = setup_logging(config, root)

    video_path = Path(args.video)
    if not video_path.is_absolute():
        video_path = (root / video_path).resolve()

    if not video_path.is_file():
        logger.error("Input video not found: %s", video_path)
        return 2

    try:
        overrides = parse_track_roles_arg(args.track_roles)
    except ValueError as exc:
        logger.error("Invalid --track-roles argument: %s", exc)
        return 2

    try:
        manifest = ingest_media(
            source_path=video_path,
            config=config,
            project_root=root,
            track_role_overrides=overrides or None,
            vfr_policy_override=args.vfr_policy,
            force=args.force,
        )
    except (FfmpegError, FileNotFoundError, ValueError) as exc:
        logger.error("Phase 1 ingestion failed: %s", exc)
        return 1

    if args.json:
        print(manifest.model_dump_json(indent=2))
        return 0

    vs = manifest.video_stream
    print("=== Phase 1 Media Ingestion Result ===")
    print(f"Media ID        : {manifest.media_id} (cache_hit={manifest.cache_hit})")
    print(f"Source          : {manifest.source_path}")
    print(f"Working Video   : {manifest.working_video_path}")
    print(
        f"Video Stream    : {vs.width}x{vs.height} {vs.codec_name} | "
        f"{vs.nominal_fps} FPS ({vs.fps_num}/{vs.fps_den}) | "
        f"{vs.frame_count} frames ({manifest.duration_seconds:.2f}s) | TC {vs.start_timecode}"
    )
    print(
        f"VFR Analysis    : is_vfr={manifest.vfr_analysis.is_vfr} "
        f"(action={manifest.vfr_conform.action_taken}) — {manifest.vfr_analysis.reason}"
    )
    print(f"Audio Tracks ({len(manifest.extracted_audio_tracks)}):")
    for t in manifest.extracted_audio_tracks:
        flags = []
        if t.enabled_for_transcription:
            flags.append("transcribe")
        if t.enabled_for_timeline:
            flags.append("timeline")
        if t.is_redundant_mix:
            flags.append("REDUNDANT_MIX")
        if t.user_overridden:
            flags.append("override")
        print(
            f"  - A{t.audio_track_index} (stream {t.stream_index}): role={t.role:13s} "
            f"(conf={t.role_confidence:.2f}) | rms={t.rms_dbfs:6.1f} dBFS | "
            f"silence={t.silence_ratio * 100:5.1f}% | speech_band={t.speech_band_ratio:.2f} | "
            f"flags=[{', '.join(flags)}]"
        )
        print(f"      reason: {t.role_reason}")
    print(f"Source Untouched: {manifest.source_untouched}")
    print(f"Manifest Cached : {Path(manifest.cache_dir) / 'media_manifest.json'}")
    if manifest.warnings:
        print("Warnings:")
        for w in manifest.warnings:
            print(f"  - {w}")
    return 0


def cmd_transcribe(args: argparse.Namespace) -> int:
    root = get_project_root()
    config = load_config(project_root=root)
    logger = setup_logging(config, root)

    video_path = Path(args.video)
    if not video_path.is_absolute():
        video_path = (root / video_path).resolve()
    if not video_path.is_file():
        logger.error("Input video not found: %s", video_path)
        return 2

    try:
        overrides = parse_track_roles_arg(args.track_roles)
        track_indices = parse_track_indices_arg(args.tracks)
    except ValueError as exc:
        logger.error("Invalid argument: %s", exc)
        return 2

    try:
        manifest = transcribe_media(
            source_path=video_path,
            config=config,
            project_root=root,
            model_size=args.model,
            device=args.device,
            compute_type=args.compute_type,
            task=args.task,
            language=args.language,
            extraction_passes=args.passes,
            track_indices=track_indices,
            track_role_overrides=overrides or None,
            force=args.force,
        )
    except Exception as exc:
        logger.error("Phase 2 transcription failed: %s", exc)
        return 1

    if args.json:
        print(manifest.model_dump_json(indent=2))
        return 0

    print("=== Phase 2 Transcription Result ===")
    print(f"Media ID        : {manifest.media_id} (cache_hit={manifest.cache_hit})")
    print(
        f"Model / Device  : {manifest.model_size} | device={manifest.resolved_device} "
        f"(requested={manifest.requested_device}, compute={manifest.compute_type})"
    )
    print(f"Device Reason   : {manifest.device_reason}")
    print(f"Tracks Analyzed : {manifest.transcribed_track_indices}")
    print(
        f"Summary         : {len(manifest.merged_segments)} segments | {manifest.total_words} words | "
        f"{manifest.total_speech_seconds:.2f}s VAD speech | elapsed={manifest.total_elapsed_seconds:.2f}s"
    )
    for tr in manifest.tracks:
        print(
            f"  - A{tr.audio_track_index} [{tr.speaker_label}/{tr.track_role}]: "
            f"lang={tr.detected_language or 'n/a'} ({tr.language_probability:.2f}) | "
            f"vad_speech={tr.vad.speech_seconds:.2f}s ({tr.vad.speech_ratio * 100:.1f}%, "
            f"{len(tr.vad.speech_intervals)} intervals, {len(tr.vad.silence_intervals)} silences) | "
            f"segs={len(tr.segments)}, words={tr.word_count}, elapsed={tr.elapsed_seconds:.2f}s (RTF={tr.realtime_factor:.3f})"
        )
    if manifest.merged_segments:
        print("Transcript Preview (first 10 segments):")
        for seg in manifest.merged_segments[:10]:
            print(
                f"  [{seg.segment_id}] {seg.start:7.2f}s–{seg.end:7.2f}s "
                f"[{seg.speaker_label}]: {seg.text}"
            )
    print(f"Manifest Cached : {Path(manifest.cache_dir) / 'transcript_manifest.json'}")
    if manifest.warnings:
        print("Warnings:")
        for w in manifest.warnings:
            print(f"  - {w}")
    return 0


def cmd_benchmark_whisper(args: argparse.Namespace) -> int:
    root = get_project_root()
    config = load_config(project_root=root)
    logger = setup_logging(config, root)

    video_path = Path(args.video)
    if not video_path.is_absolute():
        video_path = (root / video_path).resolve()
    if not video_path.is_file():
        logger.error("Input video not found: %s", video_path)
        return 2

    manifest_p1 = ingest_media(source_path=video_path, config=config, project_root=root, force=False)
    active_tracks = [t for t in manifest_p1.extracted_audio_tracks if t.enabled_for_transcription]
    if not active_tracks:
        active_tracks = manifest_p1.extracted_audio_tracks[:1]
    if not active_tracks:
        logger.error("No audio tracks found in video for benchmarking.")
        return 1

    wav_path = Path(active_tracks[0].analysis_wav_path)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    devices = [d.strip().lower() for d in args.devices.split(",") if d.strip()]

    report = benchmark_whisper_hardware(
        wav_path=wav_path,
        config=config,
        project_root=root,
        models=models,
        devices=devices,
    )

    exports_dir = config.workspace.exports_dir(root)
    exports_dir.mkdir(parents=True, exist_ok=True)
    out_path = (
        Path(args.save_report).resolve()
        if args.save_report
        else exports_dir / f"whisper_benchmark_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    print("=== Phase 2 Whisper Hardware Benchmark ===")
    print(f"GPU             : {report.gpu_name or 'None'}")
    print(f"Audio Sample    : {report.sample_wav_path} ({report.audio_duration_seconds:.2f}s)")
    for row in report.results:
        if row.success:
            print(
                f"  - model={row.model_size:14s} | req={row.requested_device:4s} -> "
                f"{row.resolved_device:4s} ({row.compute_type:12s}) | "
                f"load={row.load_seconds:5.2f}s | infer={row.transcribe_seconds:5.2f}s | "
                f"speedup={row.speedup_vs_realtime:6.2f}x | segs={row.segments_found} | "
                f"vram_used={row.vram_before_mb}->{row.vram_after_mb} MiB"
            )
        else:
            print(
                f"  - model={row.model_size:14s} | req={row.requested_device:4s} | FAILED: {row.error}"
            )
    print(f"Benchmark Saved : {out_path}")
    return 0


def cmd_analyze_audio(args: argparse.Namespace) -> int:
    root = get_project_root()
    config = load_config(project_root=root)
    logger = setup_logging(config, root)

    video_path = Path(args.video)
    if not video_path.is_absolute():
        video_path = (root / video_path).resolve()
    if not video_path.is_file():
        logger.error("Input video not found: %s", video_path)
        return 2

    try:
        overrides = parse_track_roles_arg(args.track_roles)
        track_indices = parse_track_indices_arg(args.tracks)
    except ValueError as exc:
        logger.error("Invalid argument: %s", exc)
        return 2

    try:
        manifest = analyze_audio_intelligence(
            source_path=video_path,
            config=config,
            project_root=root,
            track_indices=track_indices,
            track_role_overrides=overrides or None,
            step_seconds=args.step_seconds,
            force=args.force,
        )
    except Exception as exc:
        logger.error("Phase 3 audio intelligence failed: %s", exc)
        return 1

    if args.json:
        print(manifest.model_dump_json(indent=2))
        return 0

    print("=== Phase 3 Audio Intelligence Result ===")
    print(f"Media ID        : {manifest.media_id} (cache_hit={manifest.cache_hit})")
    print(f"Tracks Analyzed : {manifest.analyzed_track_indices} (step={manifest.timeline_step_seconds}s)")
    print(f"Total Events    : {manifest.total_events} | Elapsed: {manifest.elapsed_seconds:.2f}s")
    for tr in manifest.tracks:
        vb = tr.vocal_baseline
        vb_str = (
            f"baseline_pitch={vb.median_pitch_hz}Hz, baseline_rms={vb.median_rms_dbfs}dBFS"
            if vb and vb.valid
            else "no vocal baseline"
        )
        print(
            f"  - A{tr.audio_track_index} [{tr.speaker_label}/{tr.track_role}, mode={tr.analysis_mode}]: "
            f"mean_int={tr.mean_intensity:.2f}, peak_int={tr.peak_intensity:.2f}, "
            f"events={len(tr.events)} ({vb_str})"
        )
    if manifest.merged_events:
        print("Detected Acoustic Events (top 15 by chronology):")
        for ev in manifest.merged_events[:15]:
            print(
                f"  [{ev.event_id}] {ev.start_seconds:6.2f}s–{ev.end_seconds:6.2f}s "
                f"[{ev.speaker_label}] {ev.event_type:22s} "
                f"(conf={ev.confidence:.2f}, int={ev.intensity:.2f}) — {ev.reason}"
            )
    print(f"Manifest Cached : {Path(manifest.cache_dir) / 'audio_intelligence_manifest.json'}")
    if manifest.warnings:
        print("Warnings:")
        for w in manifest.warnings:
            print(f"  - {w}")
    return 0


def cmd_analyze_visual(args: argparse.Namespace) -> int:
    root = get_project_root()
    config = load_config(project_root=root)
    logger = setup_logging(config, root)

    video_path = Path(args.video)
    if not video_path.is_absolute():
        video_path = (root / video_path).resolve()
    if not video_path.is_file():
        logger.error("Input video not found: %s", video_path)
        return 2

    plugins = (
        [p.strip() for p in args.plugins.split(",") if p.strip()]
        if args.plugins
        else None
    )

    try:
        manifest = analyze_visual_intelligence(
            source_path=video_path,
            config=config,
            project_root=root,
            sample_fps=args.sample_fps,
            plugins=plugins,
            ocr_enabled=False if args.no_ocr else None,
            extract_keyframes=True if args.extract_keyframes else None,
            force=args.force,
        )
    except Exception as exc:
        logger.error("Phase 4 visual intelligence failed: %s", exc)
        return 1

    if args.json:
        print(manifest.model_dump_json(indent=2))
        return 0

    print("=== Phase 4 Visual & Gameplay Intelligence Result ===")
    print(f"Media ID        : {manifest.media_id} (cache_hit={manifest.cache_hit})")
    print(
        f"Sampling        : {manifest.sampled_frames} frames @ {manifest.sample_fps} FPS "
        f"({manifest.analysis_resolution[0]}x{manifest.analysis_resolution[1]}) | "
        f"scene_cuts={manifest.scene_cut_count} | elapsed={manifest.elapsed_seconds:.2f}s"
    )
    print(f"Plugins / OCR   : plugins={manifest.enabled_plugins} | ocr_enabled={manifest.ocr_enabled} ({len(manifest.ocr_detections)} hits)")
    print(f"Total Events    : {manifest.total_events} | Keyframes Saved: {len(manifest.keyframes)}")
    if manifest.events:
        print("Detected Visual Events (first 15):")
        for ev in manifest.events[:15]:
            prot = " [DO_NOT_FRAGMENT]" if ev.do_not_fragment else ""
            print(
                f"  [{ev.event_id}] {ev.start_seconds:6.2f}s–{ev.end_seconds:6.2f}s "
                f"{ev.event_type:20s} ({ev.plugin_name}, conf={ev.confidence:.2f}, int={ev.intensity:.2f}){prot}"
            )
            print(f"      {ev.reason}")
    if manifest.ocr_detections:
        print("Sample OCR Detections (first 8):")
        for det in manifest.ocr_detections[:8]:
            print(f"  - t={det.time_seconds:6.2f}s ({det.roi_name}, conf={det.confidence:.2f}): {det.text!r}")
    if manifest.vlm_summary.skipped_reason:
        print(f"VLM Status      : skipped — {manifest.vlm_summary.skipped_reason}")
    print(f"Manifest Cached : {Path(manifest.cache_dir) / 'visual_intelligence_manifest.json'}")
    if manifest.warnings:
        print("Warnings:")
        for w in manifest.warnings:
            print(f"  - {w}")
    return 0


def cmd_fuse(args: argparse.Namespace) -> int:
    root = get_project_root()
    config = load_config(project_root=root)
    logger = setup_logging(config, root)

    video_path = Path(args.video)
    if not video_path.is_absolute():
        video_path = (root / video_path).resolve()
    if not video_path.is_file():
        logger.error("Input video not found: %s", video_path)
        return 2

    try:
        overrides = parse_track_roles_arg(args.track_roles)
    except ValueError as exc:
        logger.error("Invalid --track-roles argument: %s", exc)
        return 2

    try:
        manifest = run_multimodal_fusion(
            source_path=video_path,
            config=config,
            project_root=root,
            profile_name=args.profile,
            include_transcript=not args.no_transcript,
            include_audio=not args.no_audio,
            include_visual=not args.no_visual,
            ocr_enabled=False if args.no_ocr else None,
            track_role_overrides=overrides or None,
            force=args.force,
        )
    except Exception as exc:
        logger.error("Phase 5 multimodal fusion failed: %s", exc)
        return 1

    if args.json:
        print(manifest.model_dump_json(indent=2))
        return 0

    print("=== Phase 5 Multimodal Feature Fusion Result ===")
    print(f"Media ID        : {manifest.media_id} (cache_hit={manifest.cache_hit})")
    print(
        f"Profile         : {manifest.profile_name} (pacing={manifest.pacing_style}) | "
        f"modalities={manifest.modalities_available}"
    )
    print(
        f"Overview        : {len(manifest.unified_events)} unified events -> "
        f"{len(manifest.candidates)} ranked candidates ({manifest.protected_arc_count} protected), "
        f"{len(manifest.trim_candidates)} trim zones | "
        f"est_keep={manifest.estimated_keep_seconds:.1f}s / {manifest.duration_seconds:.1f}s "
        f"({manifest.estimated_keep_ratio * 100:.1f}%) | elapsed={manifest.elapsed_seconds:.2f}s"
    )
    if manifest.candidates:
        print("Top Candidate Highlights (by rank):")
        for c in manifest.candidates[:10]:
            prot = " [DO_NOT_FRAGMENT]" if c.do_not_fragment else ""
            print(
                f"  #{c.rank:02d} [{c.candidate_id}] {c.start_seconds:6.2f}s–{c.end_seconds:6.2f}s "
                f"({c.duration_seconds:5.1f}s) | score={c.score:.2f} | conf={c.confidence:.2f} | "
                f"action={c.action:9s} | mods={c.modalities_present}{prot}"
            )
            print(f"      why: {c.explanation}")
            if c.transcript_excerpt:
                print(f"      txt: {c.transcript_excerpt[:140]}")
    if manifest.trim_candidates:
        print("Trim Candidates (first 5):")
        for t in manifest.trim_candidates[:5]:
            print(
                f"  [{t.trim_id}] {t.start_seconds:6.2f}s–{t.end_seconds:6.2f}s "
                f"({t.duration_seconds:5.1f}s, conf={t.confidence:.2f}) — {t.reason}"
            )
    print(f"Manifest Cached : {Path(manifest.cache_dir) / f'fusion_{manifest.profile_name}_manifest.json'}")
    return 0


def cmd_direct(args: argparse.Namespace) -> int:
    root = get_project_root()
    config = load_config(project_root=root)
    logger = setup_logging(config, root)

    video_path = Path(args.video)
    if not video_path.is_absolute():
        video_path = (root / video_path).resolve()
    if not video_path.is_file():
        logger.error("Input video not found: %s", video_path)
        return 2

    try:
        overrides = parse_track_roles_arg(args.track_roles)
    except ValueError as exc:
        logger.error("Invalid --track-roles argument: %s", exc)
        return 2

    if args.target_duration is not None and args.target_duration <= 0:
        logger.error("--target-duration must be positive, got %s", args.target_duration)
        return 2

    try:
        plan = direct_story(
            source_path=video_path,
            config=config,
            project_root=root,
            profile_name=args.profile,
            target_duration_seconds=args.target_duration,
            user_instruction=args.instruction or "",
            provider_override=args.provider,
            model_override=args.model,
            ocr_enabled=False if args.no_ocr else None,
            track_role_overrides=overrides or None,
            force=args.force,
        )
    except Exception as exc:
        logger.error("Phase 6 AI Story Director failed: %s", exc)
        return 1

    if args.json:
        print(plan.model_dump_json(indent=2))
        return 0

    provider_info = (
        f"{plan.llm_provider}/{plan.llm_model}"
        if plan.llm_provider
        else "deterministic_offline"
    )
    print("=== Phase 6 AI Story Director Plan ===")
    print(f"Media ID        : {plan.media_id} (cache_hit={plan.cache_hit})")
    print(
        f"Profile / Mode  : {plan.profile_name} ({plan.pacing_style}) | "
        f"mode={plan.director_mode} ({provider_info})"
    )
    print(
        f"Duration Budget : planned={plan.planned_output_duration_seconds:.1f}s / "
        f"source={plan.source_duration_seconds:.1f}s ({plan.compression_ratio * 100:.1f}%)"
        + (f" | target={plan.target_duration_seconds:.1f}s" if plan.target_duration_seconds else "")
    )
    print(
        f"Decisions       : keep={plan.kept_count}, shorten={plan.shortened_count}, "
        f"remove={plan.removed_count}, review={plan.review_count} | "
        f"cuts/min={plan.estimated_cuts_per_minute:.1f} (within_budget={plan.pacing_within_budget}) | "
        f"chunks={len(plan.chunk_summaries)} | elapsed={plan.elapsed_seconds:.2f}s"
    )
    print(f"Vision          : {plan.narrative_summary}")
    if plan.decisions:
        print("Editorial Decisions (chronological):")
        for dec in plan.decisions[:20]:
            prot = " [DO_NOT_FRAGMENT]" if dec.do_not_fragment else ""
            ord_str = f"#{dec.target_order:02d}" if dec.target_order > 0 else " --"
            print(
                f"  [{dec.decision_id}->{dec.source_ref_id}] {ord_str} {dec.decision.upper():7s} "
                f"({dec.beat_role:11s}) {dec.start_seconds:6.2f}s–{dec.end_seconds:6.2f}s "
                f"({dec.planned_duration_seconds:5.1f}s) | prio={dec.priority_score:.2f} "
                f"conf={dec.confidence:.2f}{prot}"
            )
            print(f"      why: {dec.reason}")
            if dec.transcript_excerpt:
                print(f"      txt: {dec.transcript_excerpt[:140]}")
    print(f"Plan Cached     : {Path(plan.cache_dir) / f'editorial_plan_{plan.profile_name}.json'}")
    if plan.warnings:
        print("Warnings:")
        for w in plan.warnings:
            print(f"  - {w}")
    return 0


def cmd_rough_cut(args: argparse.Namespace) -> int:
    root = get_project_root()
    config = load_config(project_root=root)
    logger = setup_logging(config, root)

    video_path = Path(args.video)
    if not video_path.is_absolute():
        video_path = (root / video_path).resolve()
    if not video_path.is_file():
        logger.error("Input video not found: %s", video_path)
        return 2

    try:
        overrides = parse_track_roles_arg(args.track_roles)
    except ValueError as exc:
        logger.error("Invalid --track-roles argument: %s", exc)
        return 2

    if args.target_duration is not None and args.target_duration <= 0:
        logger.error("--target-duration must be positive, got %s", args.target_duration)
        return 2

    try:
        edm, report = run_rough_cut_pipeline(
            source_path=video_path,
            config=config,
            project_root=root,
            profile_name=args.profile,
            target_duration_seconds=args.target_duration,
            user_instruction=args.instruction or "",
            provider_override=args.provider,
            model_override=args.model,
            include_review=args.include_review,
            add_markers=not args.no_markers,
            export_fcpxml=args.export_fcpxml,
            dry_run=args.dry_run,
            project_name=args.project_name,
            timeline_name=args.timeline_name,
            ocr_enabled=False if args.no_ocr else None,
            track_role_overrides=overrides or None,
            force_direct=args.force_direct,
        )
    except Exception as exc:
        logger.error("Phase 7 automatic rough-cut failed: %s", exc)
        return 1

    if args.json:
        print(report.model_dump_json(indent=2))
        return 0 if report.success else 1

    print("=== Phase 7 Automatic Rough-Cut Result (V0.3 Core MVP) ===")
    print(f"Success         : {report.success} (dry_run={report.dry_run})")
    print(f"Media ID        : {report.media_id} | Profile: {edm.profile_name} ({edm.pacing_style})")
    print(
        f"Duration        : {edm.source_duration_seconds:.2f}s -> {edm.total_output_seconds:.2f}s "
        f"({edm.compression_ratio * 100:.1f}% kept | {len(edm.clips)} clips | "
        f"{edm.total_output_frames} frames @ {edm.nominal_fps} FPS)"
    )
    print(
        f"Pre-Validation  : valid={report.validation.is_valid} "
        f"(errors={report.validation.error_count}, warnings={report.validation.warning_count}, "
        f"cuts/min={report.validation.estimated_cuts_per_minute:.1f})"
    )
    if not report.dry_run:
        if report.resolve_info and report.resolve_info.connected:
            print(
                f"DaVinci Resolve : {report.resolve_info.product_name} {report.resolve_info.version_string} "
                f"| Project: {report.project_name} | Timeline: {report.timeline_name}"
            )
        if report.sync_validation:
            sv = report.sync_validation
            print(
                f"Resolve Audit   : clips={sv.observed_video_clips}/{sv.expected_video_clips} | "
                f"frames={sv.observed_timeline_duration_frames}/{sv.expected_total_frames} "
                f"(match={sv.duration_matches_expected}) | av_sync={sv.av_aligned_all_clips} "
                f"(audio_tracks={sv.audio_track_count}, items/track={sv.audio_items_per_track})"
            )
            print(
                f"Markers / Audio : markers={report.markers_applied}/{report.markers_requested} | "
                f"muted_tracks={report.muted_audio_tracks} | source_untouched={report.source_media_untouched}"
            )
    if edm.clips:
        print("Placed Clips (first 12):")
        for c in edm.clips[:12]:
            prot = " [PROTECTED]" if c.do_not_fragment else ""
            print(
                f"  [{c.clip_id}<-{c.source_ref_id}] {c.beat_role:11s} "
                f"src={c.source_start_seconds:6.2f}s–{c.source_end_seconds:6.2f}s "
                f"[{c.source_start_frame:5d},{c.source_end_frame:5d}) -> "
                f"out={c.output_start_seconds:6.2f}s–{c.output_end_seconds:6.2f}s ({c.duration_seconds:5.1f}s){prot}"
            )
    print(f"EDM Export      : {report.edm_path}")
    print(f"Cut Report (MD) : {report.cut_report_md_path}")
    if report.fcpxml_path:
        print(f"FCPXML Export   : {report.fcpxml_path}")
    if report.error:
        print(f"Error           : {report.error}")
    if report.warnings:
        print("Warnings:")
        for w in report.warnings[:8]:
            print(f"  - {w}")

    if args.with_subtitles and report.success:
        sub_manifest = generate_subtitles(
            source_path=video_path,
            config=config,
            project_root=root,
            profile_name=args.profile,
            style_name=args.subtitle_style,
            whisper_model=args.whisper_model,
            task=args.task,
            language=args.language,
            edm_override=edm,
            apply_to_resolve=not args.dry_run,
            resolve_project_name=report.project_name,
            resolve_timeline_name=report.timeline_name,
            ocr_enabled=False if args.no_ocr else None,
            track_role_overrides=overrides or None,
            force=True,
        )
        print("=== Phase 8 Attached Subtitles ===")
        print(
            f"Style / Cues    : {sub_manifest.style_name} (EN verified={sub_manifest.verified_context_used}, "
            f"laughs={sub_manifest.laughs_injected}) | {len(sub_manifest.cues)} cues "
            f"(words retained={sub_manifest.retained_words}/{sub_manifest.total_source_words}, "
            f"highlighted={sub_manifest.highlighted_word_count}) | sync_valid={sub_manifest.sync_validation.is_valid}"
        )
        print(f"SRT / ASS       : {sub_manifest.srt_path} | {sub_manifest.ass_path}")
        print(f"Fusion Template : {sub_manifest.fusion_template_path}")
        if sub_manifest.resolve_import:
            ri = sub_manifest.resolve_import
            print(
                f"Resolve Import  : media_pool={ri.srt_imported_to_media_pool} | "
                f"track_added={ri.subtitle_track_added} | items_placed={ri.subtitle_items_placed}"
            )
            for rw in ri.warnings:
                print(f"  - {rw}")

    if args.with_sfx and report.success:
        sfx_manifest = run_creative_sfx_pipeline(
            source_path=video_path,
            config=config,
            project_root=root,
            profile_name=args.profile,
            edm_override=edm,
            youtube_safe_only=False if args.allow_explicit else None,
            apply_to_resolve=not args.dry_run,
            resolve_project_name=report.project_name,
            resolve_timeline_name=report.timeline_name,
            ocr_enabled=False if args.no_ocr else None,
            track_role_overrides=overrides or None,
            force=True,
        )
        print("=== Phase 9 Attached Memes & SFX ===")
        print(
            f"Library / Beats : {sfx_manifest.library_total_assets} assets | "
            f"{sfx_manifest.candidate_beats_evaluated} beats -> "
            f"sfx={sfx_manifest.placed_sfx_count}, memes={sfx_manifest.placed_meme_count}, "
            f"skipped={sfx_manifest.skipped_beat_count} ({sfx_manifest.effective_sfx_per_minute:.1f}/min)"
        )
        for dec in [d for d in sfx_manifest.decisions if d.action == "place"][:10]:
            print(
                f"  [{dec.decision_id}] {dec.output_start_seconds:6.2f}s "
                f"-> {dec.asset_title} (score={dec.match_score:.2f}) — {dec.reason}"
            )
        if sfx_manifest.resolve_import and sfx_manifest.resolve_import.attempted:
            ri = sfx_manifest.resolve_import
            print(
                f"Resolve Import  : sfx_track={ri.sfx_track_name} | "
                f"sfx_placed={ri.sfx_placed}/{ri.sfx_requested} | "
                f"memes_placed={ri.memes_placed}/{ri.memes_requested} | error={ri.error}"
            )
    return 0 if report.success else 1


def cmd_subtitles(args: argparse.Namespace) -> int:
    root = get_project_root()
    config = load_config(project_root=root)
    logger = setup_logging(config, root)

    video_path = Path(args.video)
    if not video_path.is_absolute():
        video_path = (root / video_path).resolve()
    if not video_path.is_file():
        logger.error("Input video not found: %s", video_path)
        return 2

    try:
        overrides = parse_track_roles_arg(args.track_roles)
    except ValueError as exc:
        logger.error("Invalid --track-roles argument: %s", exc)
        return 2

    try:
        manifest = generate_subtitles(
            source_path=video_path,
            config=config,
            project_root=root,
            profile_name=args.profile,
            style_name=args.style,
            whisper_model=args.whisper_model,
            task=args.task,
            language=args.language,
            force_transcribe=args.force_transcribe,
            verifier_provider=args.verifier_provider,
            verifier_model=args.verifier_model,
            target_duration_seconds=args.target_duration,
            apply_to_resolve=args.apply_resolve,
            resolve_project_name=args.project_name,
            resolve_timeline_name=args.timeline_name,
            ocr_enabled=False if args.no_ocr else None,
            track_role_overrides=overrides or None,
            force=args.force,
        )
    except Exception as exc:
        logger.error("Phase 8 subtitle generation failed: %s", exc)
        return 1

    if args.json:
        print(manifest.model_dump_json(indent=2))
        return 0

    sv = manifest.sync_validation
    print("=== Phase 8 Intelligent Subtitle Engine Result ===")
    print(f"Media ID        : {manifest.media_id} (cache_hit={manifest.cache_hit})")
    print(f"Profile / Style : {manifest.profile_name} | style={manifest.style_name}")
    print(
        f"Remapping       : {manifest.retained_words}/{manifest.total_source_words} words kept "
        f"({manifest.dropped_cut_words} dropped in cuts) -> {len(manifest.cues)} cues "
        f"| highlighted={manifest.highlighted_word_count} | elapsed={manifest.elapsed_seconds:.2f}s"
    )
    print(
        f"Sync Audit      : valid={sv.is_valid} (oob={sv.out_of_bounds_count}, overlaps={sv.overlap_count}, "
        f"cut_crossings={sv.cut_boundary_crossing_count}, max_cps={sv.max_observed_cps})"
    )
    if manifest.cues:
        print("Subtitle Preview (first 10 cues):")
        for cue in manifest.cues[:10]:
            hl = f" [HL: {', '.join(cue.highlighted_words)}]" if cue.highlighted_words else ""
            print(
                f"  #{cue.cue_index:03d} [{cue.clip_id}] {cue.start_seconds:6.2f}s–{cue.end_seconds:6.2f}s "
                f"({cue.chars_per_second:4.1f} cps): {' / '.join(cue.lines)}{hl}"
            )
    print(f"SRT Export      : {manifest.srt_path}")
    print(f"ASS Export      : {manifest.ass_path}")
    print(f"Fusion Template : {manifest.fusion_template_path}")
    if manifest.resolve_import and manifest.resolve_import.attempted:
        ri = manifest.resolve_import
        print(
            f"Resolve Import  : connected={ri.connected} | project={ri.project_name} | "
            f"timeline={ri.timeline_name} | media_pool={ri.srt_imported_to_media_pool} | "
            f"sub_track={ri.subtitle_track_added} | placed={ri.subtitle_items_placed} | error={ri.error}"
        )
    if manifest.warnings:
        print("Warnings:")
        for w in manifest.warnings:
            print(f"  - {w}")
    return 0


def cmd_verify_subtitles(args: argparse.Namespace) -> int:
    root = get_project_root()
    config = load_config(project_root=root)
    logger = setup_logging(config, root)

    video_path = Path(args.video)
    if not video_path.is_absolute():
        video_path = (root / video_path).resolve()
    if not video_path.is_file():
        logger.error("Input video not found: %s", video_path)
        return 2

    try:
        overrides = parse_track_roles_arg(args.track_roles)
    except ValueError as exc:
        logger.error("Invalid --track-roles argument: %s", exc)
        return 2

    try:
        report = verify_transcript_pipeline(
            source_path=video_path,
            config=config,
            project_root=root,
            provider_override=args.provider,
            model_override=args.model,
            ocr_enabled=False if args.no_ocr else None,
            track_role_overrides=overrides or None,
            force=args.force,
        )
    except Exception as exc:
        logger.error("Subtitle verification failed: %s", exc)
        return 1

    if args.json:
        print(report.model_dump_json(indent=2))
        return 0

    print("=== Subtitle Verifier Agent Report ===")
    print(f"Media ID        : {report.media_id} (cache_hit={report.cache_hit})")
    print(f"Game / Topic    : {report.game_or_topic} (pack={report.game_pack_id}, mode={report.verifier_mode}, passes={report.extraction_passes_reconciled})")
    print(f"Glossary        : {', '.join(report.glossary_terms[:15])}")
    print(
        f"Summary         : {report.verified_segments_count}/{report.total_segments} verified | "
        f"dropped={report.dropped_hallucination_count} | repairs={report.repairs_applied} | "
        f"expressions={report.expressions_injected} | sfx_eligible={report.sfx_eligible_count} | "
        f"elapsed={report.elapsed_seconds:.2f}s"
    )
    sfx_segs = [s for s in report.segments if not s.was_dropped and s.sfx_eligible]
    if sfx_segs:
        print("SFX-Eligible Context Moments (first 12):")
        for s in sfx_segs[:12]:
            print(
                f"  [{s.segment_id}] {s.start:6.1f}s–{s.end:6.1f}s ({s.intent:14s}, tone={s.sfx_tone}): "
                f"{s.verified_text[:90]}"
            )
    return 0


def cmd_index_assets(args: argparse.Namespace) -> int:
    root = get_project_root()
    config = load_config(project_root=root)
    setup_logging(config, root)

    library = sync_project_asset_library(config, root)
    all_assets = library.list_assets()
    by_tone: dict[str, int] = {}
    explicit_count = 0
    for a in all_assets:
        by_tone[a.emotional_tone] = by_tone.get(a.emotional_tone, 0) + 1
        if a.explicit_language:
            explicit_count += 1

    print("=== Phase 9 Meme & SFX Asset Library ===")
    print(f"SQLite Index    : {library.db_path}")
    print(f"Total Assets    : {len(all_assets)} (youtube_safe={len(all_assets) - explicit_count}, explicit={explicit_count})")
    print(f"By Tone         : {dict(sorted(by_tone.items(), key=lambda kv: -kv[1]))}")

    if args.search:
        hits = library.search(
            query=args.search,
            category=args.category,
            youtube_safe_only=not args.allow_explicit,
            top_k=args.top_k,
        )
        print(f"Semantic Search : {args.search!r} (top {len(hits)}):")
        for h in hits:
            a = h.asset
            print(
                f"  - [{a.asset_id}] {a.title:36s} | tone={a.emotional_tone:14s} | "
                f"dur={a.duration_seconds:4.2f}s | score={h.total_score:.2f} ({h.match_reason})"
            )
    return 0


def cmd_add_sfx(args: argparse.Namespace) -> int:
    root = get_project_root()
    config = load_config(project_root=root)
    logger = setup_logging(config, root)

    video_path = Path(args.video)
    if not video_path.is_absolute():
        video_path = (root / video_path).resolve()
    if not video_path.is_file():
        logger.error("Input video not found: %s", video_path)
        return 2

    try:
        overrides = parse_track_roles_arg(args.track_roles)
    except ValueError as exc:
        logger.error("Invalid --track-roles argument: %s", exc)
        return 2

    try:
        manifest = run_creative_sfx_pipeline(
            source_path=video_path,
            config=config,
            project_root=root,
            profile_name=args.profile,
            target_duration_seconds=args.target_duration,
            youtube_safe_only=False if args.allow_explicit else None,
            apply_to_resolve=args.apply_resolve,
            resolve_project_name=args.project_name,
            resolve_timeline_name=args.timeline_name,
            ocr_enabled=False if args.no_ocr else None,
            track_role_overrides=overrides or None,
            force=args.force,
        )
    except Exception as exc:
        logger.error("Phase 9 Comedy & Creative Director failed: %s", exc)
        return 1

    if args.json:
        print(manifest.model_dump_json(indent=2))
        return 0

    print("=== Phase 9 Meme & Sound-Effect Intelligence Result ===")
    print(f"Media ID        : {manifest.media_id} (cache_hit={manifest.cache_hit})")
    print(
        f"Profile / Safe  : {manifest.profile_name} | youtube_safe_only={manifest.youtube_safe_only} "
        f"| library={manifest.library_total_assets} assets"
    )
    print(
        f"Summary         : {manifest.candidate_beats_evaluated} beats -> "
        f"placed_sfx={manifest.placed_sfx_count}, placed_memes={manifest.placed_meme_count}, "
        f"skipped={manifest.skipped_beat_count} ({manifest.effective_sfx_per_minute:.1f} SFX/min) "
        f"| elapsed={manifest.elapsed_seconds:.2f}s"
    )
    if manifest.decisions:
        print("Creative Decisions:")
        for d in manifest.decisions[:18]:
            if d.action == "place":
                print(
                    f"  [{d.decision_id}] PLACE  @{d.output_start_seconds:6.2f}s [{d.clip_id}] "
                    f"-> {d.asset_title} ({d.target_track_name}, score={d.match_score:.2f})"
                )
                print(f"      why: {d.reason}")
            else:
                print(
                    f"  [{d.decision_id}] SKIP   @{d.output_start_seconds:6.2f}s [{d.clip_id}] "
                    f"— {d.reason}"
                )
    if manifest.resolve_import and manifest.resolve_import.attempted:
        ri = manifest.resolve_import
        print(
            f"Resolve Import  : connected={ri.connected} | project={ri.project_name} | "
            f"timeline={ri.timeline_name} | sfx_track={ri.sfx_track_name} | "
            f"sfx_placed={ri.sfx_placed}/{ri.sfx_requested} | "
            f"memes_placed={ri.memes_placed}/{ri.memes_requested} | error={ri.error}"
        )
    if manifest.warnings:
        print("Warnings:")
        for w in manifest.warnings:
            print(f"  - {w}")
    return 0


def cmd_polish(args: argparse.Namespace) -> int:
    root = get_project_root()
    config = load_config(project_root=root)
    logger = setup_logging(config, root)

    video_path = Path(args.video)
    if not video_path.is_absolute():
        video_path = (root / video_path).resolve()
    if not video_path.is_file():
        logger.error("Input video not found: %s", video_path)
        return 2

    try:
        overrides = parse_track_roles_arg(args.track_roles)
    except ValueError as exc:
        logger.error("Invalid --track-roles argument: %s", exc)
        return 2

    music_path = Path(args.music).resolve() if args.music else None
    preview_out = Path(args.render_preview).resolve() if args.render_preview else None

    try:
        manifest = run_creative_edit_pipeline(
            source_path=video_path,
            config=config,
            project_root=root,
            profile_name=args.profile,
            preset_name=args.preset,
            intensity_override=args.intensity,
            music_asset_path=music_path,
            target_duration_seconds=args.target_duration,
            render_stems=args.render_stems,
            apply_to_resolve=args.apply_resolve,
            resolve_project_name=args.project_name,
            resolve_timeline_name=args.timeline_name,
            render_preview_mp4=preview_out,
            ocr_enabled=False if args.no_ocr else None,
            track_role_overrides=overrides or None,
            force=args.force,
        )
    except Exception as exc:
        logger.error("Phase 10 creative editing & audio mixing failed: %s", exc)
        return 1

    if args.json:
        print(manifest.model_dump_json(indent=2))
        return 0

    non_hard_tr = [t for t in manifest.transitions if t.transition_type != "hard_cut"]
    am = manifest.audio_mix
    print("=== Phase 10 Creative Editing & Audio Mixing Result (V0.5) ===")
    print(f"Media ID        : {manifest.media_id} (cache_hit={manifest.cache_hit})")
    print(
        f"Profile / Preset: {manifest.profile_name} | preset={manifest.preset_name} "
        f"(intensity={manifest.intensity_scale:.2f}) | elapsed={manifest.elapsed_seconds:.2f}s"
    )
    print(
        f"Visual FX       : {len(manifest.visual_effects)} planned | "
        f"Transitions: {len(non_hard_tr)} non-cut / {len(manifest.transitions)} boundaries | "
        f"Fusion Templates: {len(manifest.fusion_templates)}"
    )
    for fx in manifest.visual_effects[:12]:
        print(
            f"  [{fx.effect_id}] {fx.effect_type:16s} @{fx.output_start_seconds:6.2f}s-{fx.output_end_seconds:6.2f}s "
            f"(zoom={fx.zoom_factor:.2f}x, via={fx.resolve_strategy}) — {fx.reason}"
        )
    for tr in non_hard_tr[:8]:
        print(
            f"  [{tr.transition_id}] {tr.transition_type:14s} @{tr.output_time_seconds:6.2f}s "
            f"({tr.duration_seconds:.2f}s) — {tr.reason}"
        )
    print(
        f"Audio Mix       : target={am.target_integrated_lufs:.1f} LUFS (voice={am.dialogue_target_lufs:.1f} LUFS) | "
        f"voice_gain={am.voice_gain_db:+.1f} dB, game_gain={am.game_gain_db:+.1f} dB, "
        f"duck_windows={len(am.duck_windows)}, stems={len(am.processed_stems)}"
    )
    for m in am.track_measurements:
        print(
            f"  - A{m.track_index} [{m.track_role}]: measured={m.measured_integrated_lufs:.1f} LUFS "
            f"(peak={m.measured_peak_dbfs:.1f} dBFS) -> target={m.target_lufs:.1f} LUFS (gain={m.recommended_gain_db:+.1f} dB)"
        )
    if manifest.resolve_result and manifest.resolve_result.attempted:
        rr = manifest.resolve_result
        print(
            f"Resolve Apply   : connected={rr.connected} | zooms={rr.zooms_applied}/{rr.zooms_requested} | "
            f"freezes={rr.freeze_frames_placed}/{rr.freeze_frames_requested} | "
            f"tr_markers={rr.transition_markers_placed} | stems={rr.audio_stems_placed} | error={rr.error}"
        )
    if manifest.preview_mp4_path:
        print(f"Preview MP4     : {manifest.preview_mp4_path}")
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    root = get_project_root()
    config = load_config(project_root=root)
    logger = setup_logging(config, root)

    video_path = Path(args.video)
    if not video_path.is_absolute():
        video_path = (root / video_path).resolve()
    if not video_path.is_file():
        logger.error("Input video not found: %s", video_path)
        return 2

    try:
        overrides = parse_track_roles_arg(args.track_roles)
    except ValueError as exc:
        logger.error("Invalid --track-roles argument: %s", exc)
        return 2

    if args.max_iterations < 1 or args.max_iterations > 5:
        logger.error("--max-iterations must be between 1 and 5, got %s", args.max_iterations)
        return 2

    try:
        manifest = run_quality_audit_pipeline(
            source_path=video_path,
            config=config,
            project_root=root,
            profile_name=args.profile,
            preset_name=args.preset,
            target_duration_seconds=args.target_duration,
            auto_fix=not args.no_auto_fix,
            max_iterations=args.max_iterations,
            ocr_enabled=False if args.no_ocr else None,
            track_role_overrides=overrides or None,
            force=args.force,
        )
    except Exception as exc:
        logger.error("Phase 11 Quality Assurance & Self-Correction failed: %s", exc)
        return 1

    if args.json:
        print(manifest.model_dump_json(indent=2))
        return 0 if manifest.passed else 1

    print("=== Phase 11 Independent Quality Assurance & Self-Correction ===")
    print(f"Media ID        : {manifest.media_id} (cache_hit={manifest.cache_hit})")
    print(
        f"Profile / Preset: {manifest.profile_name} | preset={manifest.preset_name} | "
        f"auto_fix={manifest.auto_fix_enabled} (iterations={manifest.iterations_run}/{manifest.max_iterations})"
    )
    print(
        f"QA Verdict      : {'PASS' if manifest.passed else 'REVIEW REQUIRED'} | "
        f"score={manifest.initial_quality_score:.1f} -> {manifest.final_quality_score:.1f} / 100.0 | "
        f"elapsed={manifest.elapsed_seconds:.2f}s"
    )
    print(
        f"Findings        : initial={len(manifest.initial_findings)} -> "
        f"remaining={len(manifest.remaining_findings)} | "
        f"fixes_applied={len(manifest.corrective_actions)} | "
        f"human_review={len(manifest.human_review_items)}"
    )
    if manifest.iteration_history:
        print("Iteration Progression:")
        for it in manifest.iteration_history:
            print(
                f"  iter {it.iteration}: score={it.quality_score:5.1f} | "
                f"crit={it.critical_count} high={it.high_count} med={it.medium_count} low={it.low_count} | "
                f"applied={it.actions_applied}"
            )
    if manifest.corrective_actions:
        print("Applied Corrective Actions (first 12):")
        for act in manifest.corrective_actions[:12]:
            print(
                f"  [{act.action_id} iter={act.iteration}] {act.action_type:18s} "
                f"target={act.target_id} ({act.reason})"
            )
    if manifest.remaining_findings:
        print("Remaining Findings (first 12):")
        for f in manifest.remaining_findings[:12]:
            print(
                f"  [{f.finding_id}] {f.severity.upper():8s} ({f.category:19s}) "
                f"@{f.output_time_seconds:6.2f}s [{f.target_id}] — {f.description}"
            )
    if manifest.human_review_items:
        print("Human Review Queue (first 8):")
        for r in manifest.human_review_items[:8]:
            print(
                f"  [{r.review_id}] @{r.output_time_seconds:6.2f}s (conf={r.confidence:.2f}, {r.category}) "
                f"— {r.prompt_question} [Rec: {r.recommended_choice}]"
            )
    if manifest.corrected_edm_path:
        print(f"Corrected EDM   : {manifest.corrected_edm_path}")
    if manifest.audit_report_md_path:
        print(f"Audit Report MD : {manifest.audit_report_md_path}")
    return 0


def cmd_feedback(args: argparse.Namespace) -> int:
    root = get_project_root()
    config = load_config(project_root=root)
    logger = setup_logging(config, root)

    if args.diff_edm:
        ai_path = Path(args.diff_edm[0])
        ed_path = Path(args.diff_edm[1])
        if not ai_path.is_absolute():
            ai_path = (root / ai_path).resolve()
        if not ed_path.is_absolute():
            ed_path = (root / ed_path).resolve()
        if not ai_path.is_file() or not ed_path.is_file():
            logger.error("EDM file(s) not found: %s | %s", ai_path, ed_path)
            return 2

        diff, prof = ingest_edm_diff_feedback(
            project_root=root,
            ai_edm_path=ai_path,
            edited_edm_path=ed_path,
            user_profile_id=args.user_profile,
            auto_retrain=not args.no_retrain,
            min_model_samples=args.min_samples,
        )
        if args.json:
            print(diff.model_dump_json(indent=2))
            return 0
        print("=== Phase 12 Implicit Feedback Extracted from Timeline Diff ===")
        print(f"User Profile    : {diff.user_profile_id} | Content: {diff.content_profile} | Media: {diff.media_id}")
        print(
            f"Clip Changes    : ai={diff.ai_clip_count} -> edited={diff.edited_clip_count} | "
            f"approved={diff.approved_untouched_count}, rejected={diff.rejected_deleted_count}, "
            f"extended={diff.extended_clip_count}, shortened={diff.shortened_clip_count} "
            f"(mean_delta={diff.mean_duration_delta_seconds:+.2f}s)"
        )
        if prof is not None:
            print(
                f"Profile Updated : total_events={prof.total_feedback_events} | "
                f"pacing_mult={prof.pacing_duration_multiplier:.2f}x | "
                f"model_active={bool(prof.preference_model and prof.preference_model.activated)}"
            )
        return 0

    if not args.target_type or not args.target_id or not args.action:
        logger.error("Provide either --diff-edm <ai.json> <edited.json> OR --target-type, --target-id, and --action.")
        return 2

    metadata = {"emotional_tone": args.tone} if args.tone else {}
    rec, prof = record_explicit_feedback(
        project_root=root,
        user_profile_id=args.user_profile,
        content_profile=args.content_profile,
        target_type=args.target_type,
        target_id=args.target_id,
        action=args.action,
        media_id=args.media_id or "",
        numeric_value=args.value,
        text_value=args.text,
        metadata=metadata,
        note=args.note or "",
        auto_retrain=not args.no_retrain,
        min_model_samples=args.min_samples,
    )
    if args.json:
        print(rec.model_dump_json(indent=2))
        return 0

    print("=== Phase 12 Feedback Recorded ===")
    print(
        f"Event           : [{rec.feedback_id}] profile={rec.user_profile_id} ({rec.content_profile}) | "
        f"{rec.target_type}:{rec.target_id} -> {rec.action}"
    )
    if prof is not None:
        print(
            f"Profile State   : total_events={prof.total_feedback_events} | "
            f"pacing={prof.pacing_duration_multiplier:.2f}x | "
            f"sfx_freq={prof.sfx_frequency_multiplier:.2f}x | "
            f"blocked_sfx={len(prof.blocked_sfx_ids)} | "
            f"model_active={bool(prof.preference_model and prof.preference_model.activated)}"
        )
    return 0


def cmd_personalize(args: argparse.Namespace) -> int:
    root = get_project_root()
    config = load_config(project_root=root)
    logger = setup_logging(config, root)

    if args.list_profiles:
        profs = list_personal_profiles(root)
        print("=== Personal Editing Profiles ===")
        print(f"Profiles ({len(profs)}): {', '.join(profs) if profs else '(none yet)'}")
        return 0

    if args.reset:
        store = get_feedback_store(root)
        deleted = store.delete_profile_feedback(args.user_profile)
        print(f"Cleared {deleted} feedback event(s) for user profile '{args.user_profile}'.")

    preview_path: Path | None = None
    if args.preview_video:
        preview_path = Path(args.preview_video)
        if not preview_path.is_absolute():
            preview_path = (root / preview_path).resolve()
        if not preview_path.is_file():
            logger.error("Preview video not found: %s", preview_path)
            return 2

    try:
        overrides = parse_track_roles_arg(args.track_roles)
    except ValueError as exc:
        logger.error("Invalid --track-roles argument: %s", exc)
        return 2

    report = train_and_evaluate_personal_profile(
        project_root=root,
        user_profile_id=args.user_profile,
        min_model_samples=args.min_samples,
        preview_video=preview_path,
        preview_content_profile=args.content_profile,
        config=config,
        track_role_overrides=overrides or None,
    )

    if args.json:
        print(report.model_dump_json(indent=2))
        return 0

    p = report.profile
    m = p.preference_model
    print("=== Phase 12 Personalized Editing Intelligence (Milestone V0.8) ===")
    print(f"Personal Profile: {p.profile_id} ({p.display_name}) | feedback_events={p.total_feedback_events}")
    print(
        f"Pacing Learned  : duration_mult={p.pacing_duration_multiplier:.2f}x | "
        f"bridge_mult={p.bridge_gap_multiplier:.2f}x | prefer_immersion={p.prefer_immersion}"
    )
    print(
        f"SFX Taste       : freq_mult={p.sfx_frequency_multiplier:.2f}x | "
        f"cooldown_delta={p.sfx_cooldown_delta_seconds:+.1f}s | "
        f"favorites={len(p.preferred_sfx_ids)} | blocked={len(p.blocked_sfx_ids)}"
    )
    if p.preferred_subtitle_styles or p.preferred_creative_presets or p.effect_intensity_overrides:
        print(
            f"Style Defaults  : subtitles={p.preferred_subtitle_styles} | "
            f"presets={p.preferred_creative_presets} | intensity={p.effect_intensity_overrides}"
        )
    if m is not None:
        print(
            f"Preference Model: backend={m.model_backend} | samples={m.total_samples} "
            f"(train={m.train_samples}, val={m.val_samples}) | "
            f"val_auc={m.val_roc_auc:.3f} vs baseline={m.baseline_roc_auc:.3f} "
            f"(gain={m.auc_gain_vs_baseline:+.3f}) | activated={m.activated}"
        )
        print(f"Gate Reason     : {m.activation_reason}")
    if report.top_positive_features or report.top_negative_features:
        print(f"Liked Signals   : {', '.join(report.top_positive_features) or 'none'}")
        print(f"Disliked Signals: {', '.join(report.top_negative_features) or 'none'}")
    if report.reranked_preview:
        print("Personalized Highlight Preview (top 6):")
        for item in report.reranked_preview[:6]:
            print(
                f"  #{item['new_rank']:02d} (was #{item['old_rank']:02d}) [{item['candidate_id']}] "
                f"{item['start_seconds']:6.1f}s-{item['end_seconds']:6.1f}s | "
                f"score {item['old_score']:.3f} -> {item['new_score']:.3f} | {item['excerpt']}"
            )
    print(f"Profile Saved   : {report.profile_path}")
    print(f"Feedback DB     : {report.feedback_db_path}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import threading
    import webbrowser

    import uvicorn

    from backend.app import create_app

    root = get_project_root()
    config = load_config(project_root=root)
    setup_logging(config, root)

    url = f"http://{args.host}:{args.port}"
    print(f"=== Auto Video Editing AI Studio (Phase 13) ===")
    print(f"Studio UI URL   : {url}")
    print(f"API Docs (JSON) : {url}/docs")
    print("Press Ctrl+C to stop the Studio server.")

    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()

    app = create_app(project_root=root, config=config)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    from core.benchmark import run_pipeline_benchmark

    root = get_project_root()
    config = load_config(project_root=root)
    logger = setup_logging(config, root)

    video_path = Path(args.video)
    if not video_path.is_absolute():
        video_path = (root / video_path).resolve()
    if not video_path.is_file():
        logger.error("Input video not found: %s", video_path)
        return 2

    try:
        overrides = parse_track_roles_arg(args.track_roles)
    except ValueError as exc:
        logger.error("Invalid --track-roles argument: %s", exc)
        return 2

    report = run_pipeline_benchmark(
        source_path=video_path,
        config=config,
        project_root=root,
        profile_name=args.profile,
        preset_name=args.preset,
        target_duration_seconds=args.target_duration,
        track_role_overrides=overrides or None,
        force=args.force,
    )
    if args.save_report:
        out = Path(args.save_report)
        if not out.is_absolute():
            out = (root / out).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    if args.json:
        print(report.model_dump_json(indent=2))
        return 0 if report.passed else 1

    print("=== Phase 14 Hardware & Pipeline Benchmark (V1.0) ===")
    print(f"Video           : {report.source_video_path}")
    print(f"Status / Total  : {'PASS' if report.passed else 'FAIL'} | elapsed={report.total_elapsed_seconds:.2f}s")
    print(
        f"Host RAM / RSS  : total={report.memory_after.total_ram_mb:.0f} MiB | "
        f"avail={report.memory_after.available_ram_mb:.0f} MiB | "
        f"proc_rss={report.memory_after.process_rss_mb:.1f} MiB (peak={report.memory_after.process_peak_rss_mb:.1f} MiB)"
    )
    print(
        f"GPU VRAM        : {report.gpu_after.name or 'CPU'} | "
        f"free={report.gpu_after.free_vram_mb}/{report.gpu_after.total_vram_mb} MiB"
    )
    print(
        f"Workspace Disk  : total={report.storage.total_mb:.1f} MiB "
        f"(cache={report.storage.cache_mb:.1f} MiB, exports={report.storage.exports_mb:.1f} MiB, "
        f"media_folders={report.storage.media_cache_folders})"
    )
    print("Stage Timings:")
    for st in report.stages:
        print(f"  - {st.stage_name:18s} [{st.status:9s}] {st.elapsed_seconds:6.2f}s — {st.message}")
    if args.save_report:
        print(f"Saved Report    : {args.save_report}")
    return 0 if report.passed else 1


def cmd_cache_prune(args: argparse.Namespace) -> int:
    from core.resource_manager import compute_workspace_storage_summary, prune_workspace_cache

    root = get_project_root()
    config = load_config(project_root=root)
    setup_logging(config, root)

    before = compute_workspace_storage_summary(root)
    report = prune_workspace_cache(
        project_root=root,
        max_age_days=args.max_age_days,
        keep_recent_media=args.keep_recent,
        dry_run=not args.apply,
    )
    if args.json:
        print(report.model_dump_json(indent=2))
        return 0

    print("=== Phase 14 Workspace Storage & Cache Management ===")
    print(
        f"Workspace Disk  : total={before.total_mb:.1f} MiB "
        f"(cache={before.cache_mb:.1f} MiB, exports={before.exports_mb:.1f} MiB, "
        f"profiles={before.profiles_mb:.1f} MiB, media_folders={before.media_cache_folders})"
    )
    print(
        f"Prune Mode      : {'APPLY (deleted)' if not report.dry_run else 'DRY-RUN (preview only)'} | "
        f"scanned={report.scanned_media_folders}, kept={report.kept_media_folders}, "
        f"pruned={len(report.pruned_media_folders)}, reclaimable={report.reclaimed_mb:.2f} MiB"
    )
    print(f"Protected DBs   : {', '.join(report.protected_files)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ave",
        description="Auto Video Editing AI — CLI (V1.0 — Phases 0–14)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_env = sub.add_parser("check-env", help="Verify environment, paths, disk space, and optional Resolve ping")
    p_env.add_argument("--live-resolve", action="store_true", help="Attempt live connection to DaVinci Resolve")
    p_env.add_argument("--json", action="store_true", help="Output JSON instead of human-readable text")
    p_env.set_defaults(func=cmd_check_env)

    p_demo = sub.add_parser("phase0-demo", help="Run isolated Phase 0 3-clip timeline prototype in DaVinci Resolve")
    p_demo.add_argument("--video", required=True, help="Path to sample video file")
    p_demo.add_argument(
        "--ranges",
        default=None,
        help="Optional 3 half-open [start,end) source frame ranges, e.g. '0:60,120:180,240:300' (auto-derived if omitted)",
    )
    p_demo.add_argument("--skip-fcpxml", action="store_true", help="Skip FCPXML 1.10 ImportTimelineFromFile spike")
    p_demo.add_argument("--save-report", default=None, help="Optional path to save JSON evidence report")
    p_demo.set_defaults(func=cmd_phase0_demo)

    p_ingest = sub.add_parser(
        "ingest",
        help="Phase 1: Probe video, detect VFR, extract all audio tracks, and classify track roles",
    )
    p_ingest.add_argument("--video", required=True, help="Path to raw video recording")
    p_ingest.add_argument(
        "--track-roles",
        default=None,
        help="Optional comma-separated role overrides, e.g. '1:full_mix,2:mic,3:game_audio'",
    )
    p_ingest.add_argument(
        "--vfr-policy",
        choices=["warn", "conform"],
        default=None,
        help="Override VFR handling policy (warn vs non-destructive CFR conform)",
    )
    p_ingest.add_argument("--force", action="store_true", help="Bypass cache and re-run ingestion")
    p_ingest.add_argument("--json", action="store_true", help="Print full MediaAssetManifest as JSON")
    p_ingest.set_defaults(func=cmd_ingest)

    p_tx = sub.add_parser(
        "transcribe",
        help="Phase 2: Run Silero VAD and word-level faster-whisper transcription across voice tracks",
    )
    p_tx.add_argument("--video", required=True, help="Path to raw video recording")
    p_tx.add_argument("--model", default=None, help="Whisper model size (e.g., tiny, base, small, medium, large-v3-turbo)")
    p_tx.add_argument("--device", choices=["auto", "cuda", "cpu"], default=None, help="Compute device")
    p_tx.add_argument("--compute-type", default=None, help="CTranslate2 compute type (auto, float16, int8_float16, int8)")
    p_tx.add_argument("--task", choices=["translate", "transcribe"], default=None, help="Whisper task: 'translate' (default -> English) or 'transcribe'")
    p_tx.add_argument("--language", default=None, help="Source language code ('auto', 'en', 'hi', etc.)")
    p_tx.add_argument("--passes", type=int, choices=[1, 2, 3], default=None, help="Number of Whisper extraction passes to reconcile (default from config: 3)")
    p_tx.add_argument("--tracks", default=None, help="Optional comma-separated 1-based audio tracks to transcribe (e.g., '2,3')")
    p_tx.add_argument("--track-roles", default=None, help="Optional Phase 1 track role overrides")
    p_tx.add_argument("--force", action="store_true", help="Bypass transcript cache and re-run")
    p_tx.add_argument("--json", action="store_true", help="Print full TranscriptManifest as JSON")
    p_tx.set_defaults(func=cmd_transcribe)

    p_bench = sub.add_parser(
        "benchmark-whisper",
        help="Phase 2: Benchmark faster-whisper models on local GPU (CUDA) vs CPU",
    )
    p_bench.add_argument("--video", required=True, help="Path to sample video recording")
    p_bench.add_argument("--models", default="tiny,small", help="Comma-separated model sizes (default: 'tiny,small')")
    p_bench.add_argument("--devices", default="cuda,cpu", help="Comma-separated devices (default: 'cuda,cpu')")
    p_bench.add_argument("--save-report", default=None, help="Optional output JSON report path")
    p_bench.set_defaults(func=cmd_benchmark_whisper)

    p_audio = sub.add_parser(
        "analyze-audio",
        help="Phase 3: Extract vocal pitch/baseline, emotional intensity, and acoustic events",
    )
    p_audio.add_argument("--video", required=True, help="Path to raw video recording")
    p_audio.add_argument("--tracks", default=None, help="Optional comma-separated 1-based audio tracks to analyze")
    p_audio.add_argument("--track-roles", default=None, help="Optional Phase 1 track role overrides")
    p_audio.add_argument("--step-seconds", type=float, default=None, help="Timeline sampling step in seconds (default: 0.5)")
    p_audio.add_argument("--force", action="store_true", help="Bypass Phase 3 cache and re-run")
    p_audio.add_argument("--json", action="store_true", help="Print full AudioIntelligenceManifest as JSON")
    p_audio.set_defaults(func=cmd_analyze_audio)

    p_vis = sub.add_parser(
        "analyze-visual",
        help="Phase 4: Coarse-to-fine scene cuts, motion, HUD ROI changes, selective OCR, and visual plugins",
    )
    p_vis.add_argument("--video", required=True, help="Path to raw video recording")
    p_vis.add_argument("--sample-fps", type=float, default=None, help="Frame sampling rate in FPS (default: 2.0)")
    p_vis.add_argument(
        "--plugins",
        default=None,
        help="Comma-separated plugins (e.g., 'generic_gameplay,fps_hud' or 'generic_gameplay,tutorial_screen')",
    )
    p_vis.add_argument("--no-ocr", action="store_true", help="Disable selective RapidOCR pass")
    p_vis.add_argument("--extract-keyframes", action="store_true", help="Save selective JPEG keyframes to cache")
    p_vis.add_argument("--force", action="store_true", help="Bypass Phase 4 cache and re-run")
    p_vis.add_argument("--json", action="store_true", help="Print full VisualIntelligenceManifest as JSON")
    p_vis.set_defaults(func=cmd_analyze_visual)

    p_fuse = sub.add_parser(
        "fuse",
        help="Phase 5: Fuse transcript, audio, and visual intelligence into ranked candidate highlights",
    )
    p_fuse.add_argument("--video", required=True, help="Path to raw video recording")
    p_fuse.add_argument(
        "--profile",
        default="gameplay",
        help=f"Editing profile name or YAML path (available: {', '.join(list_available_profiles(get_project_root()))})",
    )
    p_fuse.add_argument("--no-transcript", action="store_true", help="Skip Phase 2 transcript modality")
    p_fuse.add_argument("--no-audio", action="store_true", help="Skip Phase 3 audio modality")
    p_fuse.add_argument("--no-visual", action="store_true", help="Skip Phase 4 visual modality")
    p_fuse.add_argument("--no-ocr", action="store_true", help="Disable RapidOCR during Phase 4 visual pass")
    p_fuse.add_argument("--track-roles", default=None, help="Optional Phase 1 track role overrides")
    p_fuse.add_argument("--force", action="store_true", help="Bypass Phase 5 cache and re-run fusion")
    p_fuse.add_argument("--json", action="store_true", help="Print full MultimodalFusionManifest as JSON")
    p_fuse.set_defaults(func=cmd_fuse)

    p_dir = sub.add_parser(
        "direct",
        help="Phase 6: Generate a structured AI Story Director editorial plan (offline, local Ollama, or cloud LLM)",
    )
    p_dir.add_argument("--video", required=True, help="Path to raw video recording")
    p_dir.add_argument(
        "--profile",
        default="gameplay",
        help=f"Editing profile name or YAML path (available: {', '.join(list_available_profiles(get_project_root()))})",
    )
    p_dir.add_argument(
        "--target-duration",
        type=float,
        default=None,
        help="Optional target output duration in seconds (e.g., 45 or 600)",
    )
    p_dir.add_argument(
        "--provider",
        choices=["offline", "ollama", "gemini", "openai", "anthropic"],
        default=None,
        help="Override Story Director provider (default from config: offline)",
    )
    p_dir.add_argument(
        "--model",
        default=None,
        help="Optional model name override (e.g., qwen2.5:3b, gemini-2.5-flash)",
    )
    p_dir.add_argument(
        "--instruction",
        default="",
        help="Optional natural-language editing note (e.g., 'Focus on boss fights and funny reactions')",
    )
    p_dir.add_argument("--no-ocr", action="store_true", help="Disable RapidOCR if Phase 4 has not run yet")
    p_dir.add_argument("--track-roles", default=None, help="Optional Phase 1 track role overrides")
    p_dir.add_argument("--force", action="store_true", help="Bypass Phase 6 cache and regenerate editorial plan")
    p_dir.add_argument("--json", action="store_true", help="Print full EditorialPlanManifest as JSON")
    p_dir.set_defaults(func=cmd_direct)

    p_cut = sub.add_parser(
        "rough-cut",
        help="Phase 7 (V0.3 MVP): Build validated EDM, cut report, and editable DaVinci Resolve rough-cut timeline",
    )
    p_cut.add_argument("--video", required=True, help="Path to raw video recording")
    p_cut.add_argument(
        "--profile",
        default="gameplay",
        help=f"Editing profile name or YAML path (available: {', '.join(list_available_profiles(get_project_root()))})",
    )
    p_cut.add_argument("--target-duration", type=float, default=None, help="Optional target output duration in seconds")
    p_cut.add_argument(
        "--provider",
        choices=["offline", "ollama", "gemini", "openai", "anthropic"],
        default=None,
        help="Override Story Director provider (default from config: offline)",
    )
    p_cut.add_argument("--model", default=None, help="Optional LLM model override")
    p_cut.add_argument("--instruction", default="", help="Optional natural-language editing note")
    p_cut.add_argument("--include-review", action="store_true", help="Include 'review'-flagged clips in rough cut")
    p_cut.add_argument("--no-markers", action="store_true", help="Do not add editorial beat markers on timeline")
    p_cut.add_argument("--export-fcpxml", action="store_true", help="Also export an FCPXML 1.10 interchange file")
    p_cut.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate and validate EDM + Cut Report without executing in DaVinci Resolve",
    )
    p_cut.add_argument("--project-name", default=None, help="Optional isolated DaVinci Resolve project name")
    p_cut.add_argument("--timeline-name", default=None, help="Optional DaVinci Resolve timeline name")
    p_cut.add_argument("--no-ocr", action="store_true", help="Disable RapidOCR if Phase 4 has not run yet")
    p_cut.add_argument("--track-roles", default=None, help="Optional Phase 1 track role overrides")
    p_cut.add_argument("--force-direct", action="store_true", help="Bypass Phase 6 cache before building EDM")
    p_cut.add_argument("--with-subtitles", action="store_true", help="Also generate and attach Phase 8 subtitles")
    p_cut.add_argument(
        "--subtitle-style",
        choices=sorted(SUBTITLE_STYLES.keys()),
        default=None,
        help="Optional Phase 8 subtitle style preset when --with-subtitles is used",
    )
    p_cut.add_argument(
        "--task",
        choices=["translate", "transcribe"],
        default=None,
        help="Whisper task: 'translate' (default -> English) or 'transcribe'",
    )
    p_cut.add_argument("--whisper-model", default=None, help="Optional Whisper model override for subtitles (e.g., medium)")
    p_cut.add_argument("--language", default=None, help="Optional Whisper source language override (e.g., auto, en, hi)")
    p_cut.add_argument("--with-sfx", action="store_true", help="Also plan and attach Phase 9 contextual SFX/memes")
    p_cut.add_argument("--allow-explicit", action="store_true", help="Allow explicit-language SFX/memes (overrides youtube_safe_only)")
    p_cut.add_argument("--json", action="store_true", help="Print full RoughCutExecutionReport as JSON")
    p_cut.set_defaults(func=cmd_rough_cut)

    p_sub = sub.add_parser(
        "subtitles",
        help="Phase 8: Remap word-level subtitles onto edited cuts, export SRT/ASS/Fusion Text+, and import to Resolve",
    )
    p_sub.add_argument("--video", required=True, help="Path to raw video recording")
    p_sub.add_argument(
        "--profile",
        default="gameplay",
        help=f"Editing profile name or YAML path (available: {', '.join(list_available_profiles(get_project_root()))})",
    )
    p_sub.add_argument(
        "--style",
        choices=sorted(SUBTITLE_STYLES.keys()),
        default=None,
        help="Subtitle style preset (auto-selected from profile if omitted)",
    )
    p_sub.add_argument(
        "--task",
        choices=["translate", "transcribe"],
        default=None,
        help="Whisper task: 'translate' (default -> clean English) or 'transcribe'",
    )
    p_sub.add_argument("--whisper-model", default=None, help="Whisper model override (e.g., medium, small, large-v3-turbo)")
    p_sub.add_argument("--language", default=None, help="Whisper source language mode (e.g., auto, en, hi)")
    p_sub.add_argument("--verifier-provider", choices=["offline", "ollama", "gemini", "openai", "anthropic"], default=None, help="Optional LLM provider for Subtitle Verifier Agent")
    p_sub.add_argument("--verifier-model", default=None, help="Optional model name for Subtitle Verifier Agent")
    p_sub.add_argument("--force-transcribe", action="store_true", help="Re-run Phase 2 Whisper transcription before building subtitles")
    p_sub.add_argument("--target-duration", type=float, default=None, help="Optional target rough-cut duration in seconds")
    p_sub.add_argument("--apply-resolve", action="store_true", help="Import generated .srt into DaVinci Resolve project")
    p_sub.add_argument("--project-name", default=None, help="Target Resolve project name (defaults to active AVE_* project)")
    p_sub.add_argument("--timeline-name", default=None, help="Target Resolve timeline name (defaults to active timeline)")
    p_sub.add_argument("--no-ocr", action="store_true", help="Disable RapidOCR if Phase 4 has not run yet")
    p_sub.add_argument("--track-roles", default=None, help="Optional Phase 1 track role overrides")
    p_sub.add_argument("--force", action="store_true", help="Bypass Phase 8 subtitle cache")
    p_sub.add_argument("--json", action="store_true", help="Print full SubtitleManifest as JSON")
    p_sub.set_defaults(func=cmd_subtitles)

    p_ver = sub.add_parser(
        "verify-subtitles",
        help="Run Subtitle Verifier Agent: repair English/gaming terms, detect [laughs], and develop SFX context",
    )
    p_ver.add_argument("--video", required=True, help="Path to raw video recording")
    p_ver.add_argument("--provider", choices=["offline", "ollama", "gemini", "openai", "anthropic"], default=None, help="Optional LLM verifier provider (default: offline)")
    p_ver.add_argument("--model", default=None, help="Optional LLM model override")
    p_ver.add_argument("--no-ocr", action="store_true", help="Disable RapidOCR if Phase 4 has not run yet")
    p_ver.add_argument("--track-roles", default=None, help="Optional Phase 1 track role overrides")
    p_ver.add_argument("--force", action="store_true", help="Bypass verifier cache")
    p_ver.add_argument("--json", action="store_true", help="Print full VerifiedTranscriptReport as JSON")
    p_ver.set_defaults(func=cmd_verify_subtitles)

    p_idx = sub.add_parser(
        "index-assets",
        help="Phase 9: Sync local Meme & SFX folders into SQLite semantic index and test queries",
    )
    p_idx.add_argument("--search", default=None, help="Optional semantic query to test (e.g. 'shocked vine boom')")
    p_idx.add_argument(
        "--category",
        choices=["sound_effect", "meme_video", "meme_image", "overlay", "music"],
        default=None,
        help="Optional asset category filter",
    )
    p_idx.add_argument("--allow-explicit", action="store_true", help="Include explicit-language assets in search")
    p_idx.add_argument("--top-k", type=int, default=5, help="Max search hits to display (default: 5)")
    p_idx.set_defaults(func=cmd_index_assets)

    p_sfx = sub.add_parser(
        "add-sfx",
        help="Phase 9: Context-aware Meme & Sound-Effect placement with Taste Rules and Resolve track import",
    )
    p_sfx.add_argument("--video", required=True, help="Path to raw video recording")
    p_sfx.add_argument(
        "--profile",
        default="gameplay",
        help=f"Editing profile name or YAML path (available: {', '.join(list_available_profiles(get_project_root()))})",
    )
    p_sfx.add_argument("--target-duration", type=float, default=None, help="Optional target rough-cut duration in seconds")
    p_sfx.add_argument("--allow-explicit", action="store_true", help="Allow explicit-language SFX/memes")
    p_sfx.add_argument("--apply-resolve", action="store_true", help="Place selected SFX/memes onto editable Resolve tracks")
    p_sfx.add_argument("--project-name", default=None, help="Target Resolve project name (defaults to active AVE_* project)")
    p_sfx.add_argument("--timeline-name", default=None, help="Target Resolve timeline name (defaults to active timeline)")
    p_sfx.add_argument("--no-ocr", action="store_true", help="Disable RapidOCR if Phase 4 has not run yet")
    p_sfx.add_argument("--track-roles", default=None, help="Optional Phase 1 track role overrides")
    p_sfx.add_argument("--force", action="store_true", help="Bypass Phase 9 placement cache")
    p_sfx.add_argument("--json", action="store_true", help="Print full CreativePlacementManifest as JSON")
    p_sfx.set_defaults(func=cmd_add_sfx)

    p_pol = sub.add_parser(
        "polish",
        help="Phase 10 (V0.5): Creative editing (zooms, freeze frames, transitions, Fusion macros) & LUFS audio mixing",
    )
    p_pol.add_argument("--video", required=True, help="Path to raw video recording")
    p_pol.add_argument(
        "--profile",
        default="gameplay",
        help=f"Editing profile name or YAML path (available: {', '.join(list_available_profiles(get_project_root()))})",
    )
    p_pol.add_argument(
        "--preset",
        choices=sorted(CREATIVE_PRESETS.keys()),
        default=None,
        help="Creative editing preset (auto-selected from profile if omitted)",
    )
    p_pol.add_argument(
        "--intensity",
        type=float,
        default=None,
        help="User effect intensity multiplier 0.0 (off) to 1.5 (hype)",
    )
    p_pol.add_argument("--music", default=None, help="Optional background music audio file path")
    p_pol.add_argument("--target-duration", type=float, default=None, help="Optional target rough-cut duration in seconds")
    p_pol.add_argument("--render-stems", action="store_true", help="Render normalized/ducked stereo WAV stems via FFmpeg")
    p_pol.add_argument("--apply-resolve", action="store_true", help="Apply zooms, freeze stills, transition markers, and audio stems in Resolve")
    p_pol.add_argument("--render-preview", default=None, help="Optional path to render polished playable MP4 preview")
    p_pol.add_argument("--project-name", default=None, help="Target Resolve project name (defaults to active AVE_* project)")
    p_pol.add_argument("--timeline-name", default=None, help="Target Resolve timeline name (defaults to active timeline)")
    p_pol.add_argument("--no-ocr", action="store_true", help="Disable RapidOCR if Phase 4 has not run yet")
    p_pol.add_argument("--track-roles", default=None, help="Optional Phase 1 track role overrides")
    p_pol.add_argument("--force", action="store_true", help="Bypass Phase 10 creative edit cache")
    p_pol.add_argument("--json", action="store_true", help="Print full CreativeEditManifest as JSON")
    p_pol.set_defaults(func=cmd_polish)

    p_aud = sub.add_parser(
        "audit",
        help="Phase 11: Independent Quality Assurance audit, bounded self-correction loop, and human review queue",
    )
    p_aud.add_argument("--video", required=True, help="Path to raw video recording")
    p_aud.add_argument(
        "--profile",
        default="gameplay",
        help=f"Editing profile name or YAML path (available: {', '.join(list_available_profiles(get_project_root()))})",
    )
    p_aud.add_argument(
        "--preset",
        choices=sorted(CREATIVE_PRESETS.keys()),
        default=None,
        help="Creative editing preset to audit (auto-selected from profile if omitted)",
    )
    p_aud.add_argument("--target-duration", type=float, default=None, help="Optional target rough-cut duration in seconds")
    p_aud.add_argument("--no-auto-fix", action="store_true", help="Audit only without running bounded self-correction")
    p_aud.add_argument("--max-iterations", type=int, default=3, help="Max bounded self-correction passes (1..5, default: 3)")
    p_aud.add_argument("--no-ocr", action="store_true", help="Disable RapidOCR if Phase 4 has not run yet")
    p_aud.add_argument("--track-roles", default=None, help="Optional Phase 1 track role overrides")
    p_aud.add_argument("--force", action="store_true", help="Bypass Phase 11 QA cache")
    p_aud.add_argument("--json", action="store_true", help="Print full QualityAuditManifest as JSON")
    p_aud.set_defaults(func=cmd_audit)

    p_fb = sub.add_parser(
        "feedback",
        help="Phase 12: Record explicit editing feedback or extract implicit feedback from AI vs edited EDM diffs",
    )
    p_fb.add_argument("--user-profile", default="default", help="Personal user profile ID (default: 'default')")
    p_fb.add_argument("--content-profile", default="gameplay", help="Content profile context (e.g., gameplay, tutorial)")
    p_fb.add_argument(
        "--diff-edm",
        nargs=2,
        metavar=("AI_EDM_JSON", "EDITED_EDM_JSON"),
        default=None,
        help="Diff an AI-generated EDM against a user-modified EDM to infer approve/reject/trim feedback",
    )
    p_fb.add_argument(
        "--target-type",
        choices=["highlight", "clip", "sfx", "meme", "vfx", "subtitle_style", "creative_preset", "pacing", "human_review"],
        default=None,
        help="Target category for explicit feedback",
    )
    p_fb.add_argument("--target-id", default=None, help="Target ID (clip ID, highlight ID, asset ID, or profile key)")
    p_fb.add_argument(
        "--action",
        choices=["approve", "reject", "prefer", "dislike", "trim_extend", "trim_shorten", "override_style"],
        default=None,
        help="Feedback action to record",
    )
    p_fb.add_argument("--media-id", default=None, help="Optional source media ID")
    p_fb.add_argument("--value", type=float, default=None, help="Optional numeric value (e.g., intensity or trim seconds)")
    p_fb.add_argument("--text", default=None, help="Optional text value (e.g., subtitle style, preset name, pacing label)")
    p_fb.add_argument("--tone", default=None, help="Optional SFX emotional tone (e.g., shock, funny_absurd)")
    p_fb.add_argument("--note", default="", help="Optional explanation note")
    p_fb.add_argument("--min-samples", type=int, default=20, help="Minimum labeled clips before activating ML ranker")
    p_fb.add_argument("--no-retrain", action="store_true", help="Log feedback without immediately rebuilding personal profile")
    p_fb.add_argument("--json", action="store_true", help="Print recorded feedback or diff summary as JSON")
    p_fb.set_defaults(func=cmd_feedback)

    p_pers = sub.add_parser(
        "personalize",
        help="Phase 12 (V0.8): Train/evaluate personal preference model on held-out examples and preview reranking",
    )
    p_pers.add_argument("--user-profile", default="default", help="Personal user profile ID (default: 'default')")
    p_pers.add_argument("--content-profile", default="gameplay", help="Content profile to preview against (default: gameplay)")
    p_pers.add_argument("--preview-video", default=None, help="Optional video path to preview personalized highlight reranking")
    p_pers.add_argument("--track-roles", default=None, help="Optional Phase 1 track role overrides for preview video")
    p_pers.add_argument("--min-samples", type=int, default=20, help="Minimum labeled clips required to activate preference model")
    p_pers.add_argument("--list-profiles", action="store_true", help="List saved personal editing profiles")
    p_pers.add_argument("--reset", action="store_true", help="Clear stored feedback for --user-profile before rebuilding")
    p_pers.add_argument("--json", action="store_true", help="Print full PersonalizationReport as JSON")
    p_pers.set_defaults(func=cmd_personalize)

    p_srv = sub.add_parser(
        "serve",
        help="Phase 13: Launch the local Auto Video Editing AI Studio web interface & FastAPI backend",
    )
    p_srv.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_srv.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    p_srv.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab on startup")
    p_srv.set_defaults(func=cmd_serve)

    p_bmk = sub.add_parser(
        "benchmark",
        help="Phase 14: Benchmark CPU, RAM, RTX 3050 VRAM, storage, and 7-stage pipeline performance",
    )
    p_bmk.add_argument("--video", required=True, help="Path to real sample video recording")
    p_bmk.add_argument("--profile", default="gameplay", help="Editing profile (default: gameplay)")
    p_bmk.add_argument("--preset", choices=sorted(CREATIVE_PRESETS.keys()), default="balanced", help="Creative preset")
    p_bmk.add_argument("--target-duration", type=float, default=600.0, help="Target duration in seconds")
    p_bmk.add_argument("--track-roles", default=None, help="Optional Phase 1 track role overrides")
    p_bmk.add_argument("--force", action="store_true", help="Bypass caches for cold benchmark run")
    p_bmk.add_argument("--save-report", default=None, help="Optional path to save JSON benchmark report")
    p_bmk.add_argument("--json", action="store_true", help="Print HardwareBenchmarkReport as JSON")
    p_bmk.set_defaults(func=cmd_benchmark)

    p_prn = sub.add_parser(
        "cache-prune",
        help="Phase 14: Inspect workspace disk usage and safely prune stale media caches (dry-run by default)",
    )
    p_prn.add_argument("--max-age-days", type=float, default=30.0, help="Prune media caches older than N days")
    p_prn.add_argument("--keep-recent", type=int, default=3, help="Always keep the N most recent media caches")
    p_prn.add_argument("--apply", action="store_true", help="Actually delete stale cache directories (default is dry-run)")
    p_prn.add_argument("--json", action="store_true", help="Print CachePruneReport as JSON")
    p_prn.set_defaults(func=cmd_cache_prune)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
