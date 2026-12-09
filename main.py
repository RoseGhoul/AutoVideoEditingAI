"""CLI entry point for Auto Video Editing AI (Phase 0)."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from core.config import check_disk_space, get_project_root, load_config
from core.logging_utils import setup_logging
from integrations.davinci.bridge import ResolveBridgeClient, ResolveBridgeError
from integrations.ffmpeg.probe import FfmpegError, get_binary_version
from preprocessing.audio_classifier import VALID_AUDIO_ROLES
from preprocessing.pipeline import ingest_media
from schemas.phase0 import ClipRange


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

    summary = {
        "project_root": str(root),
        "core_python_version": sys.version.split()[0],
        "core_python_executable": sys.executable,
        "workspace_root": str(workspace_root),
        "disk_space": disk.model_dump(),
        "ffmpeg_paths": ffmpeg_summary,
        "resolve_paths": {
            key: {"path": str(val) if val else None, "exists": bool(val and val.exists())}
            for key, val in paths.items()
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
        print("FFmpeg Tools  :")
        for key, info in summary["ffmpeg_paths"].items():
            status = "OK" if info["exists"] else "MISSING"
            ver = f" ({info['version']})" if info.get("version") else ""
            print(f"  - {key:18s}: [{status}] {info['path']}{ver}")
        print("Resolve Paths :")
        for key, info in summary["resolve_paths"].items():
            status = "OK" if info["exists"] else "MISSING"
            print(f"  - {key:18s}: [{status}] {info['path']}")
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ave",
        description="Auto Video Editing AI — CLI (Phases 0–1)",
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

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
