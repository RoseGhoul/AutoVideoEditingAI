"""Phase 7 Edit Planner — orchestrates full raw-video -> EDM -> Cut Report -> DaVinci Resolve rough cut."""

from __future__ import annotations

import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from agents.story_director.pipeline import direct_story
from core.config import AppConfig
from core.profile_loader import load_editing_profile
from core.timeline_mapper import build_edit_decision_manifest
from core.validator import validate_edit_manifest
from integrations.davinci.bridge import ResolveBridgeClient
from integrations.davinci.fcpxml_builder import write_minimal_fcpxml
from preprocessing.pipeline import ingest_media
from schemas.phase0 import ClipRange
from schemas.phase6 import EditorialPlanManifest
from schemas.phase7 import EditDecisionManifest, RoughCutExecutionReport

logger = logging.getLogger("ave.edit_planner")


def _fmt_tc(seconds: float) -> str:
    total_ms = int(round(max(0.0, seconds) * 1000))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    s = total_s % 60
    m = (total_s // 60) % 60
    h = total_s // 3600
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def edm_cache_path(media_cache_dir: Path, profile_name: str) -> Path:
    safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", profile_name.strip().lower())
    return media_cache_dir / f"edm_{safe_name}.json"


def render_cut_report_markdown(
    edm: EditDecisionManifest,
    plan: EditorialPlanManifest,
    report: RoughCutExecutionReport,
) -> str:
    """Generate a clean, human-reviewable Markdown Cut Report for editorial inspection."""
    lines: list[str] = [
        f"# Auto Video Editing AI — Rough-Cut Report (`{edm.profile_name}`)",
        "",
        f"- **Generated**: {report.created_at}",
        f"- **Source Video**: `{edm.source_path}`",
        f"- **Working Media**: `{edm.working_video_path}` (`{edm.width}x{edm.height}` @ `{edm.nominal_fps} FPS`, `{edm.total_source_frames}` frames)",
        f"- **Profile / Director**: `{edm.profile_name}` (`{edm.pacing_style}`) | `{edm.director_mode}`"
        + (f" ({edm.llm_provider}/{edm.llm_model})" if edm.llm_provider else ""),
        f"- **Duration Reduction**: `{edm.source_duration_seconds:.2f}s` → **`{edm.total_output_seconds:.2f}s`** "
        f"(`{edm.compression_ratio * 100:.1f}%` kept, `{len(edm.clips)}` clips, `{edm.total_output_frames}` frames)",
        f"- **Mode**: `{'DRY RUN (no Resolve execution)' if report.dry_run else 'LIVE DAVINCI RESOLVE EXECUTION'}`",
        f"- **Validation**: `{'PASS' if report.validation.is_valid else 'FAIL'}` "
        f"(errors={report.validation.error_count}, warnings={report.validation.warning_count}, "
        f"cuts/min={report.validation.estimated_cuts_per_minute:.1f})",
    ]

    if not report.dry_run:
        lines.extend(
            [
                f"- **DaVinci Resolve Project**: `{report.project_name}`",
                f"- **Timeline**: `{report.timeline_name}`",
                f"- **Source Media Untouched (SHA-256 verified)**: `{report.source_media_untouched}`",
            ]
        )
        if report.sync_validation:
            sv = report.sync_validation
            lines.append(
                f"- **Resolve Sync Audit**: clips=`{sv.observed_video_clips}/{sv.expected_video_clips}`, "
                f"frames=`{sv.observed_timeline_duration_frames}/{sv.expected_total_frames}` "
                f"(match=`{sv.duration_matches_expected}`), A/V aligned=`{sv.av_aligned_all_clips}`, "
                f"markers=`{report.markers_applied}/{report.markers_requested}`, "
                f"muted_tracks=`{report.muted_audio_tracks}`"
            )

    lines.extend(["", "## Narrative Vision", "", f"> {edm.narrative_summary}", ""])

    if edm.audio_tracks:
        lines.extend(
            [
                "## Multi-Track Audio Routing",
                "",
                "| Track | Role | Resolve Track Name | Timeline State | Reason |",
                "| :---: | :--- | :--- | :---: | :--- |",
            ]
        )
        for tr in edm.audio_tracks:
            state = "ACTIVE" if tr.enabled_on_timeline else "MUTED (non-destructive)"
            lines.append(
                f"| A{tr.track_index} | `{tr.role}` | `{tr.resolve_track_name}` | {state} | {tr.reason} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Kept Timeline Clips (Cut Sheet)",
            "",
            "| Clip | Ref | Role | Source Range | Source Frames | Output Range | Dur | Conf | Justification |",
            "| :---: | :---: | :--- | :--- | :---: | :--- | :---: | :---: | :--- |",
        ]
    )
    for c in edm.clips:
        prot = " **[PROTECTED]**" if c.do_not_fragment else ""
        why = c.reason.replace("|", "/")[:140]
        lines.append(
            f"| {c.clip_id} | {c.source_ref_id} | `{c.beat_role}`{prot} | "
            f"`{_fmt_tc(c.source_start_seconds)}`–`{_fmt_tc(c.source_end_seconds)}` | "
            f"`[{c.source_start_frame}, {c.source_end_frame})` | "
            f"`{_fmt_tc(c.output_start_seconds)}`–`{_fmt_tc(c.output_end_seconds)}` | "
            f"{c.duration_seconds:.1f}s | {c.confidence:.2f} | {why} |"
        )

    removed_or_review = [d for d in plan.decisions if d.decision in ("remove", "review")]
    if removed_or_review:
        lines.extend(
            [
                "",
                "## Removed & Review Segments",
                "",
                "| Decision | Ref | Action | Source Range | Duration | Reason |",
                "| :---: | :---: | :---: | :--- | :---: | :--- |",
            ]
        )
        for d in removed_or_review:
            span = max(0.0, d.original_end_seconds - d.original_start_seconds)
            why = d.reason.replace("|", "/")[:140]
            lines.append(
                f"| {d.decision_id} | {d.source_ref_id} | **{d.decision.upper()}** | "
                f"`{_fmt_tc(d.original_start_seconds)}`–`{_fmt_tc(d.original_end_seconds)}` | "
                f"{span:.1f}s | {why} |"
            )

    if report.validation.issues or report.warnings:
        lines.extend(["", "## Validation Notes & Warnings", ""])
        for iss in report.validation.issues:
            lines.append(f"- **[{iss.severity.upper()} / {iss.code}]** {iss.message}")
        for w in report.warnings:
            lines.append(f"- **[WARN]** {w}")

    return "\n".join(lines) + "\n"


def run_rough_cut_pipeline(
    source_path: Path,
    config: AppConfig,
    project_root: Path,
    profile_name: str = "gameplay",
    target_duration_seconds: float | None = None,
    user_instruction: str = "",
    provider_override: str | None = None,
    model_override: str | None = None,
    include_review: bool = False,
    add_markers: bool = True,
    export_fcpxml: bool = False,
    dry_run: bool = False,
    project_name: str | None = None,
    timeline_name: str | None = None,
    ocr_enabled: bool | None = None,
    track_role_overrides: dict[int, str] | None = None,
    force_direct: bool = False,
) -> tuple[EditDecisionManifest, RoughCutExecutionReport]:
    """Run complete raw-video -> validated EDM -> cut report -> optional DaVinci Resolve timeline."""
    t0 = time.perf_counter()
    profile = load_editing_profile(profile_name, project_root)

    # Phase 1 media truth (cache hit if already ingested)
    media = ingest_media(
        source_path=source_path,
        config=config,
        project_root=project_root,
        track_role_overrides=track_role_overrides,
        force=False,
    )

    # Phase 6 Story Director (runs Phases 2-5 with caching as needed)
    plan = direct_story(
        source_path=source_path,
        config=config,
        project_root=project_root,
        profile_name=profile.name,
        target_duration_seconds=target_duration_seconds,
        user_instruction=user_instruction,
        provider_override=provider_override,
        model_override=model_override,
        ocr_enabled=ocr_enabled,
        track_role_overrides=track_role_overrides,
        force=force_direct,
    )

    # Phase 7 deterministic frame-accurate timeline mapping + strict validation
    edm = build_edit_decision_manifest(
        media=media,
        plan=plan,
        profile=profile,
        include_review=include_review,
        add_markers=add_markers,
    )
    validation = validate_edit_manifest(edm, profile=profile, check_media_exists=True)
    edm = edm.model_copy(update={"validation": validation})

    # Save cached EDM inside media cache dir
    cached_edm = edm_cache_path(Path(media.cache_dir), profile.name)
    cached_edm.parent.mkdir(parents=True, exist_ok=True)
    cached_edm.write_text(edm.model_dump_json(indent=2), encoding="utf-8")

    exports_dir = config.workspace.exports_dir(project_root)
    exports_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_prof = re.sub(r"[^a-zA-Z0-9_-]+", "_", profile.name)
    base_name = f"rough_cut_{safe_prof}_{media.media_id[:10]}_{stamp}"

    edm_export_path = exports_dir / f"{base_name}_edm.json"
    edm_export_path.write_text(edm.model_dump_json(indent=2), encoding="utf-8")

    fcpxml_out_path: Path | None = None
    if export_fcpxml and validation.is_valid and edm.clips:
        clip_ranges = [
            ClipRange(
                start_frame=c.source_start_frame,
                end_frame=c.source_end_frame,
                label=c.clip_id,
            )
            for c in edm.clips
        ]
        fcpxml_out_path = write_minimal_fcpxml(
            output_path=exports_dir / f"{base_name}.fcpxml",
            source_media_path=Path(edm.working_video_path),
            ranges=clip_ranges,
            fps=edm.nominal_fps,
            total_source_frames=edm.total_source_frames,
            width=edm.width,
            height=edm.height,
            timeline_name=timeline_name or f"AVE_{safe_prof}_{stamp}",
        )

    if not validation.is_valid:
        report = RoughCutExecutionReport(
            created_at=datetime.now(timezone.utc).isoformat(),
            dry_run=dry_run,
            success=False,
            media_id=edm.media_id,
            profile_name=edm.profile_name,
            source_media_path=edm.source_path,
            working_video_path=edm.working_video_path,
            edm_path=str(edm_export_path),
            fcpxml_path=str(fcpxml_out_path) if fcpxml_out_path else None,
            validation=validation,
            elapsed_seconds=round(time.perf_counter() - t0, 3),
            warnings=edm.warnings,
            error=(
                "Pre-execution validation failed: "
                + "; ".join(i.message for i in validation.issues if i.severity == "error")
            ),
        )
    elif dry_run:
        report = RoughCutExecutionReport(
            created_at=datetime.now(timezone.utc).isoformat(),
            dry_run=True,
            success=True,
            media_id=edm.media_id,
            profile_name=edm.profile_name,
            source_media_path=edm.source_path,
            working_video_path=edm.working_video_path,
            edm_path=str(edm_export_path),
            fcpxml_path=str(fcpxml_out_path) if fcpxml_out_path else None,
            validation=validation,
            markers_requested=len(edm.markers),
            markers_applied=0,
            muted_audio_tracks=[t.track_index for t in edm.audio_tracks if not t.enabled_on_timeline],
            source_media_untouched=True,
            elapsed_seconds=round(time.perf_counter() - t0, 3),
            warnings=edm.warnings,
        )
    else:
        client = ResolveBridgeClient(config, project_root)
        report = client.execute_rough_cut(
            edm=edm,
            project_name=project_name,
            timeline_name=timeline_name,
        )
        report = report.model_copy(
            update={
                "edm_path": str(edm_export_path),
                "fcpxml_path": str(fcpxml_out_path) if fcpxml_out_path else None,
                "elapsed_seconds": round(time.perf_counter() - t0, 3),
            }
        )

    # Write human-readable Markdown & JSON cut reports
    md_path = exports_dir / f"{base_name}_report.md"
    json_path = exports_dir / f"{base_name}_report.json"
    report = report.model_copy(
        update={
            "cut_report_md_path": str(md_path),
            "cut_report_json_path": str(json_path),
        }
    )
    md_path.write_text(render_cut_report_markdown(edm, plan, report), encoding="utf-8")
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    logger.info(
        "Phase 7 rough-cut complete: success=%s dry_run=%s clips=%d report=%s",
        report.success,
        report.dry_run,
        len(edm.clips),
        md_path,
    )
    return edm, report
