"""End-to-end Phase 11 Quality Assurance & Bounded Self-Correction pipeline."""

from __future__ import annotations

import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from agents.audio_analyst.pipeline import analyze_audio_intelligence
from agents.comedy_director.pipeline import run_creative_sfx_pipeline
from agents.creative_editor.pipeline import run_creative_edit_pipeline
from agents.creative_editor.presets import default_creative_preset_for_profile, get_creative_preset
from agents.quality_auditor.corrector import run_self_correction_loop
from agents.quality_auditor.report import render_audit_report_markdown
from agents.story_director.pipeline import direct_story
from agents.subtitle_designer.pipeline import generate_subtitles
from agents.subtitle_verifier.pipeline import verify_transcript_pipeline
from agents.transcript_analyst.pipeline import transcribe_media
from core.config import AppConfig
from core.edit_planner import run_rough_cut_pipeline
from core.profile_loader import load_editing_profile
from schemas.phase7 import EditDecisionManifest
from schemas.phase11 import QualityAuditManifest

logger = logging.getLogger("ave.qa.pipeline")


def qa_cache_path(media_cache_dir: Path, profile_name: str, preset_name: str) -> Path:
    safe_p = re.sub(r"[^a-zA-Z0-9_-]+", "_", profile_name.strip().lower())
    safe_pr = re.sub(r"[^a-zA-Z0-9_-]+", "_", preset_name.strip().lower())
    return media_cache_dir / f"quality_audit_{safe_p}_{safe_pr}.json"


def run_quality_audit_pipeline(
    source_path: Path,
    config: AppConfig,
    project_root: Path,
    profile_name: str = "gameplay",
    preset_name: str | None = None,
    target_duration_seconds: float | None = None,
    auto_fix: bool = True,
    max_iterations: int = 3,
    edm_override: EditDecisionManifest | None = None,
    ocr_enabled: bool | None = None,
    track_role_overrides: dict[int, str] | None = None,
    force: bool = False,
) -> QualityAuditManifest:
    """Independently audit Phases 7–10 outputs and run bounded self-correction."""
    t0 = time.perf_counter()
    profile = load_editing_profile(profile_name, project_root)
    eff_preset = preset_name or default_creative_preset_for_profile(profile.name)
    preset = get_creative_preset(eff_preset)

    if edm_override is not None:
        edm = edm_override
    else:
        edm, _ = run_rough_cut_pipeline(
            source_path=source_path,
            config=config,
            project_root=project_root,
            profile_name=profile.name,
            target_duration_seconds=target_duration_seconds,
            dry_run=True,
            ocr_enabled=ocr_enabled,
            track_role_overrides=track_role_overrides,
        )
    media_cache_dir = Path(edm.cache_dir)
    cache_file = qa_cache_path(media_cache_dir, profile.name, preset.name)

    if not force and cache_file.is_file():
        try:
            cached = QualityAuditManifest.model_validate_json(cache_file.read_text(encoding="utf-8"))
            if cached.media_id == edm.media_id and cached.auto_fix_enabled == auto_fix:
                return cached.model_copy(update={"cache_hit": True})
        except Exception:
            pass

    transcript = transcribe_media(
        source_path=source_path, config=config, project_root=project_root,
        track_role_overrides=track_role_overrides, force=False,
    )
    audio = analyze_audio_intelligence(
        source_path=source_path, config=config, project_root=project_root,
        track_role_overrides=track_role_overrides, force=False,
    )
    editorial_plan = direct_story(
        source_path=source_path, config=config, project_root=project_root,
        profile_name=profile.name, target_duration_seconds=target_duration_seconds,
        ocr_enabled=ocr_enabled, track_role_overrides=track_role_overrides, force=False,
    )
    verified = verify_transcript_pipeline(
        source_path=source_path, config=config, project_root=project_root,
        transcript_override=transcript, audio_override=audio,
        ocr_enabled=ocr_enabled, track_role_overrides=track_role_overrides, force=False,
    )
    subtitles = generate_subtitles(
        source_path=source_path, config=config, project_root=project_root,
        profile_name=profile.name, verified_report_override=verified, edm_override=edm,
        ocr_enabled=ocr_enabled, track_role_overrides=track_role_overrides, force=False,
    )
    sfx_manifest = run_creative_sfx_pipeline(
        source_path=source_path, config=config, project_root=project_root,
        profile_name=profile.name, edm_override=edm, verified_report_override=verified,
        ocr_enabled=ocr_enabled, track_role_overrides=track_role_overrides, force=False,
    )
    creative_manifest = run_creative_edit_pipeline(
        source_path=source_path, config=config, project_root=project_root,
        profile_name=profile.name, preset_name=preset.name, edm_override=edm,
        verified_report_override=verified, subtitle_manifest_override=subtitles,
        sfx_manifest_override=sfx_manifest, ocr_enabled=ocr_enabled,
        track_role_overrides=track_role_overrides, force=False,
    )

    (
        corr_edm,
        _corr_sub,
        _corr_sfx,
        _corr_creative,
        init_findings,
        rem_findings,
        actions,
        reviews,
        history,
    ) = run_self_correction_loop(
        edm=edm,
        profile=profile,
        transcript=transcript,
        audio=audio,
        verified_report=verified,
        editorial_plan=editorial_plan,
        subtitles=subtitles,
        sfx_manifest=sfx_manifest,
        creative_manifest=creative_manifest,
        creative_preset=preset,
        auto_fix=auto_fix,
        max_iterations=max_iterations,
    )

    init_score = history[0].quality_score if history else 100.0
    final_score = history[-1].quality_score if history else 100.0
    critical_or_high = sum(1 for f in rem_findings if f.severity in ("critical", "high"))
    passed = critical_or_high == 0 and final_score >= 75.0

    exports_dir = config.workspace.exports_dir(project_root)
    exports_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    corrected_edm_path: str | None = None
    if actions:
        edm_out = exports_dir / f"qa_corrected_edm_{profile.name}_{edm.media_id[:10]}_{stamp}.json"
        edm_out.write_text(corr_edm.model_dump_json(indent=2), encoding="utf-8")
        corrected_edm_path = str(edm_out)

    manifest = QualityAuditManifest(
        created_at=datetime.now(timezone.utc).isoformat(),
        media_id=edm.media_id,
        source_path=edm.source_path,
        profile_name=profile.name,
        preset_name=preset.name,
        auto_fix_enabled=auto_fix,
        max_iterations=max_iterations,
        iterations_run=max(0, len(history) - 1),
        passed=passed,
        initial_quality_score=init_score,
        final_quality_score=final_score,
        initial_findings=init_findings,
        remaining_findings=rem_findings,
        corrective_actions=actions,
        human_review_items=reviews,
        iteration_history=history,
        corrected_edm_path=corrected_edm_path,
        elapsed_seconds=round(time.perf_counter() - t0, 3),
        cache_dir=str(media_cache_dir),
        cache_hit=False,
    )

    report_md = render_audit_report_markdown(
        manifest,
        exports_dir / f"qa_audit_report_{profile.name}_{edm.media_id[:10]}_{stamp}.md",
    )
    manifest = manifest.model_copy(update={"audit_report_md_path": str(report_md)})

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    logger.info(
        "Phase 11 QA complete: passed=%s score=%.1f->%.1f fixes=%d remaining=%d reviews=%d",
        passed,
        init_score,
        final_score,
        len(actions),
        len(rem_findings),
        len(reviews),
    )
    return manifest
