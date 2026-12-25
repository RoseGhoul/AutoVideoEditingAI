"""Integration test for Phase 11 Independent Quality Assurance & Self-Correction on real cached Tricephalos VOD."""

from __future__ import annotations

from pathlib import Path

import pytest

from agents.quality_auditor.pipeline import run_quality_audit_pipeline
from core.config import get_project_root, load_config

TRICEPHALOS_RAW = Path(r"C:\Users\Harsh\OneDrive\Videos\Testing\Raw\Tricephalos_base version.mp4")


@pytest.mark.integration
def test_phase11_quality_audit_and_self_correction_on_real_video() -> None:
    if not TRICEPHALOS_RAW.is_file():
        pytest.skip(f"Sample VOD not present: {TRICEPHALOS_RAW}")

    root = get_project_root()
    config = load_config(project_root=root)

    manifest = run_quality_audit_pipeline(
        source_path=TRICEPHALOS_RAW,
        config=config,
        project_root=root,
        profile_name="gameplay",
        preset_name="balanced",
        target_duration_seconds=600.0,
        auto_fix=True,
        max_iterations=3,
        track_role_overrides={1: "game_audio", 2: "mic"},
        force=True,
    )

    assert manifest.profile_name == "gameplay"
    assert manifest.preset_name == "balanced"
    assert manifest.final_quality_score >= manifest.initial_quality_score
    assert manifest.iterations_run <= 3
    assert manifest.audit_report_md_path is not None
    assert Path(manifest.audit_report_md_path).is_file()
    if manifest.corrective_actions:
        assert manifest.corrected_edm_path is not None
        assert Path(manifest.corrected_edm_path).is_file()
