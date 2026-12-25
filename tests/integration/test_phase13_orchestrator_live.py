"""Integration test for Phase 13 Checkpointed Pipeline Orchestrator on real cached Tricephalos VOD."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.config import get_project_root, load_config
from core.orchestrator import (
    PipelineOrchestrator,
    ProjectStore,
    load_project_artifacts,
)
from schemas.phase13 import PIPELINE_STAGE_ORDER, ProjectConfigSpec

TRICEPHALOS_RAW = Path(r"C:\Users\Harsh\OneDrive\Videos\Testing\Raw\Tricephalos_base version.mp4")


@pytest.mark.integration
def test_phase13_end_to_end_orchestrator_on_real_cached_vod(tmp_path: Path) -> None:
    if not TRICEPHALOS_RAW.is_file():
        pytest.skip(f"Sample VOD not present: {TRICEPHALOS_RAW}")

    root = get_project_root()
    config = load_config(project_root=root)
    store = ProjectStore(tmp_path / "live_projects.sqlite3")
    orch = PipelineOrchestrator(project_root=root, config=config, store=store)

    proj = store.create(
        "Tricephalos Studio Integration",
        ProjectConfigSpec(
            source_video_path=str(TRICEPHALOS_RAW),
            profile_name="gameplay",
            creative_preset="balanced",
            target_duration_seconds=600.0,
            track_role_overrides={1: "game_audio", 2: "mic"},
            auto_fix_qa=True,
        ),
    )

    finished = orch.start_job(proj.project_id, resume_from_checkpoint=True, force=False, synchronous=True)
    assert finished.job.status == "completed", f"Job failed: {finished.job.error}"
    assert finished.job.progress_pct == 100.0
    assert len(finished.job.checkpoints) == len(PIPELINE_STAGE_ORDER)
    assert all(c.status == "completed" for c in finished.job.checkpoints)
    assert finished.results.clip_count >= 1
    assert finished.results.subtitle_cue_count >= 1
    assert finished.results.qa_final_score is not None and finished.results.qa_final_score >= 75.0

    arts = load_project_artifacts(finished)
    assert arts["fusion"] is not None
    assert arts["edm"] is not None
    assert arts["qa"] is not None
