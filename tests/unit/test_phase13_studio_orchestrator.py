"""Unit & API tests for Phase 13 Studio FastAPI Backend, Checkpointed Orchestrator, Cancellation & Overrides."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from core.config import get_project_root, load_config
from core.orchestrator import PipelineOrchestrator, ProjectStore
from schemas.phase7 import EditDecisionClip, EditDecisionManifest
from schemas.phase13 import PIPELINE_STAGE_ORDER, ProjectConfigSpec, ProjectRecord


def _write_sample_edm(path: Path) -> Path:
    clips = [
        EditDecisionClip(
            clip_id="C001",
            order_index=1,
            source_decision_id="D001",
            source_ref_id="H0001",
            beat_role="action",
            source_start_frame=300,
            source_end_frame=600,
            source_start_seconds=10.0,
            source_end_seconds=20.0,
            output_start_frame=0,
            output_end_frame=300,
            output_start_seconds=0.0,
            output_end_seconds=10.0,
        ),
        EditDecisionClip(
            clip_id="C002",
            order_index=2,
            source_decision_id="D002",
            source_ref_id="H0002",
            beat_role="climax",
            source_start_frame=900,
            source_end_frame=1350,
            source_start_seconds=30.0,
            source_end_seconds=45.0,
            output_start_frame=300,
            output_end_frame=750,
            output_start_seconds=10.0,
            output_end_seconds=25.0,
        ),
    ]
    edm = EditDecisionManifest(
        created_at="2026-12-26T00:00:00Z",
        media_id="p13_unit_media",
        source_path="sample.mp4",
        working_video_path="sample.mp4",
        fps_num=30,
        fps_den=1,
        nominal_fps=30.0,
        width=1920,
        height=1080,
        total_source_frames=3600,
        source_duration_seconds=120.0,
        profile_name="gameplay",
        clips=clips,
        total_output_frames=750,
        total_output_seconds=25.0,
        compression_ratio=0.2083,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(edm.model_dump_json(indent=2), encoding="utf-8")
    return path


@pytest.mark.unit
def test_orchestrator_cancellation_checkpoint_recovery_and_failure_retry(tmp_path: Path) -> None:
    root = get_project_root()
    cfg = load_config(project_root=root)
    store = ProjectStore(tmp_path / "projects.sqlite3")

    executed_stages: list[str] = []
    entered_stage3 = threading.Event()
    fail_once = {"memes_sfx": True}

    def fake_runner(stage: str, _proj: ProjectRecord, ctx: dict[str, Any], _force: bool) -> tuple[str, str | None]:
        executed_stages.append(stage)
        if stage == "rough_cut":
            entered_stage3.set()
            time.sleep(0.18)
        if stage == "memes_sfx" and fail_once["memes_sfx"]:
            fail_once["memes_sfx"] = False
            raise RuntimeError("Transient simulated SFX failure")
        return f"Done {stage}", None

    orch = PipelineOrchestrator(project_root=tmp_path, config=cfg, store=store, stage_runner=fake_runner)
    proj = store.create("Checkpoint Test", ProjectConfigSpec(source_video_path="sample.mp4"))

    # 1) Start async run and cancel while inside stage 3 ('rough_cut')
    orch.start_job(proj.project_id, resume_from_checkpoint=True)
    assert entered_stage3.wait(timeout=3.0)
    orch.cancel_job(proj.project_id)
    after_cancel = orch.wait_for_job(proj.project_id, timeout=5.0)
    assert after_cancel is not None
    assert after_cancel.job.status == "cancelled"

    cp_map = {c.stage_name: c.status for c in after_cancel.job.checkpoints}
    assert cp_map["multimodal_fusion"] == "completed"
    assert cp_map["story_director"] == "completed"

    # 2) Resume from checkpoint -> stages 1 & 2 MUST NOT re-run; hits simulated failure on stage 5 ('memes_sfx')
    executed_stages.clear()
    after_fail = orch.start_job(proj.project_id, resume_from_checkpoint=True, synchronous=True)
    assert after_fail.job.status == "failed"
    assert "multimodal_fusion" not in executed_stages
    assert "story_director" not in executed_stages
    assert executed_stages == ["rough_cut", "subtitles", "memes_sfx"]

    # 3) Retry from checkpoint -> skips stages 1..4, completes stages 5..7 cleanly!
    executed_stages.clear()
    after_retry = orch.start_job(proj.project_id, resume_from_checkpoint=True, synchronous=True)
    assert after_retry.job.status == "completed"
    assert after_retry.job.progress_pct == 100.0
    assert executed_stages == ["memes_sfx", "creative_polish", "quality_audit"]
    assert all(c.status == "completed" for c in after_retry.job.checkpoints)


@pytest.mark.unit
def test_studio_fastapi_crud_browse_overrides_and_personalization_loop(tmp_path: Path) -> None:
    root = get_project_root()
    cfg = load_config(project_root=root)

    # Create sample video & pre-built EDM in isolated tmp_path
    sample_dir = tmp_path / "videos"
    sample_dir.mkdir(parents=True, exist_ok=True)
    sample_mp4 = sample_dir / "boss_run.mp4"
    sample_mp4.write_bytes(b"fake_mp4_bytes")
    edm_file = _write_sample_edm(tmp_path / "workspace" / "exports" / "rough_cut_unit.json")

    store = ProjectStore(tmp_path / "workspace" / "cache" / "projects.sqlite3")

    def quick_runner(stage: str, _proj: ProjectRecord, ctx: dict[str, Any], _force: bool) -> tuple[str, str | None]:
        if stage == "rough_cut":
            ctx["_results_patch"] = {
                "media_id": "p13_unit_media",
                "source_duration_seconds": 120.0,
                "edited_duration_seconds": 25.0,
                "clip_count": 2,
                "edm_path": str(edm_file),
            }
        return f"OK {stage}", None

    orch = PipelineOrchestrator(project_root=tmp_path, config=cfg, store=store, stage_runner=quick_runner)
    app = create_app(project_root=root, config=cfg, orchestrator=orch)
    # Point app project_root to tmp_path for isolated exports & personalization writes
    app.state.project_root = tmp_path

    # Build app rooted at tmp_path with real frontend static files copied/symlinked?
    # Better: verify root HTML on real create_app and run API mutations on tmp_path-backed app!
    real_app = create_app(project_root=root, config=cfg, orchestrator=orch)
    with TestClient(real_app) as ui_client:
        home = ui_client.get("/")
        assert home.status_code == 200
        assert "Auto Video Editing AI" in home.text
        caps = ui_client.get("/api/capabilities")
        assert caps.status_code == 200
        assert "gameplay" in caps.json()["profiles"]

    isolated_app = create_app(project_root=tmp_path, config=cfg, orchestrator=orch)
    with TestClient(isolated_app) as client:
        # 1) Health & Browse
        assert client.get("/api/health").status_code == 200
        browse = client.get(f"/api/browse?path={sample_dir}")
        assert browse.status_code == 200
        assert any(v["name"] == "boss_run.mp4" for v in browse.json()["videos"])

        # 2) Create & Update project (natural-language instruction)
        create_res = client.post(
            "/api/projects",
            json={
                "name": "Nightreign Studio Test",
                "config": {
                    "source_video_path": str(sample_mp4),
                    "profile_name": "gameplay",
                    "personal_profile_id": "studio_tester",
                    "user_instruction": "Keep boss parries and funny moments.",
                },
            },
        )
        assert create_res.status_code == 201
        pid = create_res.json()["project_id"]

        patch_res = client.patch(
            f"/api/projects/{pid}",
            json={"name": "Nightreign Studio v2"},
        )
        assert patch_res.status_code == 200
        assert patch_res.json()["name"] == "Nightreign Studio v2"

        # 3) Run pipeline & wait for completion
        run_res = client.post(f"/api/projects/{pid}/run", json={"resume_from_checkpoint": True, "force": False})
        assert run_res.status_code == 200
        done = orch.wait_for_job(pid, timeout=5.0)
        assert done is not None and done.job.status == "completed"
        assert len(done.job.checkpoints) == len(PIPELINE_STAGE_ORDER)

        # 4) Inspect artifacts & apply manual UI overrides (extend C001, reject C002, block SFX)
        arts = client.get(f"/api/projects/{pid}/artifacts")
        assert arts.status_code == 200
        assert len(arts.json()["clips"]) == 2

        ov_ext = client.post(
            f"/api/projects/{pid}/overrides",
            json={"target_type": "clip", "target_id": "C001", "action": "extend", "delta_seconds": 2.5},
        )
        assert ov_ext.status_code == 200
        assert ov_ext.json()["project"]["results"]["edited_duration_seconds"] > 25.0

        ov_cut = client.post(
            f"/api/projects/{pid}/overrides",
            json={"target_type": "clip", "target_id": "C002", "action": "reject"},
        )
        assert ov_cut.status_code == 200
        assert ov_cut.json()["project"]["results"]["clip_count"] == 1

        ov_sfx = client.post(
            f"/api/projects/{pid}/overrides",
            json={"target_type": "sfx", "target_id": "sfx_annoying", "action": "block_sfx"},
        )
        assert ov_sfx.status_code == 200

        # 5) Verify Phase 12 personalization captured all 3 UI overrides automatically!
        pers = client.get("/api/personalization/studio_tester")
        assert pers.status_code == 200
        prof_data = pers.json()["profile"]
        assert prof_data["total_feedback_events"] == 3
        assert "sfx_annoying" in prof_data["blocked_sfx_ids"]

        # 6) Delete project cleanly
        del_res = client.delete(f"/api/projects/{pid}")
        assert del_res.status_code == 200
        assert client.get(f"/api/projects/{pid}").status_code == 404
