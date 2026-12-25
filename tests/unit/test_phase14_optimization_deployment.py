"""Unit tests for Phase 14 Resource Telemetry, Safe Cache Pruning, Crash Recovery, and Windows Packaging."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from core.config import get_project_root, load_config
from core.orchestrator import PipelineOrchestrator, ProjectStore, default_checkpoints
from core.resource_manager import (
    compute_workspace_storage_summary,
    prune_workspace_cache,
    query_system_memory,
    release_gpu_memory,
)
from schemas.phase13 import ProjectConfigSpec, ProjectJobState


@pytest.mark.unit
def test_system_memory_telemetry_and_gpu_release() -> None:
    mem = query_system_memory()
    assert mem.cpu_count >= 1
    if os.name == "nt":
        assert mem.total_ram_mb > 0.0
        assert mem.process_rss_mb > 0.0
        assert mem.process_peak_rss_mb >= mem.process_rss_mb * 0.9

    res = release_gpu_memory()
    assert res["gc_collected"] is True


@pytest.mark.unit
def test_safe_workspace_cache_pruning_preserves_dbs_and_recent_media(tmp_path: Path) -> None:
    cache = tmp_path / "workspace" / "cache"
    cache.mkdir(parents=True, exist_ok=True)

    # Protected SQLite DBs must NEVER be touched
    for db_name in ("asset_library.sqlite3", "personalization.sqlite3", "projects.sqlite3"):
        (cache / db_name).write_bytes(b"SQLITE_HEADER" * 50)

    # Create 4 media cache folders: 2 old (45 days ago) and 2 recent (today)
    now = time.time()
    old_ts = now - 45 * 86400
    for idx, name in enumerate(("old_a", "old_b", "new_c", "new_d")):
        d = cache / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "track.wav").write_bytes(b"\x00" * (256 * 1024))
        ts = old_ts + idx * 10 if name.startswith("old_") else now + idx * 10
        os.utime(d, (ts, ts))

    summary = compute_workspace_storage_summary(tmp_path)
    assert summary.media_cache_folders == 4
    assert summary.cache_mb >= 0.9

    # Dry run identifies old_a & old_b without deleting anything
    dry = prune_workspace_cache(tmp_path, max_age_days=30.0, keep_recent_media=2, dry_run=True)
    assert dry.dry_run is True
    assert set(dry.pruned_media_folders) == {"old_a", "old_b"}
    assert (cache / "old_a").is_dir()

    # Apply removes only old_a & old_b; keeps new_c, new_d and all SQLite DBs intact
    applied = prune_workspace_cache(tmp_path, max_age_days=30.0, keep_recent_media=2, dry_run=False)
    assert applied.dry_run is False
    assert set(applied.pruned_media_folders) == {"old_a", "old_b"}
    assert not (cache / "old_a").exists()
    assert not (cache / "old_b").exists()
    assert (cache / "new_c").is_dir()
    assert (cache / "new_d").is_dir()
    for db_name in ("asset_library.sqlite3", "personalization.sqlite3", "projects.sqlite3"):
        assert (cache / db_name).is_file()


@pytest.mark.unit
def test_orchestrator_startup_crash_recovery_preserves_completed_checkpoints(tmp_path: Path) -> None:
    root = get_project_root()
    cfg = load_config(project_root=root)
    store = ProjectStore(tmp_path / "projects.sqlite3")
    proj = store.create("Crash Recovery Test", ProjectConfigSpec(source_video_path="raw.mp4"))

    # Simulate an unclean process crash while stage 3 ('rough_cut') was running
    cps = default_checkpoints()
    cps[0] = cps[0].model_copy(update={"status": "completed"})
    cps[1] = cps[1].model_copy(update={"status": "completed"})
    cps[2] = cps[2].model_copy(update={"status": "running"})
    store.save(
        proj.model_copy(
            update={
                "job": ProjectJobState(
                    job_id="JOB_CRASHED",
                    status="running",
                    current_stage="rough_cut",
                    checkpoints=cps,
                )
            }
        )
    )

    # Fresh orchestrator startup recovers stale jobs cleanly
    orch = PipelineOrchestrator(project_root=tmp_path, config=cfg, store=store)
    recovered_ids = orch.recover_stale_jobs()
    assert recovered_ids == [proj.project_id]

    reloaded = store.get(proj.project_id)
    assert reloaded is not None
    assert reloaded.job.status == "cancelled"
    assert reloaded.job.current_stage is None
    cp_map = {c.stage_name: c.status for c in reloaded.job.checkpoints}
    assert cp_map["multimodal_fusion"] == "completed"
    assert cp_map["story_director"] == "completed"
    assert cp_map["rough_cut"] == "cancelled"


@pytest.mark.unit
def test_windows_deployment_scripts_and_v1_packaging_present() -> None:
    root = get_project_root()
    launcher = root / "Launch_AutoVideoEditingAI_Studio.bat"
    installer = root / "scripts" / "install_windows.ps1"
    pyproject = root / "pyproject.toml"

    assert launcher.is_file()
    assert "main.py serve" in launcher.read_text(encoding="utf-8")
    assert installer.is_file()
    assert "uv sync" in installer.read_text(encoding="utf-8")
    assert 'version = "1.0.0"' in pyproject.read_text(encoding="utf-8")
