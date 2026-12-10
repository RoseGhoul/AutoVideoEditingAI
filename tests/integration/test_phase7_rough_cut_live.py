"""Live Phase 7 integration test verifying end-to-end dry-run and real DaVinci Resolve Studio rough-cut."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from core.config import get_project_root, load_config
from core.edit_planner import run_rough_cut_pipeline
from integrations.davinci.bridge import ResolveBridgeClient


def _pick_sample_video(root: Path, config) -> Path | None:
    sample_env = os.environ.get("AVE_PHASE0_SAMPLE_VIDEO", "").strip()
    if sample_env:
        p = Path(sample_env)
        p = p if p.is_absolute() else (root / p).resolve()
        return p if p.is_file() else None
    candidates = sorted(config.workspace.samples_dir(root).glob("*.mp4"))
    return candidates[0] if candidates else None


@pytest.mark.integration
def test_live_phase7_rough_cut_dry_run_and_fcpxml() -> None:
    root = get_project_root()
    config = load_config(project_root=root)
    sample_path = _pick_sample_video(root, config)
    if sample_path is None:
        pytest.skip("No sample .mp4 found in workspace/samples.")

    edm, report = run_rough_cut_pipeline(
        source_path=sample_path,
        config=config,
        project_root=root,
        profile_name="gameplay",
        provider_override="offline",
        export_fcpxml=True,
        dry_run=True,
        ocr_enabled=False,
    )
    assert report.success is True
    assert report.dry_run is True
    assert report.validation.is_valid is True
    assert len(edm.clips) >= 1
    assert report.edm_path and Path(report.edm_path).is_file()
    assert report.cut_report_md_path and Path(report.cut_report_md_path).is_file()
    assert report.fcpxml_path and Path(report.fcpxml_path).is_file()


@pytest.mark.integration
def test_live_phase7_rough_cut_davinci_resolve_studio() -> None:
    root = get_project_root()
    config = load_config(project_root=root)
    sample_path = _pick_sample_video(root, config)
    if sample_path is None:
        pytest.skip("No sample .mp4 found in workspace/samples.")

    client = ResolveBridgeClient(config, root)
    ping = client.ping()
    if not ping.connected:
        pytest.skip(f"DaVinci Resolve not open/connected: {ping.error}")

    edm, report = run_rough_cut_pipeline(
        source_path=sample_path,
        config=config,
        project_root=root,
        profile_name="gameplay",
        provider_override="offline",
        dry_run=False,
        ocr_enabled=False,
    )
    assert report.success is True, f"Resolve rough cut failed: {report.error}"
    assert report.source_media_untouched is True
    assert report.sync_validation is not None
    assert report.sync_validation.observed_video_clips == len(edm.clips)
    assert report.sync_validation.duration_matches_expected is True
    assert report.sync_validation.av_aligned_all_clips is True
    assert report.cut_report_md_path and Path(report.cut_report_md_path).is_file()
