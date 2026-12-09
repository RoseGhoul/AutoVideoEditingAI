"""Live DaVinci Resolve Studio integration tests (NEVER mocked).

Run explicitly once DaVinci Resolve Studio is open (External Scripting = Local)
and AVE_PHASE0_SAMPLE_VIDEO points to a real sample recording:
    $env:AVE_PHASE0_SAMPLE_VIDEO = "workspace\\samples\\your_video.mp4"
    uv run pytest -m integration -s
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from core.config import get_project_root, load_config
from integrations.davinci.bridge import ResolveBridgeClient


@pytest.mark.integration
def test_live_resolve_ping() -> None:
    root = get_project_root()
    config = load_config(project_root=root)
    client = ResolveBridgeClient(config, root)
    ping = client.ping()
    if not ping.connected:
        pytest.skip(f"DaVinci Resolve not reachable: {ping.error}")

    assert ping.product_name
    assert ping.version_string
    assert ping.bridge_python_version


@pytest.mark.integration
def test_live_phase0_three_clip_timeline_and_integrity() -> None:
    sample_env = os.environ.get("AVE_PHASE0_SAMPLE_VIDEO", "").strip()
    if not sample_env:
        pytest.skip("Set AVE_PHASE0_SAMPLE_VIDEO to a real sample video path to run live Phase 0 test.")

    sample_path = Path(sample_env)
    root = get_project_root()
    if not sample_path.is_absolute():
        sample_path = (root / sample_path).resolve()
    if not sample_path.is_file():
        pytest.skip(f"Sample video not found: {sample_path}")

    config = load_config(project_root=root)
    client = ResolveBridgeClient(config, root)
    ping = client.ping()
    if not ping.connected:
        pytest.skip(f"DaVinci Resolve not reachable: {ping.error}")

    report = client.run_phase0_demo(source_media_path=sample_path, validate_fcpxml=True)

    assert report.source_media_untouched is True
    assert report.resolve_info.connected is True
    assert report.sync_validation is not None
    assert report.sync_validation.observed_video_clips == 3
    assert report.sync_validation.duration_matches_expected is True
    assert report.sync_validation.av_aligned_all_clips is True
    assert report.success is True
