"""Live Phase 6 integration test verifying end-to-end Story Director planning and caching."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from agents.story_director.pipeline import direct_story
from core.config import get_project_root, load_config


@pytest.mark.integration
def test_live_phase6_story_director_and_cache() -> None:
    root = get_project_root()
    config = load_config(project_root=root)

    sample_env = os.environ.get("AVE_PHASE0_SAMPLE_VIDEO", "").strip()
    if sample_env:
        sample_path = Path(sample_env)
        if not sample_path.is_absolute():
            sample_path = (root / sample_path).resolve()
    else:
        candidates = sorted(config.workspace.samples_dir(root).glob("*.mp4"))
        if not candidates:
            pytest.skip("No sample .mp4 found in workspace/samples.")
        sample_path = candidates[0]

    if not sample_path.is_file():
        pytest.skip(f"Sample video not found: {sample_path}")

    plan1 = direct_story(
        source_path=sample_path,
        config=config,
        project_root=root,
        profile_name="gameplay",
        provider_override="offline",
        ocr_enabled=False,
        force=True,
    )
    assert plan1.cache_hit is False
    assert plan1.director_mode == "offline_deterministic"
    assert plan1.profile_name == "gameplay"
    assert len(plan1.chunk_summaries) >= 1
    assert len(plan1.decisions) >= 1

    plan2 = direct_story(
        source_path=sample_path,
        config=config,
        project_root=root,
        profile_name="gameplay",
        provider_override="offline",
        ocr_enabled=False,
        force=False,
    )
    assert plan2.cache_hit is True
    assert plan2.media_id == plan1.media_id
    assert len(plan2.decisions) == len(plan1.decisions)
