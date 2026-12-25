"""Live Phase 9 integration test verifying SQLite indexing of user's meme_library & contextual SFX planning."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from agents.comedy_director.pipeline import run_creative_sfx_pipeline, sync_project_asset_library
from core.config import get_project_root, load_config


@pytest.mark.integration
def test_live_phase9_asset_library_and_sfx_plan() -> None:
    root = get_project_root()
    config = load_config(project_root=root)

    library = sync_project_asset_library(config, root)
    assets = library.list_assets()
    if not assets:
        pytest.skip("No local SFX or meme assets found in configured folders.")

    hits = library.search("surprised shocked vine boom", desired_tone="shock", top_k=5)
    assert len(hits) >= 1

    sample_env = os.environ.get("AVE_PHASE0_SAMPLE_VIDEO", "").strip()
    if sample_env:
        sample_path = Path(sample_env)
        sample_path = sample_path if sample_path.is_absolute() else (root / sample_path).resolve()
    else:
        candidates = sorted(config.workspace.samples_dir(root).glob("*.mp4"))
        if not candidates:
            pytest.skip("No sample .mp4 found in workspace/samples.")
        sample_path = candidates[0]

    plan1 = run_creative_sfx_pipeline(
        source_path=sample_path,
        config=config,
        project_root=root,
        profile_name="gameplay",
        apply_to_resolve=False,
        ocr_enabled=False,
        force=True,
    )
    assert plan1.cache_hit is False
    assert plan1.library_total_assets == len(assets)

    plan2 = run_creative_sfx_pipeline(
        source_path=sample_path,
        config=config,
        project_root=root,
        profile_name="gameplay",
        apply_to_resolve=False,
        ocr_enabled=False,
        force=False,
    )
    assert plan2.cache_hit is True
