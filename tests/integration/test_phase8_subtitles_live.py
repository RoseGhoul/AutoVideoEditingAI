"""Live Phase 8 integration test verifying remapped subtitle generation, sync audit, and exports."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from agents.subtitle_designer.pipeline import generate_subtitles
from core.config import get_project_root, load_config


@pytest.mark.integration
def test_live_phase8_subtitles_and_cache() -> None:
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

    sub1 = generate_subtitles(
        source_path=sample_path,
        config=config,
        project_root=root,
        profile_name="gameplay",
        style_name="gaming_punchy",
        apply_to_resolve=False,
        ocr_enabled=False,
        force=True,
    )
    assert sub1.cache_hit is False
    assert sub1.sync_validation.is_valid is True
    assert sub1.srt_path and Path(sub1.srt_path).is_file()
    assert sub1.ass_path and Path(sub1.ass_path).is_file()
    assert sub1.fusion_template_path and Path(sub1.fusion_template_path).is_file()

    sub2 = generate_subtitles(
        source_path=sample_path,
        config=config,
        project_root=root,
        profile_name="gameplay",
        style_name="gaming_punchy",
        apply_to_resolve=False,
        ocr_enabled=False,
        force=False,
    )
    assert sub2.cache_hit is True
    assert sub2.media_id == sub1.media_id
