"""Live Phase 5 integration test verifying end-to-end multimodal fusion and profile caching."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from core.config import get_project_root, load_config
from core.highlight_scorer import run_multimodal_fusion


@pytest.mark.integration
def test_live_phase5_multimodal_fusion_and_cache() -> None:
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

    fused1 = run_multimodal_fusion(
        source_path=sample_path,
        config=config,
        project_root=root,
        profile_name="gameplay",
        ocr_enabled=False,
        force=True,
    )
    assert fused1.cache_hit is False
    assert fused1.profile_name == "gameplay"
    assert set(fused1.modalities_available) == {"transcript", "audio", "visual"}

    fused2 = run_multimodal_fusion(
        source_path=sample_path,
        config=config,
        project_root=root,
        profile_name="gameplay",
        ocr_enabled=False,
        force=False,
    )
    assert fused2.cache_hit is True
    assert fused2.media_id == fused1.media_id
