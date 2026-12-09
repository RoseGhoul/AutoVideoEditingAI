"""Live Phase 3 integration test running real audio intelligence on real multi-track footage."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from agents.audio_analyst.pipeline import analyze_audio_intelligence
from core.config import get_project_root, load_config


@pytest.mark.integration
def test_live_phase3_audio_intelligence_and_cache() -> None:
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

    manifest1 = analyze_audio_intelligence(
        source_path=sample_path,
        config=config,
        project_root=root,
        force=True,
    )
    assert manifest1.cache_hit is False
    assert len(manifest1.tracks) == len(manifest1.analyzed_track_indices)
    assert len(manifest1.combined_intensity_timeline) > 0
    for tr in manifest1.tracks:
        assert tr.duration_seconds > 0
        assert len(tr.timeline) > 0

    manifest2 = analyze_audio_intelligence(
        source_path=sample_path,
        config=config,
        project_root=root,
        force=False,
    )
    assert manifest2.cache_hit is True
    assert manifest2.media_id == manifest1.media_id
