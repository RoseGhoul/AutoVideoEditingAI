"""Live Phase 2 integration test running real Silero VAD + faster-whisper on real footage."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from agents.transcript_analyst.pipeline import transcribe_media
from core.config import get_project_root, load_config


@pytest.mark.integration
def test_live_phase2_transcribe_and_cache() -> None:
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

    # Cold run with tiny/small model for fast live integration check
    manifest1 = transcribe_media(
        source_path=sample_path,
        config=config,
        project_root=root,
        model_size="small",
        force=True,
    )
    assert manifest1.cache_hit is False
    assert manifest1.resolved_device in ("cuda", "cpu")
    assert len(manifest1.tracks) == len(manifest1.transcribed_track_indices)
    for tr in manifest1.tracks:
        assert tr.duration_seconds > 0
        assert 0.0 <= tr.vad.speech_ratio <= 1.0

    # Repeat run must hit transcript cache
    manifest2 = transcribe_media(
        source_path=sample_path,
        config=config,
        project_root=root,
        model_size="small",
        force=False,
    )
    assert manifest2.cache_hit is True
    assert manifest2.media_id == manifest1.media_id
