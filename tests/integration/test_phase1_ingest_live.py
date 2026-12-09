"""Live Phase 1 integration test running real FFprobe + FFmpeg on real multi-track footage."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from core.config import get_project_root, load_config
from preprocessing.pipeline import ingest_media


@pytest.mark.integration
def test_live_phase1_multitrack_ingest_and_cache() -> None:
    root = get_project_root()
    config = load_config(project_root=root)

    ffmpeg_paths = config.ffmpeg.resolved_paths()
    if not (ffmpeg_paths["ffmpeg_executable"] and ffmpeg_paths["ffprobe_executable"]):
        pytest.skip("FFmpeg/FFprobe not installed on system.")

    sample_env = os.environ.get("AVE_PHASE0_SAMPLE_VIDEO", "").strip()
    if sample_env:
        sample_path = Path(sample_env)
        if not sample_path.is_absolute():
            sample_path = (root / sample_path).resolve()
    else:
        default_candidates = sorted(config.workspace.samples_dir(root).glob("*.mp4"))
        if not default_candidates:
            pytest.skip("No sample .mp4 found in workspace/samples.")
        sample_path = default_candidates[0]

    if not sample_path.is_file():
        pytest.skip(f"Sample video not found: {sample_path}")

    manifest1 = ingest_media(sample_path, config, root, force=True)
    assert manifest1.cache_hit is False
    assert manifest1.source_untouched is True
    assert manifest1.video_stream.width > 0
    assert manifest1.video_stream.height > 0
    assert manifest1.video_stream.frame_count > 0
    assert len(manifest1.extracted_audio_tracks) == len(manifest1.audio_streams)
    for track in manifest1.extracted_audio_tracks:
        assert Path(track.analysis_wav_path).is_file()
        assert Path(track.analysis_wav_path).stat().st_size > 0

    # Second run should hit cache cleanly
    manifest2 = ingest_media(sample_path, config, root, force=False)
    assert manifest2.cache_hit is True
    assert manifest2.media_id == manifest1.media_id
