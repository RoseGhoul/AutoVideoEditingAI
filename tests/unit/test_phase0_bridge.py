"""Unit tests for Phase 0 schemas, multi-track audio parsing, sync checks, and FCPXML."""

from __future__ import annotations

import json
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from integrations.davinci.bridge import (
    ResolveBridgeError,
    compute_media_integrity,
    derive_default_three_ranges,
    extract_bridge_json,
    parse_audio_mapping,
    validate_timeline_sync,
)
from integrations.davinci.fcpxml_builder import build_minimal_fcpxml, fps_to_frame_duration
from main import parse_clip_ranges_arg
from schemas.phase0 import ClipRange, TimelineItemSummary


@pytest.mark.unit
def test_clip_range_half_open_duration_and_validation() -> None:
    r = ClipRange(start_frame=0, end_frame=24, label="Clip_1")
    assert r.duration_frames == 24

    with pytest.raises(ValueError):
        ClipRange(start_frame=50, end_frame=50)
    with pytest.raises(ValueError):
        ClipRange(start_frame=50, end_frame=20)


@pytest.mark.unit
def test_parse_audio_mapping_multitrack() -> None:
    sample_mapping = json.dumps(
        {
            "embedded_audio_channels": 6,
            "linked_audio": {},
            "track_mapping": {
                "1": {"channel_idx": [1, 2], "mute": False, "type": "Stereo"},
                "2": {"channel_idx": [3, 4], "mute": False, "type": "Stereo"},
                "3": {"channel_idx": [5, 6], "mute": True, "type": "Stereo"},
            },
        }
    )
    inspection = parse_audio_mapping(sample_mapping)
    assert inspection.embedded_audio_channels == 6
    assert inspection.track_count == 3
    assert inspection.is_multitrack is True
    assert inspection.tracks[0].channel_indices == [1, 2]
    assert inspection.tracks[2].muted is True


@pytest.mark.unit
def test_parse_audio_mapping_handles_empty_or_invalid() -> None:
    assert parse_audio_mapping(None).track_count == 0
    assert parse_audio_mapping("{invalid-json").track_count == 0


@pytest.mark.unit
def test_derive_default_three_ranges_non_overlapping() -> None:
    ranges = derive_default_three_ranges(total_frames=1800, fps=60.0, clip_seconds=3.0)
    assert len(ranges) == 3
    assert all(r.duration_frames == 180 for r in ranges)
    assert ranges[0].end_frame <= ranges[1].start_frame
    assert ranges[1].end_frame <= ranges[2].start_frame
    assert ranges[2].end_frame <= 1800

    with pytest.raises(ValueError):
        derive_default_three_ranges(total_frames=5, fps=30.0)


@pytest.mark.unit
def test_validate_timeline_sync_multitrack_aligned() -> None:
    ranges = [
        ClipRange(start_frame=0, end_frame=60),
        ClipRange(start_frame=120, end_frame=180),
        ClipRange(start_frame=240, end_frame=300),
    ]
    items = [
        # Video track 1
        TimelineItemSummary(track_type="video", track_index=1, name="c", start_frame=86400, end_frame=86460, duration_frames=60),
        TimelineItemSummary(track_type="video", track_index=1, name="c", start_frame=86460, end_frame=86520, duration_frames=60),
        TimelineItemSummary(track_type="video", track_index=1, name="c", start_frame=86520, end_frame=86580, duration_frames=60),
        # Audio track 1 (Mic)
        TimelineItemSummary(track_type="audio", track_index=1, name="c", start_frame=86400, end_frame=86460, duration_frames=60),
        TimelineItemSummary(track_type="audio", track_index=1, name="c", start_frame=86460, end_frame=86520, duration_frames=60),
        TimelineItemSummary(track_type="audio", track_index=1, name="c", start_frame=86520, end_frame=86580, duration_frames=60),
        # Audio track 2 (Game)
        TimelineItemSummary(track_type="audio", track_index=2, name="c", start_frame=86400, end_frame=86460, duration_frames=60),
        TimelineItemSummary(track_type="audio", track_index=2, name="c", start_frame=86460, end_frame=86520, duration_frames=60),
        TimelineItemSummary(track_type="audio", track_index=2, name="c", start_frame=86520, end_frame=86580, duration_frames=60),
    ]
    summary = validate_timeline_sync(ranges, items, expected_audio_tracks=2, timeline_duration_frames=180)
    assert summary.observed_video_clips == 3
    assert summary.duration_matches_expected is True
    assert summary.audio_track_count == 2
    assert summary.audio_items_per_track == {1: 3, 2: 3}
    assert summary.av_aligned_all_clips is True
    assert summary.discrepancies == []


@pytest.mark.unit
def test_validate_timeline_sync_detects_av_drift() -> None:
    ranges = [ClipRange(start_frame=0, end_frame=60)]
    items = [
        TimelineItemSummary(track_type="video", track_index=1, name="c", start_frame=0, end_frame=60, duration_frames=60),
        TimelineItemSummary(track_type="audio", track_index=1, name="c", start_frame=10, end_frame=70, duration_frames=60),
    ]
    summary = validate_timeline_sync(ranges, items, expected_audio_tracks=1, timeline_duration_frames=60)
    assert summary.av_aligned_all_clips is False
    assert any("desync" in d.lower() for d in summary.discrepancies)


@pytest.mark.unit
def test_extract_bridge_json_ignores_leading_stdout_noise() -> None:
    noisy = "Some C++ DLL log message\n___AVE_JSON_RESULT___" + json.dumps({"connected": True})
    assert extract_bridge_json(noisy) == {"connected": True}

    with pytest.raises(ResolveBridgeError):
        extract_bridge_json("no sentinel here")


@pytest.mark.unit
def test_compute_media_integrity_streaming_hash(tmp_path: Path) -> None:
    sample = tmp_path / "dummy.bin"
    sample.write_bytes(b"hello-auto-video-editor" * 100)
    snap1 = compute_media_integrity(sample, chunk_size=64)
    snap2 = compute_media_integrity(sample, chunk_size=128)
    assert snap1.sha256 == snap2.sha256
    assert snap1.size_bytes == len(b"hello-auto-video-editor" * 100)


@pytest.mark.unit
def test_build_minimal_fcpxml_structure(tmp_path: Path) -> None:
    media = tmp_path / "sample.mp4"
    media.write_bytes(b"")
    ranges = [
        ClipRange(start_frame=0, end_frame=59, label="Clip_1"),
        ClipRange(start_frame=120, end_frame=179, label="Clip_2"),
        ClipRange(start_frame=240, end_frame=299, label="Clip_3"),
    ]
    xml_text = build_minimal_fcpxml(
        source_media_path=media,
        ranges=ranges,
        fps=59.94,
        total_source_frames=600,
    )
    assert str(fps_to_frame_duration(59.94)) == "1001/60000"
    # Parse XML body (skip XML declaration + DOCTYPE)
    root = ET.fromstring("\n".join(xml_text.splitlines()[2:]))
    assert root.tag == "fcpxml"
    assert root.attrib["version"] == "1.10"
    clips = root.findall(".//spine/asset-clip")
    assert len(clips) == 3


@pytest.mark.unit
def test_parse_clip_ranges_arg() -> None:
    parsed = parse_clip_ranges_arg("0:59, 120:179, 240:299")
    assert parsed is not None
    assert len(parsed) == 3
    assert parsed[1].start_frame == 120
    assert parsed[1].end_frame == 179

    with pytest.raises(ValueError):
        parse_clip_ranges_arg("0:59,120:179")
