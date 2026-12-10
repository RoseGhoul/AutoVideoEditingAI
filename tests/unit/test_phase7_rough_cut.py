"""Offline unit tests for Phase 7 EDM timeline mapper, validator, cut report, and Resolve bridge guardrails."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.config import AppConfig, get_project_root
from core.edit_planner import render_cut_report_markdown
from core.profile_loader import load_editing_profile
from core.timeline_mapper import (
    build_edit_decision_manifest,
    frame_to_seconds,
    map_source_time_to_output,
    seconds_to_frame,
)
from core.validator import validate_edit_manifest
from integrations.davinci.bridge import ResolveBridgeClient, ResolveBridgeError
from schemas.phase1 import (
    ExtractedAudioTrack,
    MediaAssetManifest,
    MediaFingerprint,
    VfrAnalysis,
    VfrConformResult,
    VideoStreamMetadata,
)
from schemas.phase6 import EditorialPlanManifest, EditorialSegmentDecision
from schemas.phase7 import RoughCutExecutionReport


def _make_media_manifest(tmp_path: Path, is_vfr: bool = False) -> MediaAssetManifest:
    video_file = tmp_path / "raw_gameplay.mp4"
    video_file.write_bytes(b"fake-mp4-bytes")
    return MediaAssetManifest(
        media_id="test_media_p7",
        created_at="2026-01-01T00:00:00Z",
        source_path=str(video_file),
        working_video_path=str(video_file),
        fingerprint=MediaFingerprint(
            media_id="test_media_p7",
            hash_mode="full_sha256",
            size_bytes=14,
            mtime_ns=123456,
            digest="0" * 64,
        ),
        duration_seconds=100.0,
        video_stream=VideoStreamMetadata(
            stream_index=0,
            codec_name="hevc",
            width=1920,
            height=1080,
            fps_num=60,
            fps_den=1,
            nominal_fps=60.0,
            frame_count=6000,
            duration_seconds=100.0,
            start_timecode="00:00:00:00",
        ),
        vfr_analysis=VfrAnalysis(is_vfr=is_vfr, reason="test"),
        vfr_conform=VfrConformResult(action_taken="none"),
        extracted_audio_tracks=[
            ExtractedAudioTrack(
                audio_track_index=1,
                stream_index=1,
                channels_source=2,
                role="mic",
                role_confidence=0.9,
                role_reason="Primary voice track",
                analysis_wav_path=str(tmp_path / "a1.wav"),
                enabled_for_transcription=True,
                enabled_for_timeline=True,
                is_redundant_mix=False,
            ),
            ExtractedAudioTrack(
                audio_track_index=2,
                stream_index=2,
                channels_source=2,
                role="game_audio",
                role_confidence=0.85,
                role_reason="Game audio",
                analysis_wav_path=str(tmp_path / "a2.wav"),
                enabled_for_transcription=False,
                enabled_for_timeline=True,
                is_redundant_mix=False,
            ),
            ExtractedAudioTrack(
                audio_track_index=3,
                stream_index=3,
                channels_source=2,
                role="full_mix",
                role_confidence=0.95,
                role_reason="Redundant OBS full mix",
                analysis_wav_path=str(tmp_path / "a3.wav"),
                enabled_for_transcription=False,
                enabled_for_timeline=False,
                is_redundant_mix=True,
            ),
        ],
        cache_dir=str(tmp_path),
    )


def _make_editorial_plan(media: MediaAssetManifest) -> EditorialPlanManifest:
    return EditorialPlanManifest(
        media_id=media.media_id,
        created_at="2026-01-01T00:00:00Z",
        source_path=media.source_path,
        working_video_path=media.working_video_path,
        profile_name="gameplay",
        pacing_style="balanced",
        director_mode="offline_deterministic",
        source_duration_seconds=100.0,
        planned_output_duration_seconds=40.0,
        compression_ratio=0.4,
        narrative_summary="Keep intro setup, merge overlapping fight beats, remove loading screen, keep climax.",
        decisions=[
            EditorialSegmentDecision(
                decision_id="D0001",
                source_ref_id="H0001",
                decision="keep",
                beat_role="setup",
                target_order=1,
                start_seconds=5.0,
                end_seconds=20.0,
                original_start_seconds=5.0,
                original_end_seconds=20.0,
                priority_score=0.75,
                confidence=0.85,
                reason="Setup combat entry",
            ),
            # Overlaps slightly with D0001 (18.0 < 20.0) -> mapper must merge cleanly!
            EditorialSegmentDecision(
                decision_id="D0002",
                source_ref_id="H0002",
                decision="keep",
                beat_role="action",
                target_order=2,
                start_seconds=18.0,
                end_seconds=30.0,
                original_start_seconds=18.0,
                original_end_seconds=30.0,
                priority_score=0.88,
                confidence=0.90,
                do_not_fragment=True,
                reason="Continuous boss attack",
            ),
            # Explicit loading screen removal -> never bridged across
            EditorialSegmentDecision(
                decision_id="D0003",
                source_ref_id="T0001",
                decision="remove",
                beat_role="downtime",
                target_order=0,
                start_seconds=30.5,
                end_seconds=60.0,
                original_start_seconds=30.5,
                original_end_seconds=60.0,
                priority_score=0.05,
                confidence=0.90,
                reason="Loading screen (29.5s)",
            ),
            EditorialSegmentDecision(
                decision_id="D0004",
                source_ref_id="H0003",
                decision="shorten",
                beat_role="climax",
                target_order=3,
                start_seconds=65.0,
                end_seconds=80.0,
                original_start_seconds=62.0,
                original_end_seconds=85.0,
                priority_score=0.95,
                confidence=0.92,
                reason="Victory clutch reaction",
            ),
        ],
        kept_count=2,
        shortened_count=1,
        removed_count=1,
        review_count=0,
        cache_dir=media.cache_dir,
    )


@pytest.mark.unit
def test_rational_frame_conversion_60fps_and_ntsc() -> None:
    assert seconds_to_frame(10.0, 60, 1) == 600
    assert frame_to_seconds(600, 60, 1) == 10.0
    # 29.97 NTSC (30000/1001)
    f_ntsc = seconds_to_frame(10.0, 30000, 1001)
    assert f_ntsc == 300
    assert abs(frame_to_seconds(f_ntsc, 30000, 1001) - 10.01) < 0.005


@pytest.mark.unit
def test_timeline_mapper_overlap_merge_coordinates_and_audio_routing(tmp_path: Path) -> None:
    profile = load_editing_profile("gameplay", get_project_root())
    media = _make_media_manifest(tmp_path)
    plan = _make_editorial_plan(media)

    edm = build_edit_decision_manifest(media, plan, profile, add_markers=True)

    # D0001 (5-20s) + D0002 (18-30s) merged into C0001 (5-30s = 1500 frames), C0002 (65-80s = 900 frames)
    assert edm.merged_overlap_count == 1
    assert len(edm.clips) == 2
    assert edm.clips[0].source_start_frame == 300
    assert edm.clips[0].source_end_frame == 1800
    assert edm.clips[0].output_start_frame == 0
    assert edm.clips[0].output_end_frame == 1500
    assert edm.clips[0].do_not_fragment is True

    assert edm.clips[1].source_start_frame == 3900
    assert edm.clips[1].source_end_frame == 4800
    assert edm.clips[1].output_start_frame == 1500
    assert edm.clips[1].output_end_frame == 2400
    assert edm.total_output_frames == 2400
    assert edm.total_output_seconds == 40.0

    # Audio track routing mutes redundant OBS full_mix
    by_idx = {t.track_index: t for t in edm.audio_tracks}
    assert by_idx[1].enabled_on_timeline is True and by_idx[1].resolve_track_name == "A1_Mic"
    assert by_idx[2].enabled_on_timeline is True and by_idx[2].resolve_track_name == "A2_Game"
    assert by_idx[3].enabled_on_timeline is False and "MUTED" in by_idx[3].resolve_track_name

    # Source -> Output timestamp remapper (Phase 8 foundation)
    assert map_source_time_to_output(10.0, edm.clips) == 5.0
    assert map_source_time_to_output(45.0, edm.clips) is None  # inside cut loading screen
    assert map_source_time_to_output(70.0, edm.clips) == 30.0

    # Markers placed at output start offsets
    assert len(edm.markers) == 2
    assert edm.markers[0].frame_offset == 0
    assert edm.markers[1].frame_offset == 1500


@pytest.mark.unit
def test_validator_passes_valid_and_rejects_malformed_edms(tmp_path: Path) -> None:
    profile = load_editing_profile("gameplay", get_project_root())
    media = _make_media_manifest(tmp_path, is_vfr=True)
    plan = _make_editorial_plan(media)
    edm = build_edit_decision_manifest(media, plan, profile)

    res = validate_edit_manifest(edm, profile=profile, check_media_exists=True)
    assert res.is_valid is True
    assert res.error_count == 0
    assert any(i.code == "UNCONFORMED_VFR_MEDIA" for i in res.issues)

    # 1. Reject empty clips
    empty_edm = edm.model_copy(update={"clips": [], "total_output_frames": 0})
    r_empty = validate_edit_manifest(empty_edm, check_media_exists=False)
    assert r_empty.is_valid is False
    assert any(i.code == "EMPTY_CLIP_LIST" for i in r_empty.issues)

    # 2. Reject out-of-range source frame
    bad_clip = edm.clips[1].model_copy(update={"source_end_frame": 99999})
    oob_edm = edm.model_copy(update={"clips": [edm.clips[0], bad_clip]})
    r_oob = validate_edit_manifest(oob_edm, check_media_exists=False)
    assert r_oob.is_valid is False
    assert any(i.code == "SOURCE_FRAME_OUT_OF_RANGE" for i in r_oob.issues)
    assert any(i.code == "DURATION_COORDINATE_MISMATCH" for i in r_oob.issues)

    # 3. Reject output discontinuity
    gap_clip = edm.clips[1].model_copy(
        update={"output_start_frame": 1600, "output_end_frame": 2500}
    )
    disc_edm = edm.model_copy(update={"clips": [edm.clips[0], gap_clip]})
    r_disc = validate_edit_manifest(disc_edm, check_media_exists=False)
    assert r_disc.is_valid is False
    assert any(i.code == "OUTPUT_TIMELINE_DISCONTINUITY" for i in r_disc.issues)

    # 4. Reject missing working media
    missing_edm = edm.model_copy(update={"working_video_path": str(tmp_path / "does_not_exist.mp4")})
    r_miss = validate_edit_manifest(missing_edm, check_media_exists=True)
    assert r_miss.is_valid is False
    assert any(i.code == "MISSING_WORKING_MEDIA" for i in r_miss.issues)


@pytest.mark.unit
def test_bridge_refuses_unvalidated_edm_and_cut_report_renders(tmp_path: Path) -> None:
    profile = load_editing_profile("gameplay", get_project_root())
    media = _make_media_manifest(tmp_path)
    plan = _make_editorial_plan(media)
    edm = build_edit_decision_manifest(media, plan, profile)

    # Unvalidated EDM (validation=None) must be rejected before invoking Resolve
    client = ResolveBridgeClient(AppConfig(), get_project_root())
    with pytest.raises(ResolveBridgeError, match="unvalidated or invalid"):
        client.execute_rough_cut(edm)

    val = validate_edit_manifest(edm, profile=profile, check_media_exists=True)
    edm_valid = edm.model_copy(update={"validation": val})
    rep = RoughCutExecutionReport(
        created_at="2026-01-01T00:00:00Z",
        dry_run=True,
        success=True,
        media_id=edm.media_id,
        profile_name=edm.profile_name,
        source_media_path=edm.source_path,
        working_video_path=edm.working_video_path,
        validation=val,
    )
    md = render_cut_report_markdown(edm_valid, plan, rep)
    assert "# Auto Video Editing AI — Rough-Cut Report" in md
    assert "A3_FullMix_Redundant_MUTED" in md
    assert "C0001" in md and "C0002" in md
    assert "T0001" in md
