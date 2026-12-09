"""Offline unit tests for Phase 5 YAML profiles, multimodal fusion, immersion bridging, and caching."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.config import get_project_root
from core.highlight_scorer import (
    fuse_multimodal_signals,
    load_cached_fusion,
    save_fusion_manifest,
)
from core.profile_loader import list_available_profiles, load_editing_profile
from schemas.phase2 import TranscriptManifest, TranscriptSegment
from schemas.phase3 import (
    AcousticEvent,
    AudioIntelligenceManifest,
    CombinedIntensityPoint,
)
from schemas.phase4 import VisualEvent, VisualIntelligenceManifest, VisualTimelinePoint


@pytest.mark.unit
def test_all_five_yaml_profiles_load_cleanly() -> None:
    root = get_project_root()
    names = list_available_profiles(root)
    for expected in ("gameplay", "immersive_gameplay", "tutorial", "commentary", "shorts"):
        assert expected in names

    immersive = load_editing_profile("immersive_gameplay", root)
    shorts = load_editing_profile("shorts", root)
    tutorial = load_editing_profile("tutorial", root)

    assert immersive.pacing_style == "immersive"
    assert immersive.min_shot_duration_seconds > shorts.min_shot_duration_seconds
    assert immersive.bridge_gap_seconds > shorts.bridge_gap_seconds
    assert immersive.max_cuts_per_minute < shorts.max_cuts_per_minute
    assert tutorial.weights.transcript_importance > shorts.weights.transcript_importance


@pytest.mark.unit
def test_multimodal_fusion_setup_action_payoff_and_trim_candidates(tmp_path: Path) -> None:
    root = get_project_root()
    profile = load_editing_profile("gameplay", root)

    tx = TranscriptManifest(
        media_id="m1",
        created_at="2026-12-09T00:00:00Z",
        source_path="vid.mp4",
        model_size="small",
        compute_type="float16",
        requested_device="auto",
        resolved_device="cuda",
        cache_dir=str(tmp_path),
        merged_segments=[
            TranscriptSegment(
                segment_id="S0001",
                track_index=2,
                track_role="mic",
                speaker_label="HOST",
                start=19.5,
                end=23.5,
                text="Oh my god! No way, what a clutch!",
            )
        ],
    )
    audio = AudioIntelligenceManifest(
        media_id="m1",
        created_at="2026-12-09T00:00:00Z",
        source_path="vid.mp4",
        cache_dir=str(tmp_path),
        combined_intensity_timeline=[
            CombinedIntensityPoint(
                time_seconds=i * 0.5,
                voice_intensity=0.90 if 20.0 <= i * 0.5 <= 22.5 else 0.1,
                game_intensity=0.80 if 16.0 <= i * 0.5 <= 19.5 else 0.1,
                combined_intensity=0.85 if 16.0 <= i * 0.5 <= 22.5 else 0.1,
            )
            for i in range(80)
        ],
        merged_events=[
            AcousticEvent(
                event_id="AE0001",
                track_index=3,
                track_role="game_audio",
                speaker_label="GAME_AUDIO",
                event_type="game_impact",
                start_seconds=16.5,
                end_seconds=18.5,
                peak_seconds=17.5,
                confidence=0.85,
                intensity=0.82,
            ),
            AcousticEvent(
                event_id="AE0002",
                track_index=2,
                track_role="mic",
                speaker_label="HOST",
                event_type="scream",
                start_seconds=20.0,
                end_seconds=22.0,
                peak_seconds=21.0,
                confidence=0.90,
                intensity=0.92,
            ),
        ],
    )
    visual = VisualIntelligenceManifest(
        media_id="m1",
        created_at="2026-12-09T00:00:00Z",
        source_path="vid.mp4",
        working_video_path="vid.mp4",
        sample_fps=2.0,
        cache_dir=str(tmp_path),
        timeline=[
            VisualTimelinePoint(
                time_seconds=i * 0.5,
                frame_index=i * 30,
                visual_activity=0.78 if 15.5 <= i * 0.5 <= 19.5 else 0.05,
                is_dark_frame=(i * 0.5 < 5.5),
                is_static=(i * 0.5 < 5.5),
            )
            for i in range(80)
        ],
        events=[
            VisualEvent(
                event_id="VE0001",
                event_type="loading_screen",
                start_seconds=0.0,
                end_seconds=5.5,
                peak_seconds=2.5,
                confidence=0.85,
                intensity=0.1,
                do_not_fragment=False,
            ),
            VisualEvent(
                event_id="VE0002",
                event_type="visual_action_burst",
                start_seconds=15.5,
                end_seconds=19.5,
                peak_seconds=17.5,
                confidence=0.88,
                intensity=0.80,
                do_not_fragment=True,
            ),
        ],
    )

    fused = fuse_multimodal_signals(
        media_id="m1",
        source_path="vid.mp4",
        working_video_path="vid.mp4",
        duration_seconds=40.0,
        cache_dir=str(tmp_path),
        profile=profile,
        transcript_manifest=tx,
        audio_manifest=audio,
        visual_manifest=visual,
    )

    assert len(fused.trim_candidates) == 1
    assert fused.trim_candidates[0].start_seconds == 0.0
    assert len(fused.candidates) >= 1

    top = fused.candidates[0]
    assert top.rank == 1
    assert top.candidate_id == "H0001"
    # Setup padded before 15.5s and payoff extended past 23.5s (no mid-sentence cut!)
    assert top.start_seconds <= 14.0
    assert top.end_seconds >= 23.5
    assert top.do_not_fragment is True
    assert top.breakdown.cross_modal_synergy >= 0.6
    assert set(top.modalities_present) == {"audio", "transcript", "visual"}
    assert "clutch" in top.transcript_excerpt.lower()


@pytest.mark.unit
def test_immersive_profile_bridges_nearby_moments_while_shorts_splits(tmp_path: Path) -> None:
    root = get_project_root()
    immersive = load_editing_profile("immersive_gameplay", root)
    shorts = load_editing_profile("shorts", root)

    visual = VisualIntelligenceManifest(
        media_id="m2",
        created_at="2026-12-09T00:00:00Z",
        source_path="vid.mp4",
        working_video_path="vid.mp4",
        sample_fps=2.0,
        cache_dir=str(tmp_path),
        timeline=[
            VisualTimelinePoint(
                time_seconds=i * 0.5,
                frame_index=i * 30,
                visual_activity=0.80 if (10.0 <= i * 0.5 <= 13.0 or 23.0 <= i * 0.5 <= 26.0) else 0.05,
            )
            for i in range(80)
        ],
        events=[
            VisualEvent(
                event_id="VE0001",
                event_type="visual_action_burst",
                start_seconds=10.0,
                end_seconds=13.0,
                peak_seconds=11.5,
                confidence=0.85,
                intensity=0.82,
                do_not_fragment=True,
            ),
            VisualEvent(
                event_id="VE0002",
                event_type="visual_action_burst",
                start_seconds=23.0,
                end_seconds=26.0,
                peak_seconds=24.5,
                confidence=0.85,
                intensity=0.82,
                do_not_fragment=True,
            ),
        ],
    )

    fused_imm = fuse_multimodal_signals(
        "m2", "vid.mp4", "vid.mp4", 40.0, str(tmp_path), immersive, visual_manifest=visual
    )
    fused_sho = fuse_multimodal_signals(
        "m2", "vid.mp4", "vid.mp4", 40.0, str(tmp_path), shorts, visual_manifest=visual
    )

    # Immersive bridges the ~10s gap into 1 continuous uncut shot; shorts keeps 2 tight clips
    assert len(fused_imm.candidates) == 1
    assert len(fused_sho.candidates) == 2


@pytest.mark.unit
def test_graceful_degradation_transcript_only_tutorial(tmp_path: Path) -> None:
    root = get_project_root()
    tutorial = load_editing_profile("tutorial", root)
    tx = TranscriptManifest(
        media_id="m3",
        created_at="2026-12-09T00:00:00Z",
        source_path="tut.mp4",
        model_size="small",
        compute_type="float16",
        requested_device="auto",
        resolved_device="cuda",
        cache_dir=str(tmp_path),
        merged_segments=[
            TranscriptSegment(
                segment_id="S0001",
                track_index=1,
                track_role="mic",
                speaker_label="HOST",
                start=5.0,
                end=12.0,
                text="First step, run the install command and make sure you configure the path.",
            )
        ],
    )
    fused = fuse_multimodal_signals(
        "m3", "tut.mp4", "tut.mp4", 30.0, str(tmp_path), tutorial, transcript_manifest=tx
    )
    assert fused.modalities_available == ["transcript"]
    assert len(fused.candidates) == 1
    assert fused.candidates[0].start_seconds <= 5.0
    assert fused.candidates[0].end_seconds >= 12.0


@pytest.mark.unit
def test_fusion_cache_hit_and_profile_isolation(tmp_path: Path) -> None:
    root = get_project_root()
    gp = load_editing_profile("gameplay", root)
    fused = fuse_multimodal_signals("m4", "v.mp4", "v.mp4", 20.0, str(tmp_path), gp)
    save_fusion_manifest(fused)

    hit = load_cached_fusion(tmp_path, "m4", "gameplay", [])
    assert hit is not None and hit.cache_hit is True
    # Different profile does not collide
    assert load_cached_fusion(tmp_path, "m4", "immersive_gameplay", []) is None
