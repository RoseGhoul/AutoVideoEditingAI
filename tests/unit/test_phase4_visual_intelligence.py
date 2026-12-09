"""Offline unit tests for Phase 4 OpenCV visual analysis, plugins, immersion protection, and VLM privacy."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from agents.visual_analyst.analyzer import (
    analyze_frame_pair,
    compute_optical_flow_motion,
    detect_letterbox_bars,
)
from agents.visual_analyst.pipeline import (
    load_cached_visual_intelligence,
    save_visual_intelligence_manifest,
)
from agents.visual_analyst.plugins import run_visual_plugins
from agents.visual_analyst.vlm_client import evaluate_vlm_keyframes
from core.config import VisualAnalysisConfig
from schemas.phase4 import (
    KeyframeReference,
    OcrDetection,
    VisualIntelligenceManifest,
    VisualTimelinePoint,
)


@pytest.mark.unit
def test_letterbox_cutscene_vs_dark_and_normal_frames() -> None:
    rng = np.random.default_rng(7)
    # Letterboxed cinematic frame: black top/bottom 15%, textured center
    cinematic = np.zeros((180, 320), dtype=np.uint8)
    cinematic[30:150, :] = rng.integers(50, 200, size=(120, 320), dtype=np.uint8)
    assert detect_letterbox_bars(cinematic) is True

    # All-black loading frame is NOT a letterboxed cutscene
    all_black = np.zeros((180, 320), dtype=np.uint8)
    assert detect_letterbox_bars(all_black) is False

    # Normal full-screen gameplay is NOT letterboxed
    normal = rng.integers(40, 210, size=(180, 320), dtype=np.uint8)
    assert detect_letterbox_bars(normal) is False


@pytest.mark.unit
def test_scene_cut_and_hud_roi_change_detection() -> None:
    cfg = VisualAnalysisConfig()
    # Frame 1: blue scene
    f1 = np.full((180, 320, 3), (200, 50, 30), dtype=np.uint8)
    pt1, h1, s1 = analyze_frame_pair(f1, None, 0.0, 0, cfg)
    assert pt1.is_scene_cut is False

    # Frame 2: same background, bright killfeed flash ONLY in top_right HUD ROI
    f2 = f1.copy()
    f2[5:40, 225:315] = (255, 255, 255)
    pt2, h2, s2 = analyze_frame_pair(f2, f1, 0.5, 15, cfg, prev_hist=h1, prev_small_gray=s1)
    assert pt2.is_scene_cut is False
    assert pt2.hud_roi_scores["top_right"] > 0.25
    assert pt2.hud_roi_scores["bottom_left"] < 0.01

    # Frame 3: abrupt scene cut to bright yellow/red frame
    f3 = np.full((180, 320, 3), (20, 220, 240), dtype=np.uint8)
    pt3, _, _ = analyze_frame_pair(f3, f2, 1.0, 30, cfg, prev_hist=h2, prev_small_gray=s2)
    assert pt3.is_scene_cut is True
    assert pt3.hist_diff >= cfg.scene_cut_hist_threshold


@pytest.mark.unit
def test_optical_flow_motion_static_vs_moving() -> None:
    # Structured grid moving rapidly to the right
    y, x = np.mgrid[0:90, 0:160]
    g1 = (((x // 10 + y // 10) % 2) * 200 + 25).astype(np.uint8)
    g2_static = g1.copy()
    g2_moved = np.roll(g1, shift=6, axis=1)

    m_static = compute_optical_flow_motion(g1, g2_static)
    m_moved = compute_optical_flow_motion(g1, g2_moved)
    assert m_static < 0.02
    assert m_moved > 0.35


@pytest.mark.unit
def test_generic_gameplay_plugin_and_immersion_protection() -> None:
    cfg = VisualAnalysisConfig(sample_fps=2.0, static_min_duration_seconds=2.5)
    timeline = [
        # 0.0-2.5s: dark loading screen (6 samples)
        *[
            VisualTimelinePoint(
                time_seconds=i * 0.5, frame_index=i * 30, brightness=0.02, is_dark_frame=True, is_static=True
            )
            for i in range(6)
        ],
        # 3.0s: scene cut into cinematic letterboxed cutscene (3.0-5.5s, 6 samples)
        VisualTimelinePoint(
            time_seconds=3.0, frame_index=180, hist_diff=0.85, frame_diff=0.45, is_scene_cut=True, is_letterboxed=True
        ),
        *[
            VisualTimelinePoint(
                time_seconds=i * 0.5, frame_index=i * 30, brightness=0.45, is_letterboxed=True
            )
            for i in range(7, 12)
        ],
        # 6.0-7.5s: intense combat motion burst
        *[
            VisualTimelinePoint(
                time_seconds=i * 0.5,
                frame_index=i * 30,
                brightness=0.5,
                motion_score=0.72,
                visual_activity=0.75,
            )
            for i in range(12, 16)
        ],
    ]

    events = run_visual_plugins(["generic_gameplay"], timeline, [], cfg)
    by_type = {e.event_type: e for e in events}

    assert "loading_screen" in by_type
    assert by_type["loading_screen"].do_not_fragment is False

    assert "scene_cut" in by_type
    assert "cinematic_cutscene" in by_type
    assert by_type["cinematic_cutscene"].do_not_fragment is True

    assert "visual_action_burst" in by_type
    assert by_type["visual_action_burst"].do_not_fragment is True


@pytest.mark.unit
def test_fps_hud_and_tutorial_plugins_on_ocr() -> None:
    cfg = VisualAnalysisConfig(sample_fps=2.0)
    timeline = [
        VisualTimelinePoint(time_seconds=10.0, frame_index=600, motion_score=0.05),
        VisualTimelinePoint(time_seconds=20.0, frame_index=1200, motion_score=0.35),
    ]
    ocr_hits = [
        OcrDetection(time_seconds=10.0, frame_index=600, roi_name="full_frame", text="uv sync --extra dev", confidence=0.92),
        OcrDetection(time_seconds=10.0, frame_index=600, roi_name="full_frame", text="pytest -m unit -v", confidence=0.90),
        OcrDetection(time_seconds=10.0, frame_index=600, roi_name="full_frame", text="python main.py ingest", confidence=0.88),
        OcrDetection(time_seconds=20.0, frame_index=1200, roi_name="center_banner", text="CLUTCH VICTORY", confidence=0.94),
    ]

    events = run_visual_plugins(["fps_hud", "tutorial_screen"], timeline, ocr_hits, cfg)
    types = {e.event_type for e in events}
    assert "ocr_keyword_hit" in types
    assert "tutorial_text_screen" in types
    assert all(e.do_not_fragment is True for e in events)


@pytest.mark.unit
def test_vlm_privacy_guardrail_enforced() -> None:
    class _DummyVlm:
        name = "dummy_vlm"
        called = False

        def analyze_keyframes(self, keyframes: list[KeyframeReference]) -> list[str]:
            self.called = True
            return [f"seen {len(keyframes)}"]

    kfs = [KeyframeReference(time_seconds=1.0, frame_index=60, image_path="kf.jpg", reason="scene_cut")]

    vlm = _DummyVlm()
    blocked = evaluate_vlm_keyframes(kfs, data_egress_mode="local_only", provider=vlm)
    assert blocked.attempted is False
    assert vlm.called is False
    assert blocked.skipped_reason and "privacy policy" in blocked.skipped_reason.lower()

    allowed = evaluate_vlm_keyframes(kfs, data_egress_mode="transcript_and_keyframes", provider=vlm)
    assert allowed.attempted is True
    assert vlm.called is True
    assert allowed.keyframes_sent == 1


@pytest.mark.unit
def test_visual_cache_hit_and_invalidation(tmp_path: Path) -> None:
    manifest = VisualIntelligenceManifest(
        media_id="v123_555",
        created_at="2026-12-09T00:00:00Z",
        source_path="vid.mp4",
        working_video_path="vid.mp4",
        sample_fps=2.0,
        enabled_plugins=["generic_gameplay", "fps_hud"],
        ocr_enabled=True,
        cache_dir=str(tmp_path),
    )
    save_visual_intelligence_manifest(manifest)

    hit = load_cached_visual_intelligence(tmp_path, "v123_555", 2.0, ["fps_hud", "generic_gameplay"], True)
    assert hit is not None and hit.cache_hit is True
    assert load_cached_visual_intelligence(tmp_path, "v123_555", 1.0, ["generic_gameplay", "fps_hud"], True) is None
    assert load_cached_visual_intelligence(tmp_path, "v123_555", 2.0, ["generic_gameplay"], True) is None
    assert load_cached_visual_intelligence(tmp_path, "v123_555", 2.0, ["generic_gameplay", "fps_hud"], False) is None
