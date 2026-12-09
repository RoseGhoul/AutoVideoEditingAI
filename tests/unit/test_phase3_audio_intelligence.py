"""Offline unit tests for Phase 3 YIN pitch, vocal baselines, acoustic events, and caching."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from agents.audio_analyst.detector import (
    analyze_track_points,
    build_combined_timeline_and_merge_events,
)
from agents.audio_analyst.features import extract_windowed_features
from agents.audio_analyst.pipeline import (
    load_cached_audio_intelligence,
    save_audio_intelligence_manifest,
)
from agents.audio_analyst.pitch import (
    estimate_pitch_track_vad_gated,
    estimate_pitch_yin_frame,
    hz_to_semitone_delta,
)
from core.config import AudioAnalysisConfig
from schemas.phase2 import SpeechInterval
from schemas.phase3 import (
    AudioIntelligenceManifest,
    AudioTimelinePoint,
    TrackAudioIntelligence,
)


def _harmonic_voice(t: np.ndarray, f0: float, amp: float) -> np.ndarray:
    """Generate a harmonic vocal-like tone (f0 + 2*f0 + 3*f0)."""
    sig = (
        0.65 * np.sin(2.0 * np.pi * f0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
        + 0.10 * np.sin(2.0 * np.pi * 3.0 * f0 * t)
    )
    return (amp * sig).astype(np.float32)


@pytest.mark.unit
def test_yin_pitch_accuracy_across_vocal_frequencies() -> None:
    sr = 16000
    t = np.arange(640, dtype=np.float64) / sr  # 40 ms frame
    for target_hz in (140.0, 220.0, 440.0):
        frame = _harmonic_voice(t, target_hz, amp=0.2)
        est = estimate_pitch_yin_frame(frame, sample_rate=sr)
        assert est is not None
        assert abs(est - target_hz) <= 2.0

    # Silence returns None
    assert estimate_pitch_yin_frame(np.zeros(640, dtype=np.float32), sample_rate=sr) is None
    # One octave = +12 semitones
    assert abs(hz_to_semitone_delta(440.0, 220.0) - 12.0) < 0.01


@pytest.mark.unit
def test_vad_gated_pitch_skips_non_speech() -> None:
    sr = 16000
    t = np.arange(sr * 4, dtype=np.float64) / sr
    samples = _harmonic_voice(t, 180.0, amp=0.2)
    intervals = [SpeechInterval(start_seconds=1.0, end_seconds=2.0)]

    times, pitches = estimate_pitch_track_vad_gated(
        samples, sample_rate=sr, speech_intervals=intervals
    )
    outside = pitches[(times < 0.8) | (times > 2.2)]
    inside = pitches[(times >= 1.1) & (times <= 1.9)]
    assert np.all(np.isnan(outside))
    valid_inside = inside[~np.isnan(inside)]
    assert valid_inside.size > 10
    assert abs(float(np.median(valid_inside)) - 180.0) <= 2.0


@pytest.mark.unit
def test_vocal_baseline_scream_and_whisper_detection() -> None:
    sr = 16000
    dur = 14
    t = np.arange(sr * dur, dtype=np.float64) / sr
    samples = np.zeros_like(t, dtype=np.float32)

    # 0..8s: calm baseline speech at 140 Hz (~ -23 dBFS)
    m_base = t < 8.0
    samples[m_base] = _harmonic_voice(t[m_base], 140.0, amp=0.10)

    # 8..10s: loud high-pitched scream at 320 Hz (+14 semitones, ~ -8 dBFS)
    m_scream = (t >= 8.0) & (t < 10.0)
    samples[m_scream] = _harmonic_voice(t[m_scream], 320.0, amp=0.55)

    # 11..13s: quiet tension whisper at 135 Hz (~ -37 dBFS)
    m_whisper = (t >= 11.0) & (t < 13.0)
    samples[m_whisper] = _harmonic_voice(t[m_whisper], 135.0, amp=0.02)

    cfg = AudioAnalysisConfig()
    speech_ivs = [
        SpeechInterval(start_seconds=0.0, end_seconds=10.0),
        SpeechInterval(start_seconds=11.0, end_seconds=13.0),
    ]
    pts = extract_windowed_features(
        samples, sr, cfg, analysis_mode="voice", speech_intervals=speech_ivs
    )
    baseline, scored, events = analyze_track_points(
        pts,
        audio_track_index=2,
        track_role="mic",
        speaker_label="HOST",
        analysis_mode="voice",
        cfg=cfg,
        step_seconds=0.5,
    )

    assert baseline is not None and baseline.valid is True
    assert baseline.median_pitch_hz is not None
    assert abs(baseline.median_pitch_hz - 140.0) <= 5.0

    event_types = {e.event_type for e in events}
    assert "scream" in event_types
    assert "whisper_tension" in event_types
    scream_ev = next(e for e in events if e.event_type == "scream")
    assert 7.5 <= scream_ev.start_seconds <= 8.5
    assert scream_ev.confidence >= 0.65


@pytest.mark.unit
def test_laughter_rhythmic_modulation_detection() -> None:
    sr = 16000
    dur = 10
    t = np.arange(sr * dur, dtype=np.float64) / sr
    samples = np.zeros_like(t, dtype=np.float32)

    # 0..6s: steady baseline voice
    m_base = t < 6.0
    samples[m_base] = _harmonic_voice(t[m_base], 150.0, amp=0.08)

    # 6..9s: rhythmic 5.5 Hz "ha-ha-ha" laughter bursts at elevated amplitude & pitch
    m_laugh = (t >= 6.0) & (t < 9.0)
    t_l = t[m_laugh]
    syllable_env = np.maximum(0.0, np.sin(2.0 * np.pi * 5.5 * t_l)) ** 2
    samples[m_laugh] = (syllable_env * _harmonic_voice(t_l, 210.0, amp=0.22)).astype(np.float32)

    cfg = AudioAnalysisConfig()
    speech_ivs = [SpeechInterval(start_seconds=0.0, end_seconds=9.0)]
    pts = extract_windowed_features(
        samples, sr, cfg, analysis_mode="voice", speech_intervals=speech_ivs
    )
    _, _, events = analyze_track_points(
        pts,
        audio_track_index=2,
        track_role="mic",
        speaker_label="HOST",
        analysis_mode="voice",
        cfg=cfg,
        step_seconds=0.5,
    )
    laugh_events = [e for e in events if e.event_type == "laughter"]
    assert len(laugh_events) >= 1
    assert 5.5 <= laugh_events[0].start_seconds <= 7.0


@pytest.mark.unit
def test_game_track_impact_detection() -> None:
    sr = 16000
    dur = 10
    rng = np.random.default_rng(42)
    t = np.arange(sr * dur, dtype=np.float64) / sr
    # Low ambient game floor
    samples = (0.015 * np.sin(2.0 * np.pi * 120.0 * t) + 0.004 * rng.standard_normal(t.size)).astype(
        np.float32
    )
    # Sharp explosion impact at 5.0..5.6s (loud sub-bass + broadband burst)
    m_imp = (t >= 5.0) & (t < 5.6)
    samples[m_imp] += (
        0.55 * np.sin(2.0 * np.pi * 80.0 * t[m_imp])
        + 0.25 * rng.standard_normal(int(np.sum(m_imp)))
    ).astype(np.float32)

    cfg = AudioAnalysisConfig()
    pts = extract_windowed_features(samples, sr, cfg, analysis_mode="game")
    _, _, events = analyze_track_points(
        pts,
        audio_track_index=3,
        track_role="game_audio",
        speaker_label="GAME_AUDIO",
        analysis_mode="game",
        cfg=cfg,
        step_seconds=0.5,
    )
    impact_events = [e for e in events if e.event_type == "game_impact"]
    assert len(impact_events) >= 1
    assert 4.5 <= impact_events[0].start_seconds <= 5.5


@pytest.mark.unit
def test_combined_timeline_and_group_reaction_fusion() -> None:
    def _make_track(idx: int, role: str, label: str, mode: str, ints: list[float]) -> TrackAudioIntelligence:
        return TrackAudioIntelligence(
            audio_track_index=idx,
            track_role=role,
            speaker_label=label,
            analysis_mode=mode,  # type: ignore[arg-type]
            source_wav_path=f"t{idx}.wav",
            duration_seconds=len(ints) * 0.5,
            timeline_step_seconds=0.5,
            timeline=[
                AudioTimelinePoint(time_seconds=i * 0.5, emotional_intensity=v)
                for i, v in enumerate(ints)
            ],
        )

    t_host = _make_track(2, "mic", "HOST", "voice", [0.1, 0.2, 0.80, 0.85, 0.2])
    t_mate = _make_track(3, "discord_voice", "TEAMMATE", "voice", [0.1, 0.1, 0.75, 0.70, 0.1])
    t_game = _make_track(4, "game_audio", "GAME_AUDIO", "game", [0.2, 0.7, 0.65, 0.30, 0.1])

    combined, merged_events = build_combined_timeline_and_merge_events(
        [t_host, t_mate, t_game], step_seconds=0.5
    )
    assert len(combined) == 5
    assert combined[2].combined_intensity > combined[0].combined_intensity
    group_events = [e for e in merged_events if e.event_type == "group_reaction"]
    assert len(group_events) == 1
    assert group_events[0].event_id == "AE0001"
    assert group_events[0].start_seconds == 1.0
    assert group_events[0].end_seconds == 2.0


@pytest.mark.unit
def test_audio_intelligence_cache_hit_and_invalidation(tmp_path: Path) -> None:
    manifest = AudioIntelligenceManifest(
        media_id="m123_999",
        created_at="2026-12-09T00:00:00Z",
        source_path="vid.mp4",
        timeline_step_seconds=0.5,
        analyzed_track_indices=[2, 3],
        cache_dir=str(tmp_path),
    )
    save_audio_intelligence_manifest(manifest)

    hit = load_cached_audio_intelligence(tmp_path, "m123_999", 0.5, [3, 2])
    assert hit is not None and hit.cache_hit is True
    # Changing step_seconds invalidates cache
    assert load_cached_audio_intelligence(tmp_path, "m123_999", 1.0, [2, 3]) is None
    # Changing tracks invalidates cache
    assert load_cached_audio_intelligence(tmp_path, "m123_999", 0.5, [2]) is None
