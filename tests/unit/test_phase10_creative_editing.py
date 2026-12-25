"""Offline unit tests for Phase 10 Creative Editing (zooms, freeze frames, transitions, Fusion macros) & Audio Mixing."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from agents.creative_editor.audio_mixer import measure_wav_loudness, plan_audio_mix
from agents.creative_editor.fusion_templates import export_all_creative_fusion_templates
from agents.creative_editor.planner import plan_transitions, plan_visual_effects
from agents.creative_editor.presets import (
    default_creative_preset_for_profile,
    get_creative_preset,
)
from core.config import get_project_root
from core.profile_loader import load_editing_profile
from schemas.phase1 import (
    ExtractedAudioTrack,
    MediaAssetManifest,
    MediaFingerprint,
    VideoStreamMetadata,
)
from schemas.phase2 import TranscriptManifest, TranscriptSegment
from schemas.phase4 import VisualEvent, VisualIntelligenceManifest
from schemas.phase7 import AudioTrackPlan, EditDecisionClip, EditDecisionManifest
from schemas.phase8 import VerifiedSegmentContext, VerifiedTranscriptReport
from schemas.phase9 import CreativePlacementDecision, CreativePlacementManifest


def _write_tone_wav(path: Path, seconds: float, amp: float, sr: int = 16000) -> Path:
    t = np.arange(int(seconds * sr), dtype=np.float32) / sr
    sig = (amp * np.sin(2.0 * np.pi * 220.0 * t) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(sig.tobytes())
    return path


def _make_edm(tmp_path: Path, profile_name: str = "gameplay") -> EditDecisionManifest:
    # Clip 1: src 0..60s -> out 0..60s
    # Big 300s chapter jump! (60s -> 360s)
    # Clip 2: src 360..420s -> out 60..120s
    # Small 10s cut! (420s -> 430s)
    # Clip 3: src 430..490s -> out 120..180s
    return EditDecisionManifest(
        created_at="2026-12-26T00:00:00Z",
        media_id="p10_test",
        source_path=str(tmp_path / "raw.mp4"),
        working_video_path=str(tmp_path / "raw.mp4"),
        fps_num=60,
        fps_den=1,
        nominal_fps=60.0,
        width=1920,
        height=1080,
        total_source_frames=36000,
        source_duration_seconds=600.0,
        profile_name=profile_name,
        pacing_style="balanced",
        audio_tracks=[
            AudioTrackPlan(track_index=1, role="game_audio", resolve_track_name="A1_game", enabled_on_timeline=True),
            AudioTrackPlan(track_index=2, role="mic", resolve_track_name="A2_mic", enabled_on_timeline=True),
        ],
        clips=[
            EditDecisionClip(
                clip_id="C0001", order_index=1, source_decision_id="D1", source_ref_id="H1", beat_role="setup",
                source_start_frame=0, source_end_frame=3600, source_start_seconds=0.0, source_end_seconds=60.0,
                output_start_frame=0, output_end_frame=3600, output_start_seconds=0.0, output_end_seconds=60.0,
            ),
            EditDecisionClip(
                clip_id="C0002", order_index=2, source_decision_id="D2", source_ref_id="H2", beat_role="action",
                source_start_frame=21600, source_end_frame=25200, source_start_seconds=360.0, source_end_seconds=420.0,
                output_start_frame=3600, output_end_frame=7200, output_start_seconds=60.0, output_end_seconds=120.0,
            ),
            EditDecisionClip(
                clip_id="C0003", order_index=3, source_decision_id="D3", source_ref_id="H3", beat_role="climax",
                source_start_frame=25800, source_end_frame=29400, source_start_seconds=430.0, source_end_seconds=490.0,
                output_start_frame=7200, output_end_frame=10800, output_start_seconds=120.0, output_end_seconds=180.0,
            ),
        ],
        total_output_frames=10800,
        total_output_seconds=180.0,
        compression_ratio=0.3,
        cache_dir=str(tmp_path),
    )


@pytest.mark.unit
def test_creative_presets_intensity_scaling_and_fusion_templates(tmp_path: Path) -> None:
    assert default_creative_preset_for_profile("gameplay") == "balanced"
    assert default_creative_preset_for_profile("tutorial") == "clean_tutorial"
    assert default_creative_preset_for_profile("immersive_gameplay") == "subtle"
    assert default_creative_preset_for_profile("shorts") == "shorts_punchy"

    # Intensity scale = 0.0 cleanly disables zooms & freeze frames (user control!)
    off = get_creative_preset("balanced", intensity_override=0.0)
    assert off.allow_zooms is False
    assert off.allow_freeze_frames is False
    assert off.max_zoom_factor == 1.0

    # Export reusable Fusion .setting templates
    templates = export_all_creative_fusion_templates(tmp_path / "fusion", zoom_factor=1.18)
    assert set(templates.keys()) == {"punch_zoom", "freeze_emphasis", "impact_vignette"}
    for name, p_str in templates.items():
        p = Path(p_str)
        assert p.is_file(), f"Missing Fusion template: {name}"
        txt = p.read_text(encoding="utf-8")
        assert "MacroOperator" in txt


@pytest.mark.unit
def test_creative_visual_effects_transitions_cutscene_protection_and_shorts_reframe(tmp_path: Path) -> None:
    edm = _make_edm(tmp_path)
    root = get_project_root()
    gameplay = load_editing_profile("gameplay", root)
    preset = get_creative_preset("balanced")

    # 1. Contextual Transitions: 300s jump -> dip_to_black; 10s jump -> hard_cut!
    trs = plan_transitions(edm, preset)
    assert len(trs) == 2
    assert trs[0].transition_type == "dip_to_black" and trs[0].source_time_jump_seconds == 300.0
    assert trs[1].transition_type == "hard_cut" and trs[1].source_time_jump_seconds == 10.0

    # Tutorial preset uses cross_dissolve instead of dip_to_black
    tut_trs = plan_transitions(edm, get_creative_preset("clean_tutorial"))
    assert tut_trs[0].transition_type == "cross_dissolve"

    # 2. Visual Effects: respects cutscene protection, cooldowns, freeze frame cap, and intensity_scale
    verified = VerifiedTranscriptReport(
        created_at="2026-12-26T00:00:00Z",
        media_id="p10_test",
        source_path=edm.source_path,
        segments=[
            # Peak funny_fail at 15s -> triggers freeze_frame!
            VerifiedSegmentContext(
                segment_id="S1", start=12.0, end=15.0, original_text="I died!", verified_text="I died!",
                intent="funny_fail", sfx_eligible=True, sfx_intensity=0.88, sfx_trigger_time=15.0,
            ),
            # Beat inside a cutscene at 375s -> MUST BE PROTECTED (skipped!)
            VerifiedSegmentContext(
                segment_id="S2", start=372.0, end=375.0, original_text="What?!", verified_text="What?!",
                intent="shock_wtf", sfx_eligible=True, sfx_intensity=0.90, sfx_trigger_time=375.0,
            ),
            # High-impact boss clutch at 460s (out=150s) -> triggers punch_zoom!
            VerifiedSegmentContext(
                segment_id="S3", start=457.0, end=460.0, original_text="Let's go!", verified_text="Let's go!",
                intent="hype_clutch", sfx_eligible=True, sfx_intensity=0.85, sfx_trigger_time=460.0,
            ),
        ],
    )
    visual = VisualIntelligenceManifest(
        media_id="p10_test", created_at="2026-12-26T00:00:00Z",
        source_path=edm.source_path, working_video_path=edm.source_path,
        duration_seconds=600.0, sample_fps=2.0, cache_dir=str(tmp_path),
        events=[
            VisualEvent(
                event_id="V1", plugin_name="generic_gameplay", event_type="cinematic_cutscene",
                start_seconds=365.0, end_seconds=390.0, peak_seconds=375.0,
                intensity=0.8, confidence=0.9, do_not_fragment=True, reason="Story cutscene",
            )
        ],
    )

    fx = plan_visual_effects(edm, gameplay, preset, verified_report=verified, visual=visual)
    assert any(e.effect_type == "freeze_frame" and e.clip_id == "C0001" for e in fx)
    assert any(e.effect_type == "punch_zoom" and e.clip_id == "C0003" for e in fx)
    # Cutscene clip C0002 must have ZERO creative effects!
    assert not any(e.clip_id == "C0002" for e in fx)

    # Shorts profile adds 9:16 vertical reframing on landscape clips
    shorts_edm = _make_edm(tmp_path, profile_name="shorts")
    shorts_prof = load_editing_profile("shorts", root)
    shorts_fx = plan_visual_effects(shorts_edm, shorts_prof, get_creative_preset("shorts_punchy"))
    assert sum(1 for e in shorts_fx if e.effect_type == "reframe_vertical") == 3


@pytest.mark.unit
def test_audio_loudness_measurement_voice_game_balance_and_ducking(tmp_path: Path) -> None:
    # Quiet mic (-28 dBFS) vs loud game (-14 dBFS) -> mixer MUST boost mic and attenuate game!
    game_wav = _write_tone_wav(tmp_path / "game.wav", seconds=4.0, amp=0.25)
    mic_wav = _write_tone_wav(tmp_path / "mic.wav", seconds=4.0, amp=0.05)
    music_wav = _write_tone_wav(tmp_path / "music.wav", seconds=4.0, amp=0.15)

    m_mic = measure_wav_loudness(mic_wav, 2, "mic", "HOST", target_lufs=-16.0)
    m_game = measure_wav_loudness(game_wav, 1, "game_audio", "GAME", target_lufs=-24.0)
    assert m_mic.recommended_gain_db > 5.0   # quiet mic gets boosted cleanly!
    assert m_game.recommended_gain_db < -3.0  # loud game gets pulled down below dialogue!

    edm = _make_edm(tmp_path)
    media = MediaAssetManifest(
        media_id="p10_test", created_at="2026-12-26T00:00:00Z",
        source_path=edm.source_path, working_video_path=edm.working_video_path,
        fingerprint=MediaFingerprint(
            media_id="p10_test", hash_mode="full_sha256", size_bytes=1000, mtime_ns=1, digest="abc"
        ),
        video_stream=VideoStreamMetadata(
            stream_index=0, codec_name="h264", width=1920, height=1080, fps_num=60, fps_den=1,
            nominal_fps=60.0, duration_seconds=600.0, total_frames=36000,
        ),
        cache_dir=str(tmp_path),
        extracted_audio_tracks=[
            ExtractedAudioTrack(
                audio_track_index=1, stream_index=1, role="game_audio",
                analysis_wav_path=str(game_wav), duration_seconds=4.0,
                enabled_for_transcription=False, keep_on_timeline=True,
            ),
            ExtractedAudioTrack(
                audio_track_index=2, stream_index=2, role="mic",
                analysis_wav_path=str(mic_wav), duration_seconds=4.0,
                enabled_for_transcription=True, keep_on_timeline=True,
            ),
        ],
    )
    tx = TranscriptManifest(
        media_id="p10_test", created_at="2026-12-26T00:00:00Z",
        source_path=edm.source_path, model_size="medium", requested_device="cpu",
        resolved_device="cpu", compute_type="int8", cache_dir=str(tmp_path),
        merged_segments=[
            TranscriptSegment(segment_id="S1", track_index=2, speaker_label="HOST", start=5.0, end=10.0, text="Boss fight start!"),
        ],
    )
    sfx = CreativePlacementManifest(
        created_at="2026-12-26T00:00:00Z", media_id="p10_test", source_path=edm.source_path,
        profile_name="gameplay", edited_duration_seconds=180.0,
        decisions=[
            CreativePlacementDecision(
                decision_id="FX1", beat_id="B1", clip_id="C0001", action="place",
                asset_title="Vine boom", output_start_seconds=25.0, output_end_seconds=26.0,
                output_frame_offset=1500,
            )
        ],
    )

    mix = plan_audio_mix(
        edm=edm,
        preset=get_creative_preset("balanced"),
        media_manifest=media,
        transcript=tx,
        sfx_manifest=sfx,
        music_asset_path=music_wav,
    )
    assert mix.voice_gain_db > 5.0
    assert mix.game_gain_db < -3.0
    assert mix.music_asset_path is not None
    # Both speech-over-music AND SFX-over-both ducking windows present!
    assert any(w.target_bus == "music" for w in mix.duck_windows)
    assert any(w.target_bus == "both" and w.duck_db == -5.5 for w in mix.duck_windows)
