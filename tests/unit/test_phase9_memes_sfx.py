"""Offline unit tests for Phase 9 Meme & SFX Asset Library, semantic search, and Comedy Director."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from agents.comedy_director.director import (
    _asset_family_key,
    extract_comedic_beats,
    plan_creative_placements,
)
from agents.subtitle_verifier.verifier import verify_transcript_context
from core.asset_library import AssetLibrary, infer_asset_metadata
from core.config import get_project_root
from core.profile_loader import load_editing_profile
from integrations.ffmpeg.preview_render import compute_sfx_gain_db
from schemas.phase2 import TranscriptManifest, TranscriptSegment
from schemas.phase3 import AcousticEvent, AudioIntelligenceManifest
from schemas.phase4 import VisualEvent, VisualIntelligenceManifest
from schemas.phase7 import EditDecisionClip, EditDecisionManifest


def _write_dummy_wav(path: Path, seconds: float = 1.0, sr: int = 48000) -> Path:
    samples = np.zeros((int(seconds * sr), 2), dtype=np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())
    return path


def _make_edm(tmp_path: Path) -> EditDecisionManifest:
    return EditDecisionManifest(
        created_at="2026-01-01T00:00:00Z",
        media_id="p9_test",
        source_path=str(tmp_path / "src.mp4"),
        working_video_path=str(tmp_path / "src.mp4"),
        fps_num=60,
        fps_den=1,
        nominal_fps=60.0,
        width=1920,
        height=1080,
        total_source_frames=7200,
        source_duration_seconds=120.0,
        profile_name="gameplay",
        pacing_style="balanced",
        clips=[
            EditDecisionClip(
                clip_id="C0001",
                order_index=1,
                source_decision_id="D0001",
                source_ref_id="H0001",
                beat_role="action",
                source_start_frame=0,
                source_end_frame=5400,
                source_start_seconds=0.0,
                source_end_seconds=90.0,
                output_start_frame=0,
                output_end_frame=5400,
                output_start_seconds=0.0,
                output_end_seconds=90.0,
            )
        ],
        total_output_frames=5400,
        total_output_seconds=90.0,
        compression_ratio=0.75,
        cache_dir=str(tmp_path),
    )


@pytest.mark.unit
def test_asset_metadata_inference_and_sqlite_semantic_search(tmp_path: Path) -> None:
    sfx_dir = tmp_path / "sfx"
    sfx_dir.mkdir()
    _write_dummy_wav(sfx_dir / "Vine boom.wav", seconds=0.9)
    _write_dummy_wav(sfx_dir / "Mission failed we will get them next time.wav", seconds=2.5)
    _write_dummy_wav(sfx_dir / "Bonk.wav", seconds=0.7)
    _write_dummy_wav(sfx_dir / "The f_ck.wav", seconds=0.8)

    meta_explicit = infer_asset_metadata(sfx_dir / "The f_ck.wav", "sound_effect")
    assert meta_explicit.explicit_language is True

    meta_fail = infer_asset_metadata(
        sfx_dir / "Mission failed we will get them next time.wav", "sound_effect"
    )
    assert meta_fail.emotional_tone == "fail_death"
    assert abs(meta_fail.duration_seconds - 2.5) < 0.05

    lib = AssetLibrary(tmp_path / "lib.sqlite3")
    count = lib.sync_directories(sfx_dirs=[sfx_dir], meme_dirs=[])
    assert count == 4

    # YouTube-safe mode excludes explicit SFX
    safe_hits = lib.search("the fuck wtf", youtube_safe_only=True, top_k=5)
    assert all(not h.asset.explicit_language for h in safe_hits)

    # Opting into explicit allows it
    all_hits = lib.search("the f_ck", youtube_safe_only=False, top_k=5)
    assert any(h.asset.title == "The f_ck" for h in all_hits)

    # Semantic match for death/fail returns Mission failed first
    fail_hits = lib.search("death fail mission failed", desired_tone="fail_death", top_k=3)
    assert fail_hits and "Mission failed" in fail_hits[0].asset.title

    # Repetition exclusion works
    excl = {fail_hits[0].asset.asset_id}
    next_hits = lib.search("death fail", exclude_ids=excl, top_k=3)
    assert all(h.asset.asset_id not in excl for h in next_hits)


@pytest.mark.unit
def test_comedy_director_restraint_cooldowns_and_forbidden_contexts(tmp_path: Path) -> None:
    sfx_dir = tmp_path / "sfx"
    sfx_dir.mkdir()
    _write_dummy_wav(sfx_dir / "Vine boom.wav", seconds=1.0)
    _write_dummy_wav(sfx_dir / "Super mario death.wav", seconds=1.8)
    _write_dummy_wav(sfx_dir / "Bonk.wav", seconds=0.8)
    _write_dummy_wav(sfx_dir / "Headshot csgo.wav", seconds=1.1)

    lib = AssetLibrary(tmp_path / "lib.sqlite3")
    lib.sync_directories(sfx_dirs=[sfx_dir], meme_dirs=[])

    edm = _make_edm(tmp_path)
    root = get_project_root()
    gameplay = load_editing_profile("gameplay", root)
    tutorial = load_editing_profile("tutorial", root)
    immersive = load_editing_profile("immersive_gameplay", root)

    audio = AudioIntelligenceManifest(
        media_id="p9_test",
        created_at="2026-01-01T00:00:00Z",
        source_path=edm.source_path,
        duration_seconds=120.0,
        cache_dir=str(tmp_path),
        merged_events=[
            # Beat 1 at 10s -> allowed scream -> should match Vine boom
            AcousticEvent(
                event_id="A1",
                track_index=1,
                speaker_label="HOST",
                event_type="scream",
                start_seconds=9.5,
                end_seconds=11.0,
                peak_seconds=10.0,
                intensity=0.90,
                confidence=0.88,
                reason="Scream",
            ),
            # Beat 2 at 15s (only 5s after Beat 1 < 12s cooldown!) -> must be SKIPPED by cooldown
            AcousticEvent(
                event_id="A2",
                track_index=1,
                speaker_label="HOST",
                event_type="game_impact",
                start_seconds=14.8,
                end_seconds=15.4,
                peak_seconds=15.0,
                intensity=0.85,
                confidence=0.85,
                reason="Heavy bonk hit",
            ),
            # Beat 3 at 40s INSIDE a cutscene -> must be SKIPPED by never_place_during
            AcousticEvent(
                event_id="A3",
                track_index=1,
                speaker_label="HOST",
                event_type="scream",
                start_seconds=39.5,
                end_seconds=41.0,
                peak_seconds=40.0,
                intensity=0.92,
                confidence=0.90,
                reason="Cutscene gasp",
            ),
        ],
    )
    tx = TranscriptManifest(
        media_id="p9_test",
        created_at="2026-01-01T00:00:00Z",
        source_path=edm.source_path,
        model_size="small",
        requested_device="cpu",
        resolved_device="cpu",
        compute_type="int8",
        cache_dir=str(tmp_path),
        merged_segments=[
            # Beat 4 at 65s -> death fail -> outside cooldown -> should place Super mario death
            TranscriptSegment(
                segment_id="S1",
                track_index=1,
                speaker_label="HOST",
                start=65.0,
                end=67.0,
                text="Oh no I died, mission failed!",
            ),
        ],
    )
    visual = VisualIntelligenceManifest(
        media_id="p9_test",
        created_at="2026-01-01T00:00:00Z",
        source_path=edm.source_path,
        working_video_path=edm.source_path,
        duration_seconds=120.0,
        sample_fps=2.0,
        cache_dir=str(tmp_path),
        events=[
            VisualEvent(
                event_id="V1",
                plugin_name="generic_gameplay",
                event_type="cinematic_cutscene",
                start_seconds=35.0,
                end_seconds=50.0,
                peak_seconds=42.0,
                intensity=0.8,
                confidence=0.9,
                do_not_fragment=True,
                reason="Story cutscene",
            )
        ],
    )

    beats = extract_comedic_beats(edm, gameplay, transcript=tx, audio=audio, visual=visual)
    assert len(beats) == 4
    plan = plan_creative_placements(beats, lib, edm, gameplay)
    placed = [d for d in plan.decisions if d.action == "place"]
    skipped = [d for d in plan.decisions if d.action == "skip"]
    assert len(placed) == 2
    assert any("cooldown" in d.reason.lower() for d in skipped)
    assert any("cutscene" in d.reason.lower() for d in skipped)

    # Tutorial and immersive profiles must place ZERO SFX
    tut_plan = plan_creative_placements(beats, lib, edm, tutorial)
    imm_plan = plan_creative_placements(beats, lib, edm, immersive)
    assert tut_plan.placed_sfx_count == 0
    assert imm_plan.placed_sfx_count == 0


@pytest.mark.unit
def test_niche_literal_sfx_blocked_from_generic_laughs_and_verified_context_drives_sfx(tmp_path: Path) -> None:
    sfx_dir = tmp_path / "sfx"
    sfx_dir.mkdir()
    _write_dummy_wav(sfx_dir / "Kissing.wav", seconds=1.2)
    _write_dummy_wav(sfx_dir / "Cartoon eating bite.wav", seconds=1.0)
    _write_dummy_wav(sfx_dir / "Hehe boy.wav", seconds=1.1)
    _write_dummy_wav(sfx_dir / "Vine boom.wav", seconds=0.9)
    _write_dummy_wav(sfx_dir / "Mission failed we will get them next time.wav", seconds=2.2)

    # Kissing & Cartoon eating bite must be isolated to neutral/literal_meme_match
    kiss_meta = infer_asset_metadata(sfx_dir / "Kissing.wav", "sound_effect")
    bite_meta = infer_asset_metadata(sfx_dir / "Cartoon eating bite.wav", "sound_effect")
    assert kiss_meta.emotional_tone == "neutral"
    assert bite_meta.emotional_tone == "neutral"

    lib = AssetLibrary(tmp_path / "lib.sqlite3")
    lib.sync_directories(sfx_dirs=[sfx_dir], meme_dirs=[])

    # Generic laugh query must match Hehe boy, NEVER Kissing or Cartoon eating bite
    laugh_hits = lib.search("funny laugh lol hehe bruh", desired_tone="funny_absurd", top_k=3)
    assert laugh_hits and laugh_hits[0].asset.title == "Hehe boy"
    assert all(h.asset.title not in ("Kissing", "Cartoon eating bite") for h in laugh_hits[:1])

    # Verified context: routine callouts get 0 beats, only shock_wtf & funny_fail fire!
    edm = _make_edm(tmp_path)
    gameplay = load_editing_profile("gameplay", get_project_root())
    tx = TranscriptManifest(
        media_id="p9_ctx",
        created_at="2026-01-01T00:00:00Z",
        source_path=edm.source_path,
        model_size="medium",
        requested_device="cpu",
        resolved_device="cpu",
        compute_type="int8",
        cache_dir=str(tmp_path),
        merged_segments=[
            TranscriptSegment(
                segment_id="S1",
                track_index=2,
                speaker_label="HOST",
                start=5.0,
                end=8.0,
                text="I am recording in 1080p, pick up lightning attack power.",
            ),
            TranscriptSegment(
                segment_id="S2",
                track_index=2,
                speaker_label="HOST",
                start=20.0,
                end=23.0,
                text="Wait a minute, what the hell was that?!",
            ),
            TranscriptSegment(
                segment_id="S3",
                track_index=2,
                speaker_label="HOST",
                start=60.0,
                end=63.0,
                text="Oh no I died, I forgot how the game works!",
            ),
        ],
    )
    verified = verify_transcript_context(tx)
    beats = extract_comedic_beats(edm, gameplay, transcript=tx, verified_report=verified)
    assert len(beats) == 2  # S1 (routine callout) completely ignored!
    assert beats[0].trigger_type == "verified_shock_wtf"
    assert beats[1].trigger_type == "verified_funny_fail"

    plan = plan_creative_placements(beats, lib, edm, gameplay)
    placed = [d for d in plan.decisions if d.action == "place"]
    assert len(placed) == 2
    assert placed[0].asset_title == "Vine boom"
    assert "Mission failed" in (placed[1].asset_title or "")
    # Verify punchline timing: SFX lands near the reaction payoff, NOT before the sentence is spoken!
    assert beats[0].source_time_seconds > 20.5
    assert beats[1].source_time_seconds > 60.5


@pytest.mark.unit
def test_sfx_family_diversity_and_audible_loudness_gain(tmp_path: Path) -> None:
    # 1. Family key groups related variants so 'wait a minute*' doesn't spam 5x in one video
    assert _asset_family_key("wait a minute") == _asset_family_key("wait a minute who are you")
    assert _asset_family_key("Vine boom") != _asset_family_key("wait a minute")

    # 2. Loudness gain normalizer boosts a quiet -28 dBFS SFX cleanly without clipping (> -1.5 dBFS)
    quiet_wav = tmp_path / "quiet_sfx.wav"
    sr = 48000
    t = np.arange(sr, dtype=np.float32) / sr
    # Amplitude 0.05 (~ -26 dBFS peak, -29 dBFS RMS) -> should receive strong positive dB boost!
    sig = (0.05 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
    stereo = np.stack([sig, sig], axis=1)
    with wave.open(str(quiet_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(stereo.tobytes())

    gain_db = compute_sfx_gain_db(quiet_wav)
    assert gain_db >= 10.0  # boosted loudly so it cuts through loud gameplay music!
    assert gain_db <= 16.0  # bounded safely without clipping
