"""Offline unit tests for Phase 8 Intelligent Subtitle Engine (remapping, segmentation, exports, sync)."""

from __future__ import annotations

from pathlib import Path

import pytest

from agents.subtitle_designer.exporters import (
    export_ass,
    export_fusion_textplus_template,
    export_srt,
)
from agents.subtitle_designer.remapper import (
    build_subtitle_cues,
    remap_transcript_to_edm,
    verify_subtitle_sync,
)
from agents.subtitle_designer.styles import default_style_for_profile, get_subtitle_style
from schemas.phase2 import TranscriptManifest, TranscriptSegment, TranscriptWord
from schemas.phase3 import AcousticEvent, AudioIntelligenceManifest
from schemas.phase7 import EditDecisionClip, EditDecisionManifest


def _make_edm(tmp_path: Path) -> EditDecisionManifest:
    # Clip 1: source 10.0s..20.0s -> output 0.0s..10.0s
    # Cut out: source 20.0s..40.0s (20s loading screen!)
    # Clip 2: source 40.0s..50.0s -> output 10.0s..20.0s
    return EditDecisionManifest(
        created_at="2026-01-01T00:00:00Z",
        media_id="sub_test_001",
        source_path=str(tmp_path / "src.mp4"),
        working_video_path=str(tmp_path / "src.mp4"),
        fps_num=60,
        fps_den=1,
        nominal_fps=60.0,
        width=1920,
        height=1080,
        total_source_frames=3600,
        source_duration_seconds=60.0,
        profile_name="gameplay",
        pacing_style="balanced",
        clips=[
            EditDecisionClip(
                clip_id="C0001",
                order_index=1,
                source_decision_id="D0001",
                source_ref_id="H0001",
                beat_role="setup",
                source_start_frame=600,
                source_end_frame=1200,
                source_start_seconds=10.0,
                source_end_seconds=20.0,
                output_start_frame=0,
                output_end_frame=600,
                output_start_seconds=0.0,
                output_end_seconds=10.0,
            ),
            EditDecisionClip(
                clip_id="C0002",
                order_index=2,
                source_decision_id="D0002",
                source_ref_id="H0002",
                beat_role="climax",
                source_start_frame=2400,
                source_end_frame=3000,
                source_start_seconds=40.0,
                source_end_seconds=50.0,
                output_start_frame=600,
                output_end_frame=1200,
                output_start_seconds=10.0,
                output_end_seconds=20.0,
            ),
        ],
        total_output_frames=1200,
        total_output_seconds=20.0,
        compression_ratio=0.3333,
        cache_dir=str(tmp_path),
    )


def _make_transcript(tmp_path: Path) -> TranscriptManifest:
    return TranscriptManifest(
        media_id="sub_test_001",
        created_at="2026-01-01T00:00:00Z",
        source_path=str(tmp_path / "src.mp4"),
        model_size="small",
        requested_device="auto",
        resolved_device="cpu",
        compute_type="int8",
        cache_dir=str(tmp_path),
        merged_segments=[
            # Inside Clip 1 (11.0..13.5 -> output 1.0..3.5)
            TranscriptSegment(
                segment_id="S001",
                track_index=1,
                speaker_label="HOST",
                start=11.0,
                end=13.5,
                text="wait watch this boss parry!",
                words=[
                    TranscriptWord(word="wait", start=11.0, end=11.4, probability=0.95),
                    TranscriptWord(word="watch", start=11.5, end=11.9, probability=0.96),
                    TranscriptWord(word="this", start=12.0, end=12.3, probability=0.97),
                    TranscriptWord(word="boss", start=12.4, end=12.8, probability=0.94),
                    TranscriptWord(word="parry!", start=12.9, end=13.5, probability=0.92),
                ],
            ),
            # Inside CUT-OUT loading screen (25.0..28.0) -> MUST BE DROPPED
            TranscriptSegment(
                segment_id="S002",
                track_index=1,
                speaker_label="HOST",
                start=25.0,
                end=28.0,
                text="boring loading screen chatter",
                words=[
                    TranscriptWord(word="boring", start=25.0, end=25.6, probability=0.9),
                    TranscriptWord(word="loading", start=25.7, end=26.4, probability=0.9),
                    TranscriptWord(word="screen", start=26.5, end=27.1, probability=0.9),
                    TranscriptWord(word="chatter", start=27.2, end=28.0, probability=0.9),
                ],
            ),
            # Inside Clip 2 (41.0..43.2 -> output 11.0..13.2) by DISCORD friend
            TranscriptSegment(
                segment_id="S003",
                track_index=2,
                speaker_label="DISCORD",
                start=41.0,
                end=43.2,
                text="insane clutch bro!",
                words=[
                    TranscriptWord(word="insane", start=41.0, end=41.7, probability=0.95),
                    TranscriptWord(word="clutch", start=41.8, end=42.5, probability=0.96),
                    TranscriptWord(word="bro!", start=42.6, end=43.2, probability=0.93),
                ],
            ),
        ],
    )


@pytest.mark.unit
def test_subtitle_style_presets_and_defaults() -> None:
    assert default_style_for_profile("gameplay") == "gaming_punchy"
    assert default_style_for_profile("shorts") == "shorts_dynamic"
    assert default_style_for_profile("tutorial") == "tutorial_clear"
    assert default_style_for_profile("immersive_gameplay") == "youtube_clean"
    with pytest.raises(ValueError):
        get_subtitle_style("nonexistent_style")


@pytest.mark.unit
def test_word_remapping_drops_cuts_and_tags_acoustic_emphasis(tmp_path: Path) -> None:
    edm = _make_edm(tmp_path)
    tx = _make_transcript(tmp_path)
    audio = AudioIntelligenceManifest(
        media_id="sub_test_001",
        created_at="2026-01-01T00:00:00Z",
        source_path=str(tmp_path / "src.mp4"),
        duration_seconds=60.0,
        cache_dir=str(tmp_path),
        merged_events=[
            AcousticEvent(
                event_id="A001",
                track_index=2,
                speaker_label="DISCORD",
                event_type="scream",
                start_seconds=40.8,
                end_seconds=43.5,
                peak_seconds=42.0,
                intensity=0.92,
                confidence=0.88,
                reason="High vocal excitement",
            )
        ],
    )

    words, total_src, dropped = remap_transcript_to_edm(tx, edm, audio_manifest=audio)
    assert total_src == 12
    assert dropped == 4  # all 4 words from cut-out loading screen dropped
    assert len(words) == 8

    # Check exact output coordinate remapping
    assert words[0].word == "wait" and words[0].output_start == 1.0 and words[0].clip_id == "C0001"
    discord_words = [w for w in words if w.speaker_label == "DISCORD"]
    assert len(discord_words) == 3
    assert discord_words[0].output_start == 11.0 and discord_words[0].clip_id == "C0002"
    assert all(w.emphasized for w in discord_words)


@pytest.mark.unit
def test_cue_segmentation_never_crosses_cuts_and_exports_cleanly(tmp_path: Path) -> None:
    edm = _make_edm(tmp_path)
    tx = _make_transcript(tmp_path)
    style = get_subtitle_style("gaming_punchy")

    words, _, _ = remap_transcript_to_edm(tx, edm)
    cues = build_subtitle_cues(words, edm, style)
    assert len(cues) == 2
    assert cues[0].clip_id == "C0001"
    assert cues[1].clip_id == "C0002"
    # Multi-speaker gaming_punchy adds speaker prefix
    assert cues[0].text.startswith("[HOST]")
    assert cues[1].text.startswith("[DISCORD]")
    assert cues[0].highlighted_words  # "wait", "boss", "parry!"

    sync = verify_subtitle_sync(cues, edm, style)
    assert sync.is_valid is True
    assert sync.out_of_bounds_count == 0
    assert sync.overlap_count == 0
    assert sync.cut_boundary_crossing_count == 0

    # Export SRT, ASS, and Fusion Text+ template
    srt_file = export_srt(cues, tmp_path / "out.srt")
    ass_file = export_ass(cues, style, 1920, 1080, tmp_path / "out.ass")
    tpl_file = export_fusion_textplus_template(style, tmp_path / "tpl.setting")

    srt_txt = srt_file.read_text(encoding="utf-8")
    assert "00:00:01,000 -->" in srt_txt
    assert "00:00:11,000 -->" in srt_txt
    assert "loading" not in srt_txt  # cut-out words absent

    ass_txt = ass_file.read_text(encoding="utf-8")
    assert "PlayResX: 1920" in ass_txt
    assert "\\c&H00EAFF" in ass_txt  # highlight color BGR for #FFEA00

    tpl_txt = tpl_file.read_text(encoding="utf-8")
    assert "TextPlus" in tpl_txt
    assert "AVE_Subtitle_gaming_punchy" in tpl_txt


@pytest.mark.unit
def test_verify_subtitle_sync_catches_cut_crossing_and_overlap(tmp_path: Path) -> None:
    edm = _make_edm(tmp_path)
    style = get_subtitle_style("youtube_clean")
    words, _, _ = remap_transcript_to_edm(_make_transcript(tmp_path), edm)
    cues = build_subtitle_cues(words, edm, style)

    # Corrupt cue 0 to cross Clip 1 end (10.0s) and overlap cue 1 (11.0s)
    bad_cue = cues[0].model_copy(update={"end_seconds": 12.0})
    res = verify_subtitle_sync([bad_cue, cues[1]], edm, style)
    assert res.is_valid is False
    assert res.overlap_count == 1
    assert res.cut_boundary_crossing_count == 1
