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
from agents.subtitle_verifier.gaming_context import apply_gaming_term_repairs, build_gaming_context
from agents.subtitle_verifier.verifier import (
    align_words_to_repaired_text,
    reconcile_multipass_segments,
    verify_segment_text,
    verify_transcript_context,
)
from schemas.phase2 import (
    SpeechInterval,
    TrackTranscript,
    TranscriptManifest,
    TranscriptPassResult,
    TranscriptSegment,
    TranscriptWord,
    VadSummary,
)
from schemas.phase3 import AcousticEvent, AudioIntelligenceManifest, AudioTimelinePoint, TrackAudioIntelligence
from schemas.phase4 import OcrDetection, VisualIntelligenceManifest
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
    assert words[0].word.lower() == "wait" and words[0].output_start == 1.0 and words[0].clip_id == "C0001"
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

    # Corrupt cue 0 to cross Clip 1 end (10.0s) and overlap a same-track cue 1 (11.0s)
    bad_cue = cues[0].model_copy(update={"end_seconds": 12.0})
    same_track_next = cues[1].model_copy(update={"track_index": bad_cue.track_index})
    res = verify_subtitle_sync([bad_cue, same_track_next], edm, style)
    assert res.is_valid is False
    assert res.overlap_count == 1
    assert res.cut_boundary_crossing_count == 1

    # Simultaneous dialogue across DIFFERENT tracks (e.g. Track 1 HOST + Track 2 TEAMMATE) is valid
    diff_track_cue = cues[1].model_copy(
        update={
            "track_index": bad_cue.track_index + 1,
            "clip_id": cues[0].clip_id,
            "start_seconds": cues[0].start_seconds,
            "end_seconds": cues[0].end_seconds,
        }
    )
    res_multi = verify_subtitle_sync([cues[0], diff_track_cue], edm, style)
    assert res_multi.is_valid is True
    assert res_multi.overlap_count == 0


@pytest.mark.unit
def test_multitrack_srt_ass_separation_whisper_norm_and_dark_souls_pack(tmp_path: Path) -> None:
    import numpy as np
    from agents.subtitle_designer.exporters import export_ass, export_per_track_srts
    from agents.subtitle_verifier.gaming_context import build_gaming_context
    from agents.transcript_analyst.transcriber import (
        _is_whisper_silence_hallucination,
        _normalize_audio_for_whisper,
    )

    # 1) Quiet voice track (-37 dBFS) is peak-normalized cleanly before Whisper
    quiet = np.array([0.0, 0.05, -0.05, 0.02], dtype=np.float32)
    boosted = _normalize_audio_for_whisper(quiet)
    assert float(np.max(np.abs(boosted))) > 0.50

    # 2) Prompt-leak hallucinations are always rejected
    assert _is_whisper_silence_hallucination("Gaming commentary in Hindi and Hindi.", 1.5, 0.1) is True
    assert _is_whisper_silence_hallucination("Now remove the aggro or else I will die.", 2.0, 0.1) is False

    # 3) Dark Souls II folder/filename beats casual mentions of Elden Ring
    ctx = build_gaming_context(
        source_path=r"D:\YT Vods\DS2\Demon_of_song.mp4",
        sample_texts=["What is the difference between Elden Ring and Dark Souls?"],
    )
    assert ctx.pack_id == "dark_souls"
    assert "Dark Souls II" in ctx.game_title

    # 4) Multi-track cues export separate per-track SRTs and distinct ASS speaker lanes
    edm = _make_edm(tmp_path)
    style = get_subtitle_style("youtube_clean")
    words, _, _ = remap_transcript_to_edm(_make_transcript(tmp_path), edm)
    cues = build_subtitle_cues(words, edm, style)
    per_track = export_per_track_srts(cues, tmp_path, "sub_multi")
    assert len(per_track) == 2
    assert all(Path(p).is_file() for p in per_track.values())
    ass_path = export_ass(cues, style, 1920, 1080, tmp_path / "sub_multi.ass")
    ass_txt = ass_path.read_text(encoding="utf-8")
    assert "Style: Speaker2" in ass_txt
    assert ",Speaker2," in ass_txt

    # 5) Regression: extra segment inserted in VerifiedTranscriptReport NEVER shifts subsequent speaker/timestamps
    from schemas.phase8 import VerifiedSegmentContext, VerifiedTranscriptReport

    vrep = VerifiedTranscriptReport(
        created_at="2026-12-26T00:00:00Z",
        media_id="sub_unit_01",
        source_path="sample.mp4",
        segments=[
            VerifiedSegmentContext(
                segment_id="S0001", track_index=2, speaker_label="HOST",
                start=12.0, end=14.0, original_text="First", verified_text="First host line",
            ),
            VerifiedSegmentContext(
                segment_id="S0002", track_index=3, speaker_label="TEAMMATE",
                start=15.0, end=16.0, original_text="Inserted", verified_text="Inserted pass2 line",
            ),
            VerifiedSegmentContext(
                segment_id="S0003", track_index=3, speaker_label="TEAMMATE",
                start=41.0, end=43.0, original_text="Second", verified_text="Second teammate line",
            ),
        ],
    )
    v_words, _, _ = remap_transcript_to_edm(_make_transcript(tmp_path), edm, verified_report=vrep)
    v_cues = build_subtitle_cues(v_words, edm, style)
    t3_texts = [c.text for c in v_cues if c.track_index == 3]
    assert any("Second teammate line" in t for t in t3_texts)
    assert all(c.speaker_label == "TEAMMATE" for c in v_cues if "Second teammate" in c.text)


@pytest.mark.unit
def test_subtitle_verifier_repairs_gaming_terms_translates_slang_and_injects_laughs(tmp_path: Path) -> None:
    # 1. Gaming ASR homophones + broken phonetic Hinglish repaired to clean English
    txt1, drop1, notes1 = verify_segment_text(
        "laitni aatak pavar and holy aatak pavar, teeping now in 20-30gb",
        glossary_terms=["Tricephalos", "Commence expedition"],
        start=10.0,
        end=13.0,
    )
    assert not drop1
    assert "lightning attack power" in txt1.lower()
    assert "holy attack power" in txt1.lower()
    assert "TPing" in txt1
    assert "20-30 GB" in txt1
    assert notes1

    # 2. OCR-anchored term repair ("press comments" -> "press Commence")
    txt2, drop2, _ = verify_segment_text(
        "hey press comments now bhai",
        glossary_terms=["Commence expedition"],
        start=14.0,
        end=16.0,
    )
    assert not drop2
    assert "Commence" in txt2
    assert "bro" in txt2.lower() and "bhai" not in txt2.lower()

    # 3. Residual Hinglish slang translated into natural English (NOT Hinglish)
    txt3, drop3, _ = verify_segment_text(
        "arey bhai kya hua, mar gaya yaar!",
        glossary_terms=[],
        start=17.0,
        end=19.0,
    )
    assert not drop3
    assert "hey bro" in txt3.lower()
    assert "what happened" in txt3.lower()
    assert "i'm dead" in txt3.lower()
    assert "man" in txt3.lower()

    # 4. Whisper silence hallucinations & non-Latin garbage dropped cleanly
    _, drop_hal, _ = verify_segment_text("Thank you very much.", glossary_terms=[], start=1.0, end=1.6)
    assert drop_hal is True
    _, drop_cjk, _ = verify_segment_text("줘 礼 ौौु", glossary_terms=[], start=2.0, end=2.5)
    assert drop_cjk is True

    # 5. Full verifier report: OCR game context + [laughs] injection + strict SFX eligibility
    edm = _make_edm(tmp_path)
    tx = TranscriptManifest(
        media_id="sub_test_001",
        created_at="2026-01-01T00:00:00Z",
        source_path=str(tmp_path / "Tricephalos_base version.mp4"),
        model_size="medium",
        requested_device="cuda",
        resolved_device="cuda",
        compute_type="int8_float16",
        task="translate",
        cache_dir=str(tmp_path),
        merged_segments=[
            TranscriptSegment(
                segment_id="S1",
                track_index=2,
                speaker_label="HOST",
                start=11.0,
                end=13.0,
                text="I am recording in 1080p settings right now.",
            ),
            TranscriptSegment(
                segment_id="S2",
                track_index=2,
                speaker_label="HOST",
                start=14.0,
                end=16.0,
                text="What the fuck? Why did a shield fall on me!",
            ),
            TranscriptSegment(
                segment_id="S3",
                track_index=2,
                speaker_label="HOST",
                start=41.0,
                end=43.0,
                text="I forgot how the game works, I died!",
            ),
        ],
    )
    audio = AudioIntelligenceManifest(
        media_id="sub_test_001",
        created_at="2026-01-01T00:00:00Z",
        source_path=tx.source_path,
        duration_seconds=60.0,
        cache_dir=str(tmp_path),
        merged_events=[
            # Genuine loud laugh in speech gap (16.5..18.0s) -> MUST inject [laughs]
            AcousticEvent(
                event_id="A1",
                track_index=2,
                speaker_label="HOST",
                event_type="laughter",
                start_seconds=16.5,
                end_seconds=18.0,
                peak_seconds=17.2,
                intensity=0.84,
                confidence=0.86,
                peak_rms_dbfs=-18.0,
                reason="Genuine laugh burst",
            )
        ],
    )
    visual = VisualIntelligenceManifest(
        media_id="sub_test_001",
        created_at="2026-01-01T00:00:00Z",
        source_path=tx.source_path,
        working_video_path=tx.source_path,
        duration_seconds=60.0,
        sample_fps=1.0,
        cache_dir=str(tmp_path),
        ocr_detections=[
            OcrDetection(frame_index=5, time_seconds=5.0, roi_name="center", text="Tricephalos", confidence=0.95),
            OcrDetection(frame_index=6, time_seconds=6.0, roi_name="center", text="Commence expedition", confidence=0.92),
        ],
    )

    report = verify_transcript_context(tx, audio=audio, visual=visual)
    assert "Nightreign" in report.game_or_topic
    assert report.laughs_injected == 1
    by_id = {s.segment_id: s for s in report.segments}
    # Routine recording callout MUST NOT trigger SFX
    assert by_id["S1"].intent == "normal_callout"
    assert by_id["S1"].sfx_eligible is False
    # WTF shock & funny fail MUST be SFX-eligible
    assert by_id["S2"].intent == "shock_wtf" and by_id["S2"].sfx_eligible is True
    assert by_id["S3"].intent == "funny_fail" and by_id["S3"].sfx_eligible is True

    # Remap with verified report -> [laughs] renders as its own clean cue!
    words, _, _ = remap_transcript_to_edm(tx, edm, audio_manifest=audio, verified_report=report)
    cues = build_subtitle_cues(words, edm, get_subtitle_style("gaming_punchy"))
    assert any("[laughs]" in c.text for c in cues)


@pytest.mark.unit
def test_gaming_context_engine_3pass_reconciliation_sentence_sync_and_expressions(tmp_path: Path) -> None:
    # 1. Gaming Context Engine pack detection + specialized Nightreign repairs
    profile = build_gaming_context(
        source_path="Tricephalos_base version.mp4",
        sample_texts=["Commence expedition", "Recluse", "Glintstone Shard"],
    )
    assert profile.pack_id == "nightreign_souls"
    fixed, notes = apply_gaming_term_repairs(
        "can i get a single star, blackknife and magma worm near reduce kill, need flash",
        profile,
    )
    assert "a single staff" in fixed.lower()
    assert "Black Knife" in fixed
    assert "Magma Wyrm" in fixed
    assert "Recluse kill" in fixed
    assert "flask" in fixed.lower()
    assert len(notes) >= 4

    # 2. 3-Pass Reconciliation: picks fluent English translation over untranslated Hinglish, drops 1-pass hallucination
    p1 = TranscriptPassResult(
        pass_index=1,
        pass_name="auto_translate",
        segments=[
            TranscriptSegment(
                track_index=2, speaker_label="HOST", start=11.0, end=13.5,
                text="kya kar raha bhai mar gaya",
                words=[TranscriptWord(word="kya", start=11.0, end=11.4, probability=0.65)],
            ),
            # Low-confidence single-pass hallucination not present in Pass 2 or Pass 3
            TranscriptSegment(
                track_index=2, speaker_label="HOST", start=18.0, end=18.8,
                text="uhh",
                words=[TranscriptWord(word="uhh", start=18.0, end=18.8, probability=0.25)],
                no_speech_prob=0.70,
            ),
        ],
    )
    p2 = TranscriptPassResult(
        pass_index=2,
        pass_name="hindi_translate",
        segments=[
            TranscriptSegment(
                track_index=2, speaker_label="HOST", start=11.0, end=13.5,
                text="Bro what are you doing, I'm dead!",
                words=[
                    TranscriptWord(word="Bro", start=11.0, end=11.3, probability=0.92),
                    TranscriptWord(word="what", start=11.4, end=11.6, probability=0.91),
                    TranscriptWord(word="are", start=11.7, end=11.9, probability=0.90),
                    TranscriptWord(word="you", start=12.0, end=12.2, probability=0.93),
                    TranscriptWord(word="doing,", start=12.3, end=12.6, probability=0.90),
                    TranscriptWord(word="I'm", start=12.7, end=13.0, probability=0.91),
                    TranscriptWord(word="dead!", start=13.1, end=13.5, probability=0.94),
                ],
            )
        ],
    )
    p3 = TranscriptPassResult(
        pass_index=3,
        pass_name="en_gaming_verbatim",
        segments=[
            TranscriptSegment(
                track_index=2, speaker_label="HOST", start=11.0, end=13.5,
                text="kya kar raha hai bro",
                words=[TranscriptWord(word="kya", start=11.0, end=11.4, probability=0.55)],
            )
        ],
    )
    reconciled, _, win_counts = reconcile_multipass_segments([p1, p2, p3], profile)
    assert len(reconciled) == 1  # single-pass hallucination dropped!
    assert "what are you doing" in reconciled[0].text.lower()
    assert win_counts.get("hindi_translate") == 1

    # 2b. Overlapping duplicate segments across passes MUST deduplicate cleanly (zero word interleaving!)
    p_dup1 = TranscriptPassResult(
        pass_index=1,
        pass_name="auto_translate",
        segments=[
            TranscriptSegment(
                track_index=2, speaker_label="HOST", start=752.7, end=759.8,
                text="Holy attack power, lightning attack power, holy attack power.",
            )
        ],
    )
    p_dup2 = TranscriptPassResult(
        pass_index=2,
        pass_name="hindi_translate",
        segments=[
            TranscriptSegment(
                track_index=2, speaker_label="HOST", start=754.2, end=759.5,
                text="Holy attack power lightning attack power what the fuck",
            )
        ],
    )
    rec_dup, _, _ = reconcile_multipass_segments([p_dup1, p_dup2], profile)
    assert len(rec_dup) == 1  # ZERO overlapping duplicates!

    # 2c. Hallucination loop (cr=7.73) in Pass 1 MUST be purged so Pass 3's real dialogue is rescued 100%!
    p_loop = TranscriptPassResult(
        pass_index=1,
        pass_name="auto_translate",
        segments=[
            TranscriptSegment(
                track_index=2, speaker_label="HOST", start=840.0, end=875.0,
                text="Please, please, please, please, please, please, please",
                compression_ratio=7.73,
            )
        ],
    )
    p_real = TranscriptPassResult(
        pass_index=3,
        pass_name="en_gaming_verbatim",
        segments=[
            TranscriptSegment(track_index=2, speaker_label="HOST", start=843.4, end=844.4, text="My staff is gone"),
            TranscriptSegment(track_index=2, speaker_label="HOST", start=856.2, end=857.1, text="How did his HP increase?"),
            TranscriptSegment(track_index=2, speaker_label="HOST", start=860.9, end=861.8, text="He is dead"),
        ],
    )
    rec_rescued, _, _ = reconcile_multipass_segments([p_loop, p_real], profile)
    assert len(rec_rescued) == 3
    assert "staff is gone" in rec_rescued[0].text.lower()
    assert "hp increase" in rec_rescued[1].text.lower()
    assert "he is dead" in rec_rescued[2].text.lower()

    # 3. Exact word timestamp preservation via SequenceMatcher + leading-silence clamp
    raw_w = [
        TranscriptWord(word="Oh", start=10.0, end=14.0, probability=0.90),  # 4s silence stretch!
        TranscriptWord(word="blackknife", start=14.05, end=14.55, probability=0.88),
        TranscriptWord(word="is", start=14.60, end=14.80, probability=0.95),
        TranscriptWord(word="here.", start=14.85, end=15.20, probability=0.96),
    ]
    aligned = align_words_to_repaired_text(raw_w, "Oh Black Knife is here.", 10.0, 15.2)
    assert aligned[0].start >= 13.4  # leading 4s silence stretch snapped tightly to speech!
    assert aligned[-2].word == "is" and aligned[-2].start == 14.60  # untouched exact timestamp!
    assert aligned[-1].word == "here." and aligned[-1].end == 15.20

    # 4. Strict Sentence Differentiation: two consecutive segments NEVER merge into "again. I'm"
    edm = _make_edm(tmp_path)
    tx_two = TranscriptManifest(
        media_id="sub_test_001",
        created_at="2026-01-01T00:00:00Z",
        source_path=str(tmp_path / "Tricephalos_base version.mp4"),
        model_size="medium",
        requested_device="cuda",
        resolved_device="cuda",
        compute_type="int8_float16",
        task="translate",
        cache_dir=str(tmp_path),
        tracks=[
            TrackTranscript(
                audio_track_index=2,
                track_role="mic",
                speaker_label="HOST",
                source_wav_path=str(tmp_path / "mic.wav"),
                duration_seconds=60.0,
                vad=VadSummary(
                    audio_track_index=2,
                    total_duration_seconds=60.0,
                    speech_seconds=6.0,
                    silence_seconds=54.0,
                    speech_ratio=0.1,
                    speech_intervals=[
                        SpeechInterval(start_seconds=11.0, end_seconds=13.0),
                        # Unintelligible loud speech interval at 16.0..17.8 -> should inject [inaudible]!
                        SpeechInterval(start_seconds=16.0, end_seconds=17.8),
                    ],
                ),
            )
        ],
        merged_segments=[
            TranscriptSegment(
                segment_id="S1", track_index=2, speaker_label="HOST",
                start=11.0, end=12.0, text="God I am her again.",
                words=[
                    TranscriptWord(word="God", start=11.0, end=11.2, probability=0.95),
                    TranscriptWord(word="I", start=11.2, end=11.4, probability=0.95),
                    TranscriptWord(word="am", start=11.4, end=11.6, probability=0.95),
                    TranscriptWord(word="her", start=11.6, end=11.8, probability=0.95),
                    TranscriptWord(word="again.", start=11.8, end=12.0, probability=0.95),
                ],
            ),
            TranscriptSegment(
                segment_id="S2", track_index=2, speaker_label="HOST",
                start=12.05, end=13.0, text="I'm not skipping this.",
                words=[
                    TranscriptWord(word="I'm", start=12.05, end=12.25, probability=0.95),
                    TranscriptWord(word="not", start=12.3, end=12.5, probability=0.95),
                    TranscriptWord(word="skipping", start=12.5, end=12.8, probability=0.95),
                    TranscriptWord(word="this.", start=12.8, end=13.0, probability=0.95),
                ],
            ),
        ],
    )
    audio_expr = AudioIntelligenceManifest(
        media_id="sub_test_001",
        created_at="2026-01-01T00:00:00Z",
        source_path=tx_two.source_path,
        duration_seconds=60.0,
        cache_dir=str(tmp_path),
        tracks=[
            TrackAudioIntelligence(
                audio_track_index=2,
                track_role="mic",
                speaker_label="HOST",
                analysis_mode="voice",
                source_wav_path=str(tmp_path / "mic.wav"),
                duration_seconds=60.0,
                timeline_step_seconds=0.5,
                timeline=[
                    AudioTimelinePoint(time_seconds=16.0, rms_dbfs=-26.0, is_speech=True),
                    AudioTimelinePoint(time_seconds=16.5, rms_dbfs=-24.0, is_speech=True),
                    AudioTimelinePoint(time_seconds=17.0, rms_dbfs=-25.0, is_speech=True),
                ],
            )
        ],
    )
    rep = verify_transcript_context(tx_two, audio=audio_expr)
    assert rep.expressions_injected.get("inaudible", 0) >= 1

    words2, _, _ = remap_transcript_to_edm(tx_two, edm, verified_report=rep)
    cues2 = build_subtitle_cues(words2, edm, get_subtitle_style("gaming_punchy"))
    # Sentences MUST be strictly separated AND [inaudible] cue present & italic-styled in ASS!
    assert any("again." in c.text and "I'm" not in c.text for c in cues2)
    assert any(c.text.startswith("I'm not skipping") for c in cues2)
    assert any(c.text == "[inaudible]" for c in cues2)
    ass_path = export_ass(cues2, get_subtitle_style("gaming_punchy"), 1920, 1080, tmp_path / "expr.ass")
    assert "\\i1" in ass_path.read_text(encoding="utf-8")

