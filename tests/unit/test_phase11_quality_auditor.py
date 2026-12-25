"""Unit tests for Phase 11 Independent Quality Auditor, Bounded Self-Correction, and Markdown Report."""

from __future__ import annotations

from pathlib import Path

import pytest

from agents.creative_editor.presets import get_creative_preset
from agents.quality_auditor.auditor import audit_edit_package, compute_quality_score
from agents.quality_auditor.corrector import run_self_correction_loop
from agents.quality_auditor.report import render_audit_report_markdown
from core.config import get_project_root
from core.profile_loader import load_editing_profile
from schemas.phase2 import TranscriptManifest, TranscriptSegment, TranscriptWord
from schemas.phase6 import EditorialPlanManifest, EditorialSegmentDecision
from schemas.phase7 import AudioTrackPlan, EditDecisionClip, EditDecisionManifest
from schemas.phase8 import SubtitleManifest, SubtitleSyncValidation
from schemas.phase9 import CreativePlacementDecision, CreativePlacementManifest
from schemas.phase10 import (
    AudioMixPlan,
    CreativeEditManifest,
    TrackLoudnessMeasurement,
    VisualEffectInstruction,
)
from schemas.phase11 import QualityAuditManifest


def _make_clip(
    clip_id: str,
    order_index: int,
    src_s: float,
    src_e: float,
    out_s: float,
    beat_role: str = "action",
    fps: int = 30,
) -> EditDecisionClip:
    dur = src_e - src_s
    out_e = out_s + dur
    return EditDecisionClip(
        clip_id=clip_id,
        order_index=order_index,
        source_decision_id=f"D{order_index:03d}",
        source_ref_id=f"H{order_index:04d}",
        beat_role=beat_role,  # type: ignore[arg-type]
        source_start_frame=int(round(src_s * fps)),
        source_end_frame=int(round(src_e * fps)),
        source_start_seconds=src_s,
        source_end_seconds=src_e,
        output_start_frame=int(round(out_s * fps)),
        output_end_frame=int(round(out_e * fps)),
        output_start_seconds=out_s,
        output_end_seconds=out_e,
    )


def _make_edm(
    clips: list[EditDecisionClip],
    audio_tracks: list[AudioTrackPlan] | None = None,
    source_duration: float = 120.0,
    fps: int = 30,
) -> EditDecisionManifest:
    total_out_s = sum(c.duration_seconds for c in clips)
    total_out_f = sum(c.duration_frames for c in clips)
    return EditDecisionManifest(
        created_at="2026-12-26T00:00:00Z",
        media_id="unit_test_media_01",
        source_path="sample.mp4",
        working_video_path="sample.mp4",
        fps_num=fps,
        fps_den=1,
        nominal_fps=float(fps),
        width=1920,
        height=1080,
        total_source_frames=int(source_duration * fps),
        source_duration_seconds=source_duration,
        profile_name="gameplay",
        audio_tracks=audio_tracks
        or [
            AudioTrackPlan(track_index=1, role="game_audio", resolve_track_name="A1_game", enabled_on_timeline=True),
            AudioTrackPlan(track_index=2, role="mic", resolve_track_name="A2_mic", enabled_on_timeline=True),
        ],
        clips=clips,
        total_output_frames=total_out_f,
        total_output_seconds=total_out_s,
        compression_ratio=round(total_out_s / source_duration, 4),
    )


def _make_transcript(segments: list[TranscriptSegment]) -> TranscriptManifest:
    return TranscriptManifest(
        media_id="unit_test_media_01",
        created_at="2026-12-26T00:00:00Z",
        source_path="sample.mp4",
        model_size="small",
        compute_type="int8",
        requested_device="cpu",
        resolved_device="cpu",
        merged_segments=segments,
        cache_dir=".",
    )


def _make_word_segment(seg_id: str, start: float, end: float, text: str) -> TranscriptSegment:
    tokens = text.split()
    step = (end - start) / max(1, len(tokens))
    words = [
        TranscriptWord(
            word=tok,
            start=round(start + i * step, 3),
            end=round(start + (i + 1) * step, 3),
            probability=0.95,
        )
        for i, tok in enumerate(tokens)
    ]
    return TranscriptSegment(
        segment_id=seg_id,
        track_index=2,
        track_role="mic",
        speaker_label="HOST",
        start=start,
        end=end,
        text=text,
        words=words,
    )


@pytest.mark.unit
def test_audit_detects_all_seven_categories_and_human_review_queue() -> None:
    profile = load_editing_profile("gameplay", get_project_root())
    preset = get_creative_preset("balanced")

    # 1) Abrupt micro-clip + short payoff clip + redundant unmuted full_mix
    clips = [
        _make_clip("C001", 1, 10.0, 20.0, 0.0, beat_role="action"),
        _make_clip("C002", 2, 30.0, 30.8, 10.0, beat_role="action"),  # 0.8s abrupt micro-clip
        _make_clip("C003", 3, 50.0, 52.8, 10.8, beat_role="payoff"),  # 2.8s short payoff (< 3.5s)
    ]
    edm = _make_edm(
        clips,
        audio_tracks=[
            AudioTrackPlan(track_index=1, role="full_mix", resolve_track_name="A1_mix", enabled_on_timeline=True),
            AudioTrackPlan(track_index=2, role="mic", resolve_track_name="A2_mic", enabled_on_timeline=True),
            AudioTrackPlan(track_index=3, role="game_audio", resolve_track_name="A3_game", enabled_on_timeline=True),
        ],
    )

    # 2) Mid-sentence cut at BOTH start and end of C001
    transcript = _make_transcript(
        [
            _make_word_segment("S001", 8.8, 11.2, "Wait hold on watch this boss move right now"),
            _make_word_segment("S002", 18.8, 21.4, "Oh no he just one-shot me through the shield"),
        ]
    )

    # 3) Low-confidence decision in editorial plan -> human review queue
    editorial_plan = EditorialPlanManifest(
        media_id="unit_test_media_01",
        created_at="2026-12-26T00:00:00Z",
        source_path="sample.mp4",
        working_video_path="sample.mp4",
        profile_name="gameplay",
        pacing_style="balanced",
        source_duration_seconds=120.0,
        cache_dir=".",
        decisions=[
            EditorialSegmentDecision(
                decision_id="D099",
                source_ref_id="H0099",
                decision="review",
                beat_role="setup",
                start_seconds=40.0,
                end_seconds=46.0,
                original_start_seconds=40.0,
                original_end_seconds=46.0,
                confidence=0.42,
                reason="Borderline banter moment.",
            )
        ],
    )

    # 4) Broken subtitle sync (OOB + overlap + cut crossing)
    subtitles = SubtitleManifest(
        created_at="2026-12-26T00:00:00Z",
        media_id="unit_test_media_01",
        source_path="sample.mp4",
        profile_name="gameplay",
        style_name="gaming_punchy",
        source_duration_seconds=120.0,
        edited_duration_seconds=edm.total_output_seconds,
        sync_validation=SubtitleSyncValidation(
            is_valid=False,
            total_cues=4,
            out_of_bounds_count=1,
            overlap_count=1,
            cut_boundary_crossing_count=1,
        ),
    )

    # 5) Excess SFX + cooldown violation
    sfx_manifest = CreativePlacementManifest(
        created_at="2026-12-26T00:00:00Z",
        media_id="unit_test_media_01",
        source_path="sample.mp4",
        profile_name="gameplay",
        edited_duration_seconds=edm.total_output_seconds,
        placed_sfx_count=4,
        decisions=[
            CreativePlacementDecision(
                decision_id=f"SFX{i}",
                beat_id=f"B{i}",
                clip_id="C001",
                action="place",
                asset_id=f"A{i}",
                asset_title=f"Vine Boom {i}",
                asset_category="sound_effect",
                output_start_seconds=1.0 + i * 1.5,
                output_end_seconds=2.0 + i * 1.5,
                output_frame_offset=int((1.0 + i * 1.5) * 30),
                match_score=0.5 + 0.1 * i,
            )
            for i in range(4)
        ],
    )

    # 6) Audio overdrive + game bed masking dialogue + excess zooms & freezes
    creative_manifest = CreativeEditManifest(
        created_at="2026-12-26T00:00:00Z",
        media_id="unit_test_media_01",
        source_path="sample.mp4",
        profile_name="gameplay",
        preset_name="balanced",
        edited_duration_seconds=edm.total_output_seconds,
        visual_effects=[
            VisualEffectInstruction(
                effect_id=f"Z{i}",
                effect_type="punch_zoom",
                clip_id="C001",
                output_start_seconds=float(i * 2),
                output_end_seconds=float(i * 2 + 1),
                output_start_frame=i * 60,
                output_end_frame=i * 60 + 30,
                zoom_factor=1.15,
                intensity=0.5 + i * 0.1,
            )
            for i in range(4)
        ]
        + [
            VisualEffectInstruction(
                effect_id=f"F{i}",
                effect_type="freeze_frame",
                clip_id="C001",
                output_start_seconds=float(i * 2),
                output_end_seconds=float(i * 2 + 0.7),
                output_start_frame=i * 60,
                output_end_frame=i * 60 + 21,
                intensity=0.4 + i * 0.1,
            )
            for i in range(4)
        ],
        audio_mix=AudioMixPlan(
            voice_gain_db=15.0,
            game_gain_db=6.0,
            track_measurements=[
                TrackLoudnessMeasurement(
                    track_index=2,
                    track_role="mic",
                    measured_integrated_lufs=-28.0,
                    measured_peak_dbfs=-1.0,
                    recommended_gain_db=15.0,  # projected peak +14.0 dBFS -> overdrive!
                ),
                TrackLoudnessMeasurement(
                    track_index=3,
                    track_role="game_audio",
                    measured_integrated_lufs=-18.0,
                    measured_peak_dbfs=-5.0,
                    recommended_gain_db=6.0,  # effective -12.0 vs voice -13.0 -> masks dialogue!
                ),
            ],
        ),
    )

    findings, reviews = audit_edit_package(
        edm=edm,
        profile=profile,
        transcript=transcript,
        editorial_plan=editorial_plan,
        subtitles=subtitles,
        sfx_manifest=sfx_manifest,
        creative_manifest=creative_manifest,
        creative_preset=preset,
    )

    categories_found = {f.category for f in findings}
    expected_categories = {
        "timeline_structure",
        "cut_boundary",
        "incomplete_sentence",
        "narrative_context",
        "subtitle_sync",
        "audio_mixing",
        "creative_overuse",
    }
    assert expected_categories.issubset(categories_found), f"Missing categories: {expected_categories - categories_found}"
    # Both start & end mid-sentence cuts on C001 should be caught in one pass
    incomp = [f for f in findings if f.category == "incomplete_sentence"]
    assert {f.suggested_action for f in incomp} == {"extend_clip_start", "extend_clip_end"}
    # Human review queue catches both short payoff and low-confidence editorial decision
    assert len(reviews) >= 2
    assert compute_quality_score(findings) < 50.0


@pytest.mark.unit
def test_bounded_self_correction_fixes_flaws_resyncs_subtitles_and_improves_score() -> None:
    profile = load_editing_profile("gameplay", get_project_root())
    preset = get_creative_preset("balanced")

    clips = [
        _make_clip("C001", 1, 10.0, 20.0, 0.0, beat_role="action"),
        _make_clip("C002", 2, 30.0, 30.7, 10.0, beat_role="action"),  # abrupt micro-clip -> removed
        _make_clip("C003", 3, 50.0, 62.0, 10.7, beat_role="climax"),
    ]
    edm = _make_edm(clips)
    transcript = _make_transcript(
        [
            _make_word_segment("S001", 12.0, 15.0, "Here comes the boss attack right now."),
            _make_word_segment("S002", 19.0, 21.2, "Wait dodge the fire breath right now!"),
            _make_word_segment("S003", 52.0, 56.0, "Yes we actually beat the boss!"),
        ]
    )
    subtitles = SubtitleManifest(
        created_at="2026-12-26T00:00:00Z",
        media_id="unit_test_media_01",
        source_path="sample.mp4",
        profile_name="gameplay",
        style_name="gaming_punchy",
        source_duration_seconds=120.0,
        edited_duration_seconds=edm.total_output_seconds,
        sync_validation=SubtitleSyncValidation(is_valid=False, total_cues=1, out_of_bounds_count=1),
    )
    sfx_manifest = CreativePlacementManifest(
        created_at="2026-12-26T00:00:00Z",
        media_id="unit_test_media_01",
        source_path="sample.mp4",
        profile_name="gameplay",
        edited_duration_seconds=edm.total_output_seconds,
        placed_sfx_count=3,
        decisions=[
            CreativePlacementDecision(
                decision_id=f"SFX{i}",
                beat_id=f"B{i}",
                clip_id="C001",
                action="place",
                asset_id=f"A{i}",
                asset_title=f"Boom {i}",
                asset_category="sound_effect",
                output_start_seconds=2.0 + i * 1.2,
                output_end_seconds=3.0 + i * 1.2,
                output_frame_offset=int((2.0 + i * 1.2) * 30),
                match_score=0.6 + i * 0.1,
            )
            for i in range(3)
        ],
    )
    creative_manifest = CreativeEditManifest(
        created_at="2026-12-26T00:00:00Z",
        media_id="unit_test_media_01",
        source_path="sample.mp4",
        profile_name="gameplay",
        preset_name="balanced",
        edited_duration_seconds=edm.total_output_seconds,
        visual_effects=[
            VisualEffectInstruction(
                effect_id=f"Z{i}",
                effect_type="punch_zoom",
                clip_id="C001",
                output_start_seconds=float(i * 3),
                output_end_seconds=float(i * 3 + 1),
                output_start_frame=i * 90,
                output_end_frame=i * 90 + 30,
                zoom_factor=1.15,
                intensity=0.5 + i * 0.1,
            )
            for i in range(3)
        ],
        audio_mix=AudioMixPlan(
            voice_gain_db=4.0,
            game_gain_db=4.0,
            track_measurements=[
                TrackLoudnessMeasurement(
                    track_index=2,
                    track_role="mic",
                    measured_integrated_lufs=-20.0,
                    measured_peak_dbfs=-6.0,
                    recommended_gain_db=4.0,
                ),
                TrackLoudnessMeasurement(
                    track_index=1,
                    track_role="game_audio",
                    measured_integrated_lufs=-19.0,
                    measured_peak_dbfs=-6.0,
                    recommended_gain_db=4.0,
                ),
            ],
        ),
    )

    (
        corr_edm,
        corr_sub,
        corr_sfx,
        corr_creative,
        init_findings,
        rem_findings,
        actions,
        _reviews,
        history,
    ) = run_self_correction_loop(
        edm=edm,
        profile=profile,
        transcript=transcript,
        subtitles=subtitles,
        sfx_manifest=sfx_manifest,
        creative_manifest=creative_manifest,
        creative_preset=preset,
        auto_fix=True,
        max_iterations=3,
    )

    # Loop must be bounded and strictly improve quality score
    assert 1 <= len(history) - 1 <= 3
    assert history[-1].quality_score > history[0].quality_score
    assert len(rem_findings) < len(init_findings)
    assert len(actions) >= 5

    # Abrupt micro-clip C002 removed, C001 extended past 21.2s, contiguous output coordinates rebuilt
    assert [c.clip_id for c in corr_edm.clips] == ["C001", "C003"]
    assert corr_edm.clips[0].source_end_seconds >= 21.2
    assert corr_edm.clips[0].output_start_frame == 0
    assert corr_edm.clips[1].output_start_frame == corr_edm.clips[0].output_end_frame

    # Subtitles automatically re-synchronized to updated clip boundaries
    assert corr_sub is not None
    assert corr_sub.sync_validation.is_valid is True
    assert len(corr_sub.cues) >= 2

    # SFX, VFX, and game audio gain corrected
    assert corr_sfx is not None and corr_sfx.placed_sfx_count <= 1
    assert corr_creative is not None and len(corr_creative.visual_effects) <= 1
    assert corr_creative.audio_mix.game_gain_db < 4.0


@pytest.mark.unit
def test_audit_no_auto_fix_and_markdown_report_rendering(tmp_path: Path) -> None:
    profile = load_editing_profile("gameplay", get_project_root())
    clips = [
        _make_clip("C001", 1, 10.0, 20.0, 0.0, beat_role="action"),
        _make_clip("C002", 2, 30.0, 30.8, 10.0, beat_role="action"),
    ]
    edm = _make_edm(clips)

    corr_edm, _s, _sfx, _c, init_f, rem_f, actions, reviews, history = run_self_correction_loop(
        edm=edm,
        profile=profile,
        auto_fix=False,
        max_iterations=3,
    )
    assert len(history) == 1
    assert actions == []
    assert len(corr_edm.clips) == 2
    assert len(init_f) == len(rem_f) >= 1

    manifest = QualityAuditManifest(
        created_at="2026-12-26T00:00:00Z",
        media_id=edm.media_id,
        source_path=edm.source_path,
        profile_name="gameplay",
        preset_name="balanced",
        auto_fix_enabled=False,
        iterations_run=0,
        passed=False,
        initial_quality_score=history[0].quality_score,
        final_quality_score=history[0].quality_score,
        initial_findings=init_f,
        remaining_findings=rem_f,
        corrective_actions=actions,
        human_review_items=reviews,
        iteration_history=history,
    )
    md_path = render_audit_report_markdown(manifest, tmp_path / "qa_report.md")
    assert md_path.is_file()
    content = md_path.read_text(encoding="utf-8")
    assert "Quality Assurance & Self-Correction Report" in content
    assert "Iteration Progression" in content
    assert "Abrupt micro-clip" in content


@pytest.mark.unit
def test_clean_edit_package_passes_with_perfect_score() -> None:
    profile = load_editing_profile("gameplay", get_project_root())
    preset = get_creative_preset("balanced")
    clips = [
        _make_clip("C001", 1, 10.0, 25.0, 0.0, beat_role="setup"),
        _make_clip("C002", 2, 40.0, 60.0, 15.0, beat_role="climax"),
    ]
    edm = _make_edm(clips)
    transcript = _make_transcript(
        [
            _make_word_segment("S001", 12.0, 16.0, "Setting up the fight cleanly."),
            _make_word_segment("S002", 42.0, 48.0, "Clutch victory right on time!"),
        ]
    )
    _edm, _s, _sfx, _c, init_f, rem_f, actions, reviews, history = run_self_correction_loop(
        edm=edm,
        profile=profile,
        transcript=transcript,
        creative_preset=preset,
        auto_fix=True,
        max_iterations=3,
    )
    assert init_f == []
    assert rem_f == []
    assert actions == []
    assert reviews == []
    assert len(history) == 1
    assert history[0].quality_score == 100.0
