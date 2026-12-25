"""Unit tests for Phase 12 Personalized Editing Intelligence (Feedback Store, EDM Diffing, Preference Ranker, Profiles)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from agents.comedy_director.director import plan_creative_placements
from core.asset_library import AssetLibrary
from core.config import get_project_root
from core.profile_loader import load_editing_profile
from learning.feedback import FeedbackStore, diff_edms_to_feedback
from learning.preference_model import (
    compute_roc_auc,
    rerank_candidates_with_preferences,
    train_preference_model,
)
from learning.profile_manager import (
    apply_personal_profile_to_editing_profile,
    filter_and_score_sfx_with_preferences,
    get_personalized_style_defaults,
    load_personal_profile,
    rebuild_personal_profile_from_feedback,
    save_personal_profile,
)
from schemas.phase5 import (
    CandidateHighlight,
    ModalityScoreBreakdown,
    MultimodalFusionManifest,
)
from schemas.phase7 import EditDecisionClip, EditDecisionManifest
from schemas.phase9 import AssetMetadata, ComedicBeatCandidate
from schemas.phase12 import FeedbackRecord


def _clip(cid: str, idx: int, src_s: float, src_e: float, out_s: float, ref_id: str) -> EditDecisionClip:
    fps = 30
    dur = src_e - src_s
    return EditDecisionClip(
        clip_id=cid,
        order_index=idx,
        source_decision_id=f"D{idx:03d}",
        source_ref_id=ref_id,
        beat_role="action",
        source_start_frame=int(src_s * fps),
        source_end_frame=int(src_e * fps),
        source_start_seconds=src_s,
        source_end_seconds=src_e,
        output_start_frame=int(out_s * fps),
        output_end_frame=int((out_s + dur) * fps),
        output_start_seconds=out_s,
        output_end_seconds=out_s + dur,
    )


def _edm(clips: list[EditDecisionClip]) -> EditDecisionManifest:
    total_s = sum(c.duration_seconds for c in clips)
    total_f = sum(c.duration_frames for c in clips)
    return EditDecisionManifest(
        created_at="2026-12-26T00:00:00Z",
        media_id="media_p12_unit",
        source_path="raw.mp4",
        working_video_path="raw.mp4",
        fps_num=30,
        fps_den=1,
        nominal_fps=30.0,
        width=1920,
        height=1080,
        total_source_frames=3600,
        source_duration_seconds=120.0,
        profile_name="gameplay",
        clips=clips,
        total_output_frames=total_f,
        total_output_seconds=total_s,
        compression_ratio=round(total_s / 120.0, 4),
    )


def _candidate(
    cid: str,
    rank: int,
    start: float,
    end: float,
    score: float,
    *,
    vocal: float = 0.5,
    transcript: float = 0.5,
    visual: float = 0.5,
    game_audio: float = 0.4,
    hud: float = 0.3,
    synergy: float = 0.5,
    do_not_fragment: bool = False,
) -> CandidateHighlight:
    return CandidateHighlight(
        candidate_id=cid,
        rank=rank,
        start_seconds=start,
        end_seconds=end,
        core_start_seconds=start + 1.0,
        core_end_seconds=end - 1.0,
        score=score,
        confidence=0.8,
        modalities_present=["transcript", "audio", "visual"],
        do_not_fragment=do_not_fragment,
        breakdown=ModalityScoreBreakdown(
            vocal_excitement=vocal,
            game_audio_intensity=game_audio,
            transcript_importance=transcript,
            visual_activity=visual,
            hud_ocr_significance=hud,
            cross_modal_synergy=synergy,
        ),
        explanation="base highlight",
    )


@pytest.mark.unit
def test_feedback_store_persistence_and_edm_timeline_diffing(tmp_path: Path) -> None:
    store = FeedbackStore(tmp_path / "personalization.sqlite3")
    ai_edm = _edm(
        [
            _clip("C001", 1, 5.0, 15.0, 0.0, "H0001"),
            _clip("C002", 2, 25.0, 35.0, 10.0, "H0002"),
            _clip("C003", 3, 50.0, 60.0, 20.0, "H0003"),
            _clip("C004", 4, 80.0, 92.0, 30.0, "H0004"),
        ]
    )
    # User keeps C001 untouched, deletes C002, extends C003 by +3.0s, shortens C004 by -2.0s
    edited_edm = _edm(
        [
            _clip("C001", 1, 5.0, 15.0, 0.0, "H0001"),
            _clip("C003", 2, 48.5, 61.5, 10.0, "H0003"),
            _clip("C004", 3, 81.0, 91.0, 23.0, "H0004"),
        ]
    )
    fusion = MultimodalFusionManifest(
        media_id="media_p12_unit",
        created_at="2026-12-26T00:00:00Z",
        source_path="raw.mp4",
        working_video_path="raw.mp4",
        profile_name="gameplay",
        pacing_style="balanced",
        duration_seconds=120.0,
        cache_dir=str(tmp_path),
        candidates=[
            _candidate("H0001", 1, 5.0, 15.0, 0.72, vocal=0.4, transcript=0.85, visual=0.8),
            _candidate("H0002", 2, 25.0, 35.0, 0.68, vocal=0.92, transcript=0.1, visual=0.2),
            _candidate("H0003", 3, 50.0, 60.0, 0.76, vocal=0.5, transcript=0.75, visual=0.9, do_not_fragment=True),
            _candidate("H0004", 4, 80.0, 92.0, 0.55, vocal=0.6, transcript=0.4, visual=0.4),
        ],
    )

    diff = diff_edms_to_feedback(ai_edm, edited_edm, user_profile_id="harsh", fusion_manifest=fusion)
    assert diff.approved_untouched_count == 1
    assert diff.rejected_deleted_count == 1
    assert diff.extended_clip_count == 1
    assert diff.shortened_clip_count == 1
    assert len(diff.inferred_records) == 4
    # Feature vectors were pulled directly from Phase 5 fusion candidates
    c1_rec = next(r for r in diff.inferred_records if r.target_id == "C001")
    assert c1_rec.action == "approve"
    assert c1_rec.feature_vector["transcript_importance"] == pytest.approx(0.85)

    inserted = store.record_many(diff.inferred_records)
    assert inserted == 4
    assert store.count_feedback("harsh") == 4
    assert len(store.list_feedback("harsh", target_type="clip")) == 4


@pytest.mark.unit
def test_preference_model_held_out_evaluation_safety_gate_and_reranking(tmp_path: Path) -> None:
    # 1) Exact ROC-AUC sanity check
    assert compute_roc_auc(np.array([1, 1, 0, 0]), np.array([0.9, 0.8, 0.2, 0.1])) == 1.0
    assert compute_roc_auc(np.array([1, 0, 1, 0]), np.array([0.5, 0.5, 0.5, 0.5])) == 0.5

    # 2) Cold-start safety gate (< 20 samples -> inactive)
    few = [
        FeedbackRecord(
            feedback_id=f"F{i}",
            created_at=f"2026-12-26T00:00:{i:02d}Z",
            target_type="highlight",
            target_id=f"H{i}",
            action="approve" if i % 2 == 0 else "reject",
            feature_vector={"vocal_excitement": 0.5, "transcript_importance": 0.6, "base_score": 0.5},
        )
        for i in range(8)
    ]
    cold_eval = train_preference_model(few, min_samples=20)
    assert cold_eval.activated is False
    assert "Cold-start" in cold_eval.activation_reason

    # 3) Realistic 48-sample dataset where user prefers high transcript + visual over raw loud screams
    rng = np.random.default_rng(42)
    records: list[FeedbackRecord] = []
    for i in range(48):
        liked = i % 2 == 0
        vocal = float(rng.uniform(0.15, 0.45) if liked else rng.uniform(0.70, 0.98))
        transcript = float(rng.uniform(0.70, 0.98) if liked else rng.uniform(0.05, 0.35))
        visual = float(rng.uniform(0.68, 0.95) if liked else rng.uniform(0.10, 0.40))
        # Base unpersonalized score over-rewards raw vocal loudness so baseline AUC is weaker
        base_score = round(0.65 * vocal + 0.20 * transcript + 0.15 * visual, 4)
        records.append(
            FeedbackRecord(
                feedback_id=f"TR{i:03d}",
                created_at=f"2026-12-26T01:{i // 60:02d}:{i % 60:02d}Z",
                user_profile_id="harsh_style",
                media_id=f"vid_{i // 12}",
                target_type="highlight",
                target_id=f"H{i:03d}",
                action="approve" if liked else "reject",
                feature_vector={
                    "vocal_excitement": round(vocal, 4),
                    "game_audio_intensity": 0.5,
                    "transcript_importance": round(transcript, 4),
                    "visual_activity": round(visual, 4),
                    "hud_ocr_significance": 0.4,
                    "cross_modal_synergy": 0.6,
                    "redundancy_penalty": 0.0,
                    "duration_norm": 0.3,
                    "modality_count_norm": 1.0,
                    "do_not_fragment": 1.0 if liked else 0.0,
                    "base_score": base_score,
                },
            )
        )

    store = FeedbackStore(tmp_path / "ranker.sqlite3")
    store.record_many(records)
    prof = rebuild_personal_profile_from_feedback("harsh_style", store, min_model_samples=20)
    m = prof.preference_model
    assert m is not None
    assert m.activated is True
    assert m.val_samples >= 10
    assert m.val_roc_auc >= 0.85
    assert m.val_roc_auc > m.baseline_roc_auc
    assert m.feature_weights["transcript_importance"] > 0.0
    assert m.feature_weights["vocal_excitement"] < 0.0

    # 4) Verify personalized reranking promotes funny+clutch candidate above loud-scream candidate
    c_scream = _candidate("H_SCREAM", 1, 10.0, 20.0, score=0.72, vocal=0.95, transcript=0.10, visual=0.20)
    c_clutch = _candidate("H_CLUTCH", 2, 40.0, 55.0, score=0.66, vocal=0.30, transcript=0.92, visual=0.90, do_not_fragment=True)
    reranked = rerank_candidates_with_preferences([c_scream, c_clutch], prof, blend_weight=0.45)
    assert reranked[0].candidate_id == "H_CLUTCH"
    assert reranked[0].rank == 1
    assert "personalized 'harsh_style'" in reranked[0].explanation


@pytest.mark.unit
def test_personal_profile_adaptation_pacing_sfx_subtitles_and_comedy_director_blocklist(tmp_path: Path) -> None:
    store = FeedbackStore(tmp_path / "taste.sqlite3")

    # User extends clips (+4s each -> prefers longer immersive pacing)
    for i in range(4):
        store.record(
            user_profile_id="chill_gamer",
            content_profile="gameplay",
            target_type="clip",
            target_id=f"C00{i}",
            action="trim_extend",
            numeric_value=4.5,
        )

    # User dislikes 'sfx_boom' twice (auto-blocked) and prefers 'sfx_bruh' twice (favorite)
    for _ in range(2):
        store.record(
            user_profile_id="chill_gamer",
            content_profile="gameplay",
            target_type="sfx",
            target_id="sfx_boom",
            action="dislike",
            metadata={"emotional_tone": "shock"},
        )
        store.record(
            user_profile_id="chill_gamer",
            content_profile="gameplay",
            target_type="sfx",
            target_id="sfx_bruh",
            action="prefer",
            metadata={"emotional_tone": "funny_absurd"},
        )

    # Style & preset overrides
    store.record(
        user_profile_id="chill_gamer",
        content_profile="gameplay",
        target_type="subtitle_style",
        target_id="gameplay",
        action="override_style",
        text_value="youtube_clean",
    )
    store.record(
        user_profile_id="chill_gamer",
        content_profile="gameplay",
        target_type="creative_preset",
        target_id="gameplay",
        action="override_style",
        text_value="subtle",
        numeric_value=0.65,
    )

    personal = rebuild_personal_profile_from_feedback("chill_gamer", store, min_model_samples=20)
    saved_path = save_personal_profile(tmp_path, personal)
    assert saved_path.is_file()
    reloaded = load_personal_profile(tmp_path, "chill_gamer")
    assert reloaded is not None

    assert reloaded.pacing_duration_multiplier > 1.1
    assert "sfx_boom" in reloaded.blocked_sfx_ids
    assert "sfx_bruh" in reloaded.preferred_sfx_ids

    style_defs = get_personalized_style_defaults("gameplay", reloaded)
    assert style_defs["subtitle_style"] == "youtube_clean"
    assert style_defs["creative_preset"] == "subtle"
    assert style_defs["intensity_scale"] == pytest.approx(0.65)

    # Non-destructive profile adaptation
    base_profile = load_editing_profile("gameplay", get_project_root())
    orig_min_shot = base_profile.min_shot_duration_seconds
    adapted = apply_personal_profile_to_editing_profile(base_profile, reloaded)
    assert base_profile.min_shot_duration_seconds == orig_min_shot
    assert adapted.min_shot_duration_seconds > orig_min_shot

    # SFX filter honors blocklist & favorite boost
    allowed_boom, _, _ = filter_and_score_sfx_with_preferences("sfx_boom", "shock", 0.9, reloaded)
    allowed_bruh, boosted_score, note = filter_and_score_sfx_with_preferences("sfx_bruh", "funny_absurd", 0.6, reloaded)
    assert allowed_boom is False
    assert allowed_bruh is True and boosted_score > 0.75
    assert "favorite" in note

    # Live integration with Phase 9 Comedy Director: blocked SFX must never be placed
    lib = AssetLibrary(tmp_path / "assets.sqlite3")
    boom_wav = tmp_path / "boom.wav"
    bruh_wav = tmp_path / "bruh.wav"
    boom_wav.write_bytes(b"RIFF")
    bruh_wav.write_bytes(b"RIFF")
    lib.upsert_assets(
        [
            AssetMetadata(
                asset_id="sfx_boom",
                title="Vine Boom",
                filename="boom.wav",
                file_path=str(boom_wav),
                category="sound_effect",
                description="shocked vine boom dramatic fail",
                duration_seconds=1.2,
                emotional_tone="shock",
                tags=["boom", "shock", "fail"],
            ),
            AssetMetadata(
                asset_id="sfx_bruh",
                title="Bruh Moment",
                filename="bruh.wav",
                file_path=str(bruh_wav),
                category="sound_effect",
                description="funny bruh reaction fail shock",
                duration_seconds=1.0,
                emotional_tone="funny_absurd",
                tags=["bruh", "funny", "fail", "shock"],
            ),
        ]
    )
    edm = _edm([_clip("C001", 1, 0.0, 30.0, 0.0, "H0001")])
    beats = [
        ComedicBeatCandidate(
            beat_id="B0001",
            clip_id="C001",
            output_time_seconds=8.0,
            output_frame_offset=240,
            source_time_seconds=8.0,
            trigger_type="verified_shock_wtf",
            desired_tone="shock",
            intensity=0.85,
            context_query="vine boom shock fail bruh",
            context_summary="Shocking fail moment",
        )
    ]
    placed = plan_creative_placements(
        beats=beats,
        library=lib,
        edm=edm,
        profile=base_profile,
        personal_profile=reloaded,
    )
    placed_ids = [d.asset_id for d in placed.decisions if d.action == "place"]
    assert "sfx_boom" not in placed_ids
    assert "sfx_bruh" in placed_ids
