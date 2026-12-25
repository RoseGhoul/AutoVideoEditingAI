"""Integration test for Phase 12 Personalized Editing Intelligence on real cached Tricephalos VOD."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.config import get_project_root, load_config
from core.edit_planner import run_rough_cut_pipeline
from core.highlight_scorer import run_multimodal_fusion
from learning.feedback import FeedbackStore, diff_edms_to_feedback, extract_candidate_features
from learning.preference_model import rerank_candidates_with_preferences
from learning.profile_manager import (
    apply_personal_profile_to_editing_profile,
    rebuild_personal_profile_from_feedback,
)
from core.profile_loader import load_editing_profile

TRICEPHALOS_RAW = Path(r"C:\Users\Harsh\OneDrive\Videos\Testing\Raw\Tricephalos_base version.mp4")


@pytest.mark.integration
def test_phase12_personalization_diff_train_and_rerank_on_real_vod(tmp_path: Path) -> None:
    if not TRICEPHALOS_RAW.is_file():
        pytest.skip(f"Sample VOD not present: {TRICEPHALOS_RAW}")

    root = get_project_root()
    config = load_config(project_root=root)

    fusion = run_multimodal_fusion(
        source_path=TRICEPHALOS_RAW,
        config=config,
        project_root=root,
        profile_name="gameplay",
        track_role_overrides={1: "game_audio", 2: "mic"},
        force=False,
    )
    edm, _ = run_rough_cut_pipeline(
        source_path=TRICEPHALOS_RAW,
        config=config,
        project_root=root,
        profile_name="gameplay",
        target_duration_seconds=600.0,
        dry_run=True,
        track_role_overrides={1: "game_audio", 2: "mic"},
    )
    assert len(fusion.candidates) >= 10
    assert len(edm.clips) >= 3

    # Simulate user modifying the AI rough cut: drop first clip, extend second clip by +3.0s
    edited_clips = list(edm.clips[1:])
    c0 = edited_clips[0]
    ext_frames = int(round(3.0 * edm.nominal_fps))
    edited_clips[0] = c0.model_copy(
        update={
            "source_end_frame": c0.source_end_frame + ext_frames,
            "source_end_seconds": c0.source_end_seconds + 3.0,
            "output_end_frame": c0.output_end_frame + ext_frames,
            "output_end_seconds": c0.output_end_seconds + 3.0,
        }
    )
    edited_edm = edm.model_copy(update={"clips": edited_clips})

    store = FeedbackStore(tmp_path / "live_personalization.sqlite3")
    diff = diff_edms_to_feedback(edm, edited_edm, user_profile_id="test_harsh", fusion_manifest=fusion)
    assert diff.rejected_deleted_count == 1
    assert diff.extended_clip_count == 1
    store.record_many(diff.inferred_records)

    # Label real VOD candidates (preferring candidates with higher transcript/commentary importance)
    med_tx = sorted(c.breakdown.transcript_importance for c in fusion.candidates)[len(fusion.candidates) // 2]
    for cand in fusion.candidates[:30]:
        action = "approve" if cand.breakdown.transcript_importance >= med_tx else "reject"
        store.record(
            user_profile_id="test_harsh",
            content_profile="gameplay",
            media_id=fusion.media_id,
            target_type="highlight",
            target_id=cand.candidate_id,
            action=action,
            feature_vector=extract_candidate_features(cand),
        )

    personal = rebuild_personal_profile_from_feedback("test_harsh", store, min_model_samples=20)
    assert personal.total_feedback_events >= 30
    assert personal.pacing_duration_multiplier > 1.0
    assert personal.preference_model is not None
    assert personal.preference_model.total_samples >= 20
    assert personal.preference_model.val_samples >= 4

    base_prof = load_editing_profile("gameplay", root)
    adapted = apply_personal_profile_to_editing_profile(base_prof, personal)
    assert adapted.min_shot_duration_seconds > base_prof.min_shot_duration_seconds

    reranked = rerank_candidates_with_preferences(fusion.candidates, personal)
    assert len(reranked) == len(fusion.candidates)
    assert [c.rank for c in reranked] == list(range(1, len(reranked) + 1))
