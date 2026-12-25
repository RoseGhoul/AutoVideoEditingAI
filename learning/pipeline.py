"""End-to-end Phase 12 Personalization Pipeline (Feedback Ingestion, EDM Diffing, Training & Preview)."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.config import AppConfig
from core.highlight_scorer import run_multimodal_fusion
from learning.feedback import (
    FeedbackStore,
    diff_edms_to_feedback,
    extract_candidate_features,
)
from learning.preference_model import rerank_candidates_with_preferences
from learning.profile_manager import (
    feedback_db_path,
    load_personal_profile,
    personal_profile_path,
    rebuild_personal_profile_from_feedback,
    save_personal_profile,
    top_feature_drivers,
)
from schemas.phase5 import MultimodalFusionManifest
from schemas.phase7 import EditDecisionManifest
from schemas.phase12 import (
    FeedbackAction,
    FeedbackRecord,
    FeedbackSource,
    FeedbackTargetType,
    PersonalEditingProfile,
    PersonalizationReport,
    TimelineDiffSummary,
)

logger = logging.getLogger("ave.learning.pipeline")


def get_feedback_store(project_root: Path) -> FeedbackStore:
    return FeedbackStore(feedback_db_path(project_root))


def record_explicit_feedback(
    project_root: Path,
    *,
    user_profile_id: str = "default",
    content_profile: str = "gameplay",
    target_type: FeedbackTargetType,
    target_id: str,
    action: FeedbackAction,
    media_id: str = "",
    numeric_value: float | None = None,
    text_value: str | None = None,
    feature_vector: dict[str, float] | None = None,
    metadata: dict[str, Any] | None = None,
    note: str = "",
    source: FeedbackSource = "explicit_cli",
    auto_retrain: bool = True,
    min_model_samples: int = 20,
) -> tuple[FeedbackRecord, PersonalEditingProfile | None]:
    """Log an explicit user feedback decision and optionally refresh the PersonalEditingProfile."""
    store = get_feedback_store(project_root)
    rec = store.record(
        user_profile_id=user_profile_id,
        content_profile=content_profile,
        media_id=media_id,
        target_type=target_type,
        target_id=target_id,
        action=action,
        source=source,
        numeric_value=numeric_value,
        text_value=text_value,
        feature_vector=feature_vector,
        metadata=metadata,
        note=note,
    )
    updated_prof: PersonalEditingProfile | None = None
    if auto_retrain:
        existing = load_personal_profile(project_root, user_profile_id, create_if_missing=False)
        updated_prof = rebuild_personal_profile_from_feedback(
            profile_id=user_profile_id,
            store=store,
            existing=existing,
            min_model_samples=min_model_samples,
        )
        save_personal_profile(project_root, updated_prof)
    return rec, updated_prof


def ingest_edm_diff_feedback(
    project_root: Path,
    ai_edm_path: Path,
    edited_edm_path: Path,
    *,
    user_profile_id: str = "default",
    fusion_manifest: MultimodalFusionManifest | None = None,
    auto_retrain: bool = True,
    min_model_samples: int = 20,
) -> tuple[TimelineDiffSummary, PersonalEditingProfile | None]:
    """Diff an AI-generated EDM JSON against a user-modified EDM JSON and persist implicit feedback."""
    ai_edm = EditDecisionManifest.model_validate_json(ai_edm_path.read_text(encoding="utf-8"))
    edited_edm = EditDecisionManifest.model_validate_json(edited_edm_path.read_text(encoding="utf-8"))

    # Auto-load cached Phase 5 fusion manifest when present to capture full multimodal features
    if fusion_manifest is None and ai_edm.cache_dir:
        cand_cache = Path(ai_edm.cache_dir) / f"fusion_{ai_edm.profile_name}_manifest.json"
        if cand_cache.is_file():
            try:
                fusion_manifest = MultimodalFusionManifest.model_validate_json(
                    cand_cache.read_text(encoding="utf-8")
                )
            except Exception:
                fusion_manifest = None

    diff = diff_edms_to_feedback(
        ai_edm=ai_edm,
        edited_edm=edited_edm,
        user_profile_id=user_profile_id,
        fusion_manifest=fusion_manifest,
    )
    store = get_feedback_store(project_root)
    store.record_many(diff.inferred_records)

    updated_prof: PersonalEditingProfile | None = None
    if auto_retrain:
        existing = load_personal_profile(project_root, user_profile_id, create_if_missing=False)
        updated_prof = rebuild_personal_profile_from_feedback(
            profile_id=user_profile_id,
            store=store,
            existing=existing,
            min_model_samples=min_model_samples,
        )
        save_personal_profile(project_root, updated_prof)

    logger.info(
        "Ingested EDM diff for profile=%s: approved=%d rejected=%d extended=%d shortened=%d",
        user_profile_id,
        diff.approved_untouched_count,
        diff.rejected_deleted_count,
        diff.extended_clip_count,
        diff.shortened_clip_count,
    )
    return diff, updated_prof


def train_and_evaluate_personal_profile(
    project_root: Path,
    *,
    user_profile_id: str = "default",
    min_model_samples: int = 20,
    preview_video: Path | None = None,
    preview_content_profile: str = "gameplay",
    config: AppConfig | None = None,
    track_role_overrides: dict[int, str] | None = None,
) -> PersonalizationReport:
    """Rebuild and persist a PersonalEditingProfile, run held-out model evaluation, and optionally preview reranking."""
    store = get_feedback_store(project_root)
    existing = load_personal_profile(project_root, user_profile_id, create_if_missing=False)
    profile = rebuild_personal_profile_from_feedback(
        profile_id=user_profile_id,
        store=store,
        existing=existing,
        min_model_samples=min_model_samples,
    )
    prof_path = save_personal_profile(project_root, profile)
    pos_drivers, neg_drivers = top_feature_drivers(profile)

    reranked_preview: list[dict[str, Any]] = []
    if preview_video is not None and config is not None and preview_video.is_file():
        fusion = run_multimodal_fusion(
            source_path=preview_video,
            config=config,
            project_root=project_root,
            profile_name=preview_content_profile,
            track_role_overrides=track_role_overrides,
            force=False,
        )
        base_by_id = {c.candidate_id: (c.rank, c.score) for c in fusion.candidates}
        reranked = rerank_candidates_with_preferences(fusion.candidates, profile)
        for c in reranked[:10]:
            old_rank, old_score = base_by_id.get(c.candidate_id, (c.rank, c.score))
            reranked_preview.append(
                {
                    "candidate_id": c.candidate_id,
                    "old_rank": old_rank,
                    "new_rank": c.rank,
                    "old_score": old_score,
                    "new_score": c.score,
                    "start_seconds": c.start_seconds,
                    "end_seconds": c.end_seconds,
                    "features": extract_candidate_features(c),
                    "excerpt": (c.transcript_excerpt or "")[:90],
                }
            )

    return PersonalizationReport(
        created_at=datetime.now(timezone.utc).isoformat(),
        profile=profile,
        profile_path=str(prof_path),
        feedback_db_path=str(feedback_db_path(project_root)),
        top_positive_features=pos_drivers,
        top_negative_features=neg_drivers,
        reranked_preview=reranked_preview,
    )
