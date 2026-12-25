"""Phase 12 Personalized Editing Intelligence (Feedback Store, Timeline Diffing, Preference Model, User Profiles)."""

from learning.feedback import (
    FeedbackStore,
    diff_edms_to_feedback,
    extract_candidate_features,
    extract_clip_fallback_features,
)
from learning.preference_model import (
    FEATURE_NAMES,
    compute_roc_auc,
    predict_preference_probability,
    rerank_candidates_with_preferences,
    train_preference_model,
)
from learning.profile_manager import (
    apply_personal_profile_to_editing_profile,
    filter_and_score_sfx_with_preferences,
    get_personalized_style_defaults,
    list_personal_profiles,
    load_personal_profile,
    personal_profile_path,
    rebuild_personal_profile_from_feedback,
    save_personal_profile,
)

__all__ = [
    "FEATURE_NAMES",
    "FeedbackStore",
    "apply_personal_profile_to_editing_profile",
    "compute_roc_auc",
    "diff_edms_to_feedback",
    "extract_candidate_features",
    "extract_clip_fallback_features",
    "filter_and_score_sfx_with_preferences",
    "get_personalized_style_defaults",
    "list_personal_profiles",
    "load_personal_profile",
    "personal_profile_path",
    "predict_preference_probability",
    "rebuild_personal_profile_from_feedback",
    "rerank_candidates_with_preferences",
    "save_personal_profile",
    "train_preference_model",
]
