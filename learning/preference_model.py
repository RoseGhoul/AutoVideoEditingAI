"""Lightweight local preference ranker (L2-regularized Logistic Regression) with held-out ROC-AUC validation."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
from scipy.optimize import minimize

from learning.feedback import extract_candidate_features
from schemas.phase5 import CandidateHighlight
from schemas.phase12 import (
    FeedbackRecord,
    PersonalEditingProfile,
    PreferenceModelEvaluation,
)

FEATURE_NAMES: tuple[str, ...] = (
    "vocal_excitement",
    "game_audio_intensity",
    "transcript_importance",
    "visual_activity",
    "hud_ocr_significance",
    "cross_modal_synergy",
    "redundancy_penalty",
    "duration_norm",
    "modality_count_norm",
    "do_not_fragment",
    "base_score",
)

_POSITIVE_ACTIONS = {"approve", "prefer", "trim_extend"}
_NEGATIVE_ACTIONS = {"reject", "dislike"}


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC-AUC supporting tied scores (zero external ML dependencies)."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    pos_scores = s[y == 1]
    neg_scores = s[y == 0]
    n_pos = len(pos_scores)
    n_neg = len(neg_scores)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    # Pairwise comparison matrix (small N <= few thousand -> sub-millisecond in NumPy)
    diff = pos_scores[:, None] - neg_scores[None, :]
    wins = np.sum(diff > 1e-12) + 0.5 * np.sum(np.abs(diff) <= 1e-12)
    return round(float(wins / (n_pos * n_neg)), 4)


def _records_to_dataset(records: list[FeedbackRecord]) -> tuple[np.ndarray, np.ndarray]:
    """Deduplicate highlight/clip feedback (latest decision wins) into (X, y) arrays."""
    latest: dict[tuple[str, str], FeedbackRecord] = {}
    for rec in records:
        if rec.target_type not in ("highlight", "clip", "human_review"):
            continue
        if rec.action not in _POSITIVE_ACTIONS and rec.action not in _NEGATIVE_ACTIONS:
            continue
        if not rec.feature_vector:
            continue
        key = (rec.media_id, rec.target_id) if rec.media_id else (rec.feedback_id, rec.target_id)
        latest[key] = rec

    ordered = sorted(latest.values(), key=lambda r: (r.created_at, r.feedback_id))
    if not ordered:
        return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float64), np.zeros((0,), dtype=np.int64)

    rows = [
        [float(rec.feature_vector.get(name, 0.0)) for name in FEATURE_NAMES]
        for rec in ordered
    ]
    labels = [1 if rec.action in _POSITIVE_ACTIONS else 0 for rec in ordered]
    return np.asarray(rows, dtype=np.float64), np.asarray(labels, dtype=np.int64)


def _stratified_chronological_split(
    y: np.ndarray, val_fraction: float = 0.25
) -> tuple[np.ndarray, np.ndarray]:
    """Hold out the most recent `val_fraction` of each class to evaluate generalization chronologically."""
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    if len(pos_idx) < 2 or len(neg_idx) < 2:
        return np.arange(len(y)), np.asarray([], dtype=np.int64)

    n_val_pos = max(1, int(round(len(pos_idx) * val_fraction)))
    n_val_neg = max(1, int(round(len(neg_idx) * val_fraction)))
    n_val_pos = min(n_val_pos, len(pos_idx) - 1)
    n_val_neg = min(n_val_neg, len(neg_idx) - 1)

    train_idx = np.sort(np.concatenate([pos_idx[:-n_val_pos], neg_idx[:-n_val_neg]]))
    val_idx = np.sort(np.concatenate([pos_idx[-n_val_pos:], neg_idx[-n_val_neg:]]))
    return train_idx, val_idx


def train_preference_model(
    records: list[FeedbackRecord],
    min_samples: int = 20,
    l2_reg: float = 1.5,
    val_fraction: float = 0.25,
) -> PreferenceModelEvaluation:
    """Train a lightweight L2-regularized preference ranker and gate activation on held-out ROC-AUC."""
    now_iso = datetime.now(timezone.utc).isoformat()
    X, y = _records_to_dataset(records)
    n_total = len(y)
    pos_rate = round(float(np.mean(y)), 4) if n_total > 0 else 0.0

    if n_total < min_samples:
        return PreferenceModelEvaluation(
            trained_at=now_iso,
            total_samples=n_total,
            positive_rate=pos_rate,
            activated=False,
            activation_reason=(
                f"Cold-start guard: {n_total} labeled clip/highlight examples (< {min_samples} required). "
                "Using explicit preferences and bounded modality nudges until more feedback is collected."
            ),
            feature_names=list(FEATURE_NAMES),
        )

    train_idx, val_idx = _stratified_chronological_split(y, val_fraction=val_fraction)
    if len(val_idx) < 2 or len(np.unique(y[train_idx])) < 2 or len(np.unique(y[val_idx])) < 2:
        return PreferenceModelEvaluation(
            trained_at=now_iso,
            total_samples=n_total,
            train_samples=len(train_idx),
            val_samples=len(val_idx),
            positive_rate=pos_rate,
            activated=False,
            activation_reason="Need both approved and rejected examples in train & held-out validation splits.",
            feature_names=list(FEATURE_NAMES),
        )

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    # Fit standardization strictly on training split (zero validation leakage)
    means = np.mean(X_train, axis=0)
    stds = np.std(X_train, axis=0)
    stds = np.where(stds < 1e-6, 1.0, stds)

    X_tr_std = (X_train - means) / stds
    X_va_std = (X_val - means) / stds

    n_feat = X_tr_std.shape[1]

    def _loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w = theta[:n_feat]
        b = theta[n_feat]
        logits = X_tr_std @ w + b
        probs = _sigmoid(logits)
        # Binary cross-entropy + L2 penalty on weights (not bias)
        eps = 1e-12
        bce = -np.mean(y_train * np.log(probs + eps) + (1.0 - y_train) * np.log(1.0 - probs + eps))
        reg = 0.5 * (l2_reg / len(y_train)) * float(np.dot(w, w))
        err = (probs - y_train) / len(y_train)
        grad_w = (X_tr_std.T @ err) + (l2_reg / len(y_train)) * w
        grad_b = float(np.sum(err))
        return float(bce + reg), np.concatenate([grad_w, [grad_b]])

    res = minimize(
        _loss_and_grad,
        x0=np.zeros(n_feat + 1, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 250},
    )
    w_opt = res.x[:n_feat]
    b_opt = float(res.x[n_feat])

    val_probs = _sigmoid(X_va_std @ w_opt + b_opt)
    val_preds = (val_probs >= 0.5).astype(np.int64)
    val_acc = round(float(np.mean(val_preds == y_val)), 4)
    val_auc = compute_roc_auc(y_val, val_probs)

    base_score_col = FEATURE_NAMES.index("base_score")
    baseline_auc = compute_roc_auc(y_val, X_val[:, base_score_col])
    auc_gain = round(val_auc - baseline_auc, 4)

    # Safety gate: activate only if held-out AUC is genuinely informative and competitive with baseline
    activated = val_auc >= 0.58 and val_auc >= (baseline_auc - 0.02)
    if activated:
        reason = (
            f"Activated: held-out ROC-AUC={val_auc:.3f} vs baseline={baseline_auc:.3f} "
            f"(gain={auc_gain:+.3f}, acc={val_acc:.3f}, val_n={len(y_val)})."
        )
    else:
        reason = (
            f"Safety-gated (inactive): held-out ROC-AUC={val_auc:.3f} did not sufficiently clear "
            f"threshold (>=0.58 & >=baseline {baseline_auc:.3f} - 0.02)."
        )

    return PreferenceModelEvaluation(
        trained_at=now_iso,
        model_backend="l2_logistic_numpy",
        total_samples=n_total,
        train_samples=len(y_train),
        val_samples=len(y_val),
        positive_rate=pos_rate,
        val_accuracy=val_acc,
        val_roc_auc=val_auc,
        baseline_roc_auc=baseline_auc,
        auc_gain_vs_baseline=auc_gain,
        activated=activated,
        activation_reason=reason,
        feature_names=list(FEATURE_NAMES),
        feature_means={k: round(float(v), 5) for k, v in zip(FEATURE_NAMES, means)},
        feature_stds={k: round(float(v), 5) for k, v in zip(FEATURE_NAMES, stds)},
        feature_weights={k: round(float(v), 5) for k, v in zip(FEATURE_NAMES, w_opt)},
        bias=round(b_opt, 5),
    )


def predict_preference_probability(
    features: dict[str, float],
    evaluation: PreferenceModelEvaluation,
) -> float:
    """Predict P(user approves | features) using a trained PreferenceModelEvaluation."""
    if not evaluation.feature_weights:
        return round(float(features.get("base_score", 0.5)), 4)
    z = float(evaluation.bias)
    for name in FEATURE_NAMES:
        val = float(features.get(name, 0.0))
        mu = float(evaluation.feature_means.get(name, 0.0))
        sd = float(evaluation.feature_stds.get(name, 1.0)) or 1.0
        w = float(evaluation.feature_weights.get(name, 0.0))
        z += w * ((val - mu) / sd)
    prob = float(1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0))))
    return round(prob, 4)


def rerank_candidates_with_preferences(
    candidates: list[CandidateHighlight],
    personal_profile: PersonalEditingProfile,
    blend_weight: float = 0.35,
) -> list[CandidateHighlight]:
    """Re-rank Phase 5 candidates using an activated preference model (or bounded cold-start nudges)."""
    if not candidates:
        return []

    model = personal_profile.preference_model
    bw = max(0.0, min(0.75, float(blend_weight)))
    updated: list[CandidateHighlight] = []

    if model is not None and model.activated:
        for c in candidates:
            feats = extract_candidate_features(c)
            pref_p = predict_preference_probability(feats, model)
            new_score = round(max(0.0, min(1.0, (1.0 - bw) * c.score + bw * pref_p)), 4)
            note = f" [personalized '{personal_profile.profile_id}': p={pref_p:.2f}]"
            expl = c.explanation if note in c.explanation else (c.explanation + note)
            updated.append(c.model_copy(update={"score": new_score, "explanation": expl}))
    elif personal_profile.feature_weight_multipliers:
        mults = personal_profile.feature_weight_multipliers
        for c in candidates:
            b = c.breakdown
            signal_map = {
                "vocal_excitement": b.vocal_excitement,
                "game_audio_intensity": b.game_audio_intensity,
                "transcript_importance": b.transcript_importance,
                "visual_activity": b.visual_activity,
                "hud_ocr_significance": b.hud_ocr_significance,
                "cross_modal_synergy": b.cross_modal_synergy,
            }
            delta = 0.0
            for k, val in signal_map.items():
                m = float(mults.get(k, 1.0))
                delta += (m - 1.0) * val * 0.12
            new_score = round(max(0.0, min(1.0, c.score + delta)), 4)
            note = f" [profile '{personal_profile.profile_id}' weight nudge: {delta:+.2f}]"
            expl = c.explanation if "weight nudge" in c.explanation else (c.explanation + note)
            updated.append(c.model_copy(update={"score": new_score, "explanation": expl}))
    else:
        return list(candidates)

    updated.sort(key=lambda c: (-c.score, c.start_seconds))
    return [c.model_copy(update={"rank": idx}) for idx, c in enumerate(updated, start=1)]
