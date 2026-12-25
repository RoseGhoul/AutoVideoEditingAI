"""Reusable Personal Editing Profile persistence, feedback aggregation, and non-destructive profile adaptation."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from learning.feedback import FeedbackStore
from learning.preference_model import FEATURE_NAMES, train_preference_model
from schemas.phase5 import EditingProfile
from schemas.phase12 import PersonalEditingProfile

_POSITIVE_ACTIONS = {"approve", "prefer", "trim_extend"}
_NEGATIVE_ACTIONS = {"reject", "dislike"}
_MODALITY_KEYS = (
    "vocal_excitement",
    "game_audio_intensity",
    "transcript_importance",
    "visual_activity",
    "hud_ocr_significance",
    "cross_modal_synergy",
)


def _safe_profile_id(profile_id: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", (profile_id or "default").strip().lower())
    return cleaned.strip("_") or "default"


def personal_profiles_dir(project_root: Path) -> Path:
    return project_root / "workspace" / "profiles"


def personal_profile_path(project_root: Path, profile_id: str = "default") -> Path:
    return personal_profiles_dir(project_root) / f"{_safe_profile_id(profile_id)}.json"


def feedback_db_path(project_root: Path) -> Path:
    return project_root / "workspace" / "cache" / "personalization.sqlite3"


def list_personal_profiles(project_root: Path) -> list[str]:
    pdir = personal_profiles_dir(project_root)
    if not pdir.is_dir():
        return []
    return sorted(p.stem for p in pdir.glob("*.json"))


def load_personal_profile(
    project_root: Path,
    profile_id: str = "default",
    create_if_missing: bool = False,
) -> PersonalEditingProfile | None:
    path = personal_profile_path(project_root, profile_id)
    if path.is_file():
        return PersonalEditingProfile.model_validate_json(path.read_text(encoding="utf-8"))
    if not create_if_missing:
        return None
    now_iso = datetime.now(timezone.utc).isoformat()
    safe_id = _safe_profile_id(profile_id)
    return PersonalEditingProfile(
        profile_id=safe_id,
        display_name=safe_id.replace("_", " ").title(),
        created_at=now_iso,
        updated_at=now_iso,
    )


def save_personal_profile(project_root: Path, profile: PersonalEditingProfile) -> Path:
    path = personal_profile_path(project_root, profile.profile_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(profile.model_dump_json(indent=2), encoding="utf-8")
    return path


def rebuild_personal_profile_from_feedback(
    profile_id: str,
    store: FeedbackStore,
    existing: PersonalEditingProfile | None = None,
    min_model_samples: int = 20,
) -> PersonalEditingProfile:
    """Aggregate all stored explicit & implicit feedback into an inspectable PersonalEditingProfile."""
    safe_id = _safe_profile_id(profile_id)
    now_iso = datetime.now(timezone.utc).isoformat()
    created_at = existing.created_at if existing is not None else now_iso
    display_name = (
        existing.display_name
        if existing is not None
        else safe_id.replace("_", " ").title()
    )

    records = store.list_feedback(user_profile_id=safe_id)
    notes: list[str] = []

    # 1) Pacing & immersion preferences from clip trim adjustments & explicit pacing feedback
    trim_deltas: list[float] = []
    explicit_pacing_mults: list[float] = []
    immersion_votes = 0
    fast_votes = 0

    for r in records:
        if r.target_type in ("clip", "highlight") and r.action in ("trim_extend", "trim_shorten"):
            if r.numeric_value is not None:
                trim_deltas.append(float(r.numeric_value))
            elif r.action == "trim_extend":
                trim_deltas.append(2.0)
            else:
                trim_deltas.append(-2.0)
        elif r.target_type == "pacing":
            if r.numeric_value is not None and 0.6 <= float(r.numeric_value) <= 1.6:
                explicit_pacing_mults.append(float(r.numeric_value))
            txt = (r.text_value or "").lower()
            if "immersive" in txt or "longer" in txt or "slow" in txt:
                immersion_votes += 1
            elif "fast" in txt or "tight" in txt or "snappy" in txt:
                fast_votes += 1

    pacing_mult = 1.0
    if explicit_pacing_mults:
        pacing_mult = sum(explicit_pacing_mults[-3:]) / len(explicit_pacing_mults[-3:])
    elif trim_deltas:
        avg_delta = sum(trim_deltas) / len(trim_deltas)
        # +10s mean extension -> ~1.30x pacing duration; -10s mean trim -> ~0.70x
        pacing_mult = 1.0 + max(-0.30, min(0.40, avg_delta * 0.04))
        notes.append(f"Pacing multiplier {pacing_mult:.2f}x inferred from {len(trim_deltas)} clip trim adjustments (mean {avg_delta:+.2f}s).")
    pacing_mult = round(max(0.65, min(1.50, pacing_mult)), 3)
    prefer_immersion = immersion_votes > fast_votes or pacing_mult >= 1.18
    bridge_mult = round(max(0.70, min(1.50, 1.0 + (pacing_mult - 1.0) * 0.9)), 3)

    # 2) Meme & SFX frequency, favorites, blocklist, and tone affinities
    sfx_pos = 0
    sfx_neg = 0
    sfx_asset_scores: Counter[str] = Counter()
    sfx_reject_counts: Counter[str] = Counter()
    tone_scores: defaultdict[str, list[float]] = defaultdict(list)

    for r in records:
        if r.target_type in ("sfx", "meme"):
            tone = str(r.metadata.get("emotional_tone", "") or r.text_value or "").strip().lower()
            if r.action in ("approve", "prefer"):
                sfx_pos += 1
                sfx_asset_scores[r.target_id] += 2 if r.action == "prefer" else 1
                if tone:
                    tone_scores[tone].append(1.0)
            elif r.action in ("reject", "dislike"):
                sfx_neg += 1
                sfx_asset_scores[r.target_id] -= 2 if r.action == "dislike" else 1
                sfx_reject_counts[r.target_id] += 2 if r.action == "dislike" else 1
                if tone:
                    tone_scores[tone].append(-1.0)

    sfx_total = sfx_pos + sfx_neg
    sfx_freq_mult = 1.0
    sfx_cd_delta = 0.0
    if sfx_total >= 3:
        approval_ratio = sfx_pos / sfx_total
        # 50% approval -> 1.0x; 0% approval -> 0.35x (+12s cooldown); 100% approval -> 1.35x (-3s cooldown)
        sfx_freq_mult = round(max(0.25, min(1.60, 0.35 + approval_ratio * 1.0)), 3)
        sfx_cd_delta = round(max(-6.0, min(20.0, (0.65 - approval_ratio) * 18.0)), 2)
        notes.append(
            f"SFX frequency adjusted to {sfx_freq_mult:.2f}x (cooldown {sfx_cd_delta:+.1f}s) "
            f"from {sfx_pos} approved / {sfx_neg} rejected SFX decisions."
        )

    preferred_sfx_ids = sorted(aid for aid, sc in sfx_asset_scores.items() if sc >= 2)
    blocked_sfx_ids = sorted(aid for aid, cnt in sfx_reject_counts.items() if cnt >= 2 and sfx_asset_scores[aid] < 0)
    tone_weight_deltas = {
        tone: round(max(-0.25, min(0.25, (sum(vals) / len(vals)) * 0.20)), 3)
        for tone, vals in tone_scores.items()
        if len(vals) >= 2
    }

    # 3) Subtitle style, creative preset, and VFX intensity preferences per content profile
    pref_subs: dict[str, str] = {}
    pref_presets: dict[str, str] = {}
    vfx_pos_by_prof: Counter[str] = Counter()
    vfx_neg_by_prof: Counter[str] = Counter()
    explicit_intensity: dict[str, float] = {}

    for r in records:
        cp = r.content_profile or "gameplay"
        if r.target_type == "subtitle_style" and r.text_value:
            if r.action in ("approve", "prefer", "override_style"):
                pref_subs[cp] = r.text_value.strip()
        elif r.target_type == "creative_preset":
            if r.text_value and r.action in ("approve", "prefer", "override_style"):
                pref_presets[cp] = r.text_value.strip()
            if r.numeric_value is not None and 0.0 <= float(r.numeric_value) <= 1.5:
                explicit_intensity[cp] = round(float(r.numeric_value), 3)
        elif r.target_type == "vfx":
            if r.action in ("approve", "prefer"):
                vfx_pos_by_prof[cp] += 1
            elif r.action in ("reject", "dislike"):
                vfx_neg_by_prof[cp] += 1

    effect_intensity_overrides: dict[str, float] = dict(explicit_intensity)
    for cp in set(vfx_pos_by_prof.keys()) | set(vfx_neg_by_prof.keys()):
        if cp in effect_intensity_overrides:
            continue
        tot = vfx_pos_by_prof[cp] + vfx_neg_by_prof[cp]
        if tot >= 3:
            ratio = vfx_pos_by_prof[cp] / tot
            effect_intensity_overrides[cp] = round(max(0.25, min(1.40, 0.40 + ratio * 0.90)), 3)

    # 4) Cold-start interpretable modality weight multipliers from positive vs negative feature means
    pos_feats: defaultdict[str, list[float]] = defaultdict(list)
    neg_feats: defaultdict[str, list[float]] = defaultdict(list)
    for r in records:
        if r.target_type not in ("highlight", "clip", "human_review") or not r.feature_vector:
            continue
        bucket = pos_feats if r.action in _POSITIVE_ACTIONS else (neg_feats if r.action in _NEGATIVE_ACTIONS else None)
        if bucket is None:
            continue
        for k in _MODALITY_KEYS:
            if k in r.feature_vector:
                bucket[k].append(float(r.feature_vector[k]))

    weight_mults: dict[str, float] = {}
    for k in _MODALITY_KEYS:
        if len(pos_feats[k]) >= 2 and len(neg_feats[k]) >= 2:
            diff = (sum(pos_feats[k]) / len(pos_feats[k])) - (sum(neg_feats[k]) / len(neg_feats[k]))
            weight_mults[k] = round(max(0.65, min(1.45, 1.0 + diff * 0.85)), 3)

    # 5) Train & evaluate lightweight highlight preference model on held-out examples
    model_eval = train_preference_model(records, min_samples=min_model_samples)
    notes.append(model_eval.activation_reason)

    return PersonalEditingProfile(
        profile_id=safe_id,
        display_name=display_name,
        created_at=created_at,
        updated_at=now_iso,
        total_feedback_events=len(records),
        pacing_duration_multiplier=pacing_mult,
        bridge_gap_multiplier=bridge_mult,
        prefer_immersion=prefer_immersion,
        sfx_frequency_multiplier=sfx_freq_mult,
        sfx_cooldown_delta_seconds=sfx_cd_delta,
        preferred_sfx_ids=preferred_sfx_ids,
        blocked_sfx_ids=blocked_sfx_ids,
        tone_weight_deltas=tone_weight_deltas,
        preferred_subtitle_styles=pref_subs,
        preferred_creative_presets=pref_presets,
        effect_intensity_overrides=effect_intensity_overrides,
        feature_weight_multipliers=weight_mults,
        preference_model=model_eval,
        notes=notes,
    )


def apply_personal_profile_to_editing_profile(
    base_profile: EditingProfile,
    personal: PersonalEditingProfile,
) -> EditingProfile:
    """Return a non-destructive copy of `base_profile` adapted with learned user preferences."""
    # Pacing adaptation
    new_min_shot = round(
        max(0.8, min(60.0, base_profile.min_shot_duration_seconds * personal.pacing_duration_multiplier)),
        2,
    )
    new_bridge = round(
        max(0.5, min(30.0, base_profile.bridge_gap_seconds * personal.bridge_gap_multiplier)),
        2,
    )
    new_max_cuts = round(
        max(1.0, min(40.0, base_profile.max_cuts_per_minute / max(0.6, personal.pacing_duration_multiplier))),
        2,
    )

    # Modality weights adaptation
    w_updates: dict[str, float] = {}
    for key in _MODALITY_KEYS:
        if key in personal.feature_weight_multipliers:
            orig_val = float(getattr(base_profile.weights, key))
            w_updates[key] = round(max(0.0, min(2.0, orig_val * personal.feature_weight_multipliers[key])), 4)
    new_weights = base_profile.weights.model_copy(update=w_updates) if w_updates else base_profile.weights

    # Creative SFX taste adaptation
    ct = base_profile.creative_taste
    new_max_sfx = round(max(0.0, min(12.0, ct.max_sfx_per_minute * personal.sfx_frequency_multiplier)), 2)
    new_cd = round(max(2.0, min(90.0, ct.sfx_cooldown_seconds + personal.sfx_cooldown_delta_seconds)), 2)
    new_taste = ct.model_copy(
        update={
            "max_sfx_per_minute": new_max_sfx,
            "sfx_cooldown_seconds": new_cd,
        }
    )

    return base_profile.model_copy(
        update={
            "min_shot_duration_seconds": new_min_shot,
            "bridge_gap_seconds": new_bridge,
            "max_cuts_per_minute": new_max_cuts,
            "weights": new_weights,
            "creative_taste": new_taste,
        }
    )


def get_personalized_style_defaults(
    content_profile: str,
    personal: PersonalEditingProfile | None,
) -> dict[str, object]:
    """Return learned subtitle style, creative preset, and intensity overrides for a content profile."""
    if personal is None:
        return {"subtitle_style": None, "creative_preset": None, "intensity_scale": None}
    return {
        "subtitle_style": personal.preferred_subtitle_styles.get(content_profile),
        "creative_preset": personal.preferred_creative_presets.get(content_profile),
        "intensity_scale": personal.effect_intensity_overrides.get(content_profile),
    }


def filter_and_score_sfx_with_preferences(
    asset_id: str,
    emotional_tone: str,
    base_score: float,
    personal: PersonalEditingProfile | None,
) -> tuple[bool, float, str]:
    """Honor user-blocked SFX, favorite boosts, and learned tone preferences during Phase 9 selection."""
    if personal is None:
        return True, base_score, ""
    if asset_id in personal.blocked_sfx_ids:
        return False, 0.0, f"Blocked by personal profile '{personal.profile_id}'."

    adj = float(base_score)
    reasons: list[str] = []
    if asset_id in personal.preferred_sfx_ids:
        adj += 0.15
        reasons.append("favorite +0.15")
    tone_delta = personal.tone_weight_deltas.get((emotional_tone or "").lower(), 0.0)
    if abs(tone_delta) >= 0.01:
        adj += tone_delta
        reasons.append(f"tone {tone_delta:+.2f}")
    adj = round(max(0.0, min(1.5, adj)), 4)
    return True, adj, (", ".join(reasons) if reasons else "")


def top_feature_drivers(personal: PersonalEditingProfile) -> tuple[list[str], list[str]]:
    """Return human-readable top positive & negative learned highlight drivers for explainability."""
    model = personal.preference_model
    if model is not None and model.feature_weights:
        items = [(k, v) for k, v in model.feature_weights.items() if k in FEATURE_NAMES]
        pos = [f"{k} ({v:+.2f})" for k, v in sorted(items, key=lambda kv: -kv[1])[:3] if v > 0.05]
        neg = [f"{k} ({v:+.2f})" for k, v in sorted(items, key=lambda kv: kv[1])[:3] if v < -0.05]
        return pos, neg
    if personal.feature_weight_multipliers:
        items = list(personal.feature_weight_multipliers.items())
        pos = [f"{k} ({v:.2f}x)" for k, v in sorted(items, key=lambda kv: -kv[1])[:3] if v > 1.03]
        neg = [f"{k} ({v:.2f}x)" for k, v in sorted(items, key=lambda kv: kv[1])[:3] if v < 0.97]
        return pos, neg
    return [], []
