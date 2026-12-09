"""Deterministic offline Story Director and validated LLM editorial plan integrator."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

from agents.story_director.chunker import build_story_chunks
from schemas.phase5 import CandidateHighlight, EditingProfile, MultimodalFusionManifest
from schemas.phase6 import (
    EditorialBeatRole,
    EditorialDecisionType,
    EditorialPlanManifest,
    EditorialSegmentDecision,
    StoryChunkSummary,
)

_VALID_DECISIONS: set[str] = {"keep", "shorten", "remove", "review"}
_VALID_ROLES: set[str] = {
    "hook",
    "setup",
    "action",
    "payoff",
    "transition",
    "explanation",
    "climax",
    "outro",
    "downtime",
    "filler",
}


def _infer_beat_role(
    cand: CandidateHighlight,
    profile: EditingProfile,
    is_first: bool,
    is_last: bool,
    is_top_rank: bool,
) -> EditorialBeatRole:
    if profile.name == "tutorial":
        return "explanation"
    if is_top_rank and profile.pacing_style in ("shorts", "fast"):
        return "hook"
    if is_top_rank:
        return "climax"
    if is_first:
        return "setup"
    if is_last:
        return "outro"
    if cand.breakdown.vocal_excitement >= 0.65:
        return "payoff"
    return "action"


def _shorten_around_core(
    cand: CandidateHighlight,
    profile: EditingProfile,
    target_len: float,
) -> tuple[float, float]:
    """Tighten a candidate smoothly around its core action/payoff center without micro-cutting."""
    desired = max(profile.min_shot_duration_seconds, min(cand.duration_seconds, target_len))
    core_mid = 0.5 * (cand.core_start_seconds + cand.core_end_seconds)
    new_start = max(cand.start_seconds, core_mid - 0.5 * desired)
    new_end = min(cand.end_seconds, new_start + desired)
    if (new_end - new_start) < desired:
        new_start = max(cand.start_seconds, new_end - desired)
    return round(new_start, 3), round(new_end, 3)


def _finalize_plan_metrics(
    decisions: list[EditorialSegmentDecision],
    fusion: MultimodalFusionManifest,
    profile: EditingProfile,
    chunks: list[StoryChunkSummary],
    director_mode: str,
    llm_provider: str | None,
    llm_model: str | None,
    narrative_summary: str,
    target_duration_seconds: float | None,
    user_instruction: str,
    elapsed_seconds: float,
    warnings: list[str],
) -> EditorialPlanManifest:
    """Assign sequential IDs, target ordering, cut-density validation, and summary stats."""
    ordered = sorted(decisions, key=lambda d: (d.original_start_seconds, d.original_end_seconds))

    # Enforce pacing cut-density budget: if estimated cuts/min exceeds profile ceiling on kept clips,
    # flag warning (and in Phase 7 timeline mapper, bridge closest clips automatically).
    active_clips = [d for d in ordered if d.decision in ("keep", "shorten")]
    planned_dur = round(sum(d.planned_duration_seconds for d in active_clips), 3)
    cuts = max(0, len(active_clips) - 1)
    cuts_per_min = round((cuts / (planned_dur / 60.0)), 2) if planned_dur > 1.0 else 0.0
    within_budget = cuts_per_min <= profile.max_cuts_per_minute + 1e-6

    if not within_budget:
        warnings.append(
            f"Estimated cut density ({cuts_per_min:.1f} cuts/min) exceeds profile limit "
            f"({profile.max_cuts_per_minute:.1f} cuts/min); Phase 7 rough-cutter should bridge minor gaps."
        )

    finalized: list[EditorialSegmentDecision] = []
    out_order = 0
    for idx, dec in enumerate(ordered, start=1):
        if dec.decision in ("keep", "shorten"):
            out_order += 1
            t_ord = out_order
        else:
            t_ord = 0
        finalized.append(
            dec.model_copy(update={"decision_id": f"D{idx:04d}", "target_order": t_ord})
        )

    src_dur = max(fusion.duration_seconds, 0.001)
    return EditorialPlanManifest(
        media_id=fusion.media_id,
        created_at=datetime.now(timezone.utc).isoformat(),
        source_path=fusion.source_path,
        working_video_path=fusion.working_video_path,
        profile_name=profile.name,
        pacing_style=profile.pacing_style,
        director_mode=director_mode,  # type: ignore[arg-type]
        llm_provider=llm_provider,
        llm_model=llm_model,
        user_instruction=user_instruction,
        source_duration_seconds=fusion.duration_seconds,
        target_duration_seconds=target_duration_seconds,
        planned_output_duration_seconds=planned_dur,
        compression_ratio=round(min(1.0, planned_dur / src_dur), 4),
        narrative_summary=narrative_summary,
        chunk_summaries=chunks,
        decisions=finalized,
        kept_count=sum(1 for d in finalized if d.decision == "keep"),
        shortened_count=sum(1 for d in finalized if d.decision == "shorten"),
        removed_count=sum(1 for d in finalized if d.decision == "remove"),
        review_count=sum(1 for d in finalized if d.decision == "review"),
        estimated_cuts_per_minute=cuts_per_min,
        pacing_within_budget=within_budget,
        elapsed_seconds=round(elapsed_seconds, 3),
        cache_dir=fusion.cache_dir,
        cache_hit=False,
        warnings=warnings,
    )


def build_offline_editorial_plan(
    fusion: MultimodalFusionManifest,
    profile: EditingProfile,
    target_duration_seconds: float | None = None,
    user_instruction: str = "",
    chunk_minutes: float = 10.0,
    review_confidence_threshold: float = 0.52,
) -> EditorialPlanManifest:
    """Deterministic, zero-API-key Story Director respecting immersion, profiles, and target duration."""
    t0 = time.perf_counter()
    warnings: list[str] = []
    chunks = build_story_chunks(fusion, chunk_minutes=chunk_minutes)

    chrono_cands = sorted(fusion.candidates, key=lambda c: c.start_seconds)
    top_rank_id = fusion.candidates[0].candidate_id if fusion.candidates else ""

    # Determine which candidates fit if `target_duration_seconds` is requested.
    # Always prioritize protected `do_not_fragment` arcs first, then highest-ranked candidates.
    selected_ids: set[str] = set()
    shortened_bounds: dict[str, tuple[float, float]] = {}

    if target_duration_seconds is not None and target_duration_seconds > 0:
        budget = float(target_duration_seconds)
        used = 0.0
        priority_order = sorted(
            fusion.candidates,
            key=lambda c: (not (c.do_not_fragment and profile.preserve_do_not_fragment), -c.score, c.start_seconds),
        )
        for cand in priority_order:
            dur = cand.duration_seconds
            if used + dur <= budget + 0.5:
                selected_ids.add(cand.candidate_id)
                used += dur
            elif not cand.do_not_fragment and (budget - used) >= profile.min_shot_duration_seconds:
                remaining = budget - used
                s_new, e_new = _shorten_around_core(cand, profile, remaining)
                selected_ids.add(cand.candidate_id)
                shortened_bounds[cand.candidate_id] = (s_new, e_new)
                used += (e_new - s_new)
            elif cand.do_not_fragment and profile.preserve_do_not_fragment and used == 0.0:
                # Never leave an empty output if the top protected arc exceeds target duration
                selected_ids.add(cand.candidate_id)
                used += dur
                warnings.append(
                    f"Protected arc {cand.candidate_id} ({dur:.1f}s) exceeds target duration "
                    f"({budget:.1f}s); preserved uncut to respect do_not_fragment."
                )
    else:
        selected_ids = {c.candidate_id for c in fusion.candidates}

    decisions: list[EditorialSegmentDecision] = []

    # 1. Decide on every Phase 5 candidate highlight
    for idx, cand in enumerate(chrono_cands):
        beat_role = _infer_beat_role(
            cand=cand,
            profile=profile,
            is_first=(idx == 0),
            is_last=(idx == len(chrono_cands) - 1),
            is_top_rank=(cand.candidate_id == top_rank_id),
        )
        if cand.candidate_id in shortened_bounds:
            s_new, e_new = shortened_bounds[cand.candidate_id]
            decisions.append(
                EditorialSegmentDecision(
                    decision_id="",
                    source_ref_id=cand.candidate_id,
                    decision="shorten",
                    beat_role=beat_role,
                    start_seconds=s_new,
                    end_seconds=e_new,
                    original_start_seconds=cand.start_seconds,
                    original_end_seconds=cand.end_seconds,
                    priority_score=cand.score,
                    confidence=cand.confidence,
                    do_not_fragment=cand.do_not_fragment,
                    reason=(
                        f"Shortened from {cand.duration_seconds:.1f}s to {e_new - s_new:.1f}s "
                        f"around core peak to meet target duration ({cand.explanation})."
                    ),
                    transcript_excerpt=cand.transcript_excerpt,
                )
            )
        elif cand.candidate_id in selected_ids:
            if (
                cand.confidence < review_confidence_threshold
                and not cand.do_not_fragment
                and profile.name != "tutorial"
            ):
                decisions.append(
                    EditorialSegmentDecision(
                        decision_id="",
                        source_ref_id=cand.candidate_id,
                        decision="review",
                        beat_role=beat_role,
                        start_seconds=cand.start_seconds,
                        end_seconds=cand.end_seconds,
                        original_start_seconds=cand.start_seconds,
                        original_end_seconds=cand.end_seconds,
                        priority_score=cand.score,
                        confidence=cand.confidence,
                        do_not_fragment=cand.do_not_fragment,
                        reason=(
                            f"Low confidence ({cand.confidence:.2f} < {review_confidence_threshold:.2f}); "
                            f"flagged for user review ({cand.explanation})."
                        ),
                        transcript_excerpt=cand.transcript_excerpt,
                    )
                )
            else:
                decisions.append(
                    EditorialSegmentDecision(
                        decision_id="",
                        source_ref_id=cand.candidate_id,
                        decision="keep",
                        beat_role=beat_role,
                        start_seconds=cand.start_seconds,
                        end_seconds=cand.end_seconds,
                        original_start_seconds=cand.start_seconds,
                        original_end_seconds=cand.end_seconds,
                        priority_score=cand.score,
                        confidence=cand.confidence,
                        do_not_fragment=cand.do_not_fragment,
                        reason=f"Selected under '{profile.name}' profile: {cand.explanation}.",
                        transcript_excerpt=cand.transcript_excerpt,
                    )
                )
        else:
            decisions.append(
                EditorialSegmentDecision(
                    decision_id="",
                    source_ref_id=cand.candidate_id,
                    decision="remove",
                    beat_role="filler",
                    start_seconds=cand.start_seconds,
                    end_seconds=cand.end_seconds,
                    original_start_seconds=cand.start_seconds,
                    original_end_seconds=cand.end_seconds,
                    priority_score=cand.score,
                    confidence=cand.confidence,
                    do_not_fragment=cand.do_not_fragment,
                    reason=(
                        f"Omitted to stay within {target_duration_seconds:.1f}s target duration "
                        f"(lower priority rank #{cand.rank}, score={cand.score:.2f})."
                    ),
                    transcript_excerpt=cand.transcript_excerpt,
                )
            )

    # 2. Explicitly record trim zones (loading screens / idle menus) not already inside kept shots
    kept_ranges = [(d.start_seconds, d.end_seconds) for d in decisions if d.decision in ("keep", "shorten")]
    for trim in fusion.trim_candidates:
        fully_inside_kept = any(
            ks <= trim.start_seconds + 0.5 and ke >= trim.end_seconds - 0.5
            for ks, ke in kept_ranges
        )
        if fully_inside_kept and profile.pacing_style == "immersive":
            # In immersive mode, flag long loading screens inside continuous arcs as `review`
            decisions.append(
                EditorialSegmentDecision(
                    decision_id="",
                    source_ref_id=trim.trim_id,
                    decision="review",
                    beat_role="downtime",
                    start_seconds=trim.start_seconds,
                    end_seconds=trim.end_seconds,
                    original_start_seconds=trim.start_seconds,
                    original_end_seconds=trim.end_seconds,
                    priority_score=0.05,
                    confidence=trim.confidence,
                    do_not_fragment=False,
                    reason=f"Downtime inside immersive arc (optional trim): {trim.reason}",
                )
            )
        elif not fully_inside_kept:
            decisions.append(
                EditorialSegmentDecision(
                    decision_id="",
                    source_ref_id=trim.trim_id,
                    decision="remove",
                    beat_role="downtime",
                    start_seconds=trim.start_seconds,
                    end_seconds=trim.end_seconds,
                    original_start_seconds=trim.start_seconds,
                    original_end_seconds=trim.end_seconds,
                    priority_score=0.05,
                    confidence=trim.confidence,
                    do_not_fragment=False,
                    reason=f"Removed downtime: {trim.reason}",
                )
            )

    narrative_summary = (
        f"Deterministic '{profile.display_name or profile.name}' ({profile.pacing_style}) plan across "
        f"{len(chunks)} chunk(s): retained {sum(1 for d in decisions if d.decision in ('keep', 'shorten'))} "
        f"segment(s) and flagged {sum(1 for d in decisions if d.decision == 'remove')} removal(s)."
    )
    return _finalize_plan_metrics(
        decisions=decisions,
        fusion=fusion,
        profile=profile,
        chunks=chunks,
        director_mode="offline_deterministic",
        llm_provider=None,
        llm_model=None,
        narrative_summary=narrative_summary,
        target_duration_seconds=target_duration_seconds,
        user_instruction=user_instruction,
        elapsed_seconds=time.perf_counter() - t0,
        warnings=warnings,
    )


def apply_llm_editorial_response(
    offline_plan: EditorialPlanManifest,
    llm_payload: dict[str, Any],
    fusion: MultimodalFusionManifest,
    profile: EditingProfile,
    provider_name: str,
    model_name: str,
    target_duration_seconds: float | None = None,
    user_instruction: str = "",
    elapsed_seconds: float = 0.0,
) -> EditorialPlanManifest:
    """Validate LLM indexed decisions strictly against real Phase 5 IDs (never trusts raw timestamps)."""
    warnings = list(offline_plan.warnings)
    raw_decisions = llm_payload.get("decisions")
    if not isinstance(raw_decisions, list) or not raw_decisions:
        warnings.append("LLM response contained no valid `decisions` list; keeping offline plan.")
        return offline_plan.model_copy(update={"warnings": warnings})

    cand_by_id = {c.candidate_id: c for c in fusion.candidates}
    trim_by_id = {t.trim_id: t for t in fusion.trim_candidates}
    offline_by_ref = {d.source_ref_id: d for d in offline_plan.decisions}

    llm_overrides: dict[str, EditorialSegmentDecision] = {}
    ignored_ids: list[str] = []

    for entry in raw_decisions:
        if not isinstance(entry, dict):
            continue
        ref_id = str(entry.get("source_ref_id") or "").strip()
        dec_str = str(entry.get("decision") or "").strip().lower()
        role_str = str(entry.get("beat_role") or "action").strip().lower()
        reason = str(entry.get("reason") or "").strip()

        if ref_id not in cand_by_id and ref_id not in trim_by_id:
            ignored_ids.append(ref_id or "<empty>")
            continue
        if dec_str not in _VALID_DECISIONS:
            continue
        decision_val: EditorialDecisionType = dec_str  # type: ignore[assignment]
        beat_role: EditorialBeatRole = (
            role_str if role_str in _VALID_ROLES else "action"  # type: ignore[assignment]
        )

        if ref_id in cand_by_id:
            cand = cand_by_id[ref_id]
            start_s, end_s = cand.start_seconds, cand.end_seconds
            # Protect do_not_fragment arcs against accidental fragmentation unless user asked
            if (
                cand.do_not_fragment
                and profile.preserve_do_not_fragment
                and decision_val == "shorten"
                and not user_instruction.strip()
            ):
                decision_val = "keep"
                reason = f"{reason} (kept uncut to respect do_not_fragment)".strip()
            elif decision_val == "shorten":
                try:
                    ratio = float(entry.get("shorten_ratio", 0.65))
                except (TypeError, ValueError):
                    ratio = 0.65
                ratio = max(0.3, min(0.9, ratio))
                start_s, end_s = _shorten_around_core(cand, profile, cand.duration_seconds * ratio)

            llm_overrides[ref_id] = EditorialSegmentDecision(
                decision_id="",
                source_ref_id=ref_id,
                decision=decision_val,
                beat_role=beat_role,
                start_seconds=start_s,
                end_seconds=end_s,
                original_start_seconds=cand.start_seconds,
                original_end_seconds=cand.end_seconds,
                priority_score=cand.score,
                confidence=cand.confidence,
                do_not_fragment=cand.do_not_fragment,
                reason=reason or f"LLM ({provider_name}) editorial decision.",
                transcript_excerpt=cand.transcript_excerpt,
            )
        else:
            trim = trim_by_id[ref_id]
            llm_overrides[ref_id] = EditorialSegmentDecision(
                decision_id="",
                source_ref_id=ref_id,
                decision=decision_val,
                beat_role="downtime" if decision_val == "remove" else beat_role,
                start_seconds=trim.start_seconds,
                end_seconds=trim.end_seconds,
                original_start_seconds=trim.start_seconds,
                original_end_seconds=trim.end_seconds,
                priority_score=0.05,
                confidence=trim.confidence,
                do_not_fragment=False,
                reason=reason or trim.reason,
            )

    if ignored_ids:
        warnings.append(
            f"Ignored {len(ignored_ids)} hallucinated/unknown LLM reference ID(s): {ignored_ids[:5]}"
        )

    if not llm_overrides:
        warnings.append("No valid LLM decisions matched source IDs; keeping offline plan.")
        return offline_plan.model_copy(update={"warnings": warnings})

    # Merge validated LLM decisions with any untouched offline decisions so full timeline coverage holds
    merged_decisions = [
        llm_overrides.get(ref_id, base_dec) for ref_id, base_dec in offline_by_ref.items()
    ]
    for ref_id, llm_dec in llm_overrides.items():
        if ref_id not in offline_by_ref:
            merged_decisions.append(llm_dec)

    narrative = str(llm_payload.get("narrative_summary") or "").strip() or offline_plan.narrative_summary
    return _finalize_plan_metrics(
        decisions=merged_decisions,
        fusion=fusion,
        profile=profile,
        chunks=offline_plan.chunk_summaries,
        director_mode="llm_assisted",
        llm_provider=provider_name,
        llm_model=model_name,
        narrative_summary=narrative,
        target_duration_seconds=target_duration_seconds,
        user_instruction=user_instruction,
        elapsed_seconds=elapsed_seconds,
        warnings=warnings,
    )
