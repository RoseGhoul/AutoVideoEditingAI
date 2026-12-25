"""Phase 5 Multimodal Feature Fusion & Ranked Candidate Highlight Generator."""

from __future__ import annotations

import logging
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from agents.audio_analyst.pipeline import analyze_audio_intelligence
from agents.transcript_analyst.pipeline import transcribe_media
from agents.visual_analyst.pipeline import analyze_visual_intelligence
from core.config import AppConfig
from core.profile_loader import load_editing_profile
from preprocessing.pipeline import ingest_media
from schemas.phase1 import MediaAssetManifest
from schemas.phase2 import TranscriptManifest
from schemas.phase3 import AudioIntelligenceManifest
from schemas.phase4 import VisualIntelligenceManifest
from schemas.phase5 import (
    CandidateHighlight,
    EditingProfile,
    ModalityKind,
    ModalityScoreBreakdown,
    MultimodalFusionManifest,
    TrimCandidate,
    UnifiedTimelineEvent,
)

logger = logging.getLogger("ave.core.fusion")

_REACTION_CUE_RE = re.compile(
    r"\b(oh my god|omg|no way|what|bro|clutch|nice|let'?s go|wait|holy|insane|dead|killed|"
    r"boss|win|won|victory|died|scared|run|behind|watch out|haha|lmao|lol|crazy)\b|[!?]{1,}",
    re.IGNORECASE,
)
_TUTORIAL_CUE_RE = re.compile(
    r"\b(first|next|then|step|install|run|command|click|open|configure|important|make sure|"
    r"note that|example|because|how to|tutorial|guide|finally|result|output)\b",
    re.IGNORECASE,
)


def _clamp01(val: float) -> float:
    return round(max(0.0, min(1.0, val)), 4)


def _score_transcript_text(text: str, profile_name: str) -> float:
    cleaned = (text or "").strip()
    if not cleaned:
        return 0.0
    words = cleaned.split()
    density = min(1.0, len(words) / 14.0)
    reaction_hits = len(_REACTION_CUE_RE.findall(cleaned))
    tutorial_hits = len(_TUTORIAL_CUE_RE.findall(cleaned))

    if profile_name == "tutorial":
        cue_boost = min(0.55, 0.22 * tutorial_hits + 0.08 * reaction_hits)
        return _clamp01(0.45 * density + cue_boost)
    cue_boost = min(0.55, 0.20 * reaction_hits + 0.06 * tutorial_hits)
    return _clamp01(0.40 * density + cue_boost)


def build_unified_events(
    transcript_manifest: TranscriptManifest | None,
    audio_manifest: AudioIntelligenceManifest | None,
    visual_manifest: VisualIntelligenceManifest | None,
    profile_name: str = "gameplay",
) -> list[UnifiedTimelineEvent]:
    """Synchronize Phase 2, 3, and 4 events into one unified source-timeline event list."""
    raw: list[UnifiedTimelineEvent] = []

    if transcript_manifest is not None:
        for seg in transcript_manifest.merged_segments:
            imp = _score_transcript_text(seg.text, profile_name)
            raw.append(
                UnifiedTimelineEvent(
                    unified_id="",
                    modality="transcript",
                    source_event_id=seg.segment_id or "S0000",
                    event_type="dialogue_segment",
                    start_seconds=seg.start,
                    end_seconds=seg.end,
                    peak_seconds=round(0.5 * (seg.start + seg.end), 4),
                    intensity=imp,
                    confidence=_clamp01(1.0 - seg.no_speech_prob),
                    do_not_fragment=(profile_name == "tutorial" and imp >= 0.55),
                    speaker_label=seg.speaker_label,
                    summary=seg.text[:120],
                )
            )

    if audio_manifest is not None:
        for ev in audio_manifest.merged_events:
            is_protected_audio = (
                ev.event_type == "group_reaction"
                or (ev.event_type == "scream" and ev.confidence >= 0.75)
                or (ev.event_type == "whisper_tension" and profile_name == "immersive_gameplay")
            )
            raw.append(
                UnifiedTimelineEvent(
                    unified_id="",
                    modality="audio",
                    source_event_id=ev.event_id or "AE0000",
                    event_type=ev.event_type,
                    start_seconds=ev.start_seconds,
                    end_seconds=ev.end_seconds,
                    peak_seconds=ev.peak_seconds,
                    intensity=ev.intensity,
                    confidence=ev.confidence,
                    do_not_fragment=is_protected_audio,
                    speaker_label=ev.speaker_label,
                    summary=ev.reason[:120],
                )
            )

    if visual_manifest is not None:
        for ev in visual_manifest.events:
            is_protected_vis = ev.do_not_fragment and (
                ev.event_type != "visual_action_burst" or ev.intensity >= 0.70
            )
            raw.append(
                UnifiedTimelineEvent(
                    unified_id="",
                    modality="visual",
                    source_event_id=ev.event_id or "VE0000",
                    event_type=ev.event_type,
                    start_seconds=ev.start_seconds,
                    end_seconds=ev.end_seconds,
                    peak_seconds=ev.peak_seconds,
                    intensity=ev.intensity,
                    confidence=ev.confidence,
                    do_not_fragment=is_protected_vis,
                    summary=(ev.ocr_text or ev.reason)[:120],
                )
            )

    raw.sort(key=lambda e: (e.start_seconds, -e.intensity))
    return [
        ev.model_copy(update={"unified_id": f"U{idx:04d}"})
        for idx, ev in enumerate(raw, start=1)
    ]


def _snap_boundaries_to_context(
    start_s: float,
    end_s: float,
    duration_seconds: float,
    profile: EditingProfile,
    transcript_manifest: TranscriptManifest | None,
    visual_manifest: VisualIntelligenceManifest | None,
) -> tuple[float, float]:
    """Expand setup/payoff padding while avoiding mid-sentence cuts and snapping to scene cuts."""
    exp_start = max(0.0, start_s - profile.setup_pad_seconds)
    exp_end = min(duration_seconds, end_s + profile.payoff_pad_seconds)

    # Avoid mid-sentence cuts while capping expansion on very long run-on segments
    max_snap = 4.0 if profile.pacing_style != "immersive" else 8.0
    if transcript_manifest is not None:
        for seg in transcript_manifest.merged_segments:
            if seg.start < exp_start < seg.end and (exp_start - seg.start) <= max_snap:
                exp_start = max(0.0, seg.start - 0.15)
            if seg.start < exp_end < seg.end and (seg.end - exp_end) <= max_snap:
                exp_end = min(duration_seconds, seg.end + 0.15)

    # Gently snap boundaries to nearby hard scene cuts within ±1.0s for crisp visual rhythm
    if visual_manifest is not None:
        cut_times = [pt.time_seconds for pt in visual_manifest.timeline if pt.is_scene_cut]
        for ct in cut_times:
            if abs(ct - exp_start) <= 1.0 and ct <= start_s:
                exp_start = ct
                break
        for ct in cut_times:
            if abs(ct - exp_end) <= 1.0 and ct >= end_s:
                exp_end = ct
                break

    return round(max(0.0, exp_start), 3), round(min(duration_seconds, exp_end), 3)


def fuse_multimodal_signals(
    media_id: str,
    source_path: str,
    working_video_path: str,
    duration_seconds: float,
    cache_dir: str,
    profile: EditingProfile,
    transcript_manifest: TranscriptManifest | None = None,
    audio_manifest: AudioIntelligenceManifest | None = None,
    visual_manifest: VisualIntelligenceManifest | None = None,
    grid_step_seconds: float = 0.5,
) -> MultimodalFusionManifest:
    """Fuse available modality manifests into ranked, context-expanded candidate highlights."""
    t0 = time.perf_counter()
    warnings: list[str] = []

    modalities_available: list[ModalityKind] = []
    if transcript_manifest is not None:
        modalities_available.append("transcript")
    if audio_manifest is not None:
        modalities_available.append("audio")
    if visual_manifest is not None:
        modalities_available.append("visual")

    if not modalities_available:
        warnings.append("No perception manifests supplied; returning empty fusion manifest.")

    unified_events = build_unified_events(
        transcript_manifest=transcript_manifest,
        audio_manifest=audio_manifest,
        visual_manifest=visual_manifest,
        profile_name=profile.name,
    )

    n_bins = max(1, int(math.ceil(max(duration_seconds, grid_step_seconds) / grid_step_seconds)))
    vocal_grid = np.zeros(n_bins, dtype=np.float64)
    game_grid = np.zeros(n_bins, dtype=np.float64)
    tx_grid = np.zeros(n_bins, dtype=np.float64)
    vis_grid = np.zeros(n_bins, dtype=np.float64)
    hud_grid = np.zeros(n_bins, dtype=np.float64)
    downtime_grid = np.zeros(n_bins, dtype=np.float64)
    protected_mask = np.zeros(n_bins, dtype=bool)

    def _fill_range(arr: np.ndarray, s: float, e: float, val: float) -> None:
        i0 = max(0, min(n_bins - 1, int(math.floor(s / grid_step_seconds))))
        i1 = max(i0 + 1, min(n_bins, int(math.ceil(max(e, s + grid_step_seconds) / grid_step_seconds))))
        arr[i0:i1] = np.maximum(arr[i0:i1], val)

    # 1. Populate dense timelines from Phase 3 & Phase 4
    if audio_manifest is not None:
        for pt in audio_manifest.combined_intensity_timeline:
            idx = max(0, min(n_bins - 1, int(round(pt.time_seconds / grid_step_seconds))))
            vocal_grid[idx] = max(vocal_grid[idx], pt.voice_intensity)
            game_grid[idx] = max(game_grid[idx], pt.game_intensity)

    if visual_manifest is not None:
        for pt in visual_manifest.timeline:
            idx = max(0, min(n_bins - 1, int(round(pt.time_seconds / grid_step_seconds))))
            vis_grid[idx] = max(vis_grid[idx], pt.visual_activity)
            hud_grid[idx] = max(hud_grid[idx], min(1.0, pt.hud_change_score * 3.0))
            if pt.is_letterboxed:
                vis_grid[idx] = max(vis_grid[idx], 0.65)
                if profile.preserve_do_not_fragment:
                    protected_mask[idx] = True

    # 2. Overlay discrete events onto the grid
    trim_candidates: list[TrimCandidate] = []
    for ev in unified_events:
        if ev.modality == "transcript":
            _fill_range(tx_grid, ev.start_seconds, ev.end_seconds, ev.intensity)
        elif ev.modality == "audio":
            if ev.event_type in ("game_impact", "game_action_burst"):
                _fill_range(game_grid, ev.start_seconds, ev.end_seconds, ev.intensity)
            else:
                _fill_range(vocal_grid, ev.start_seconds, ev.end_seconds, ev.intensity)
        elif ev.modality == "visual":
            if ev.event_type in ("loading_screen", "static_or_menu"):
                _fill_range(downtime_grid, ev.start_seconds, ev.end_seconds, 1.0)
                trim_candidates.append(
                    TrimCandidate(
                        trim_id=f"T{len(trim_candidates) + 1:04d}",
                        start_seconds=ev.start_seconds,
                        end_seconds=ev.end_seconds,
                        reason=f"Visual {ev.event_type}: {ev.summary}",
                        confidence=ev.confidence,
                    )
                )
            elif ev.event_type in ("hud_change", "ocr_keyword_hit", "tutorial_text_screen"):
                _fill_range(hud_grid, ev.start_seconds, ev.end_seconds, ev.intensity)
            elif ev.event_type in ("visual_action_burst", "cinematic_cutscene"):
                _fill_range(vis_grid, ev.start_seconds, ev.end_seconds, ev.intensity)

        if ev.do_not_fragment and profile.preserve_do_not_fragment:
            i0 = max(0, min(n_bins - 1, int(math.floor(ev.start_seconds / grid_step_seconds))))
            i1 = max(i0 + 1, min(n_bins, int(math.ceil(ev.end_seconds / grid_step_seconds))))
            protected_mask[i0:i1] = True

    # 3. Cross-modal synergy (co-occurring or causally adjacent ±2.5s active modalities)
    synergy_radius = max(1, int(round(2.5 / grid_step_seconds)))
    synergy_grid = np.zeros(n_bins, dtype=np.float64)
    for i in range(n_bins):
        lo = max(0, i - synergy_radius)
        hi = min(n_bins, i + synergy_radius + 1)
        has_voice = float(np.max(vocal_grid[lo:hi])) >= 0.45
        has_game = float(np.max(game_grid[lo:hi])) >= 0.45
        has_tx = float(np.max(tx_grid[lo:hi])) >= 0.45
        has_vis = float(np.max(vis_grid[lo:hi])) >= 0.45 or float(np.max(hud_grid[lo:hi])) >= 0.50
        active_count = sum([has_voice, has_game, has_tx, has_vis])
        if active_count >= 3:
            synergy_grid[i] = 1.0
        elif active_count == 2:
            synergy_grid[i] = 0.60

    # 4. Normalize profile weights across the modalities actually present so single/dual-modality degrades gracefully
    w = profile.weights
    active_weight_sum = 0.0
    if "audio" in modalities_available:
        active_weight_sum += w.vocal_excitement + w.game_audio_intensity
    if "transcript" in modalities_available:
        active_weight_sum += w.transcript_importance
    if "visual" in modalities_available:
        active_weight_sum += w.visual_activity + w.hud_ocr_significance
    if len(modalities_available) >= 2:
        active_weight_sum += w.cross_modal_synergy
    norm_denom = max(active_weight_sum, 1e-6)

    raw_score_grid = (
        w.vocal_excitement * vocal_grid
        + w.game_audio_intensity * game_grid
        + w.transcript_importance * tx_grid
        + w.visual_activity * vis_grid
        + w.hud_ocr_significance * hud_grid
        + (w.cross_modal_synergy * synergy_grid if len(modalities_available) >= 2 else 0.0)
    ) / norm_denom

    # Penalize loading/static screens UNLESS active dialogue or vocal reaction is happening over them
    effective_downtime = downtime_grid * (1.0 - np.maximum(tx_grid, vocal_grid))
    score_grid = np.clip(raw_score_grid - 0.35 * effective_downtime, 0.0, 1.0)

    # 5. Seed candidate windows from threshold hits OR protected do_not_fragment arcs
    selected_bins = (score_grid >= profile.candidate_score_threshold) | protected_mask
    hit_indices = np.flatnonzero(selected_bins)

    raw_spans: list[tuple[float, float]] = []
    if hit_indices.size > 0:
        run_start = int(hit_indices[0])
        prev = run_start
        for idx in hit_indices[1:]:
            curr = int(idx)
            if curr <= prev + 1:
                prev = curr
            else:
                raw_spans.append((run_start * grid_step_seconds, min(duration_seconds, (prev + 1) * grid_step_seconds)))
                run_start = curr
                prev = curr
        raw_spans.append((run_start * grid_step_seconds, min(duration_seconds, (prev + 1) * grid_step_seconds)))

    # 6. Setup/payoff context expansion + overlap & immersion bridging
    expanded_spans: list[tuple[float, float, float, float]] = []
    for core_s, core_e in raw_spans:
        exp_s, exp_e = _snap_boundaries_to_context(
            core_s, core_e, duration_seconds, profile, transcript_manifest, visual_manifest
        )
        # Enforce profile minimum shot duration to avoid micro-cuts
        if (exp_e - exp_s) < profile.min_shot_duration_seconds:
            deficit = profile.min_shot_duration_seconds - (exp_e - exp_s)
            exp_s = max(0.0, exp_s - 0.5 * deficit)
            exp_e = min(duration_seconds, exp_e + 0.5 * deficit)
            if (exp_e - exp_s) < profile.min_shot_duration_seconds:
                exp_s = max(0.0, exp_e - profile.min_shot_duration_seconds)
                exp_e = min(duration_seconds, exp_s + profile.min_shot_duration_seconds)
        expanded_spans.append((round(exp_s, 3), round(exp_e, 3), round(core_s, 3), round(core_e, 3)))

    # Merge overlapping spans OR bridge nearby spans within `profile.bridge_gap_seconds`,
    # unless a confirmed low-excitement loading/static screen sits cleanly inside the gap.
    merged_spans: list[tuple[float, float, float, float]] = []
    for exp_s, exp_e, core_s, core_e in sorted(expanded_spans, key=lambda x: x[0]):
        if not merged_spans:
            merged_spans.append((exp_s, exp_e, core_s, core_e))
            continue
        prev_s, prev_e, prev_cs, prev_ce = merged_spans[-1]
        gap = exp_s - prev_e
        if gap <= 0.0:
            merged_spans[-1] = (prev_s, max(prev_e, exp_e), prev_cs, max(prev_ce, core_e))
        elif gap <= profile.bridge_gap_seconds + 1e-6:
            g0 = max(0, min(n_bins - 1, int(math.floor(prev_e / grid_step_seconds))))
            g1 = max(g0 + 1, min(n_bins, int(math.ceil(exp_s / grid_step_seconds))))
            has_dead_loading = (
                float(np.mean(downtime_grid[g0:g1])) >= 0.65
                and float(np.max(vocal_grid[g0:g1])) < 0.55
            )
            if has_dead_loading:
                merged_spans.append((exp_s, exp_e, core_s, core_e))
            else:
                merged_spans[-1] = (prev_s, max(prev_e, exp_e), prev_cs, max(prev_ce, core_e))
        else:
            merged_spans.append((exp_s, exp_e, core_s, core_e))

    # 7. Score, explain, and apply redundancy penalty to merged candidates
    prelim_candidates: list[CandidateHighlight] = []
    seen_signatures: dict[tuple[str, ...], int] = {}

    for exp_s, exp_e, core_s, core_e in merged_spans:
        i0 = max(0, min(n_bins - 1, int(math.floor(exp_s / grid_step_seconds))))
        i1 = max(i0 + 1, min(n_bins, int(math.ceil(exp_e / grid_step_seconds))))

        v_peak = float(np.max(vocal_grid[i0:i1]))
        g_peak = float(np.max(game_grid[i0:i1]))
        t_peak = float(np.max(tx_grid[i0:i1]))
        vis_peak = float(np.max(vis_grid[i0:i1]))
        hud_peak = float(np.max(hud_grid[i0:i1]))
        syn_peak = float(np.max(synergy_grid[i0:i1]))

        overlapping_events = [
            ev
            for ev in unified_events
            if ev.end_seconds > exp_s and ev.start_seconds < exp_e
            and ev.event_type not in ("loading_screen", "static_or_menu")
        ]
        is_protected = bool(np.any(protected_mask[i0:i1])) or any(
            ev.do_not_fragment for ev in overlapping_events
        )
        modalities_hit = sorted({ev.modality for ev in overlapping_events})
        if not modalities_hit:
            if vis_peak >= 0.35 or hud_peak >= 0.35:
                modalities_hit.append("visual")
            if v_peak >= 0.35 or g_peak >= 0.35:
                modalities_hit.append("audio")

        event_types_sig = tuple(sorted({ev.event_type for ev in overlapping_events})[:3])
        repeat_count = seen_signatures.get(event_types_sig, 0)
        seen_signatures[event_types_sig] = repeat_count + 1

        # Apply mild redundancy penalty only for repeated low-synergy, non-protected clips
        red_penalty = 0.0
        if repeat_count >= 1 and not is_protected and syn_peak < 0.5:
            red_penalty = _clamp01(min(0.45, repeat_count * 0.12) * profile.redundancy_penalty_weight * 3.0)

        # Blend peak + 75th percentile inside window so sustained arcs outscore single blips
        win_scores = score_grid[i0:i1]
        base_score = 0.55 * float(np.max(win_scores)) + 0.45 * float(np.percentile(win_scores, 75))
        if is_protected and profile.preserve_do_not_fragment:
            base_score = max(base_score, profile.candidate_score_threshold + 0.12)
        final_score = _clamp01(base_score - red_penalty)

        confs = [ev.confidence for ev in overlapping_events]
        conf = _clamp01(float(np.mean(confs)) if confs else (0.55 + 0.35 * final_score))

        # Transcript excerpt inside candidate window
        excerpt_parts: list[str] = []
        if transcript_manifest is not None:
            for seg in transcript_manifest.merged_segments:
                if seg.end > exp_s and seg.start < exp_e:
                    excerpt_parts.append(f"[{seg.speaker_label}] {seg.text}")
        excerpt = " ".join(excerpt_parts)[:240]

        reasons: list[str] = []
        if is_protected:
            reasons.append("protected continuous arc (do_not_fragment)")
        if v_peak >= 0.45:
            reasons.append(f"vocal excitement ({v_peak:.2f})")
        if g_peak >= 0.45:
            reasons.append(f"game audio intensity ({g_peak:.2f})")
        if t_peak >= 0.45:
            reasons.append(f"key dialogue/transcript ({t_peak:.2f})")
        if vis_peak >= 0.45:
            reasons.append(f"visual action/cutscene ({vis_peak:.2f})")
        if hud_peak >= 0.45:
            reasons.append(f"HUD/OCR event ({hud_peak:.2f})")
        if syn_peak >= 0.55:
            reasons.append("cross-modal setup/payoff synergy")
        if red_penalty > 0.0:
            reasons.append(f"redundancy penalty (-{red_penalty:.2f})")
        explanation = "; ".join(reasons) if reasons else "Above profile highlight threshold."

        prelim_candidates.append(
            CandidateHighlight(
                candidate_id="",
                rank=1,
                action="highlight" if final_score >= max(0.55, profile.candidate_score_threshold + 0.12) else "keep",
                start_seconds=exp_s,
                end_seconds=exp_e,
                core_start_seconds=core_s,
                core_end_seconds=core_e,
                score=final_score,
                confidence=conf,
                modalities_present=modalities_hit,  # type: ignore[arg-type]
                do_not_fragment=is_protected,
                mandatory_context=is_protected and profile.pacing_style == "immersive",
                breakdown=ModalityScoreBreakdown(
                    vocal_excitement=_clamp01(v_peak),
                    game_audio_intensity=_clamp01(g_peak),
                    transcript_importance=_clamp01(t_peak),
                    visual_activity=_clamp01(vis_peak),
                    hud_ocr_significance=_clamp01(hud_peak),
                    cross_modal_synergy=_clamp01(syn_peak),
                    redundancy_penalty=red_penalty,
                ),
                contributing_event_ids=[ev.unified_id for ev in overlapping_events[:12]],
                transcript_excerpt=excerpt,
                explanation=explanation,
            )
        )

    # Assign ranks by descending score, then assign stable H0001.. IDs in rank order
    prelim_candidates.sort(key=lambda c: (-c.score, c.start_seconds))
    ranked_candidates = [
        cand.model_copy(update={"rank": rank_idx, "candidate_id": f"H{rank_idx:04d}"})
        for rank_idx, cand in enumerate(prelim_candidates, start=1)
    ]

    keep_seconds = round(sum(c.duration_seconds for c in ranked_candidates), 3)
    keep_ratio = round(min(1.0, keep_seconds / duration_seconds), 4) if duration_seconds > 0 else 0.0
    elapsed = round(time.perf_counter() - t0, 3)

    return MultimodalFusionManifest(
        media_id=media_id,
        created_at=datetime.now(timezone.utc).isoformat(),
        source_path=source_path,
        working_video_path=working_video_path,
        profile_name=profile.name,
        pacing_style=profile.pacing_style,
        duration_seconds=round(duration_seconds, 4),
        modalities_available=modalities_available,
        unified_events=unified_events,
        candidates=ranked_candidates,
        trim_candidates=trim_candidates,
        protected_arc_count=sum(1 for c in ranked_candidates if c.do_not_fragment),
        estimated_keep_seconds=keep_seconds,
        estimated_keep_ratio=keep_ratio,
        elapsed_seconds=elapsed,
        cache_dir=cache_dir,
        cache_hit=False,
        warnings=warnings,
    )


def fusion_cache_path(media_cache_dir: Path, profile_name: str) -> Path:
    safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", profile_name.strip().lower())
    return media_cache_dir / f"fusion_{safe_name}_manifest.json"


def load_cached_fusion(
    media_cache_dir: Path,
    expected_media_id: str,
    expected_profile_name: str,
    expected_modalities: list[ModalityKind],
) -> MultimodalFusionManifest | None:
    path = fusion_cache_path(media_cache_dir, expected_profile_name)
    if not path.is_file():
        return None
    try:
        manifest = MultimodalFusionManifest.model_validate_json(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if (
        manifest.media_id != expected_media_id
        or manifest.profile_name != expected_profile_name
        or sorted(manifest.modalities_available) != sorted(expected_modalities)
    ):
        return None
    return manifest.model_copy(update={"cache_hit": True})


def save_fusion_manifest(manifest: MultimodalFusionManifest) -> Path:
    out = fusion_cache_path(Path(manifest.cache_dir), manifest.profile_name)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return out


def run_multimodal_fusion(
    source_path: Path,
    config: AppConfig,
    project_root: Path,
    profile_name: str = "gameplay",
    include_transcript: bool = True,
    include_audio: bool = True,
    include_visual: bool = True,
    ocr_enabled: bool | None = None,
    track_role_overrides: dict[int, str] | None = None,
    force: bool = False,
    personal_profile_id: str | None = None,
) -> MultimodalFusionManifest:
    """Orchestrate Phases 1–4 (cached) and execute Phase 5 Multimodal Fusion under `profile_name`."""
    profile = load_editing_profile(profile_name, project_root)
    personal = None
    if personal_profile_id:
        from learning.profile_manager import (
            apply_personal_profile_to_editing_profile,
            load_personal_profile,
        )

        personal = load_personal_profile(project_root, personal_profile_id, create_if_missing=False)
        if personal is not None:
            profile = apply_personal_profile_to_editing_profile(profile, personal)

    manifest_p1: MediaAssetManifest = ingest_media(
        source_path=source_path,
        config=config,
        project_root=project_root,
        track_role_overrides=track_role_overrides,
        force=False,
    )
    media_cache_dir = Path(manifest_p1.cache_dir)

    expected_modalities: list[ModalityKind] = []
    if include_transcript:
        expected_modalities.append("transcript")
    if include_audio:
        expected_modalities.append("audio")
    if include_visual:
        expected_modalities.append("visual")

    if not force and personal is None:
        cached = load_cached_fusion(
            media_cache_dir=media_cache_dir,
            expected_media_id=manifest_p1.media_id,
            expected_profile_name=profile.name,
            expected_modalities=expected_modalities,
        )
        if cached is not None:
            logger.info(
                "Fusion cache hit for media_id=%s (profile=%s)",
                cached.media_id,
                profile.name,
            )
            return cached

    tx_manifest: TranscriptManifest | None = None
    audio_manifest: AudioIntelligenceManifest | None = None
    vis_manifest: VisualIntelligenceManifest | None = None

    if include_transcript:
        tx_manifest = transcribe_media(
            source_path=source_path,
            config=config,
            project_root=project_root,
            media_manifest=manifest_p1,
            force=False,
        )
    if include_audio:
        audio_manifest = analyze_audio_intelligence(
            source_path=source_path,
            config=config,
            project_root=project_root,
            media_manifest=manifest_p1,
            transcript_manifest=tx_manifest,
            force=False,
        )
    if include_visual:
        vis_manifest = analyze_visual_intelligence(
            source_path=source_path,
            config=config,
            project_root=project_root,
            media_manifest=manifest_p1,
            plugins=profile.visual_plugins,
            ocr_enabled=ocr_enabled,
            force=False,
        )

    manifest = fuse_multimodal_signals(
        media_id=manifest_p1.media_id,
        source_path=manifest_p1.source_path,
        working_video_path=manifest_p1.working_video_path,
        duration_seconds=manifest_p1.duration_seconds,
        cache_dir=str(media_cache_dir.resolve()),
        profile=profile,
        transcript_manifest=tx_manifest,
        audio_manifest=audio_manifest,
        visual_manifest=vis_manifest,
    )
    if personal is not None:
        from learning.preference_model import rerank_candidates_with_preferences

        reranked = rerank_candidates_with_preferences(manifest.candidates, personal)
        manifest = manifest.model_copy(update={"candidates": reranked})
    else:
        save_fusion_manifest(manifest)
    logger.info(
        "Phase 5 fusion complete: %s (%d candidates, %d trim zones, personalized=%s)",
        fusion_cache_path(media_cache_dir, profile.name),
        len(manifest.candidates),
        len(manifest.trim_candidates),
        personal.profile_id if personal is not None else "none",
    )
    return manifest
