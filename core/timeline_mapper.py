"""Deterministic frame-accurate timeline mapper (Phase 6 Editorial Plan -> Phase 7 EDM).

Converts floating-point editorial time ranges into exact, half-open [start_frame, end_frame)
source and output timeline coordinates using rational frame-rate math, resolves overlaps cleanly,
assigns multi-track audio routing, and prepares timeline markers.
"""

from __future__ import annotations

from datetime import datetime, timezone
from fractions import Fraction

from schemas.phase1 import MediaAssetManifest
from schemas.phase5 import EditingProfile
from schemas.phase6 import EditorialBeatRole, EditorialPlanManifest, EditorialSegmentDecision
from schemas.phase7 import (
    AudioTrackPlan,
    EditDecisionClip,
    EditDecisionManifest,
    MarkerColor,
    TimelineMarkerSpec,
)

_ROLE_TO_MARKER_COLOR: dict[EditorialBeatRole, MarkerColor] = {
    "hook": "Red",
    "climax": "Red",
    "payoff": "Green",
    "action": "Cyan",
    "setup": "Blue",
    "explanation": "Blue",
    "transition": "Purple",
    "outro": "Mint",
    "downtime": "Yellow",
    "filler": "Sand",
}

_ROLE_PRETTY_NAMES: dict[str, str] = {
    "mic": "Mic",
    "discord": "Discord",
    "game_audio": "Game",
    "full_mix": "FullMix",
    "music": "Music",
    "silent": "Silent",
    "unclassified": "Audio",
}


def seconds_to_frame(seconds: float, fps_num: int, fps_den: int) -> int:
    """Convert seconds to an exact nearest frame index using rational FPS."""
    fps_frac = Fraction(fps_num, fps_den)
    # Use Decimal-safe string conversion to avoid binary float artifacts
    sec_frac = Fraction(str(round(max(0.0, seconds), 6)))
    return int(round(sec_frac * fps_frac))


def frame_to_seconds(frame: int, fps_num: int, fps_den: int) -> float:
    """Convert a frame index back to seconds using rational FPS."""
    if fps_num <= 0:
        return 0.0
    return round(float(Fraction(frame * fps_den, fps_num)), 4)


def build_audio_track_plan(media: MediaAssetManifest) -> list[AudioTrackPlan]:
    """Build Resolve audio track names and non-destructive mute states from Phase 1 analysis."""
    plans: list[AudioTrackPlan] = []
    for tr in sorted(media.extracted_audio_tracks, key=lambda t: t.audio_track_index):
        pretty = _ROLE_PRETTY_NAMES.get(tr.role, tr.role.title())
        enabled = bool(tr.enabled_for_timeline)
        suffix = ""
        if tr.is_redundant_mix:
            suffix = "_Redundant_MUTED"
            enabled = False
        elif not enabled:
            suffix = "_MUTED"
        plans.append(
            AudioTrackPlan(
                track_index=tr.audio_track_index,
                role=tr.role,
                resolve_track_name=f"A{tr.audio_track_index}_{pretty}{suffix}",
                channels=max(1, tr.channels_source),
                enabled_on_timeline=enabled,
                is_redundant_mix=tr.is_redundant_mix,
                reason=tr.role_reason,
            )
        )
    return plans


def map_source_time_to_output(
    source_seconds: float,
    clips: list[EditDecisionClip],
) -> float | None:
    """Remap a source timestamp into edited output timeline seconds (returns None if cut out).

    Designed for Phase 8 subtitle timestamp remapping and QA verification.
    """
    for clip in clips:
        if clip.source_start_seconds <= source_seconds <= clip.source_end_seconds:
            offset = source_seconds - clip.source_start_seconds
            return round(clip.output_start_seconds + offset, 4)
    return None


def _resolve_active_decisions(
    plan: EditorialPlanManifest,
    profile: EditingProfile,
    fps_num: int,
    fps_den: int,
    total_frames: int,
    include_review: bool = False,
) -> tuple[list[tuple[int, int, EditorialSegmentDecision]], int, list[str]]:
    """Convert active decisions to sorted, non-overlapping half-open [start, end) frame spans."""
    warnings: list[str] = []
    allowed = {"keep", "shorten"}
    if include_review:
        allowed.add("review")

    raw_active = [
        d
        for d in plan.decisions
        if d.decision in allowed and d.end_seconds > d.start_seconds
    ]
    raw_active.sort(key=lambda d: (d.start_seconds, d.end_seconds))

    # Track explicit removed ranges so gap-bridging never accidentally pulls back a loading screen
    removed_ranges = [
        (
            seconds_to_frame(d.start_seconds, fps_num, fps_den),
            seconds_to_frame(d.end_seconds, fps_num, fps_den),
        )
        for d in plan.decisions
        if d.decision == "remove" and d.beat_role == "downtime"
    ]

    min_frames = max(1, seconds_to_frame(0.25, fps_num, fps_den))
    resolved: list[tuple[int, int, EditorialSegmentDecision]] = []
    merged_overlaps = 0

    for dec in raw_active:
        s_f = max(0, min(total_frames - 1, seconds_to_frame(dec.start_seconds, fps_num, fps_den)))
        e_f = max(s_f + 1, min(total_frames, seconds_to_frame(dec.end_seconds, fps_num, fps_den)))
        if (e_f - s_f) < min_frames:
            warnings.append(
                f"Skipped sub-quarter-second decision {dec.decision_id} ({s_f}..{e_f} frames)."
            )
            continue

        if not resolved:
            resolved.append((s_f, e_f, dec))
            continue

        prev_s, prev_e, prev_dec = resolved[-1]
        if s_f <= prev_e:
            # Overlap or directly contiguous frames -> merge cleanly into a single continuous cut
            merged_overlaps += 1
            new_e = max(prev_e, e_f)
            dominant = dec if dec.priority_score > prev_dec.priority_score else prev_dec
            merged_dec = dominant.model_copy(
                update={
                    "start_seconds": frame_to_seconds(prev_s, fps_num, fps_den),
                    "end_seconds": frame_to_seconds(new_e, fps_num, fps_den),
                    "do_not_fragment": prev_dec.do_not_fragment or dec.do_not_fragment,
                    "reason": (
                        f"{prev_dec.reason} + {dec.reason}"
                        if prev_dec.reason != dec.reason
                        else prev_dec.reason
                    )[:300],
                }
            )
            resolved[-1] = (prev_s, new_e, merged_dec)
        else:
            # Check if tiny non-downtime gap should be bridged to avoid micro jump-cuts
            gap_sec = frame_to_seconds(s_f - prev_e, fps_num, fps_den)
            downtime_inside_gap = any(
                rs < s_f and re > prev_e for rs, re in removed_ranges
            )
            if (
                gap_sec <= min(1.0, profile.bridge_gap_seconds)
                and not downtime_inside_gap
            ):
                merged_overlaps += 1
                dominant = dec if dec.priority_score > prev_dec.priority_score else prev_dec
                merged_dec = dominant.model_copy(
                    update={
                        "start_seconds": frame_to_seconds(prev_s, fps_num, fps_den),
                        "end_seconds": frame_to_seconds(e_f, fps_num, fps_den),
                        "do_not_fragment": prev_dec.do_not_fragment or dec.do_not_fragment,
                    }
                )
                resolved[-1] = (prev_s, e_f, merged_dec)
            else:
                resolved.append((s_f, e_f, dec))

    return resolved, merged_overlaps, warnings


def build_edit_decision_manifest(
    media: MediaAssetManifest,
    plan: EditorialPlanManifest,
    profile: EditingProfile,
    include_review: bool = False,
    add_markers: bool = True,
) -> EditDecisionManifest:
    """Translate Phase 1 media metadata + Phase 6 editorial plan into a frame-accurate EDM."""
    vs = media.video_stream
    fps_num = vs.fps_num
    fps_den = vs.fps_den
    total_source_frames = vs.frame_count
    if total_source_frames <= 0:
        total_source_frames = max(1, seconds_to_frame(media.duration_seconds, fps_num, fps_den))

    resolved_spans, merged_overlaps, warnings = _resolve_active_decisions(
        plan=plan,
        profile=profile,
        fps_num=fps_num,
        fps_den=fps_den,
        total_frames=total_source_frames,
        include_review=include_review,
    )
    warnings.extend(plan.warnings)

    clips: list[EditDecisionClip] = []
    markers: list[TimelineMarkerSpec] = []
    out_cursor = 0

    for idx, (src_start, src_end, dec) in enumerate(resolved_spans, start=1):
        dur_frames = src_end - src_start
        out_start = out_cursor
        out_end = out_cursor + dur_frames
        out_cursor = out_end

        clip = EditDecisionClip(
            clip_id=f"C{idx:04d}",
            order_index=idx,
            source_decision_id=dec.decision_id,
            source_ref_id=dec.source_ref_id,
            beat_role=dec.beat_role,
            source_start_frame=src_start,
            source_end_frame=src_end,
            source_start_seconds=frame_to_seconds(src_start, fps_num, fps_den),
            source_end_seconds=frame_to_seconds(src_end, fps_num, fps_den),
            output_start_frame=out_start,
            output_end_frame=out_end,
            output_start_seconds=frame_to_seconds(out_start, fps_num, fps_den),
            output_end_seconds=frame_to_seconds(out_end, fps_num, fps_den),
            video_track_index=1,
            confidence=dec.confidence,
            priority_score=dec.priority_score,
            do_not_fragment=dec.do_not_fragment,
            reason=dec.reason,
            transcript_excerpt=dec.transcript_excerpt,
        )
        clips.append(clip)

        if add_markers:
            color: MarkerColor = _ROLE_TO_MARKER_COLOR.get(dec.beat_role, "Blue")
            prot_tag = " [PROTECTED]" if dec.do_not_fragment else ""
            markers.append(
                TimelineMarkerSpec(
                    frame_offset=out_start,
                    duration_frames=1,
                    color=color,
                    name=f"{clip.clip_id} {dec.beat_role.upper()}{prot_tag}",
                    note=f"[{dec.source_ref_id}] {dec.reason}"[:250],
                )
            )

    audio_tracks = build_audio_track_plan(media)
    out_seconds = frame_to_seconds(out_cursor, fps_num, fps_den)
    src_dur = max(media.duration_seconds, 0.001)

    return EditDecisionManifest(
        created_at=datetime.now(timezone.utc).isoformat(),
        media_id=media.media_id,
        source_path=media.source_path,
        working_video_path=media.working_video_path,
        fps_num=fps_num,
        fps_den=fps_den,
        nominal_fps=vs.nominal_fps,
        width=vs.width,
        height=vs.height,
        total_source_frames=total_source_frames,
        source_duration_seconds=media.duration_seconds,
        source_start_timecode=vs.start_timecode,
        is_vfr=media.vfr_analysis.is_vfr,
        vfr_action=media.vfr_conform.action_taken,
        profile_name=profile.name,
        pacing_style=profile.pacing_style,
        director_mode=plan.director_mode,
        llm_provider=plan.llm_provider,
        llm_model=plan.llm_model,
        narrative_summary=plan.narrative_summary,
        target_duration_seconds=plan.target_duration_seconds,
        audio_tracks=audio_tracks,
        clips=clips,
        markers=markers,
        total_output_frames=out_cursor,
        total_output_seconds=out_seconds,
        compression_ratio=round(min(1.0, out_seconds / src_dur), 4),
        removed_decision_count=plan.removed_count,
        review_decision_count=plan.review_count,
        merged_overlap_count=merged_overlaps,
        cache_dir=media.cache_dir,
        warnings=warnings,
    )
