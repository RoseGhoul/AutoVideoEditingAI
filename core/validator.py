"""Deterministic pre-execution Edit Decision Manifest (EDM) validator (Phase 7).

Rejects malformed, out-of-range, overlapping, or missing-asset plans BEFORE any DaVinci Resolve
scripting command is ever executed.
"""

from __future__ import annotations

from pathlib import Path

from schemas.phase5 import EditingProfile
from schemas.phase7 import (
    EditDecisionManifest,
    EditManifestValidationResult,
    ValidationIssue,
)


def validate_edit_manifest(
    edm: EditDecisionManifest,
    profile: EditingProfile | None = None,
    check_media_exists: bool = True,
) -> EditManifestValidationResult:
    """Validate structural integrity, frame bounds, coordinate continuity, and pacing constraints."""
    issues: list[ValidationIssue] = []

    if check_media_exists:
        working = Path(edm.working_video_path)
        if not working.is_file():
            issues.append(
                ValidationIssue(
                    code="MISSING_WORKING_MEDIA",
                    severity="error",
                    message=f"Working video file not found on disk: {working}",
                )
            )

    if not edm.clips:
        issues.append(
            ValidationIssue(
                code="EMPTY_CLIP_LIST",
                severity="error",
                message="Edit Decision Manifest contains 0 clips; cannot construct an empty timeline.",
            )
        )

    if edm.is_vfr and edm.vfr_action != "conformed_cfr":
        issues.append(
            ValidationIssue(
                code="UNCONFORMED_VFR_MEDIA",
                severity="warning",
                message=(
                    "Source video was flagged as VFR and was not conformed to CFR; "
                    "frame-exact A/V sync in DaVinci Resolve may drift. Consider `--vfr-policy conform`."
                ),
            )
        )

    expected_out_cursor = 0
    prev_source_end: int | None = None
    seen_clip_ids: set[str] = set()

    for idx, clip in enumerate(edm.clips, start=1):
        if clip.clip_id in seen_clip_ids:
            issues.append(
                ValidationIssue(
                    code="DUPLICATE_CLIP_ID",
                    severity="error",
                    clip_id=clip.clip_id,
                    message=f"Duplicate clip_id '{clip.clip_id}'.",
                )
            )
        seen_clip_ids.add(clip.clip_id)

        if clip.order_index != idx:
            issues.append(
                ValidationIssue(
                    code="NON_SEQUENTIAL_ORDER",
                    severity="error",
                    clip_id=clip.clip_id,
                    message=f"Expected order_index={idx}, got {clip.order_index}.",
                )
            )

        if clip.source_start_frame < 0 or clip.source_end_frame > edm.total_source_frames:
            issues.append(
                ValidationIssue(
                    code="SOURCE_FRAME_OUT_OF_RANGE",
                    severity="error",
                    clip_id=clip.clip_id,
                    message=(
                        f"Source range [{clip.source_start_frame}, {clip.source_end_frame}) "
                        f"exceeds total_source_frames ({edm.total_source_frames})."
                    ),
                )
            )

        src_dur = clip.source_end_frame - clip.source_start_frame
        out_dur = clip.output_end_frame - clip.output_start_frame
        if src_dur != out_dur:
            issues.append(
                ValidationIssue(
                    code="DURATION_COORDINATE_MISMATCH",
                    severity="error",
                    clip_id=clip.clip_id,
                    message=(
                        f"Source duration ({src_dur} frames) != output duration ({out_dur} frames)."
                    ),
                )
            )

        if clip.output_start_frame != expected_out_cursor:
            issues.append(
                ValidationIssue(
                    code="OUTPUT_TIMELINE_DISCONTINUITY",
                    severity="error",
                    clip_id=clip.clip_id,
                    message=(
                        f"Expected output_start_frame={expected_out_cursor}, "
                        f"got {clip.output_start_frame}."
                    ),
                )
            )
        expected_out_cursor = clip.output_end_frame

        if prev_source_end is not None and clip.source_start_frame < prev_source_end:
            issues.append(
                ValidationIssue(
                    code="OVERLAPPING_SOURCE_RANGES",
                    severity="error",
                    clip_id=clip.clip_id,
                    message=(
                        f"Clip starts at source frame {clip.source_start_frame} before "
                        f"previous clip ended at {prev_source_end}."
                    ),
                )
            )
        prev_source_end = clip.source_end_frame

        if profile is not None and clip.duration_seconds + 0.1 < profile.min_shot_duration_seconds:
            issues.append(
                ValidationIssue(
                    code="SHORT_CLIP_BELOW_PROFILE_MIN",
                    severity="warning",
                    clip_id=clip.clip_id,
                    message=(
                        f"Clip duration {clip.duration_seconds:.2f}s is shorter than profile "
                        f"min_shot_duration_seconds ({profile.min_shot_duration_seconds:.2f}s)."
                    ),
                )
            )

    if edm.total_output_frames != expected_out_cursor:
        issues.append(
            ValidationIssue(
                code="TOTAL_OUTPUT_FRAMES_MISMATCH",
                severity="error",
                message=(
                    f"Manifest total_output_frames ({edm.total_output_frames}) != "
                    f"sum of clip frames ({expected_out_cursor})."
                ),
            )
        )

    for mk in edm.markers:
        if expected_out_cursor > 0 and mk.frame_offset >= expected_out_cursor:
            issues.append(
                ValidationIssue(
                    code="MARKER_OUT_OF_RANGE",
                    severity="warning",
                    message=(
                        f"Marker '{mk.name}' at frame_offset={mk.frame_offset} exceeds "
                        f"timeline length ({expected_out_cursor})."
                    ),
                )
            )

    out_seconds = (expected_out_cursor * edm.fps_den / edm.fps_num) if edm.fps_num > 0 else 0.0
    cuts = max(0, len(edm.clips) - 1)
    cuts_per_min = round((cuts / (out_seconds / 60.0)), 2) if out_seconds > 1.0 else 0.0

    if profile is not None and cuts_per_min > profile.max_cuts_per_minute + 1e-6:
        issues.append(
            ValidationIssue(
                code="CUT_DENSITY_EXCEEDS_PROFILE",
                severity="warning",
                message=(
                    f"Cut density ({cuts_per_min:.1f} cuts/min) exceeds profile ceiling "
                    f"({profile.max_cuts_per_minute:.1f} cuts/min)."
                ),
            )
        )

    error_count = sum(1 for i in issues if i.severity == "error")
    warning_count = sum(1 for i in issues if i.severity == "warning")
    return EditManifestValidationResult(
        is_valid=(error_count == 0),
        error_count=error_count,
        warning_count=warning_count,
        issues=issues,
        total_clips=len(edm.clips),
        expected_output_frames=expected_out_cursor,
        expected_output_seconds=round(out_seconds, 3),
        estimated_cuts_per_minute=cuts_per_min,
    )
