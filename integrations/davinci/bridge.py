"""Python 3.12 client for the isolated DaVinci Resolve subprocess bridge (ADR-001)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

from core.config import AppConfig
from integrations.davinci.fcpxml_builder import write_minimal_fcpxml
from integrations.davinci.resolve_worker import RESULT_SENTINEL
from schemas.phase0 import (
    AudioTrackMapping,
    ClipAudioInspection,
    ClipRange,
    InterchangeValidationResult,
    MediaIntegritySnapshot,
    Phase0RunReport,
    ResolvePingResult,
    SyncValidationSummary,
    TimelineItemSummary,
    TrackSummary,
)
from schemas.phase7 import EditDecisionManifest, RoughCutExecutionReport
from schemas.phase8 import ResolveSubtitleImportResult
from schemas.phase9 import CreativePlacementDecision, ResolveCreativeImportResult
from schemas.phase10 import CreativeEditManifest, ResolveCreativeEditResult

logger = logging.getLogger("ave.resolve.bridge")


class ResolveBridgeError(RuntimeError):
    """Raised when the isolated DaVinci Resolve bridge fails to execute or parse."""


def compute_media_integrity(file_path: Path, chunk_size: int = 1024 * 1024) -> MediaIntegritySnapshot:
    """Compute streaming SHA-256 + file stat without loading large video files into RAM."""
    resolved = file_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Source media file not found: {resolved}")

    stat = resolved.stat()
    hasher = hashlib.sha256()
    with resolved.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)

    return MediaIntegritySnapshot(
        path=str(resolved),
        size_bytes=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
        sha256=hasher.hexdigest(),
    )


def parse_audio_mapping(raw_mapping: str | dict[str, Any] | None) -> ClipAudioInspection:
    """Parse Resolve's `GetAudioMapping()` payload into a structured multi-track schema."""
    if raw_mapping is None or raw_mapping == "":
        return ClipAudioInspection()

    if isinstance(raw_mapping, str):
        try:
            data = json.loads(raw_mapping)
        except json.JSONDecodeError:
            return ClipAudioInspection()
    elif isinstance(raw_mapping, dict):
        data = raw_mapping
    else:
        return ClipAudioInspection()

    embedded = int(data.get("embedded_audio_channels", 0) or 0)
    linked = data.get("linked_audio") or {}
    linked_count = len(linked) if isinstance(linked, dict) else 0

    tracks: list[AudioTrackMapping] = []
    track_mapping = data.get("track_mapping") or {}
    if isinstance(track_mapping, dict):
        sortable = sorted(
            ((int(k), v) for k, v in track_mapping.items() if str(k).isdigit()),
            key=lambda pair: pair[0],
        )
        for track_idx, meta in sortable:
            if not isinstance(meta, dict):
                continue
            channels = [int(c) for c in (meta.get("channel_idx") or [])]
            tracks.append(
                AudioTrackMapping(
                    track_index=track_idx,
                    track_type=str(meta.get("type", "Unknown")),
                    channel_indices=channels,
                    muted=bool(meta.get("mute", False)),
                )
            )

    return ClipAudioInspection(
        embedded_audio_channels=embedded,
        linked_audio_count=linked_count,
        tracks=tracks,
        raw_mapping=data,
    )


def derive_default_three_ranges(
    total_frames: int, fps: float = 30.0, clip_seconds: float = 3.0
) -> list[ClipRange]:
    """Deterministically select 3 non-overlapping half-open [start, end) ranges inside `total_frames`."""
    if total_frames < 9:
        raise ValueError(f"Clip too short ({total_frames} frames) for 3 distinct ranges.")

    clip_len = max(2, min(int(round(fps * clip_seconds)), max(2, total_frames // 6)))
    anchors = [
        int(total_frames * 0.10),
        int(total_frames * 0.45),
        int(total_frames * 0.80),
    ]
    ranges: list[ClipRange] = []
    previous_end = 0
    for idx, anchor in enumerate(anchors, start=1):
        start_f = max(previous_end, min(anchor, total_frames - clip_len))
        end_f = min(total_frames, start_f + clip_len)
        if end_f <= start_f:
            raise ValueError("Unable to derive 3 non-overlapping clip ranges for source duration.")
        ranges.append(ClipRange(start_frame=start_f, end_frame=end_f, label=f"Clip_{idx}"))
        previous_end = end_f
    return ranges


def validate_timeline_sync(
    requested_ranges: list[ClipRange],
    timeline_items: list[TimelineItemSummary],
    expected_audio_tracks: int,
    timeline_duration_frames: int | None = None,
) -> SyncValidationSummary:
    """Validate placed video clip count, total duration, and multi-track A/V alignment."""
    video_items = sorted(
        (i for i in timeline_items if i.track_type == "video" and i.track_index == 1),
        key=lambda i: i.start_frame,
    )
    audio_by_track: dict[int, list[TimelineItemSummary]] = {}
    for item in timeline_items:
        if item.track_type == "audio":
            audio_by_track.setdefault(item.track_index, []).append(item)
    for items in audio_by_track.values():
        items.sort(key=lambda i: i.start_frame)

    expected_total = sum(r.duration_frames for r in requested_ranges)
    if timeline_duration_frames is not None:
        observed_total = timeline_duration_frames
    elif video_items:
        observed_total = int(round(max(i.end_frame for i in video_items) - min(i.start_frame for i in video_items)))
    else:
        observed_total = 0

    discrepancies: list[str] = []
    if len(video_items) != len(requested_ranges):
        discrepancies.append(
            f"Expected {len(requested_ranges)} video clips, observed {len(video_items)}."
        )

    duration_matches = abs(observed_total - expected_total) <= 1
    if not duration_matches:
        discrepancies.append(
            f"Expected timeline duration ~{expected_total} frames, observed {observed_total} frames."
        )

    av_aligned = True
    audio_items_per_track = {idx: len(items) for idx, items in sorted(audio_by_track.items())}

    if expected_audio_tracks > 0 and not audio_by_track:
        av_aligned = False
        discrepancies.append(
            f"Source has {expected_audio_tracks} audio track(s), but timeline has no audio items."
        )

    for track_idx, a_items in sorted(audio_by_track.items()):
        if len(a_items) != len(video_items):
            av_aligned = False
            discrepancies.append(
                f"Audio track A{track_idx} has {len(a_items)} item(s) vs {len(video_items)} video item(s)."
            )
            continue
        for clip_idx, (v_item, a_item) in enumerate(zip(video_items, a_items), start=1):
            start_diff = abs(v_item.start_frame - a_item.start_frame)
            end_diff = abs(v_item.end_frame - a_item.end_frame)
            if start_diff > 1.0 or end_diff > 1.0:
                av_aligned = False
                discrepancies.append(
                    f"A/V desync on A{track_idx} clip #{clip_idx}: "
                    f"video=({v_item.start_frame}..{v_item.end_frame}) vs "
                    f"audio=({a_item.start_frame}..{a_item.end_frame})."
                )

    return SyncValidationSummary(
        expected_video_clips=len(requested_ranges),
        observed_video_clips=len(video_items),
        expected_total_frames=expected_total,
        observed_timeline_duration_frames=observed_total,
        duration_matches_expected=duration_matches,
        audio_track_count=len(audio_by_track),
        audio_items_per_track=audio_items_per_track,
        av_aligned_all_clips=av_aligned,
        discrepancies=discrepancies,
    )


def extract_bridge_json(stdout: str) -> dict[str, Any]:
    """Extract the structured JSON payload emitted after `RESULT_SENTINEL`."""
    idx = stdout.rfind(RESULT_SENTINEL)
    if idx == -1:
        raise ResolveBridgeError(
            "Resolve bridge exited without structured JSON output. "
            f"Raw stdout: {stdout[:500]!r}"
        )
    json_blob = stdout[idx + len(RESULT_SENTINEL) :].strip()
    try:
        parsed = json.loads(json_blob)
    except json.JSONDecodeError as exc:
        raise ResolveBridgeError(f"Failed to parse bridge JSON output: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ResolveBridgeError("Bridge JSON output was not a JSON object.")
    return parsed


class ResolveBridgeClient:
    """Executes DaVinci Resolve commands in an isolated subprocess (Option B)."""

    def __init__(self, config: AppConfig, project_root: Path) -> None:
        self.config = config
        self.project_root = project_root.resolve()
        self.worker_script = Path(__file__).resolve().parent / "resolve_worker.py"

    def build_subprocess_env(self) -> dict[str, str]:
        """Inject Resolve SDK env vars strictly into the child process environment."""
        paths = self.config.resolve.resolved_paths()
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        if paths["script_api_dir"]:
            env["RESOLVE_SCRIPT_API"] = str(paths["script_api_dir"])
        if paths["script_lib_path"]:
            env["RESOLVE_SCRIPT_LIB"] = str(paths["script_lib_path"])
        if paths["script_modules_dir"]:
            existing_pp = env.get("PYTHONPATH", "")
            modules = str(paths["script_modules_dir"])
            env["PYTHONPATH"] = f"{modules}{os.pathsep}{existing_pp}" if existing_pp else modules
        return env

    def _get_bridge_python(self) -> Path:
        paths = self.config.resolve.resolved_paths()
        py_exe = paths["python_executable"]
        if py_exe is None or not py_exe.is_file():
            raise ResolveBridgeError(
                f"Configured Resolve bridge Python executable not found: {py_exe}. "
                "Update `resolve.python_executable` in config or set AVE_RESOLVE_PYTHON_EXE."
            )
        return py_exe

    def _invoke(self, payload: dict[str, Any]) -> dict[str, Any]:
        py_exe = self._get_bridge_python()
        env = self.build_subprocess_env()
        cmd = [str(py_exe), str(self.worker_script)]
        logger.debug("Invoking Resolve bridge: %s (action=%s)", py_exe, payload.get("action"))

        try:
            completed = subprocess.run(
                cmd,
                input=json.dumps(payload),
                text=True,
                capture_output=True,
                env=env,
                timeout=self.config.resolve.bridge_timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ResolveBridgeError(
                f"Resolve bridge timed out after {self.config.resolve.bridge_timeout_seconds}s."
            ) from exc

        if completed.stderr.strip():
            logger.debug("Resolve bridge stderr: %s", completed.stderr.strip()[:500])

        if completed.returncode != 0 and RESULT_SENTINEL not in completed.stdout:
            raise ResolveBridgeError(
                f"Resolve bridge crashed (exit code {completed.returncode}). "
                f"stderr={completed.stderr.strip()[:500]!r}"
            )

        return extract_bridge_json(completed.stdout)

    def ping(self) -> ResolvePingResult:
        """Probe live DaVinci Resolve connectivity without creating or modifying projects."""
        raw = self._invoke({"action": "ping"})
        return ResolvePingResult.model_validate(raw)

    def run_phase0_demo(
        self,
        source_media_path: Path,
        clip_ranges: list[ClipRange] | None = None,
        validate_fcpxml: bool = True,
    ) -> Phase0RunReport:
        """Run the isolated Phase 0 prototype with SHA-256 non-destructive verification."""
        resolved_media = source_media_path.resolve()
        integrity_before = compute_media_integrity(resolved_media)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        project_name = f"{self.config.resolve.isolated_project_prefix}{timestamp}"
        timeline_name = f"AVE_Phase0_Timeline_{timestamp}"

        fcpxml_path: Path | None = None
        if validate_fcpxml and clip_ranges:
            exports_dir = self.config.workspace.exports_dir(self.project_root)
            fcpxml_path = write_minimal_fcpxml(
                output_path=exports_dir / f"phase0_validation_{timestamp}.fcpxml",
                source_media_path=resolved_media,
                ranges=clip_ranges,
                fps=30.0,
                total_source_frames=max(r.end_frame for r in clip_ranges) + 30,
                timeline_name=f"{timeline_name}_FCPXML",
            )

        request_payload: dict[str, Any] = {
            "action": "phase0_demo",
            "project_name": project_name,
            "timeline_name": timeline_name,
            "source_media_path": str(resolved_media),
            "clip_ranges": [r.model_dump() for r in clip_ranges] if clip_ranges else [],
            "fcpxml_path": str(fcpxml_path) if fcpxml_path else None,
            "fcpxml_timeline_name": f"{timeline_name}_FCPXML",
        }

        raw = self._invoke(request_payload)

        # If clip ranges were auto-derived inside Resolve and FCPXML validation was requested,
        # build the FCPXML with the true detected FPS/resolution/frames for a clean second-pass check.
        resolve_info = ResolvePingResult.model_validate(
            raw.get("resolve_info") or {"connected": False}
        )
        warnings = list(raw.get("warnings") or [])

        if not raw.get("success"):
            integrity_after = compute_media_integrity(resolved_media)
            return Phase0RunReport(
                success=False,
                project_name=raw.get("project_name", project_name),
                timeline_name=raw.get("timeline_name", timeline_name),
                resolve_info=resolve_info,
                source_media_path=str(resolved_media),
                clip_properties=raw.get("clip_properties") or {},
                audio_inspection=parse_audio_mapping(raw.get("raw_audio_mapping")),
                integrity_before=integrity_before,
                integrity_after=integrity_after,
                source_media_untouched=(integrity_before.sha256 == integrity_after.sha256),
                warnings=warnings,
                error=raw.get("error") or "Unknown Phase 0 execution error.",
            )

        used_ranges = [ClipRange.model_validate(r) for r in (raw.get("requested_ranges") or [])]
        audio_inspection = parse_audio_mapping(raw.get("raw_audio_mapping"))
        tracks = [TrackSummary.model_validate(t) for t in (raw.get("tracks") or [])]
        items = [TimelineItemSummary.model_validate(i) for i in (raw.get("timeline_items") or [])]

        tl_start = raw.get("timeline_start_frame")
        tl_end = raw.get("timeline_end_frame")
        tl_duration = (
            int(tl_end) - int(tl_start)
            if tl_start is not None and tl_end is not None and int(tl_end) >= int(tl_start)
            else None
        )

        sync_validation = validate_timeline_sync(
            requested_ranges=used_ranges,
            timeline_items=items,
            expected_audio_tracks=audio_inspection.track_count,
            timeline_duration_frames=tl_duration,
        )

        # Auto-generate FCPXML artifact on disk even when ranges were auto-derived.
        interchange_raw = raw.get("interchange_validation") or {"attempted": False}
        if validate_fcpxml and fcpxml_path is None and used_ranges:
            exports_dir = self.config.workspace.exports_dir(self.project_root)
            derived_fps = float(raw.get("derived_fps") or 30.0)
            derived_frames = int(raw.get("derived_total_frames") or (used_ranges[-1].end_frame + 1))
            res = raw.get("derived_resolution") or [1920, 1080]
            generated_fcpxml = write_minimal_fcpxml(
                output_path=exports_dir / f"phase0_validation_{timestamp}.fcpxml",
                source_media_path=resolved_media,
                ranges=used_ranges,
                fps=derived_fps,
                total_source_frames=derived_frames,
                width=int(res[0]),
                height=int(res[1]),
                timeline_name=f"{timeline_name}_FCPXML",
                audio_channels=max(audio_inspection.embedded_audio_channels, 2),
            )
            fcpxml_check = self._invoke(
                {
                    "action": "import_fcpxml",
                    "expected_project_name": raw.get("project_name"),
                    "fcpxml_path": str(generated_fcpxml),
                    "timeline_name": f"{timeline_name}_FCPXML",
                    "restore_timeline_name": raw.get("timeline_name"),
                }
            )
            interchange_raw = fcpxml_check

        interchange_validation = InterchangeValidationResult.model_validate(interchange_raw)
        integrity_after = compute_media_integrity(resolved_media)
        untouched = (
            integrity_before.sha256 == integrity_after.sha256
            and integrity_before.size_bytes == integrity_after.size_bytes
        )

        overall_success = (
            bool(raw.get("success"))
            and untouched
            and sync_validation.observed_video_clips == len(used_ranges)
            and sync_validation.duration_matches_expected
            and sync_validation.av_aligned_all_clips
        )

        return Phase0RunReport(
            success=overall_success,
            project_name=raw.get("project_name"),
            timeline_name=raw.get("timeline_name"),
            resolve_info=resolve_info,
            source_media_path=str(resolved_media),
            clip_properties=raw.get("clip_properties") or {},
            audio_inspection=audio_inspection,
            requested_ranges=used_ranges,
            tracks=tracks,
            timeline_items=items,
            sync_validation=sync_validation,
            interchange_validation=interchange_validation,
            integrity_before=integrity_before,
            integrity_after=integrity_after,
            source_media_untouched=untouched,
            warnings=warnings,
            error=None if overall_success else "; ".join(sync_validation.discrepancies) or None,
        )

    def execute_rough_cut(
        self,
        edm: EditDecisionManifest,
        project_name: str | None = None,
        timeline_name: str | None = None,
    ) -> RoughCutExecutionReport:
        """Execute a validated Phase 7 EDM inside an isolated DaVinci Resolve Studio project."""
        if edm.validation is None or not edm.validation.is_valid:
            raise ResolveBridgeError(
                "Refusing to execute unvalidated or invalid EditDecisionManifest in DaVinci Resolve."
            )

        source_path = Path(edm.source_path).resolve()
        working_path = Path(edm.working_video_path).resolve()
        integrity_before = compute_media_integrity(source_path)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_profile = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in edm.profile_name)
        proj = project_name or f"AVE_RoughCut_{safe_profile}_{timestamp}"
        tl = timeline_name or f"AVE_{safe_profile}_RoughCut_{timestamp}"

        clip_ranges_payload = [
            {
                "start_frame": c.source_start_frame,
                "end_frame": c.source_end_frame,
                "label": c.clip_id,
            }
            for c in edm.clips
        ]
        request_payload: dict[str, Any] = {
            "action": "execute_rough_cut",
            "project_name": proj,
            "timeline_name": tl,
            "working_video_path": str(working_path),
            "clip_ranges": clip_ranges_payload,
            "audio_tracks": [t.model_dump() for t in edm.audio_tracks],
            "markers": [m.model_dump() for m in edm.markers],
        }

        raw = self._invoke(request_payload)
        resolve_info = ResolvePingResult.model_validate(
            raw.get("resolve_info") or {"connected": False}
        )
        warnings = [*edm.warnings, *(raw.get("warnings") or [])]

        integrity_after = compute_media_integrity(source_path)
        untouched = (
            integrity_before.sha256 == integrity_after.sha256
            and integrity_before.size_bytes == integrity_after.size_bytes
        )

        if not raw.get("success"):
            return RoughCutExecutionReport(
                created_at=datetime.now().isoformat(),
                dry_run=False,
                success=False,
                media_id=edm.media_id,
                profile_name=edm.profile_name,
                source_media_path=str(source_path),
                working_video_path=str(working_path),
                validation=edm.validation,
                project_name=raw.get("project_name", proj),
                timeline_name=raw.get("timeline_name", tl),
                resolve_info=resolve_info,
                audio_inspection=parse_audio_mapping(raw.get("raw_audio_mapping")),
                integrity_before=integrity_before,
                integrity_after=integrity_after,
                source_media_untouched=untouched,
                warnings=warnings,
                error=raw.get("error") or "Unknown Resolve rough-cut execution error.",
            )

        effective_ranges = [
            ClipRange.model_validate(r) for r in (raw.get("effective_ranges") or clip_ranges_payload)
        ]
        audio_inspection = parse_audio_mapping(raw.get("raw_audio_mapping"))
        tracks = [TrackSummary.model_validate(t) for t in (raw.get("tracks") or [])]
        items = [TimelineItemSummary.model_validate(i) for i in (raw.get("timeline_items") or [])]

        tl_start = raw.get("timeline_start_frame")
        tl_end = raw.get("timeline_end_frame")
        tl_duration = (
            int(tl_end) - int(tl_start)
            if tl_start is not None and tl_end is not None and int(tl_end) >= int(tl_start)
            else None
        )

        sync_validation = validate_timeline_sync(
            requested_ranges=effective_ranges,
            timeline_items=items,
            expected_audio_tracks=audio_inspection.track_count,
            timeline_duration_frames=tl_duration,
        )

        overall_success = (
            bool(raw.get("success"))
            and untouched
            and sync_validation.observed_video_clips == len(effective_ranges)
            and sync_validation.duration_matches_expected
            and sync_validation.av_aligned_all_clips
        )

        return RoughCutExecutionReport(
            created_at=datetime.now().isoformat(),
            dry_run=False,
            success=overall_success,
            media_id=edm.media_id,
            profile_name=edm.profile_name,
            source_media_path=str(source_path),
            working_video_path=str(working_path),
            validation=edm.validation,
            project_name=raw.get("project_name", proj),
            timeline_name=raw.get("timeline_name", tl),
            resolve_info=resolve_info,
            audio_inspection=audio_inspection,
            tracks=tracks,
            timeline_items=items,
            sync_validation=sync_validation,
            markers_requested=int(raw.get("markers_requested") or len(edm.markers)),
            markers_applied=int(raw.get("markers_applied") or 0),
            muted_audio_tracks=[int(x) for x in (raw.get("muted_audio_tracks") or [])],
            integrity_before=integrity_before,
            integrity_after=integrity_after,
            source_media_untouched=untouched,
            warnings=warnings,
            error=None if overall_success else "; ".join(sync_validation.discrepancies) or None,
        )

    def attach_subtitles(
        self,
        srt_path: Path,
        fusion_template_path: Path | None = None,
        expected_project_name: str | None = None,
        expected_timeline_name: str | None = None,
        subtitle_track_name: str = "S1_AI_Subtitles",
    ) -> ResolveSubtitleImportResult:
        """Import a Phase 8 .srt file into an isolated DaVinci Resolve project and subtitle track."""
        raw = self._invoke(
            {
                "action": "attach_subtitles",
                "srt_path": str(srt_path.resolve()),
                "expected_project_name": expected_project_name,
                "expected_timeline_name": expected_timeline_name,
                "subtitle_track_name": subtitle_track_name,
                "fusion_template_exported": bool(fusion_template_path and fusion_template_path.is_file()),
            }
        )
        return ResolveSubtitleImportResult.model_validate(raw)

    def attach_creative_assets(
        self,
        placements: list[CreativePlacementDecision],
        expected_project_name: str | None = None,
        expected_timeline_name: str | None = None,
    ) -> ResolveCreativeImportResult:
        """Import selected Phase 9 SFX & meme assets onto dedicated editable Resolve tracks."""
        raw = self._invoke(
            {
                "action": "attach_creative_assets",
                "placements": [p.model_dump() for p in placements],
                "expected_project_name": expected_project_name,
                "expected_timeline_name": expected_timeline_name,
            }
        )
        return ResolveCreativeImportResult.model_validate(raw)

    def apply_creative_edits(
        self,
        creative_manifest: CreativeEditManifest,
        expected_project_name: str | None = None,
        expected_timeline_name: str | None = None,
    ) -> ResolveCreativeEditResult:
        """Apply Phase 10 creative zooms, freeze stills, transition markers, and audio stems in DaVinci Resolve."""
        raw = self._invoke(
            {
                "action": "apply_creative_edits",
                "visual_effects": [fx.model_dump() for fx in creative_manifest.visual_effects],
                "transitions": [tr.model_dump() for tr in creative_manifest.transitions],
                "audio_mix": creative_manifest.audio_mix.model_dump(),
                "fusion_templates": creative_manifest.fusion_templates,
                "expected_project_name": expected_project_name,
                "expected_timeline_name": expected_timeline_name,
            }
        )
        return ResolveCreativeEditResult.model_validate(raw)
