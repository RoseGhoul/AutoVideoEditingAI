"""Isolated DaVinci Resolve worker executed in the official Windows Python runtime (Option B).

IMPORTANT: This script intentionally uses ONLY the Python standard library so it can run
inside `C:\\Python314\\python.exe` (or any configured official Python.org interpreter) without
installing third-party packages outside the project's Python 3.12 `.venv`.
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from typing import Any

RESULT_SENTINEL = "___AVE_JSON_RESULT___"


def _emit(payload: dict[str, Any]) -> None:
    sys.stdout.write("\n" + RESULT_SENTINEL + json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _connect_resolve() -> tuple[Any | None, str | None]:
    script_api = os.environ.get("RESOLVE_SCRIPT_API", "")
    modules_dir = os.path.join(script_api, "Modules") if script_api else ""
    if modules_dir and modules_dir not in sys.path:
        sys.path.insert(0, modules_dir)

    try:
        import DaVinciResolveScript as dvr  # type: ignore[import-not-found]
    except Exception as exc:
        return None, f"Failed to import DaVinciResolveScript: {exc}"

    try:
        resolve = dvr.scriptapp("Resolve")
    except Exception as exc:
        return None, f"scriptapp('Resolve') failed: {exc}"

    if resolve is None:
        return (
            None,
            "Could not connect to DaVinci Resolve. Ensure DaVinci Resolve Studio is open "
            "and Preferences -> System -> General -> External scripting using -> Local is enabled.",
        )
    return resolve, None


def _get_resolve_info(resolve: Any) -> dict[str, Any]:
    return {
        "connected": True,
        "product_name": resolve.GetProductName(),
        "version_string": resolve.GetVersionString(),
        "version_fields": list(resolve.GetVersion() or []),
        "current_page": resolve.GetCurrentPage(),
        "bridge_python_version": sys.version.split()[0],
        "bridge_python_executable": sys.executable,
        "error": None,
    }


def _parse_fps(clip_props: dict[str, Any]) -> float:
    raw = str(clip_props.get("FPS", "") or "").strip()
    if not raw:
        return 30.0
    try:
        return float(raw.split()[0])
    except ValueError:
        return 30.0


def _parse_total_frames(clip_props: dict[str, Any]) -> int:
    for key in ("Frames", "End"):
        raw = str(clip_props.get(key, "") or "").strip()
        if raw.isdigit():
            val = int(raw)
            if val > 0:
                return val
    return 0


def _parse_resolution(clip_props: dict[str, Any]) -> tuple[int, int]:
    raw = str(clip_props.get("Resolution", "") or "").strip()
    if "x" in raw.lower():
        parts = raw.lower().split("x", 1)
        try:
            return int(parts[0].strip()), int(parts[1].strip())
        except ValueError:
            pass
    return 1920, 1080


def _map_audio_subtype(track_type: str) -> str:
    cleaned = (track_type or "").strip().lower()
    mapping = {
        "mono": "mono",
        "stereo": "stereo",
        "5.1": "5.1",
        "7.1": "7.1",
        "quad": "quad",
    }
    if cleaned in mapping:
        return mapping[cleaned]
    if cleaned.startswith("adaptive"):
        return cleaned
    return "stereo"


def _collect_timeline_snapshot(timeline: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tracks: list[dict[str, Any]] = []
    items_out: list[dict[str, Any]] = []

    for track_type in ("video", "audio", "subtitle"):
        track_count = int(timeline.GetTrackCount(track_type) or 0)
        for idx in range(1, track_count + 1):
            track_items = timeline.GetItemListInTrack(track_type, idx) or []
            tracks.append(
                {
                    "track_type": track_type,
                    "track_index": idx,
                    "name": str(timeline.GetTrackName(track_type, idx) or ""),
                    "sub_type": str(timeline.GetTrackSubType(track_type, idx) or ""),
                    "enabled": bool(timeline.GetIsTrackEnabled(track_type, idx)),
                    "item_count": len(track_items),
                }
            )
            for item in track_items:
                try:
                    linked = item.GetLinkedItems() or []
                except Exception:
                    linked = []
                try:
                    src_start = item.GetSourceStartFrame()
                    src_end = item.GetSourceEndFrame()
                except Exception:
                    src_start, src_end = None, None
                items_out.append(
                    {
                        "track_type": track_type,
                        "track_index": idx,
                        "name": str(item.GetName() or ""),
                        "start_frame": float(item.GetStart()),
                        "end_frame": float(item.GetEnd()),
                        "duration_frames": float(item.GetDuration()),
                        "source_start_frame": int(src_start) if src_start is not None else None,
                        "source_end_frame": int(src_end) if src_end is not None else None,
                        "linked_item_count": len(linked),
                    }
                )
    return tracks, items_out


def _handle_ping() -> dict[str, Any]:
    resolve, err = _connect_resolve()
    if err or resolve is None:
        return {
            "connected": False,
            "product_name": None,
            "version_string": None,
            "version_fields": [],
            "current_page": None,
            "bridge_python_version": sys.version.split()[0],
            "bridge_python_executable": sys.executable,
            "error": err,
        }
    return _get_resolve_info(resolve)


def _handle_phase0_demo(req: dict[str, Any]) -> dict[str, Any]:
    resolve, err = _connect_resolve()
    if err or resolve is None:
        return {
            "success": False,
            "resolve_info": {
                "connected": False,
                "bridge_python_version": sys.version.split()[0],
                "bridge_python_executable": sys.executable,
                "error": err,
            },
            "error": err,
        }

    resolve_info = _get_resolve_info(resolve)
    warnings: list[str] = []

    project_manager = resolve.GetProjectManager()
    if project_manager is None:
        return {
            "success": False,
            "resolve_info": resolve_info,
            "error": "resolve.GetProjectManager() returned None.",
        }

    project_name = str(req["project_name"])
    timeline_name = str(req["timeline_name"])
    source_media_path = str(req["source_media_path"])
    requested_ranges = list(req.get("clip_ranges") or [])
    fcpxml_path = req.get("fcpxml_path")
    fcpxml_timeline_name = str(req.get("fcpxml_timeline_name") or f"{timeline_name}_FCPXML")

    # Never touch existing projects; always create a brand-new isolated test project.
    project = project_manager.CreateProject(project_name)
    if project is None:
        return {
            "success": False,
            "resolve_info": resolve_info,
            "project_name": project_name,
            "error": f"Failed to create isolated test project '{project_name}'.",
        }

    media_pool = project.GetMediaPool()
    if media_pool is None:
        return {
            "success": False,
            "resolve_info": resolve_info,
            "project_name": project_name,
            "error": "project.GetMediaPool() returned None.",
        }

    imported = media_pool.ImportMedia([source_media_path]) or []
    if not imported:
        return {
            "success": False,
            "resolve_info": resolve_info,
            "project_name": project_name,
            "error": f"MediaPool.ImportMedia failed for '{source_media_path}'.",
        }

    clip = imported[0]
    clip_props = clip.GetClipProperty() or {}
    fps = _parse_fps(clip_props)
    total_frames = _parse_total_frames(clip_props)
    width, height = _parse_resolution(clip_props)

    raw_audio_mapping = None
    try:
        raw_audio_mapping = clip.GetAudioMapping()
    except Exception as exc:
        warnings.append(f"GetAudioMapping() failed: {exc}")

    audio_mapping_dict: dict[str, Any] = {}
    if isinstance(raw_audio_mapping, str) and raw_audio_mapping.strip():
        try:
            audio_mapping_dict = json.loads(raw_audio_mapping)
        except json.JSONDecodeError:
            warnings.append("GetAudioMapping() returned non-JSON string.")
    elif isinstance(raw_audio_mapping, dict):
        audio_mapping_dict = raw_audio_mapping

    # Derive 3 spaced ranges automatically when not explicitly supplied.
    if not requested_ranges:
        if total_frames < 9:
            return {
                "success": False,
                "resolve_info": resolve_info,
                "project_name": project_name,
                "clip_properties": clip_props,
                "raw_audio_mapping": audio_mapping_dict,
                "error": f"Sample video too short ({total_frames} frames) to place 3 clip ranges.",
            }
        clip_len = max(2, min(int(round(fps * 3.0)), max(2, total_frames // 6)))
        anchors = [
            int(total_frames * 0.10),
            int(total_frames * 0.45),
            int(total_frames * 0.80),
        ]
        prev_end = 0
        for idx, anchor in enumerate(anchors, start=1):
            start_f = max(prev_end, min(anchor, total_frames - clip_len))
            end_f = min(total_frames, start_f + clip_len)
            requested_ranges.append(
                {"start_frame": start_f, "end_frame": end_f, "label": f"Clip_{idx}"}
            )
            prev_end = end_f

    # Validate half-open [start_frame, end_frame) bounds against observed clip duration (if known).
    if total_frames > 0:
        for r in requested_ranges:
            if r["end_frame"] > total_frames:
                return {
                    "success": False,
                    "resolve_info": resolve_info,
                    "project_name": project_name,
                    "clip_properties": clip_props,
                    "raw_audio_mapping": audio_mapping_dict,
                    "error": (
                        f"Requested range [{r['start_frame']}, {r['end_frame']}) exceeds "
                        f"clip frame count ({total_frames})."
                    ),
                }

    # Align project timeline FPS to source clip FPS before creating the timeline.
    fps_str = str(clip_props.get("FPS", "") or "").strip()
    if fps_str:
        fps_ok = project.SetSetting("timelineFrameRate", fps_str)
        if not fps_ok:
            warnings.append(f"Could not set timelineFrameRate to '{fps_str}'; using project default.")

    timeline = media_pool.CreateEmptyTimeline(timeline_name)
    if timeline is None:
        return {
            "success": False,
            "resolve_info": resolve_info,
            "project_name": project_name,
            "error": f"CreateEmptyTimeline('{timeline_name}') returned None.",
        }
    project.SetCurrentTimeline(timeline)

    # Ensure matching multi-track audio lanes exist before appending multi-track clip.
    track_mapping = audio_mapping_dict.get("track_mapping") or {}
    source_audio_tracks = sorted(
        ((int(k), v) for k, v in track_mapping.items() if str(k).isdigit()),
        key=lambda item: item[0],
    )
    if source_audio_tracks:
        existing_audio_count = int(timeline.GetTrackCount("audio") or 0)
        for track_idx, track_meta in source_audio_tracks:
            subtype = _map_audio_subtype(str(track_meta.get("type", "Stereo")))
            if track_idx > existing_audio_count:
                timeline.AddTrack("audio", subtype)
                existing_audio_count += 1
            timeline.SetTrackName("audio", track_idx, f"Source_A{track_idx}")

    clip_infos = [
        {
            "mediaPoolItem": clip,
            "startFrame": int(r["start_frame"]),
            "endFrame": int(r["end_frame"]),
        }
        for r in requested_ranges
    ]
    appended_items = media_pool.AppendToTimeline(clip_infos)
    if not appended_items:
        return {
            "success": False,
            "resolve_info": resolve_info,
            "project_name": project_name,
            "timeline_name": timeline_name,
            "clip_properties": clip_props,
            "raw_audio_mapping": audio_mapping_dict,
            "error": "MediaPool.AppendToTimeline returned empty/None.",
        }

    tracks, timeline_items = _collect_timeline_snapshot(timeline)
    timeline_start = int(timeline.GetStartFrame() or 0)
    timeline_end = int(timeline.GetEndFrame() or 0)

    # Optional FCPXML 1.10 ImportTimelineFromFile capability spike inside the isolated project.
    interchange_result: dict[str, Any] = {"attempted": False}
    if fcpxml_path:
        interchange_result = {
            "attempted": True,
            "format": "fcpxml_1_10",
            "file_path": str(fcpxml_path),
            "imported_timeline_name": fcpxml_timeline_name,
            "success": False,
            "video_item_count": 0,
            "audio_track_count": 0,
            "error": None,
        }
        try:
            imported_tl = media_pool.ImportTimelineFromFile(
                str(fcpxml_path),
                {
                    "timelineName": fcpxml_timeline_name,
                    "importSourceClips": True,
                },
            )
            if imported_tl is not None:
                v_items = imported_tl.GetItemListInTrack("video", 1) or []
                a_tracks = int(imported_tl.GetTrackCount("audio") or 0)
                interchange_result["success"] = True
                interchange_result["video_item_count"] = len(v_items)
                interchange_result["audio_track_count"] = a_tracks
            else:
                interchange_result["error"] = "ImportTimelineFromFile returned None."
        except Exception as exc:
            interchange_result["error"] = str(exc)

        # Keep the primary Phase 0 timeline selected for user inspection.
        project.SetCurrentTimeline(timeline)

    project_manager.SaveProject()

    return {
        "success": True,
        "resolve_info": resolve_info,
        "project_name": project_name,
        "timeline_name": timeline_name,
        "clip_properties": clip_props,
        "raw_audio_mapping": audio_mapping_dict,
        "derived_fps": fps,
        "derived_total_frames": total_frames,
        "derived_resolution": [width, height],
        "requested_ranges": requested_ranges,
        "timeline_start_frame": timeline_start,
        "timeline_end_frame": timeline_end,
        "tracks": tracks,
        "timeline_items": timeline_items,
        "interchange_validation": interchange_result,
        "warnings": warnings,
        "error": None,
    }


def _handle_import_fcpxml(req: dict[str, Any]) -> dict[str, Any]:
    fcpxml_path = str(req.get("fcpxml_path") or "")
    timeline_name = str(req.get("timeline_name") or "AVE_Phase0_FCPXML")
    restore_timeline_name = req.get("restore_timeline_name")
    expected_project_name = req.get("expected_project_name")

    result: dict[str, Any] = {
        "attempted": True,
        "format": "fcpxml_1_10",
        "file_path": fcpxml_path,
        "imported_timeline_name": timeline_name,
        "success": False,
        "video_item_count": 0,
        "audio_track_count": 0,
        "error": None,
    }

    resolve, err = _connect_resolve()
    if err or resolve is None:
        result["error"] = err
        return result

    pm = resolve.GetProjectManager()
    project = pm.GetCurrentProject() if pm else None
    if project is None:
        result["error"] = "No current project loaded in DaVinci Resolve."
        return result

    if expected_project_name and project.GetName() != expected_project_name:
        result["error"] = (
            f"Safety guard: active project '{project.GetName()}' does not match "
            f"isolated test project '{expected_project_name}'."
        )
        return result

    media_pool = project.GetMediaPool()
    if media_pool is None:
        result["error"] = "project.GetMediaPool() returned None."
        return result

    try:
        imported_tl = media_pool.ImportTimelineFromFile(
            fcpxml_path,
            {"timelineName": timeline_name, "importSourceClips": True},
        )
        if imported_tl is not None:
            v_items = imported_tl.GetItemListInTrack("video", 1) or []
            a_tracks = int(imported_tl.GetTrackCount("audio") or 0)
            result["success"] = True
            result["video_item_count"] = len(v_items)
            result["audio_track_count"] = a_tracks
        else:
            result["error"] = "ImportTimelineFromFile returned None."
    except Exception as exc:
        result["error"] = str(exc)

    if restore_timeline_name:
        tl_count = int(project.GetTimelineCount() or 0)
        for idx in range(1, tl_count + 1):
            tl = project.GetTimelineByIndex(idx)
            if tl and tl.GetName() == restore_timeline_name:
                project.SetCurrentTimeline(tl)
                break

    pm.SaveProject()
    return result


def _handle_rough_cut(req: dict[str, Any]) -> dict[str, Any]:
    """Execute a validated Phase 7 Edit Decision Manifest inside an isolated DaVinci Resolve project."""
    resolve, err = _connect_resolve()
    if err or resolve is None:
        return {
            "success": False,
            "resolve_info": {
                "connected": False,
                "bridge_python_version": sys.version.split()[0],
                "bridge_python_executable": sys.executable,
                "error": err,
            },
            "error": err,
        }

    resolve_info = _get_resolve_info(resolve)
    warnings: list[str] = []

    project_manager = resolve.GetProjectManager()
    if project_manager is None:
        return {
            "success": False,
            "resolve_info": resolve_info,
            "error": "resolve.GetProjectManager() returned None.",
        }

    project_name = str(req["project_name"])
    timeline_name = str(req["timeline_name"])
    working_video_path = str(req["working_video_path"])
    requested_ranges = list(req.get("clip_ranges") or [])
    audio_track_plans = list(req.get("audio_tracks") or [])
    marker_specs = list(req.get("markers") or [])

    if not requested_ranges:
        return {
            "success": False,
            "resolve_info": resolve_info,
            "project_name": project_name,
            "error": "No clip ranges provided to execute_rough_cut.",
        }

    # Always create a brand-new isolated project unless explicitly authorized later
    project = project_manager.CreateProject(project_name)
    if project is None:
        return {
            "success": False,
            "resolve_info": resolve_info,
            "project_name": project_name,
            "error": f"Failed to create isolated Resolve project '{project_name}'.",
        }

    media_pool = project.GetMediaPool()
    if media_pool is None:
        return {
            "success": False,
            "resolve_info": resolve_info,
            "project_name": project_name,
            "error": "project.GetMediaPool() returned None.",
        }

    imported = media_pool.ImportMedia([working_video_path]) or []
    if not imported:
        return {
            "success": False,
            "resolve_info": resolve_info,
            "project_name": project_name,
            "error": f"MediaPool.ImportMedia failed for '{working_video_path}'.",
        }

    clip = imported[0]
    clip_props = clip.GetClipProperty() or {}
    total_frames = _parse_total_frames(clip_props)
    width, height = _parse_resolution(clip_props)

    raw_audio_mapping = None
    try:
        raw_audio_mapping = clip.GetAudioMapping()
    except Exception as exc:
        warnings.append(f"GetAudioMapping() failed: {exc}")

    audio_mapping_dict: dict[str, Any] = {}
    if isinstance(raw_audio_mapping, str) and raw_audio_mapping.strip():
        try:
            audio_mapping_dict = json.loads(raw_audio_mapping)
        except json.JSONDecodeError:
            warnings.append("GetAudioMapping() returned non-JSON string.")
    elif isinstance(raw_audio_mapping, dict):
        audio_mapping_dict = raw_audio_mapping

    # Guard frame bounds against Resolve's observed clip length (tolerate <= 2 frame HEVC tail delta)
    effective_ranges: list[dict[str, Any]] = []
    for r in requested_ranges:
        s_f = int(r["start_frame"])
        e_f = int(r["end_frame"])
        if total_frames > 0 and e_f > total_frames:
            if e_f - total_frames <= 3 and total_frames > s_f:
                warnings.append(
                    f"Clamped clip {r.get('label', '')} end_frame {e_f} -> {total_frames} "
                    "to match Resolve's observed clip frame count."
                )
                e_f = total_frames
            else:
                return {
                    "success": False,
                    "resolve_info": resolve_info,
                    "project_name": project_name,
                    "clip_properties": clip_props,
                    "raw_audio_mapping": audio_mapping_dict,
                    "error": (
                        f"Clip {r.get('label', '')} range [{s_f}, {e_f}) exceeds "
                        f"Resolve observed clip duration ({total_frames} frames)."
                    ),
                }
        effective_ranges.append(
            {"start_frame": s_f, "end_frame": e_f, "label": str(r.get("label", ""))}
        )

    # Match timeline FPS and resolution to the source recording before creating timeline
    fps_str = str(clip_props.get("FPS", "") or "").strip()
    if fps_str:
        if not project.SetSetting("timelineFrameRate", fps_str):
            warnings.append(f"Could not set timelineFrameRate='{fps_str}'; using project default.")
    if width > 0 and height > 0:
        project.SetSetting("timelineResolutionWidth", str(width))
        project.SetSetting("timelineResolutionHeight", str(height))

    timeline = media_pool.CreateEmptyTimeline(timeline_name)
    if timeline is None:
        return {
            "success": False,
            "resolve_info": resolve_info,
            "project_name": project_name,
            "error": f"CreateEmptyTimeline('{timeline_name}') returned None.",
        }
    project.SetCurrentTimeline(timeline)
    timeline.SetTrackName("video", 1, "V1_RoughCut")

    # Prepare multi-track audio lanes with Phase 1 role names
    plan_by_idx = {
        int(p["track_index"]): p for p in audio_track_plans if "track_index" in p
    }
    track_mapping = audio_mapping_dict.get("track_mapping") or {}
    source_audio_tracks = sorted(
        ((int(k), v) for k, v in track_mapping.items() if str(k).isdigit()),
        key=lambda item: item[0],
    )
    if source_audio_tracks:
        existing_audio_count = int(timeline.GetTrackCount("audio") or 0)
        for track_idx, track_meta in source_audio_tracks:
            subtype = _map_audio_subtype(str(track_meta.get("type", "Stereo")))
            if track_idx > existing_audio_count:
                timeline.AddTrack("audio", subtype)
                existing_audio_count += 1
            planned = plan_by_idx.get(track_idx)
            t_name = (
                str(planned.get("resolve_track_name"))
                if planned and planned.get("resolve_track_name")
                else f"Source_A{track_idx}"
            )
            timeline.SetTrackName("audio", track_idx, t_name)

    # Append all validated clips using half-open [startFrame, endFrame)
    clip_infos = [
        {
            "mediaPoolItem": clip,
            "startFrame": int(r["start_frame"]),
            "endFrame": int(r["end_frame"]),
        }
        for r in effective_ranges
    ]
    appended_items = media_pool.AppendToTimeline(clip_infos)
    if not appended_items:
        return {
            "success": False,
            "resolve_info": resolve_info,
            "project_name": project_name,
            "timeline_name": timeline_name,
            "clip_properties": clip_props,
            "raw_audio_mapping": audio_mapping_dict,
            "error": "MediaPool.AppendToTimeline returned empty/None.",
        }

    # Non-destructively disable redundant OBS full-mix / duplicate / silent tracks
    muted_tracks: list[int] = []
    for track_idx, planned in sorted(plan_by_idx.items()):
        if not planned.get("enabled_on_timeline", True):
            try:
                ok = timeline.SetTrackEnable("audio", track_idx, False)
                if ok:
                    muted_tracks.append(track_idx)
                else:
                    warnings.append(
                        f"Resolve SetTrackEnable('audio', {track_idx}, False) returned False."
                    )
            except Exception as exc:
                warnings.append(f"Could not disable audio track A{track_idx}: {exc}")

    # Apply editorial timeline markers (0-based frame offset from timeline start)
    markers_applied = 0
    for mk in marker_specs:
        try:
            ok = timeline.AddMarker(
                int(mk["frame_offset"]),
                str(mk.get("color", "Blue")),
                str(mk.get("name", "Cut")),
                str(mk.get("note", "")),
                int(mk.get("duration_frames", 1)),
            )
            if ok:
                markers_applied += 1
        except Exception as exc:
            warnings.append(f"AddMarker failed at offset {mk.get('frame_offset')}: {exc}")

    tracks, timeline_items = _collect_timeline_snapshot(timeline)
    timeline_start = int(timeline.GetStartFrame() or 0)
    timeline_end = int(timeline.GetEndFrame() or 0)
    project_manager.SaveProject()

    return {
        "success": True,
        "resolve_info": resolve_info,
        "project_name": project_name,
        "timeline_name": timeline_name,
        "clip_properties": clip_props,
        "raw_audio_mapping": audio_mapping_dict,
        "effective_ranges": effective_ranges,
        "timeline_start_frame": timeline_start,
        "timeline_end_frame": timeline_end,
        "tracks": tracks,
        "timeline_items": timeline_items,
        "markers_requested": len(marker_specs),
        "markers_applied": markers_applied,
        "muted_audio_tracks": muted_tracks,
        "warnings": warnings,
        "error": None,
    }


def _handle_attach_subtitles(req: dict[str, Any]) -> dict[str, Any]:
    """Import an exported .srt subtitle track into an isolated AVE_* DaVinci Resolve project."""
    srt_path = str(req.get("srt_path") or "")
    expected_project_name = req.get("expected_project_name")
    expected_timeline_name = req.get("expected_timeline_name")
    subtitle_track_name = str(req.get("subtitle_track_name") or "S1_AI_Subtitles")

    result: dict[str, Any] = {
        "attempted": True,
        "connected": False,
        "project_name": None,
        "timeline_name": None,
        "srt_imported_to_media_pool": False,
        "subtitle_track_added": False,
        "subtitle_items_placed": 0,
        "fusion_template_exported": bool(req.get("fusion_template_exported", False)),
        "warnings": [],
        "error": None,
    }

    resolve, err = _connect_resolve()
    if err or resolve is None:
        result["error"] = err
        return result
    result["connected"] = True

    pm = resolve.GetProjectManager()
    project = None
    if pm is not None:
        if expected_project_name:
            curr = pm.GetCurrentProject()
            if curr and curr.GetName() == expected_project_name:
                project = curr
            else:
                project = pm.LoadProject(str(expected_project_name))
        else:
            project = pm.GetCurrentProject()

    if project is None:
        result["error"] = f"Target DaVinci Resolve project not found/loaded ({expected_project_name or 'current'})."
        return result

    proj_name = str(project.GetName() or "")
    result["project_name"] = proj_name
    # Safety guardrail: never modify non-AVE user projects without explicit target match
    if not expected_project_name and not proj_name.startswith("AVE_"):
        result["error"] = (
            f"Safety guard: active project '{proj_name}' is not an isolated AVE_* project. "
            "Pass --project-name explicitly or run rough-cut first."
        )
        return result

    timeline = None
    if expected_timeline_name:
        tl_count = int(project.GetTimelineCount() or 0)
        for idx in range(1, tl_count + 1):
            tl = project.GetTimelineByIndex(idx)
            if tl and tl.GetName() == expected_timeline_name:
                timeline = tl
                project.SetCurrentTimeline(tl)
                break
    if timeline is None:
        timeline = project.GetCurrentTimeline()

    if timeline is None:
        result["error"] = "No active timeline available in target DaVinci Resolve project."
        return result
    result["timeline_name"] = str(timeline.GetName() or "")

    media_pool = project.GetMediaPool()
    if media_pool is None:
        result["error"] = "project.GetMediaPool() returned None."
        return result

    if not os.path.isfile(srt_path):
        result["error"] = f"SRT file not found: {srt_path}"
        return result

    imported_srt = media_pool.ImportMedia([srt_path]) or []
    if not imported_srt:
        result["error"] = f"MediaPool.ImportMedia failed for SRT file '{srt_path}'."
        return result
    result["srt_imported_to_media_pool"] = True
    srt_item = imported_srt[0]

    # Ensure a subtitle track exists and name it cleanly
    sub_count = int(timeline.GetTrackCount("subtitle") or 0)
    if sub_count < 1:
        added = bool(timeline.AddTrack("subtitle"))
        result["subtitle_track_added"] = added
        sub_count = int(timeline.GetTrackCount("subtitle") or 0)
    else:
        result["subtitle_track_added"] = True

    if sub_count >= 1:
        try:
            timeline.SetTrackName("subtitle", 1, subtitle_track_name)
        except Exception:
            pass

    tl_start = int(timeline.GetStartFrame() or 0)
    placed_items: list[Any] = []
    try:
        placed_items = (
            media_pool.AppendToTimeline(
                [{"mediaPoolItem": srt_item, "trackIndex": 1, "recordFrame": tl_start}]
            )
            or []
        )
    except Exception as exc:
        result["warnings"].append(f"AppendToTimeline(dict) for SRT raised: {exc}")

    if not placed_items:
        try:
            placed_items = media_pool.AppendToTimeline([srt_item]) or []
        except Exception as exc:
            result["warnings"].append(f"AppendToTimeline([srt_item]) raised: {exc}")

    observed_sub_items = timeline.GetItemListInTrack("subtitle", 1) or []
    result["subtitle_items_placed"] = len(observed_sub_items)
    if result["subtitle_items_placed"] == 0:
        result["warnings"].append(
            "SRT imported cleanly into Media Pool and subtitle track created, but Resolve Scripting API "
            "did not auto-place SRT items onto Subtitle Track 1; drag the imported .srt from Media Pool "
            "onto S1_AI_Subtitles (or use Timeline -> Import Subtitle)."
        )

    pm.SaveProject()
    return result


def _handle_attach_creative_assets(req: dict[str, Any]) -> dict[str, Any]:
    """Import selected Phase 9 SFX & meme assets onto dedicated editable Resolve tracks."""
    placements = list(req.get("placements") or [])
    expected_project_name = req.get("expected_project_name")
    expected_timeline_name = req.get("expected_timeline_name")

    result: dict[str, Any] = {
        "attempted": True,
        "connected": False,
        "project_name": None,
        "timeline_name": None,
        "sfx_track_index": None,
        "sfx_track_name": None,
        "meme_track_index": None,
        "assets_imported": 0,
        "sfx_requested": sum(1 for p in placements if p.get("target_track_type") == "audio"),
        "sfx_placed": 0,
        "memes_requested": sum(1 for p in placements if p.get("target_track_type") == "video"),
        "memes_placed": 0,
        "warnings": [],
        "error": None,
    }

    if not placements:
        result["warnings"].append("No active SFX or meme placements requested; nothing added to Resolve.")
        return result

    resolve, err = _connect_resolve()
    if err or resolve is None:
        result["error"] = err
        return result
    result["connected"] = True

    pm = resolve.GetProjectManager()
    project = None
    if pm is not None:
        if expected_project_name:
            curr = pm.GetCurrentProject()
            if curr and curr.GetName() == expected_project_name:
                project = curr
            else:
                project = pm.LoadProject(str(expected_project_name))
        else:
            project = pm.GetCurrentProject()

    if project is None:
        result["error"] = f"Target DaVinci Resolve project not found/loaded ({expected_project_name or 'current'})."
        return result

    proj_name = str(project.GetName() or "")
    result["project_name"] = proj_name
    if not expected_project_name and not proj_name.startswith("AVE_"):
        result["error"] = (
            f"Safety guard: active project '{proj_name}' is not an isolated AVE_* project. "
            "Pass --project-name explicitly or run rough-cut first."
        )
        return result

    timeline = None
    if expected_timeline_name:
        tl_count = int(project.GetTimelineCount() or 0)
        for idx in range(1, tl_count + 1):
            tl = project.GetTimelineByIndex(idx)
            if tl and tl.GetName() == expected_timeline_name:
                timeline = tl
                project.SetCurrentTimeline(tl)
                break
    if timeline is None:
        timeline = project.GetCurrentTimeline()

    if timeline is None:
        result["error"] = "No active timeline available in target DaVinci Resolve project."
        return result
    result["timeline_name"] = str(timeline.GetName() or "")

    media_pool = project.GetMediaPool()
    if media_pool is None:
        result["error"] = "project.GetMediaPool() returned None."
        return result

    root_folder = media_pool.GetRootFolder()
    sfx_folder = None
    if root_folder is not None:
        for sub in (root_folder.GetSubFolderList() or []):
            if sub.GetName() == "AVE_SFX_Memes":
                sfx_folder = sub
                break
        if sfx_folder is None:
            sfx_folder = media_pool.AddSubFolder(root_folder, "AVE_SFX_Memes")
        if sfx_folder is not None:
            media_pool.SetCurrentFolder(sfx_folder)

    # Import unique existing asset files into AVE_SFX_Memes subfolder
    unique_paths: list[str] = []
    seen_norm: set[str] = set()
    for p in placements:
        fpath = str(p.get("asset_file_path") or "")
        if fpath and os.path.isfile(fpath) and fpath.lower() not in seen_norm:
            seen_norm.add(fpath.lower())
            unique_paths.append(fpath)

    imported_by_path: dict[str, Any] = {}
    for fpath in unique_paths:
        items = media_pool.ImportMedia([fpath]) or []
        if items:
            imported_by_path[fpath.lower()] = items[0]
        else:
            result["warnings"].append(f"MediaPool.ImportMedia failed for '{fpath}'.")
    result["assets_imported"] = len(imported_by_path)

    tl_start = int(timeline.GetStartFrame() or 0)

    # Dedicated editable audio track for SFX
    sfx_placements = [p for p in placements if p.get("target_track_type") == "audio"]
    if sfx_placements:
        existing_audio = int(timeline.GetTrackCount("audio") or 0)
        timeline.AddTrack("audio", "stereo")
        sfx_track_idx = int(timeline.GetTrackCount("audio") or (existing_audio + 1))
        sfx_track_name = f"A{sfx_track_idx}_AI_SFX"
        timeline.SetTrackName("audio", sfx_track_idx, sfx_track_name)
        result["sfx_track_index"] = sfx_track_idx
        result["sfx_track_name"] = sfx_track_name

        before_items = len(timeline.GetItemListInTrack("audio", sfx_track_idx) or [])
        for p in sfx_placements:
            fpath = str(p.get("asset_file_path") or "").lower()
            mp_item = imported_by_path.get(fpath)
            if mp_item is None:
                continue
            rec_frame = tl_start + int(p.get("output_frame_offset") or 0)
            try:
                media_pool.AppendToTimeline(
                    [
                        {
                            "mediaPoolItem": mp_item,
                            "mediaType": 2,
                            "trackIndex": sfx_track_idx,
                            "recordFrame": rec_frame,
                        }
                    ]
                )
            except Exception as exc:
                result["warnings"].append(f"AppendToTimeline SFX failed for {p.get('asset_title')}: {exc}")

        after_items = len(timeline.GetItemListInTrack("audio", sfx_track_idx) or [])
        result["sfx_placed"] = max(0, after_items - before_items)

    # Dedicated editable video track for visual memes (if any)
    meme_placements = [p for p in placements if p.get("target_track_type") == "video"]
    if meme_placements:
        existing_video = int(timeline.GetTrackCount("video") or 1)
        timeline.AddTrack("video")
        meme_track_idx = int(timeline.GetTrackCount("video") or (existing_video + 1))
        timeline.SetTrackName("video", meme_track_idx, f"V{meme_track_idx}_AI_Memes")
        result["meme_track_index"] = meme_track_idx

        before_v = len(timeline.GetItemListInTrack("video", meme_track_idx) or [])
        for p in meme_placements:
            fpath = str(p.get("asset_file_path") or "").lower()
            mp_item = imported_by_path.get(fpath)
            if mp_item is None:
                continue
            rec_frame = tl_start + int(p.get("output_frame_offset") or 0)
            try:
                media_pool.AppendToTimeline(
                    [
                        {
                            "mediaPoolItem": mp_item,
                            "mediaType": 1,
                            "trackIndex": meme_track_idx,
                            "recordFrame": rec_frame,
                        }
                    ]
                )
            except Exception as exc:
                result["warnings"].append(f"AppendToTimeline meme failed for {p.get('asset_title')}: {exc}")

        after_v = len(timeline.GetItemListInTrack("video", meme_track_idx) or [])
        result["memes_placed"] = max(0, after_v - before_v)

    if root_folder is not None:
        media_pool.SetCurrentFolder(root_folder)
    pm.SaveProject()
    return result


def _handle_apply_creative_edits(request: dict[str, Any]) -> dict[str, Any]:
    """Phase 10: Apply verified Resolve SDK transforms (ZoomX/ZoomY/DynamicZoomEase), freeze stills, transition markers, and mastered stems."""
    result: dict[str, Any] = {
        "attempted": True,
        "connected": False,
        "project_name": None,
        "timeline_name": None,
        "zooms_requested": 0,
        "zooms_applied": 0,
        "freeze_frames_requested": 0,
        "freeze_frames_placed": 0,
        "transition_markers_placed": 0,
        "audio_stems_placed": 0,
        "fusion_templates_exported": len(request.get("fusion_templates") or {}),
        "warnings": [],
        "error": None,
    }

    resolve, err = _connect_resolve()
    if resolve is None:
        result["error"] = err
        return result
    result["connected"] = True

    pm = resolve.GetProjectManager()
    if pm is None:
        result["error"] = "GetProjectManager() returned None."
        return result

    expected_project = request.get("expected_project_name")
    project = pm.GetCurrentProject()
    if expected_project and (project is None or project.GetName() != expected_project):
        loaded = pm.LoadProject(expected_project)
        if loaded is not None:
            project = loaded
    if project is None:
        result["error"] = "No active DaVinci Resolve project found."
        return result

    proj_name = project.GetName()
    result["project_name"] = proj_name
    if not str(proj_name).startswith("AVE_"):
        result["error"] = (
            f"Safety guardrail: refusing to modify non-AVE project '{proj_name}'. "
            "Run Phase 7 `rough-cut` first to create an isolated AVE_* project."
        )
        return result

    timeline = project.GetCurrentTimeline()
    expected_tl = request.get("expected_timeline_name")
    if expected_tl and (timeline is None or timeline.GetName() != expected_tl):
        tl_count = int(project.GetTimelineCount() or 0)
        for idx in range(1, tl_count + 1):
            cand = project.GetTimelineByIndex(idx)
            if cand is not None and cand.GetName() == expected_tl:
                project.SetCurrentTimeline(cand)
                timeline = cand
                break
    if timeline is None:
        result["error"] = "No active timeline found in Resolve project."
        return result
    result["timeline_name"] = timeline.GetName()

    tl_start = int(timeline.GetStartFrame() or 0)
    media_pool = project.GetMediaPool()
    root_folder = media_pool.GetRootFolder() if media_pool else None

    visual_effects = list(request.get("visual_effects") or [])
    transitions = list(request.get("transitions") or [])
    processed_stems = dict((request.get("audio_mix") or {}).get("processed_stems") or {})

    # 1. Apply verified static/dynamic zoom & reframe properties on V1 timeline items + markers
    v1_items = list(timeline.GetItemListInTrack("video", 1) or [])
    zoom_fx = [fx for fx in visual_effects if fx.get("effect_type") in ("punch_zoom", "slow_zoom", "reframe_vertical")]
    result["zooms_requested"] = len(zoom_fx)

    for fx in zoom_fx:
        start_off = int(fx.get("output_start_frame") or 0)
        end_off = int(fx.get("output_end_frame") or (start_off + 30))
        abs_start = tl_start + start_off
        zf = float(fx.get("zoom_factor") or 1.0)
        fx_type = str(fx.get("effect_type") or "punch_zoom")

        # Always add a visual Yellow marker on the timeline so the editor can review every zoom beat
        try:
            timeline.AddMarker(
                start_off,
                "Yellow",
                f"{fx.get('effect_id')} {fx_type} ({zf:.2f}x)",
                str(fx.get("reason") or "")[:180],
                max(1, end_off - start_off),
            )
        except Exception:
            pass

        # Find owning V1 clip and apply verified Resolve SDK SetProperty keys
        for item in v1_items:
            try:
                it_s = int(item.GetStart())
                it_e = int(item.GetEnd())
            except Exception:
                continue
            if it_s <= abs_start < it_e:
                try:
                    ok_g = item.SetProperty("ZoomGang", True)
                    ok_x = item.SetProperty("ZoomX", zf)
                    ok_y = item.SetProperty("ZoomY", zf)
                    if fx_type == "slow_zoom":
                        item.SetProperty("DynamicZoomEase", 3)  # DYNAMIC_ZOOM_EASE_IN_AND_OUT
                    if ok_x or ok_y or ok_g:
                        result["zooms_applied"] += 1
                except Exception as exc:
                    result["warnings"].append(f"SetProperty zoom failed for {fx.get('effect_id')}: {exc}")
                break

    # 2. Place freeze-frame still PNGs on dedicated V2_AI_Creative_FX track (100% editable in Resolve!)
    freeze_fx = [
        fx for fx in visual_effects
        if fx.get("effect_type") == "freeze_frame" and fx.get("freeze_still_path") and os.path.isfile(str(fx.get("freeze_still_path")))
    ]
    result["freeze_frames_requested"] = len(freeze_fx)
    if freeze_fx and media_pool is not None:
        fx_folder = None
        if root_folder is not None:
            for sub in (root_folder.GetSubFolderList() or []):
                if sub.GetName() == "AVE_Creative_FX":
                    fx_folder = sub
                    break
            if fx_folder is None:
                fx_folder = media_pool.AddSubFolder(root_folder, "AVE_Creative_FX")
            if fx_folder is not None:
                media_pool.SetCurrentFolder(fx_folder)

        existing_v = int(timeline.GetTrackCount("video") or 1)
        timeline.AddTrack("video")
        fx_v_idx = int(timeline.GetTrackCount("video") or (existing_v + 1))
        timeline.SetTrackName("video", fx_v_idx, f"V{fx_v_idx}_AI_Creative_FX")

        for fx in freeze_fx:
            still_path = str(fx.get("freeze_still_path"))
            imported = media_pool.ImportMedia([still_path]) or []
            if not imported:
                result["warnings"].append(f"Failed to import freeze still {still_path}")
                continue
            start_off = int(fx.get("output_start_frame") or 0)
            end_off = max(start_off + 15, int(fx.get("output_end_frame") or (start_off + 42)))
            try:
                timeline.AddMarker(
                    start_off,
                    "Red",
                    f"{fx.get('effect_id')} freeze_frame",
                    str(fx.get("reason") or "")[:180],
                    max(1, end_off - start_off),
                )
                media_pool.AppendToTimeline(
                    [
                        {
                            "mediaPoolItem": imported[0],
                            "mediaType": 1,
                            "trackIndex": fx_v_idx,
                            "startFrame": 0,
                            "endFrame": max(1, end_off - start_off),
                            "recordFrame": tl_start + start_off,
                        }
                    ]
                )
                result["freeze_frames_placed"] += 1
            except Exception as exc:
                result["warnings"].append(f"Freeze frame placement failed for {fx.get('effect_id')}: {exc}")

    # 3. Mark planned transitions on the timeline (Resolve Python API has no direct AddTransition() call)
    for tr in transitions:
        if tr.get("transition_type") == "hard_cut":
            continue
        try:
            ok = timeline.AddMarker(
                int(tr.get("output_frame_offset") or 0),
                "Purple",
                f"{tr.get('transition_id')} {tr.get('transition_type')} ({tr.get('duration_seconds')}s)",
                str(tr.get("reason") or "")[:180],
                1,
            )
            if ok:
                result["transition_markers_placed"] += 1
        except Exception as exc:
            result["warnings"].append(f"Transition marker failed for {tr.get('transition_id')}: {exc}")

    # 4. Import non-destructive normalized/ducked audio stems onto dedicated editable stereo tracks
    if processed_stems and media_pool is not None:
        if root_folder is not None:
            mix_folder = None
            for sub in (root_folder.GetSubFolderList() or []):
                if sub.GetName() == "AVE_Audio_Mix":
                    mix_folder = sub
                    break
            if mix_folder is None:
                mix_folder = media_pool.AddSubFolder(root_folder, "AVE_Audio_Mix")
            if mix_folder is not None:
                media_pool.SetCurrentFolder(mix_folder)

        for stem_label, stem_path in processed_stems.items():
            if not stem_path or not os.path.isfile(str(stem_path)):
                continue
            imported = media_pool.ImportMedia([str(stem_path)]) or []
            if not imported:
                continue
            try:
                timeline.AddTrack("audio", "stereo")
                a_idx = int(timeline.GetTrackCount("audio") or 1)
                timeline.SetTrackName("audio", a_idx, f"A{a_idx}_AI_{stem_label}")
                media_pool.AppendToTimeline(
                    [
                        {
                            "mediaPoolItem": imported[0],
                            "mediaType": 2,
                            "trackIndex": a_idx,
                            "recordFrame": tl_start,
                        }
                    ]
                )
                result["audio_stems_placed"] += 1
            except Exception as exc:
                result["warnings"].append(f"Audio stem placement failed for {stem_label}: {exc}")

    if root_folder is not None:
        media_pool.SetCurrentFolder(root_folder)
    pm.SaveProject()
    return result


def main() -> int:
    try:
        raw_input = sys.stdin.read()
        request = json.loads(raw_input) if raw_input.strip() else {}
        action = request.get("action")
        if action == "ping":
            result = _handle_ping()
        elif action == "phase0_demo":
            result = _handle_phase0_demo(request)
        elif action == "import_fcpxml":
            result = _handle_import_fcpxml(request)
        elif action == "execute_rough_cut":
            result = _handle_rough_cut(request)
        elif action == "attach_subtitles":
            result = _handle_attach_subtitles(request)
        elif action == "attach_creative_assets":
            result = _handle_attach_creative_assets(request)
        elif action == "apply_creative_edits":
            result = _handle_apply_creative_edits(request)
        else:
            result = {"success": False, "error": f"Unknown bridge action: {action!r}"}
        _emit(result)
        return 0
    except Exception as exc:
        _emit(
            {
                "success": False,
                "error": f"Unhandled bridge exception: {exc}",
                "traceback": traceback.format_exc(),
            }
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
