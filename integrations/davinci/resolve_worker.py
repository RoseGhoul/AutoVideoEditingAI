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
