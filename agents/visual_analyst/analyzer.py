"""Coarse-to-fine OpenCV frame sampling, scene-cut, motion, letterbox, and HUD ROI analysis."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np

from core.config import VisualAnalysisConfig
from schemas.phase4 import HudRoiSpec, KeyframeReference, OcrDetection, VisualTimelinePoint

logger = logging.getLogger("ave.visual.analyzer")

DEFAULT_HUD_ROIS: list[HudRoiSpec] = [
    HudRoiSpec(name="top_left", x=0.00, y=0.00, w=0.28, h=0.20),
    HudRoiSpec(name="top_right", x=0.68, y=0.00, w=0.32, h=0.25),
    HudRoiSpec(name="bottom_left", x=0.00, y=0.78, w=0.32, h=0.22),
    HudRoiSpec(name="bottom_right", x=0.68, y=0.78, w=0.32, h=0.22),
    HudRoiSpec(name="center_banner", x=0.22, y=0.22, w=0.56, h=0.32),
]


def _clamp01(val: float) -> float:
    return round(max(0.0, min(1.0, val)), 4)


def detect_letterbox_bars(gray_frame: np.ndarray) -> bool:
    """Detect cinematic top/bottom black letterbox bars while ignoring all-black frames."""
    h, w = gray_frame.shape[:2]
    if h < 40 or w < 40:
        return False
    band = max(4, int(round(h * 0.10)))
    top = gray_frame[:band, :]
    bottom = gray_frame[h - band :, :]
    center = gray_frame[int(h * 0.22) : int(h * 0.78), :]

    top_dark = float(np.mean(top)) < 12.0 and float(np.std(top)) < 8.0
    bot_dark = float(np.mean(bottom)) < 12.0 and float(np.std(bottom)) < 8.0
    center_active = float(np.mean(center)) > 22.0 and float(np.std(center)) > 12.0
    return bool(top_dark and bot_dark and center_active)


def compute_hsv_hist(bgr_frame: np.ndarray) -> np.ndarray:
    """Compute an L1-normalized compact 2D Hue-Saturation histogram for scene-cut detection."""
    hsv = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256]).astype(np.float32)
    total = float(hist.sum())
    if total > 0.0:
        hist /= total
    return hist


def hist_distance(hist_a: np.ndarray, hist_b: np.ndarray) -> float:
    """Return exact Total Variation distance in [0, 1] between two L1-normalized histograms."""
    tv = 0.5 * float(np.sum(np.abs(hist_a - hist_b)))
    return _clamp01(tv)


def compute_optical_flow_motion(
    prev_small_gray: np.ndarray,
    curr_small_gray: np.ndarray,
) -> float:
    """Compute normalized [0, 1] dense Farneback optical-flow motion magnitude on small frames."""
    flow = cv2.calcOpticalFlowFarneback(
        prev_small_gray,
        curr_small_gray,
        None,
        pyr_scale=0.5,
        levels=2,
        winsize=9,
        iterations=2,
        poly_n=5,
        poly_sigma=1.1,
        flags=0,
    )
    mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
    # 75th/90th blend captures both global camera pan and localized combat motion
    score_raw = 0.6 * float(np.mean(mag)) + 0.4 * float(np.percentile(mag, 90))
    return _clamp01(score_raw / 8.0)


def compute_hud_roi_diffs(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    rois: list[HudRoiSpec],
) -> dict[str, float]:
    """Compute mean normalized absolute pixel difference inside each normalized HUD ROI."""
    h, w = curr_gray.shape[:2]
    out: dict[str, float] = {}
    for roi in rois:
        x0 = max(0, min(w - 1, int(round(roi.x * w))))
        y0 = max(0, min(h - 1, int(round(roi.y * h))))
        x1 = max(x0 + 1, min(w, int(round((roi.x + roi.w) * w))))
        y1 = max(y0 + 1, min(h, int(round((roi.y + roi.h) * h))))
        diff = cv2.absdiff(prev_gray[y0:y1, x0:x1], curr_gray[y0:y1, x0:x1])
        out[roi.name] = _clamp01(float(np.mean(diff)) / 255.0)
    return out


def analyze_frame_pair(
    curr_bgr: np.ndarray,
    prev_bgr: np.ndarray | None,
    time_seconds: float,
    frame_index: int,
    cfg: VisualAnalysisConfig,
    rois: list[HudRoiSpec] | None = None,
    prev_hist: np.ndarray | None = None,
    prev_small_gray: np.ndarray | None = None,
) -> tuple[VisualTimelinePoint, np.ndarray, np.ndarray]:
    """Analyze a single resized BGR frame relative to the previous sampled frame."""
    active_rois = rois or DEFAULT_HUD_ROIS
    curr_gray = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY)
    curr_hist = compute_hsv_hist(curr_bgr)
    curr_small_gray = cv2.resize(
        curr_gray, (cfg.flow_width, cfg.flow_height), interpolation=cv2.INTER_AREA
    )

    brightness = _clamp01(float(np.mean(curr_gray)) / 255.0)
    is_dark = brightness < 0.06
    is_letterboxed = detect_letterbox_bars(curr_gray)

    if prev_bgr is None or prev_hist is None or prev_small_gray is None:
        point = VisualTimelinePoint(
            time_seconds=round(time_seconds, 4),
            frame_index=frame_index,
            brightness=brightness,
            is_letterboxed=is_letterboxed,
            is_dark_frame=is_dark,
        )
        return point, curr_hist, curr_small_gray

    prev_gray = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY)
    frame_diff = _clamp01(float(np.mean(cv2.absdiff(prev_gray, curr_gray))) / 255.0)
    h_diff = hist_distance(prev_hist, curr_hist)
    motion = compute_optical_flow_motion(prev_small_gray, curr_small_gray)
    roi_scores = compute_hud_roi_diffs(prev_gray, curr_gray, active_rois)
    hud_max = max(roi_scores.values()) if roi_scores else 0.0

    is_cut = (
        h_diff >= cfg.scene_cut_hist_threshold
        and frame_diff >= cfg.scene_cut_diff_threshold
    ) or (frame_diff >= max(0.32, cfg.scene_cut_diff_threshold * 1.8))

    is_static = frame_diff <= cfg.static_diff_threshold and motion <= 0.05
    visual_activity = _clamp01(0.55 * motion + 0.25 * min(1.0, frame_diff * 3.5) + 0.20 * min(1.0, hud_max * 3.0))

    point = VisualTimelinePoint(
        time_seconds=round(time_seconds, 4),
        frame_index=frame_index,
        brightness=brightness,
        frame_diff=frame_diff,
        hist_diff=h_diff,
        motion_score=motion,
        hud_change_score=hud_max,
        hud_roi_scores=roi_scores,
        visual_activity=visual_activity,
        is_scene_cut=is_cut,
        is_letterboxed=is_letterboxed,
        is_dark_frame=is_dark,
        is_static=is_static,
    )
    return point, curr_hist, curr_small_gray


def _iter_frames_ffmpeg_pipe(
    video_path: Path,
    ffmpeg_exe: Path,
    sample_fps: float,
    width: int,
    height: int,
    source_fps: float,
) -> Iterator[tuple[int, float, np.ndarray]]:
    """Stream downscaled BGR frames via FFmpeg (CUDA/D3D11VA hardware-accelerated decode when available)."""
    frame_bytes = width * height * 3
    # Try hardware-accelerated decode first (huge speedup on 1080p60/4K HEVC), fallback to multi-threaded CPU
    for hwaccel_args in (["-hwaccel", "auto"], []):
        cmd = [
            str(ffmpeg_exe),
            "-hide_banner",
            "-loglevel",
            "error",
            *hwaccel_args,
            "-i",
            str(video_path),
            "-vf",
            f"fps={sample_fps},scale={width}:{height}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "pipe:1",
        ]
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=frame_bytes * 4,
        )
        yielded_any = False
        sample_idx = 0
        try:
            assert proc.stdout is not None
            while True:
                buf = proc.stdout.read(frame_bytes)
                if len(buf) < frame_bytes:
                    break
                frame = np.frombuffer(buf, dtype=np.uint8).reshape((height, width, 3)).copy()
                t_sec = sample_idx / sample_fps
                frame_idx = int(round(t_sec * source_fps))
                yielded_any = True
                yield frame_idx, t_sec, frame
                sample_idx += 1
        finally:
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()
            proc.wait()

        if yielded_any:
            return


def _iter_frames_opencv(
    video_path: Path,
    sample_fps: float,
    width: int,
    height: int,
    source_fps: float | None,
) -> Iterator[tuple[int, float, np.ndarray]]:
    """Fallback OpenCV VideoCapture sampler with `grab()` skipping."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video: {video_path}")
    try:
        fps = source_fps if (source_fps and source_fps > 0) else float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 0:
            fps = 30.0
        step_frames = max(1, int(round(fps / sample_fps)))
        frame_idx = 0
        while True:
            if frame_idx % step_frames != 0:
                if not cap.grab():
                    break
                frame_idx += 1
                continue
            ret, full_bgr = cap.read()
            if not ret or full_bgr is None:
                break
            resized = cv2.resize(full_bgr, (width, height), interpolation=cv2.INTER_AREA)
            yield frame_idx, frame_idx / fps, resized
            frame_idx += 1
    finally:
        cap.release()


def sample_and_analyze_video(
    video_path: Path,
    cfg: VisualAnalysisConfig,
    source_fps: float | None = None,
    duration_seconds: float | None = None,
    ffmpeg_exe: Path | None = None,
    rois: list[HudRoiSpec] | None = None,
    ocr_callback: Callable[[np.ndarray, VisualTimelinePoint, str], list[OcrDetection]] | None = None,
    keyframe_dir: Path | None = None,
) -> tuple[list[VisualTimelinePoint], list[OcrDetection], list[KeyframeReference]]:
    """Stream-sample video frames at `cfg.sample_fps` via fast FFmpeg pipe (with OpenCV fallback)."""
    resolved = video_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Video file not found: {resolved}")

    active_rois = rois or DEFAULT_HUD_ROIS
    fps = source_fps if (source_fps and source_fps > 0) else 30.0

    # Spread OCR budget evenly across multi-hour videos instead of exhausting it in the first minutes
    if duration_seconds and duration_seconds > 0 and cfg.ocr_max_frames > 0:
        adaptive_min_interval = max(
            cfg.ocr_min_interval_seconds,
            (duration_seconds / cfg.ocr_max_frames) * 0.75,
        )
        adaptive_checkpoint = max(
            cfg.ocr_checkpoint_interval_seconds,
            duration_seconds / max(1, cfg.ocr_max_frames // 2),
        )
    else:
        adaptive_min_interval = cfg.ocr_min_interval_seconds
        adaptive_checkpoint = cfg.ocr_checkpoint_interval_seconds

    timeline: list[VisualTimelinePoint] = []
    ocr_results: list[OcrDetection] = []
    keyframes: list[KeyframeReference] = []

    prev_bgr: np.ndarray | None = None
    prev_hist: np.ndarray | None = None
    prev_small_gray: np.ndarray | None = None

    ocr_frames_used = 0
    last_ocr_time = -999.0
    keyframes_saved = 0

    if keyframe_dir is not None:
        keyframe_dir.mkdir(parents=True, exist_ok=True)

    frame_iter = (
        _iter_frames_ffmpeg_pipe(
            resolved, ffmpeg_exe, cfg.sample_fps, cfg.analysis_width, cfg.analysis_height, fps
        )
        if (ffmpeg_exe is not None and ffmpeg_exe.is_file())
        else _iter_frames_opencv(
            resolved, cfg.sample_fps, cfg.analysis_width, cfg.analysis_height, source_fps
        )
    )

    for frame_idx, t_sec, resized in frame_iter:
        point, curr_hist, curr_small_gray = analyze_frame_pair(
            curr_bgr=resized,
            prev_bgr=prev_bgr,
            time_seconds=t_sec,
            frame_index=frame_idx,
            cfg=cfg,
            rois=active_rois,
            prev_hist=prev_hist,
            prev_small_gray=prev_small_gray,
        )
        timeline.append(point)

        # Selective duration-aware OCR triggering
        if ocr_callback is not None and ocr_frames_used < cfg.ocr_max_frames:
            since_last = t_sec - last_ocr_time
            trigger_reason = ""
            if point.is_scene_cut and since_last >= adaptive_min_interval * 0.5:
                trigger_reason = "scene_cut"
            elif (
                point.hud_change_score >= cfg.hud_change_threshold
                and since_last >= adaptive_min_interval
            ):
                trigger_reason = "hud_change"
            elif since_last >= adaptive_checkpoint:
                trigger_reason = "checkpoint"

            if trigger_reason and not point.is_dark_frame:
                dets = ocr_callback(resized, point, trigger_reason)
                if dets:
                    ocr_results.extend(dets)
                ocr_frames_used += 1
                last_ocr_time = t_sec

        # Selective keyframe extraction
        if (
            keyframe_dir is not None
            and keyframes_saved < cfg.max_keyframes
            and (
                point.is_scene_cut
                or point.visual_activity >= cfg.action_motion_threshold
                or (keyframes_saved == 0 and not point.is_dark_frame)
            )
        ):
            kf_reason = (
                "scene_cut"
                if point.is_scene_cut
                else ("high_activity" if point.visual_activity >= cfg.action_motion_threshold else "opening")
            )
            kf_path = keyframe_dir / f"kf_{frame_idx:07d}_{kf_reason}.jpg"
            cv2.imwrite(str(kf_path), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            keyframes.append(
                KeyframeReference(
                    time_seconds=point.time_seconds,
                    frame_index=frame_idx,
                    image_path=str(kf_path.resolve()),
                    reason=kf_reason,
                )
            )
            keyframes_saved += 1

        prev_bgr = resized
        prev_hist = curr_hist
        prev_small_gray = curr_small_gray

    return timeline, ocr_results, keyframes
