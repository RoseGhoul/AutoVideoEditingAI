"""FFprobe media metadata inspection and two-tier VFR detection."""

from __future__ import annotations

import json
import statistics
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any

from schemas.phase1 import (
    AudioStreamMetadata,
    RationalTime,
    VfrAnalysis,
    VideoStreamMetadata,
)


class FfmpegError(RuntimeError):
    """Raised when FFmpeg or FFprobe execution or parsing fails."""


def parse_rational_rate(raw: str | None) -> tuple[int, int]:
    """Parse FFprobe rational strings like '60000/1001' or '60/1' into (num, den)."""
    cleaned = (raw or "").strip()
    if not cleaned or cleaned in ("0/0", "N/A"):
        return 0, 1
    if "/" in cleaned:
        num_s, den_s = cleaned.split("/", 1)
        try:
            num, den = int(num_s), int(den_s)
            if den <= 0:
                return 0, 1
            if num <= 0:
                return 0, 1
            frac = Fraction(num, den)
            return frac.numerator, frac.denominator
        except ValueError:
            return 0, 1
    try:
        frac = Fraction(float(cleaned)).limit_denominator(100000)
        return frac.numerator, frac.denominator
    except ValueError:
        return 0, 1


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int | None = None) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def parse_ffprobe_payload(
    payload: dict[str, Any],
) -> tuple[dict[str, Any], VideoStreamMetadata, list[AudioStreamMetadata]]:
    """Parse raw `ffprobe -show_format -show_streams` JSON into structured Phase 1 schemas."""
    fmt = payload.get("format") or {}
    streams = payload.get("streams") or []

    video_raw = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video_raw is None:
        raise FfmpegError("No video stream found in media file.")

    r_rate_str = str(video_raw.get("r_frame_rate") or "0/1")
    avg_rate_str = str(video_raw.get("avg_frame_rate") or "0/1")
    r_num, r_den = parse_rational_rate(r_rate_str)
    avg_num, avg_den = parse_rational_rate(avg_rate_str)

    # Prefer avg_frame_rate when r_frame_rate is a container timebase (e.g., 1000/1 or 90000/1)
    if r_num > 0 and (r_num / r_den) <= 240.0:
        fps_num, fps_den = r_num, r_den
    elif avg_num > 0:
        fps_num, fps_den = avg_num, avg_den
    else:
        fps_num, fps_den = 30, 1

    nominal_fps = round(fps_num / fps_den, 6)
    duration_sec = _safe_float(video_raw.get("duration"), _safe_float(fmt.get("duration"), 0.0))

    nb_frames = _safe_int(video_raw.get("nb_frames"))
    if nb_frames is None or nb_frames <= 0:
        nb_frames = int(round(duration_sec * nominal_fps)) if duration_sec > 0 else 0

    duration_rational = (
        RationalTime.from_frame(nb_frames, fps_num, fps_den)
        if nb_frames > 0
        else RationalTime.from_fraction(Fraction(duration_sec).limit_denominator(100000))
    )

    v_tags = video_raw.get("tags") or {}
    f_tags = fmt.get("tags") or {}
    start_tc = str(v_tags.get("timecode") or f_tags.get("timecode") or "00:00:00:00")

    video_meta = VideoStreamMetadata(
        stream_index=int(video_raw.get("index", 0)),
        codec_name=str(video_raw.get("codec_name") or ""),
        codec_long_name=str(video_raw.get("codec_long_name") or ""),
        profile=str(video_raw.get("profile") or ""),
        width=int(video_raw.get("width") or 0),
        height=int(video_raw.get("height") or 0),
        pix_fmt=str(video_raw.get("pix_fmt") or ""),
        r_frame_rate=r_rate_str,
        avg_frame_rate=avg_rate_str,
        fps_num=fps_num,
        fps_den=fps_den,
        nominal_fps=nominal_fps,
        time_base=str(video_raw.get("time_base") or "1/1000"),
        start_time_seconds=_safe_float(video_raw.get("start_time"), 0.0),
        start_timecode=start_tc,
        duration_seconds=round(duration_sec, 6),
        duration_rational=duration_rational,
        frame_count=nb_frames,
        bit_rate=_safe_int(video_raw.get("bit_rate")),
    )

    audio_streams: list[AudioStreamMetadata] = []
    audio_idx = 0
    for stream in streams:
        if stream.get("codec_type") != "audio":
            continue
        audio_idx += 1
        a_tags = stream.get("tags") or {}
        audio_streams.append(
            AudioStreamMetadata(
                stream_index=int(stream.get("index", audio_idx)),
                audio_track_index=audio_idx,
                codec_name=str(stream.get("codec_name") or ""),
                channels=int(stream.get("channels") or 0),
                channel_layout=str(stream.get("channel_layout") or ""),
                sample_rate=int(stream.get("sample_rate") or 0),
                bit_rate=_safe_int(stream.get("bit_rate")),
                start_time_seconds=_safe_float(stream.get("start_time"), 0.0),
                duration_seconds=round(
                    _safe_float(stream.get("duration"), duration_sec), 6
                ),
                language=str(a_tags.get("language") or ""),
                title=str(a_tags.get("title") or a_tags.get("handler_name") or ""),
            )
        )

    container_info = {
        "format_name": str(fmt.get("format_name") or ""),
        "duration_seconds": round(_safe_float(fmt.get("duration"), duration_sec), 6),
        "size_bytes": int(_safe_int(fmt.get("size"), 0) or 0),
        "bit_rate": _safe_int(fmt.get("bit_rate")),
    }
    return container_info, video_meta, audio_streams


def evaluate_vfr_metrics(
    r_frame_rate: str,
    avg_frame_rate: str,
    packet_pts_seconds: list[float],
    header_mismatch_pct: float = 0.5,
    jitter_threshold_pct: float = 1.5,
) -> VfrAnalysis:
    """Evaluate two-tier VFR signals from stream rates and sampled packet PTS timestamps."""
    r_num, r_den = parse_rational_rate(r_frame_rate)
    avg_num, avg_den = parse_rational_rate(avg_frame_rate)
    r_fps = (r_num / r_den) if r_num > 0 else 0.0
    avg_fps = (avg_num / avg_den) if avg_num > 0 else 0.0

    header_mismatch = False
    reasons: list[str] = []
    if r_fps > 240.0:
        header_mismatch = True
        reasons.append(f"Non-standard r_frame_rate ({r_frame_rate} = {r_fps:.2f} fps)")
    elif r_fps > 0 and avg_fps > 0:
        pct_diff = abs(r_fps - avg_fps) / max(r_fps, avg_fps) * 100.0
        if pct_diff > header_mismatch_pct:
            header_mismatch = True
            reasons.append(
                f"Header FPS mismatch: r_frame_rate={r_fps:.3f} vs avg_frame_rate={avg_fps:.3f} ({pct_diff:.2f}%)"
            )

    # Sort PTS to handle B-frame reordering cleanly before computing inter-frame deltas.
    sorted_pts = sorted(packet_pts_seconds)
    deltas_ms = [
        (sorted_pts[i] - sorted_pts[i - 1]) * 1000.0
        for i in range(1, len(sorted_pts))
        if (sorted_pts[i] - sorted_pts[i - 1]) > 1e-6
    ]

    min_ms = round(min(deltas_ms), 4) if deltas_ms else None
    max_ms = round(max(deltas_ms), 4) if deltas_ms else None
    median_ms = round(statistics.median(deltas_ms), 4) if deltas_ms else None
    jitter_pct: float | None = None
    packet_jitter = False

    if deltas_ms and median_ms and median_ms > 0:
        # Ignore isolated container rounding of <= 1ms; measure fraction of frames deviating > 10% from median.
        deviations = [abs(d - median_ms) / median_ms for d in deltas_ms]
        p95_dev_pct = sorted(deviations)[int(0.95 * (len(deviations) - 1))] * 100.0
        jitter_pct = round(p95_dev_pct, 3)
        if p95_dev_pct > jitter_threshold_pct and abs((max_ms or 0.0) - (min_ms or 0.0)) > 1.5:
            packet_jitter = True
            reasons.append(
                f"Packet PTS jitter detected: p95 deviation {jitter_pct:.2f}% "
                f"(median={median_ms:.2f}ms, min={min_ms:.2f}ms, max={max_ms:.2f}ms)"
            )

    is_vfr = header_mismatch or packet_jitter
    return VfrAnalysis(
        is_vfr=is_vfr,
        header_mismatch=header_mismatch,
        packet_jitter_detected=packet_jitter,
        r_frame_rate=r_frame_rate,
        avg_frame_rate=avg_frame_rate,
        nominal_fps=round(r_fps if 0 < r_fps <= 240.0 else avg_fps, 6),
        avg_fps=round(avg_fps, 6),
        sampled_packets=len(sorted_pts),
        min_delta_ms=min_ms,
        max_delta_ms=max_ms,
        median_delta_ms=median_ms,
        jitter_pct=jitter_pct,
        reason="; ".join(reasons) if reasons else "Constant frame rate verified.",
    )


def get_binary_version(executable: Path, timeout_seconds: int = 15) -> str:
    """Return the first line of `ffmpeg -version` / `ffprobe -version`."""
    completed = subprocess.run(
        [str(executable), "-version"],
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        check=False,
    )
    if completed.returncode != 0:
        raise FfmpegError(f"{executable} -version failed: {completed.stderr.strip()[:300]}")
    first_line = completed.stdout.splitlines()[0] if completed.stdout.splitlines() else ""
    return first_line.strip()


def probe_media(
    media_path: Path,
    ffprobe_exe: Path,
    timeout_seconds: int = 120,
) -> tuple[dict[str, Any], VideoStreamMetadata, list[AudioStreamMetadata]]:
    """Run FFprobe on `media_path` and parse video + all embedded audio streams."""
    resolved = media_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Media file not found: {resolved}")

    cmd = [
        str(ffprobe_exe),
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(resolved),
    ]
    completed = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        check=False,
    )
    if completed.returncode != 0:
        raise FfmpegError(f"ffprobe failed ({completed.returncode}): {completed.stderr.strip()[:500]}")

    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise FfmpegError(f"ffprobe returned invalid JSON: {exc}") from exc

    return parse_ffprobe_payload(payload)


def detect_vfr(
    media_path: Path,
    video_meta: VideoStreamMetadata,
    ffprobe_exe: Path,
    sample_seconds: int = 30,
    header_mismatch_pct: float = 0.5,
    jitter_threshold_pct: float = 1.5,
    timeout_seconds: int = 120,
) -> VfrAnalysis:
    """Inspect packet PTS timestamps over the first `sample_seconds` to catch hidden VFR."""
    cmd = [
        str(ffprobe_exe),
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-read_intervals",
        f"%+{sample_seconds}",
        "-show_entries",
        "packet=pts_time",
        "-of",
        "csv=p=0",
        str(media_path.resolve()),
    ]
    completed = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        check=False,
    )
    pts_values: list[float] = []
    if completed.returncode == 0:
        for line in completed.stdout.splitlines():
            token = line.strip().rstrip(",")
            if not token or token == "N/A":
                continue
            try:
                pts_values.append(float(token))
            except ValueError:
                continue

    return evaluate_vfr_metrics(
        r_frame_rate=video_meta.r_frame_rate,
        avg_frame_rate=video_meta.avg_frame_rate,
        packet_pts_seconds=pts_values,
        header_mismatch_pct=header_mismatch_pct,
        jitter_threshold_pct=jitter_threshold_pct,
    )
