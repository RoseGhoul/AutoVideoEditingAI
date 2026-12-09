"""Optional non-destructive VFR -> CFR conform preserving all embedded audio tracks."""

from __future__ import annotations

import subprocess
from pathlib import Path

from integrations.ffmpeg.probe import FfmpegError


def choose_standard_cfr_fps(observed_fps: float) -> float:
    """Snap a noisy VFR average FPS to the nearest standard broadcast/recording CFR rate."""
    standards = [23.976, 24.0, 25.0, 29.97, 30.0, 50.0, 59.94, 60.0, 120.0]
    if observed_fps <= 0:
        return 30.0
    nearest = min(standards, key=lambda candidate: abs(candidate - observed_fps))
    if abs(nearest - observed_fps) / nearest <= 0.08:
        return nearest
    return round(observed_fps, 3)


def conform_to_cfr(
    media_path: Path,
    target_fps: float,
    output_path: Path,
    ffmpeg_exe: Path,
    timeout_seconds: int = 1200,
) -> Path:
    """Write a non-destructive CFR working copy preserving all embedded audio streams."""
    resolved = media_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Source media not found: {resolved}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(ffmpeg_exe),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(resolved),
        "-map",
        "0:v:0",
        "-map",
        "0:a?",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-fps_mode",
        "cfr",
        "-r",
        str(target_fps),
        "-c:a",
        "copy",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    completed = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        check=False,
    )
    if completed.returncode != 0:
        raise FfmpegError(
            f"FFmpeg CFR conform failed ({completed.returncode}): {completed.stderr.strip()[:500]}"
        )
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise FfmpegError(f"CFR conform output missing or empty: {output_path}")
    return output_path
