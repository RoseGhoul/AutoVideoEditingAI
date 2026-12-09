"""Single-pass multi-track audio extraction into standardized analysis WAV files."""

from __future__ import annotations

import subprocess
from pathlib import Path

from integrations.ffmpeg.probe import FfmpegError
from schemas.phase1 import AudioStreamMetadata


def extract_all_audio_tracks(
    media_path: Path,
    audio_streams: list[AudioStreamMetadata],
    output_dir: Path,
    ffmpeg_exe: Path,
    sample_rate: int = 16000,
    timeout_seconds: int = 600,
) -> dict[int, Path]:
    """Demux every embedded audio stream in a single FFmpeg pass without modifying the source.

    Returns a mapping of 1-based `audio_track_index -> extracted mono PCM WAV Path`.
    """
    if not audio_streams:
        return {}

    resolved_media = media_path.resolve()
    if not resolved_media.is_file():
        raise FileNotFoundError(f"Media file not found: {resolved_media}")

    output_dir.mkdir(parents=True, exist_ok=True)

    cmd: list[str] = [
        str(ffmpeg_exe),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(resolved_media),
    ]

    outputs: dict[int, Path] = {}
    for stream in audio_streams:
        wav_path = output_dir / f"track_{stream.audio_track_index}_stream_{stream.stream_index}.wav"
        outputs[stream.audio_track_index] = wav_path
        cmd.extend(
            [
                "-map",
                f"0:{stream.stream_index}",
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(sample_rate),
                "-c:a",
                "pcm_s16le",
                str(wav_path),
            ]
        )

    completed = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        check=False,
    )
    if completed.returncode != 0:
        raise FfmpegError(
            f"FFmpeg multi-track audio extraction failed ({completed.returncode}): "
            f"{completed.stderr.strip()[:500]}"
        )

    for track_idx, wav_path in outputs.items():
        if not wav_path.is_file() or wav_path.stat().st_size == 0:
            raise FfmpegError(
                f"Expected extracted WAV for audio track {track_idx} is missing or empty: {wav_path}"
            )

    return outputs
