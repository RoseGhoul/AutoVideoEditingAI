"""Reusable non-destructive Meme / SFX compilation pack splitter (Phase 9 utility).

Splits an audio (MP3/WAV/M4A) or video (MP4/MKV) meme/SFX compilation using a chapter
or range timestamps text file, producing cleanly named Resolve-ready files plus a
Phase 9 `manifest.json` index.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np

from core.config import get_project_root, load_config

_LINE_RE = re.compile(
    r"^\s*(?P<start>(?:\d{1,2}:)?\d{1,2}:\d{2}(?:\.\d+)?)"
    r"(?:\s*[-–]\s*(?P<end>(?:\d{1,2}:)?\d{1,2}:\d{2}(?:\.\d+)?))?"
    r"\s+[-–:|]?\s*(?P<title>.+?)\s*$"
)
_ILLEGAL_WIN_RE = re.compile(r'[<>:"/\\|?*]+')


def parse_timestamp(raw: str) -> float:
    parts = [float(p) for p in raw.strip().split(":")]
    if len(parts) == 2:
        return parts[0] * 60.0 + parts[1]
    if len(parts) == 3:
        return parts[0] * 3600.0 + parts[1] * 60.0 + parts[2]
    raise ValueError(f"Unsupported timestamp format: {raw!r}")


def parse_timestamps_file(path: Path, total_duration: float) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.lower() == "timestamps" or line.startswith("#"):
            continue
        m = _LINE_RE.match(line)
        if not m:
            continue
        start_s = parse_timestamp(m.group("start"))
        end_raw = m.group("end")
        end_s = parse_timestamp(end_raw) if end_raw else None
        title = re.sub(r"\s+", " ", m.group("title")).strip()
        entries.append({"start_s": start_s, "end_s": end_s, "title": title})

    # Fill chapter-style end times from next entry's start time
    for idx, item in enumerate(entries):
        if item["end_s"] is None:
            if idx + 1 < len(entries):
                item["end_s"] = entries[idx + 1]["start_s"]
            else:
                item["end_s"] = total_duration
        item["start_s"] = max(0.0, min(total_duration, item["start_s"]))
        item["end_s"] = max(item["start_s"], min(total_duration, item["end_s"]))
    return entries


def sanitize_filename(title: str, seen_lower: dict[str, int]) -> str:
    cleaned = title.replace("*", "_")
    cleaned = _ILLEGAL_WIN_RE.sub("", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    if not cleaned:
        cleaned = "untitled"
    key = cleaned.lower()
    count = seen_lower.get(key, 0) + 1
    seen_lower[key] = count
    if count > 1:
        return f"{cleaned} ({count})"
    return cleaned


def trim_edge_silence(
    pcm: np.ndarray,
    sr: int,
    threshold_dbfs: float = -46.0,
    lead_pad_s: float = 0.025,
    tail_pad_s: float = 0.060,
    min_keep_s: float = 0.20,
) -> np.ndarray:
    """Gently trim leading/trailing dead silence while preserving attack & release tails."""
    if pcm.shape[0] <= int(sr * min_keep_s):
        return pcm

    mono = np.max(np.abs(pcm.astype(np.float32) / 32768.0), axis=1)
    thresh = 10.0 ** (threshold_dbfs / 20.0)
    active = np.flatnonzero(mono >= thresh)
    if active.size == 0:
        return pcm

    s_idx = max(0, int(active[0]) - int(sr * lead_pad_s))
    e_idx = min(pcm.shape[0], int(active[-1]) + 1 + int(sr * tail_pad_s))
    if (e_idx - s_idx) < int(sr * min_keep_s):
        return pcm
    return pcm[s_idx:e_idx]


def split_audio_pack(
    source_path: Path,
    timestamps_path: Path,
    output_dir: Path,
    sample_rate: int = 48000,
    channels: int = 2,
    trim_silence: bool = True,
) -> dict[str, Any]:
    root = get_project_root()
    cfg = load_config(project_root=root)
    ffmpeg_exe = str(cfg.ffmpeg.resolved_paths()["ffmpeg_executable"])

    # Decode entire audio file ONCE into 48 kHz stereo int16 PCM via FFmpeg (sample-accurate & fast)
    cmd = [
        ffmpeg_exe,
        "-v",
        "error",
        "-i",
        str(source_path),
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        "pipe:1",
    ]
    raw_bytes = subprocess.check_output(cmd)
    pcm = np.frombuffer(raw_bytes, dtype=np.int16).reshape(-1, channels)
    total_samples = pcm.shape[0]
    total_duration = total_samples / float(sample_rate)

    entries = parse_timestamps_file(timestamps_path, total_duration=total_duration)
    output_dir.mkdir(parents=True, exist_ok=True)

    seen_lower: dict[str, int] = {}
    manifest_items: list[dict[str, Any]] = []
    warnings: list[str] = []

    for idx, entry in enumerate(entries, start=1):
        s_s = entry["start_s"]
        e_s = entry["end_s"]
        if e_s <= s_s:
            warnings.append(f"Skipped zero-length entry #{idx} '{entry['title']}' ({s_s}..{e_s})")
            continue

        s_idx = max(0, min(total_samples - 1, int(round(s_s * sample_rate))))
        e_idx = max(s_idx + 1, min(total_samples, int(round(e_s * sample_rate))))
        clip_pcm = pcm[s_idx:e_idx]
        if trim_silence:
            clip_pcm = trim_edge_silence(clip_pcm, sample_rate)

        stem = sanitize_filename(entry["title"], seen_lower)
        filename = f"{stem}.wav"
        out_path = output_dir / filename

        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(clip_pcm.tobytes())

        f32 = clip_pcm.astype(np.float32) / 32768.0
        peak = float(np.max(np.abs(f32))) if f32.size else 0.0
        rms = float(np.sqrt(np.mean(f32 * f32))) if f32.size else 0.0
        peak_db = round(20.0 * math.log10(peak), 2) if peak > 1e-9 else -120.0
        rms_db = round(20.0 * math.log10(rms), 2) if rms > 1e-9 else -120.0
        dur_s = round(clip_pcm.shape[0] / float(sample_rate), 3)

        if peak_db < -45.0:
            warnings.append(f"Very quiet clip #{idx} '{filename}' (peak={peak_db} dBFS)")

        manifest_items.append(
            {
                "asset_id": f"sfx_{idx:04d}",
                "index": idx,
                "title": entry["title"],
                "filename": filename,
                "file_path": str(out_path),
                "category": "sound_effect",
                "source_start_s": round(s_s, 3),
                "source_end_s": round(e_s, 3),
                "duration_s": dur_s,
                "sample_rate": sample_rate,
                "channels": channels,
                "peak_dbfs": peak_db,
                "rms_dbfs": rms_db,
                "license": "user_provided_no_copyright_pack",
            }
        )

    manifest = {
        "schema_version": "9.0.0-pack",
        "source_pack": str(source_path),
        "timestamps_file": str(timestamps_path),
        "output_dir": str(output_dir),
        "total_extracted": len(manifest_items),
        "total_source_duration_s": round(total_duration, 3),
        "warnings": warnings,
        "assets": manifest_items,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Split an audio meme/SFX pack by timestamps")
    parser.add_argument("--source", required=True, help="Path to source audio/video pack")
    parser.add_argument("--timestamps", required=True, help="Path to timestamps text file")
    parser.add_argument("--out", required=True, help="Destination directory for sliced files")
    parser.add_argument("--no-trim-silence", action="store_true", help="Disable edge silence trimming")
    args = parser.parse_args()

    res = split_audio_pack(
        source_path=Path(args.source).resolve(),
        timestamps_path=Path(args.timestamps).resolve(),
        output_dir=Path(args.out).resolve(),
        trim_silence=not args.no_trim_silence,
    )
    print(f"Extracted : {res['total_extracted']} SFX files -> {res['output_dir']}")
    print(f"Manifest  : {Path(res['output_dir']) / 'manifest.json'}")
    if res["warnings"]:
        print(f"Warnings ({len(res['warnings'])}):")
        for w in res["warnings"][:10]:
            print(f"  - {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
