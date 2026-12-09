"""Media fingerprinting and persistent manifest caching for Phase 1 ingestion."""

from __future__ import annotations

import hashlib
from pathlib import Path

from schemas.phase1 import MediaAssetManifest, MediaFingerprint


def compute_media_fingerprint(
    media_path: Path,
    full_hash_max_mb: int = 256,
    chunk_size: int = 1024 * 1024,
) -> MediaFingerprint:
    """Compute a deterministic fingerprint without exhausting RAM or taking minutes on huge VODs.

    - Files <= `full_hash_max_mb`: streaming full SHA-256.
    - Larger files: sampled SHA-256 across head (2 MiB), middle (2 MiB), tail (2 MiB), and size/mtime.
    """
    resolved = media_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Media file not found: {resolved}")

    stat = resolved.stat()
    size_bytes = stat.st_size
    mtime_ns = stat.st_mtime_ns
    max_full_bytes = full_hash_max_mb * 1024 * 1024

    hasher = hashlib.sha256()
    if size_bytes <= max_full_bytes:
        hash_mode = "full_sha256"
        with resolved.open("rb") as handle:
            while True:
                chunk = handle.read(chunk_size)
                if not chunk:
                    break
                hasher.update(chunk)
    else:
        hash_mode = "sampled_sha256"
        sample_bytes = 2 * 1024 * 1024
        hasher.update(f"size={size_bytes};mtime={mtime_ns};".encode("utf-8"))
        with resolved.open("rb") as handle:
            # Head
            hasher.update(handle.read(sample_bytes))
            # Middle
            mid_offset = max(0, (size_bytes // 2) - (sample_bytes // 2))
            handle.seek(mid_offset)
            hasher.update(handle.read(sample_bytes))
            # Tail
            tail_offset = max(0, size_bytes - sample_bytes)
            handle.seek(tail_offset)
            hasher.update(handle.read(sample_bytes))

    digest = hasher.hexdigest()
    media_id = f"{digest[:16]}_{size_bytes}"
    return MediaFingerprint(
        media_id=media_id,
        hash_mode=hash_mode,
        size_bytes=size_bytes,
        mtime_ns=mtime_ns,
        digest=digest,
    )


def get_media_cache_dir(cache_root: Path, media_id: str) -> Path:
    return cache_root / media_id


def manifest_file_path(cache_root: Path, media_id: str) -> Path:
    return get_media_cache_dir(cache_root, media_id) / "media_manifest.json"


def load_cached_manifest(
    cache_root: Path,
    expected_fingerprint: MediaFingerprint,
    expected_vfr_policy: str,
    expected_overrides: dict[int, str] | None = None,
) -> MediaAssetManifest | None:
    """Return cached manifest only if fingerprint, artifacts, policy, and overrides still match."""
    path = manifest_file_path(cache_root, expected_fingerprint.media_id)
    if not path.is_file():
        return None

    try:
        manifest = MediaAssetManifest.model_validate_json(path.read_text(encoding="utf-8"))
    except Exception:
        return None

    if (
        manifest.fingerprint.digest != expected_fingerprint.digest
        or manifest.fingerprint.size_bytes != expected_fingerprint.size_bytes
    ):
        return None

    if manifest.vfr_conform.policy != expected_vfr_policy:
        return None

    overrides = expected_overrides or {}
    for track in manifest.extracted_audio_tracks:
        if not Path(track.analysis_wav_path).is_file():
            return None
        if track.audio_track_index in overrides:
            if track.role != overrides[track.audio_track_index] or not track.user_overridden:
                return None
        elif track.user_overridden:
            return None

    if not Path(manifest.working_video_path).is_file():
        return None

    return manifest.model_copy(update={"cache_hit": True})


def save_manifest(manifest: MediaAssetManifest) -> Path:
    """Persist `MediaAssetManifest` as formatted JSON inside its cache directory."""
    cache_dir = Path(manifest.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / "media_manifest.json"
    out_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return out_path
