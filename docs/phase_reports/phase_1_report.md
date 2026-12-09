# Phase 1 Implementation Report — Video Ingestion & Multi-Track Preprocessing

- **Date**: 2026-12-09
- **Phase**: Phase 1 — Video Ingestion and Preprocessing
- **Status**: Implemented & Live-Validated — **Awaiting Audit / User Approval**

---

## 1. Phase Objective

Build a reliable, non-destructive video ingestion and preprocessing pipeline that probes media metadata via `FFprobe`, detects source frame rates, timecodes, and variable-frame-rate (VFR) media, extracts every embedded audio stream independently in a single pass, classifies multi-track audio roles (including redundant OBS full-mix / duplicate and silent-track detection), represents timestamps with exact rational math, and caches standardized `MediaAssetManifest` outputs efficiently for lengthy recordings.

## 2. Files Created

- **Schemas**:
  - `schemas/phase1.py` (`RationalTime`, `MediaFingerprint`, `VfrAnalysis`, `VfrConformResult`, `VideoStreamMetadata`, `AudioStreamMetadata`, `ExtractedAudioTrack`, `MediaAssetManifest`)
- **FFmpeg / FFprobe Integration**:
  - `integrations/ffmpeg/__init__.py`
  - `integrations/ffmpeg/probe.py`
  - `integrations/ffmpeg/audio_extract.py`
  - `integrations/ffmpeg/vfr_conform.py`
- **Preprocessing & Multi-Track Analysis**:
  - `preprocessing/__init__.py`
  - `preprocessing/media_cache.py`
  - `preprocessing/audio_classifier.py`
  - `preprocessing/pipeline.py`
- **Tests**:
  - `tests/unit/test_phase1_preprocessing.py`
  - `tests/integration/test_phase1_ingest_live.py`
- **Documentation**:
  - `docs/phase_reports/phase_1_report.md`

## 3. Files Modified

- `pyproject.toml`: Added `numpy>=2.0,<3.0` and `preprocessing` wheel package.
- `config/default.yaml` & `core/config.py`: Added `FfmpegConfig` (with Windows PATH + WinGet auto-detection), `PreprocessingConfig`, `WorkspaceConfig.cache_dir()`, and `AVE_FFMPEG_EXE`/`AVE_FFPROBE_EXE`/`AVE_VFR_POLICY` env overrides.
- `main.py`: Added FFmpeg/FFprobe reporting to `check-env` and implemented the `ingest` CLI subcommand (`--video`, `--track-roles`, `--vfr-policy`, `--force`, `--json`).
- `docs/project_state.md` & `README.md`: Updated to reflect Phase 0 commit baseline, FFmpeg `9.1` installation, and Phase 1 deliverables.

## 4. Dependencies & Tools Introduced

- **Python package**: `numpy==2.5.5` (streaming chunked audio RMS/FFT/envelope correlation; zero GPU or heavy ML frameworks introduced).
- **System binary**: `Gyan.FFmpeg` `9.1` (`ffmpeg.exe`, `ffprobe.exe`) installed cleanly via `winget` (user-level package; zero modifications to DaVinci Resolve files).

## 5. Implementation Summary

1. **Exact Rational Timestamps (`schemas/phase1.py`)**:
   - `RationalTime` uses Python `fractions.Fraction` (`numerator`/`denominator`) to eliminate cumulative float drift across multi-hour 23.976 / 29.97 / 59.94 / 60 FPS recordings.
2. **Metadata & Two-Tier VFR Detection (`integrations/ffmpeg/probe.py`, `vfr_conform.py`)**:
   - Parses container format, video stream (`r_frame_rate`, `avg_frame_rate`, resolution, codec, `start_timecode`, frame count), and all embedded audio streams.
   - Detects VFR via both header rate comparison (`r_frame_rate` vs `avg_frame_rate`) AND sampled packet PTS delta jitter (`ffprobe -read_intervals %+30`), catching hidden VFR even when headers declare CFR.
   - Supports configurable `vfr_policy`: `"warn"` (default, zero extra disk usage) or `"conform"` (non-destructive CFR working copy in `workspace/cache/<media_id>/cfr_conformed.mp4` preserving all embedded audio tracks via `-map 0:a? -c:a copy`).
3. **Single-Pass Multi-Track Extraction (`integrations/ffmpeg/audio_extract.py`)**:
   - Demuxes all embedded audio streams into standardized 16 kHz mono 16-bit PCM WAVs in a **single FFmpeg pass** (reading raw footage from disk only once regardless of track count).
4. **Streaming Multi-Track Role Classification (`preprocessing/audio_classifier.py`)**:
   - Streams WAVs in 30-second chunks (~1 MB RAM per chunk) to compute RMS/peak dBFS, 50 ms silence ratio, 300–3400 Hz speech-band energy ratio, dynamic burstiness, and compact 10 Hz RMS envelopes.
   - Automatically detects:
     - `silent_unused` tracks (`RMS <= -60 dBFS` or `silence >= 99.5%`)
     - Redundant composite OBS `full_mix` tracks (envelope matches quadrature sum of >=2 active tracks, `corr >= 0.85`)
     - Near-identical duplicate active tracks (`corr >= 0.985` & `|ΔRMS| <= 1.5 dB`)
     - Voice (`mic`/`discord_voice`) vs broadband (`game_audio`/`music`) tracks using title hints + spectral/silence profiles
   - Supports explicit user overrides (`--track-roles` or `config/local.yaml`) and automatic single-track transcription fallback.
5. **Fast Scalable Caching (`preprocessing/media_cache.py`)**:
   - Full streaming SHA-256 for files <= 256 MB; fast sampled head/mid/tail SHA-256 + size + mtime for multi-GB recordings.
   - Cache automatically invalidates if source media, `vfr_policy`, or `track_role_overrides` change, or if any cached WAV/working video is deleted.

## 6. Tests Performed & Actual Results

### A. Offline Unit Tests (`uv run pytest -m unit -v`)
- Result: **23 passed in 0.99s** (`13` Phase 0 regression tests + `10` new Phase 1 unit tests covering `RationalTime`, FFprobe multi-track parsing, CFR/header-VFR/packet-VFR detection, 4-track `full_mix`+`mic`+`game_audio`+`silent_unused` classification, duplicate-track deduplication, single-track fallback, caching/invalidation, and CLI argument parsing).

### B. Live Phase 1 Integration Test & CLI Run
- Sample media: `workspace\samples\2026-11-08 22-06-45.mp4` (`68,538,644` bytes, 1920×1080 HEVC, `60.0` FPS, `3198` frames / `53.30s`, 4 embedded stereo AAC tracks).
- `uv run pytest tests/integration/test_phase1_ingest_live.py -v`: **1 passed in 1.50s** (cold extraction + verification of all 4 WAVs + cache hit on repeat run + source untouched).
- Live CLI `ingest --force` observed multi-track classification:
  - `A1 (stream 1)`: `silent_unused` (`-120.0 dBFS`, `100.0%` silence) → disabled
  - `A2 (stream 2)`: `silent_unused` (`-120.0 dBFS`, `100.0%` silence) → disabled
  - `A3 (stream 3)`: `game_audio` (`-35.6 dBFS`, `32.1%` silence, `speech_band=0.32`) → `flags=[transcribe, timeline]`
  - `A4 (stream 4)`: `full_mix` (`REDUNDANT_MIX`, `envelope corr=1.0000` duplicate of `A3`) → disabled for transcription and timeline to prevent double transcription and audio doubling
  - `VFR Analysis`: `is_vfr=False` (CFR verified)
  - `Source Untouched`: `True`
  - Second run: `cache_hit=True` (instant)

## 7. Acceptance Criteria Status

| Phase 1 Objective | Status | Evidence |
| :--- | :--- | :--- |
| Extract metadata via FFprobe (FPS, timecodes, audio tracks) | **PASS** | Live verified on 1920×1080 60 FPS 4-track `.mp4` + unit tests |
| Extract mic, game, and all available audio tracks independently | **PASS** | Single-pass FFmpeg extraction produced 4 independent 16 kHz mono WAVs |
| Unified rational source timestamp representation | **PASS** | `RationalTime` exact frame round-trip verified across 59.94 / 60 FPS |
| Configurable workspace & tool paths + caching & media ID | **PASS** | `media_manifest.json` cache hit verified live + invalidation unit-tested |
| Handle lengthy recordings efficiently | **PASS** | Streaming 30s audio chunks (<15 MB RAM), sampled hashing for >256 MB VODs, single-pass demux |
| Explicit handling for VFR media | **PASS** | Two-tier header + packet PTS jitter detector + opt-in non-destructive CFR conform |
| Phase 0 backward compatibility | **PASS** | All 13 Phase 0 unit tests still pass cleanly |

## 8. Known Limitations

- Heuristic spectral/silence role classification (`mic` vs `game_audio`) without speech recognition or VAD is an initial estimate; Phase 2 (`Silero VAD` + `faster-whisper`) will further refine voice-track confidence, and users can always supply explicit `--track-roles` overrides.
- Live VFR conform (`--vfr-policy conform`) was verified via unit tests and command construction, not yet executed on a live VFR recording because the provided sample (`2026-11-08 22-06-45.mp4`) is true 60.0 FPS CFR.

## 9. Blockers

- None.

## 10. Recommended Next Steps

1. Commit Phase 1 cleanly to Git once approved.
2. Proceed to **Phase 2: Speech Recognition and Transcription (`faster-whisper` + `Silero VAD`)**, running per-track transcription only on `enabled_for_transcription` tracks from the cached Phase 1 `MediaAssetManifest` (with sequential GPU VRAM management on the RTX 3050 6 GB).
