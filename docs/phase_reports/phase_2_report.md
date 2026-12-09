# Phase 2 Implementation Report — Speech Recognition, Silero VAD & Multi-Track Transcription

- **Date**: 2026-12-09
- **Phase**: Phase 2 — Speech Recognition and Transcription
- **Status**: Implemented & Live-Validated — **Awaiting Review / Commit**

---

## 1. Phase Objective

Integrate `faster-whisper` (CTranslate2) and Silero VAD ONNX to produce cached, word-level timestamped transcripts with multilingual auto-detection, speech/silence interval timelines, multi-track speaker attribution, hardware benchmarking on the RTX 3050 6GB GPU vs. i5-12450HX CPU, and automatic CPU fallback when GPU VRAM or CUDA is unavailable.

## 2. Files Created

- **Resource Management**:
  - `core/resource_manager.py` (NVIDIA GPU VRAM probing via `nvidia-smi`, DaVinci Resolve open-process contention warning, Windows `nvidia/*/bin` cuBLAS/cuDNN DLL registration, safe CUDA/CPU selection, memory cleanup)
- **Schemas**:
  - `schemas/phase2.py` (`SpeechInterval`, `SilenceInterval`, `VadSummary`, `TranscriptWord`, `TranscriptSegment`, `TrackTranscript`, `TranscriptManifest`, `WhisperBenchmarkEntry`, `WhisperBenchmarkReport`)
- **Transcript Analyst Package**:
  - `agents/__init__.py`
  - `agents/transcript_analyst/__init__.py`
  - `agents/transcript_analyst/vad.py`
  - `agents/transcript_analyst/transcriber.py`
  - `agents/transcript_analyst/pipeline.py`
  - `agents/transcript_analyst/benchmark.py`
- **Tests**:
  - `tests/unit/test_phase2_transcription.py`
  - `tests/integration/test_phase2_transcribe_live.py`
- **Documentation**:
  - `docs/phase_reports/phase_2_report.md`

## 3. Files Modified

- `pyproject.toml` & `uv.lock`: Added `faster-whisper==1.2.1`, `nvidia-cublas-cu12==12.8.5.5`, `nvidia-cudnn-cu12==9.9.0.52` (plus transitive `ctranslate2==4.9.2`, `onnxruntime==1.32.0`), and `agents` package. Zero 3+ GB PyTorch dependency required.
- `config/default.yaml` & `core/config.py`: Added `TranscriptionConfig`, `WorkspaceConfig.models_dir()`, and `AVE_WHISPER_MODEL` / `AVE_WHISPER_DEVICE` env overrides.
- `main.py`: Added GPU + CTranslate2 CUDA readiness to `check-env` and added `transcribe` and `benchmark-whisper` CLI subcommands.
- `docs/project_state.md` & `README.md`: Updated with Phase 2 deliverables, dependencies, and benchmark numbers.

## 4. Implementation Summary & Key Engineering Findings

1. **Lightweight Local-First Stack (No 3 GB PyTorch)**:
   - `faster-whisper` uses CTranslate2 + ONNX Runtime (including bundled Silero VAD ONNX), preserving disk headroom on `C:` while achieving full RTX 3050 CUDA `float16` acceleration.
   - `nvidia-cublas-cu12<12.9` was pinned because `12.9.3.13` lacked Windows wheels; `core/resource_manager.py` registers pip-installed `nvidia/*/bin` DLL directories on Windows via `os.add_dll_directory()`.
2. **PyAV 19 Compatibility Fix**:
   - Live testing caught an upstream breaking change where `av==19.0.2` removed `metadata_errors` from `av.open()`, causing `faster_whisper.audio.decode_audio(path)` to raise `TypeError`.
   - Fixed cleanly by loading the Phase 1 standardized 16 kHz mono PCM WAV once via stdlib `wave` + `numpy` and passing the `float32` array directly to both Silero VAD and `model.transcribe(samples, ...)` — eliminating double disk reads and decoupling from PyAV.
3. **Multi-Track Selective Transcription & Speaker Attribution**:
   - Automatically consumes the cached Phase 1 `MediaAssetManifest` and transcribes only tracks with `enabled_for_transcription=True` (skipping `silent_unused` and `REDUNDANT_MIX` tracks).
   - Maps track roles to deterministic speaker labels (`mic` → `HOST`, `discord_voice` → `TEAMMATE`, `game_audio` → `GAME_AUDIO`) and merges all tracks chronologically into `merged_segments[]` with sequential IDs (`S0001`, `S0002`, ...) ready for Phase 6 Story Director selection.
4. **Hardware Safety & Caching**:
   - Warns when `Resolve.exe` is open during GPU inference, falls back automatically to CPU `int8` if free VRAM < threshold or CUDA errors occur, and explicitly frees model VRAM in `finally: transcriber.close()`.
   - Caches `transcript_manifest.json` per `(media_id, model_size, language_mode, vad_enabled, transcribed_track_indices)`.

## 5. Tests Performed & Actual Results

### A. Offline Unit Tests (`uv run pytest -m unit -v`)
- Result: **29 passed in 0.94s** (`13` Phase 0 + `10` Phase 1 + `6` new Phase 2 unit tests covering VAD normalization/silence inversion, GPU/VRAM/Resolve CPU fallback selection, multi-track chronological merging, transcript cache hit/invalidation, and CLI parsing).

### B. Live Phase 2 Integration Test (`tests/integration/test_phase2_transcribe_live.py`)
- Sample video: `workspace\samples\2026-11-08 22-06-45.mp4` (`53.30s`, 4 audio tracks → Phase 1 enabled only track `A3`).
- Result: **1 passed in 6.88s** (`cache_hit=False` on cold run, `cache_hit=True` on repeat run, `resolved_device=cuda`, zero false-positive speech hallucinations on non-speech game audio).

### C. Spoken Speech Word-Level Verification (Windows SAPI 16 kHz Speech Probe)
- Audio: `7.31s` spoken English sentence (`"Welcome to Auto Video Editing AI. Let us test word level timestamps and voice activity detection."`) tested as `track_role="mic"`.
- Observed Output (`small`, `cuda/float16`, `1.93s`):
  - Detected language: `en` (`prob=0.9976`)
  - Silero VAD: `6.26s / 7.31s` (`2` intervals)
  - Transcription: `16/16` words exact match (`[HOST]`), word-level timestamps & probabilities verified (e.g., `'Welcome' 0.00–0.42s (0.940)`, `'to' 0.42–0.66s (0.995)`, `'Editing' 1.24–1.72s (0.903)`).

### D. Hardware Benchmark (`RTX 3050 6GB Laptop GPU` vs. `i5-12450HX CPU`)
Measured on `track_3_stream_3.wav` (`53.27s`, Resolve open idle using ~1.2–1.3 GiB baseline VRAM; report saved in `workspace/exports/whisper_benchmark_20261209_210119.json`):

| Model | Device | Compute Type | Load (s) | Infer (s) | Speedup vs RT | VRAM Used (MiB) |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| `tiny` | `cuda` | `float16` | 2.71 | 0.95 | 55.90× | 1218 → 1404 (+186) |
| `tiny` | `cpu` | `int8` | 1.30 | 2.62 | 20.35× | 1308 → 1308 (reclaimed) |
| `small` | `cuda` | `float16` | 3.19 | 0.43 | 123.88× | 1308 → 1892 (+584) |
| `small` | `cpu` | `int8` | 4.05 | 5.91 | 9.01× | 1316 → 1316 (reclaimed) |

*(Note: Inference times on this sample reflect VAD filtering on non-speech game audio; dense speech tracks take proportionally longer — e.g., `small` CUDA took `1.93s` for `6.26s` of dense spoken speech ≈ `3.2×` real-time including cold VAD + decoding.)*

## 6. Acceptance Criteria Status

| Phase 2 Objective | Status | Evidence |
| :--- | :--- | :--- |
| Integrate `faster-whisper` with word-level timestamps | **PASS** | Verified exact `16/16` word-level timestamps on spoken speech + live integration test |
| Support multilingual / mixed-language commentary | **PASS** | `language="auto"` auto-detection + explicit ISO language override + configurable `condition_on_previous_text` |
| Integrate Silero VAD & speech/silence detection | **PASS** | Bundled Silero VAD ONNX producing `SpeechInterval` + `SilenceInterval` timelines |
| Cache transcription results | **PASS** | `transcript_manifest.json` live cache hit + unit invalidation tests |
| Benchmark models on local hardware | **PASS** | Measured `tiny` and `small` on RTX 3050 CUDA vs. i5-12450HX CPU + verified VRAM reclamation |
| Implement CPU fallback | **PASS** | Automatic VRAM-threshold and runtime-error fallback to CPU `int8` unit-tested + verified on CPU |
| Multi-track selective transcription & speaker attribution | **PASS** | Auto-skips silent/redundant tracks; chronological merge with `HOST`/`TEAMMATE` labels |

## 7. Known Limitations

- Mixed-language commentary (e.g., Hinglish code-switching) was verified via configuration support (`language="auto"`, `condition_on_previous_text=false`), not yet benchmarked against a real bilingual gaming clip.
- Dense 1-hour spoken VOD throughput has not been benchmarked yet (short speech probe + 53s recording benchmarked).

## 8. Blockers

- None.

## 9. Recommended Next Steps

1. Commit and push Phase 2 to `origin/main` (`https://github.com/RoseGhoul/AutoVideoEditingAI`).
2. Decide between the two roadmap paths we agreed on in the Master Context:
   - **Option A (Vertical Slice Early MVP)**: Build a thin **Transcript-Driven Rough-Cut prototype** (Manifest + basic cut planner → DaVinci Resolve Studio timeline) right now to validate raw-video → transcript → Resolve rough-cut end-to-end before adding Phase 3 Audio & Phase 4 Visual signals.
   - **Option B (Continue Stage B Sequential)**: Proceed directly to **Phase 3: Audio Intelligence** (VAD-gated pitch, energy, speech rate, personal vocal baseline, laughter/screams, and game audio intensity).
