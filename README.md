# Auto Video Editing AI

A local-first, modular, multimodal AI video editing system that analyzes raw footage (including multi-track audio recordings) and builds editable timelines inside **DaVinci Resolve Studio**.

## Current Status

- **Stage A — Foundation**:
  - **Phase 0**: Complete (isolated Python 3.14 DaVinci Resolve Studio `19.1.2.3` bridge, multi-track inspection, 3-clip timeline prototype, FCPXML 1.10 spike)
  - **Phase 1**: Complete (FFprobe metadata, two-tier VFR detection & optional non-destructive CFR conform, single-pass multi-track audio extraction, streaming OBS track role & duplicate/full-mix detection, persistent manifest caching)
- **Stage B — Multimodal Video Understanding**:
  - **Phase 2**: Complete (`faster-whisper` + bundled Silero VAD ONNX on RTX 3050 CUDA `float16` with automatic CPU `int8` fallback, word-level timestamps, multi-track speaker attribution, transcript caching, and local hardware benchmarking)
  - **Phase 3**: Implemented & validated (VAD-gated FFT-YIN pitch, personal vocal baselines, rhythmic laughter/scream/excitement/whisper/game-impact detection, cross-track intensity fusion, and caching)
- **Runtime Architecture (ADR-001 Option B)**:
  - Core application & AI/ML stack: `uv`-managed **Python 3.12** (`.venv`)
  - DaVinci Resolve execution bridge: isolated subprocess running an official Windows Python.org interpreter (default `C:\Python314\python.exe`) for `fusionscript.dll` compatibility and GPU VRAM isolation.

## Quick Start (Phases 0–3)

1. Sync the Python 3.12 virtual environment:
   ```powershell
   uv sync --extra dev
   ```
2. Run offline unit tests:
   ```powershell
   uv run pytest -m unit
   ```
3. Check environment, GPU/CUDA, FFmpeg/FFprobe, and optional live DaVinci Resolve connectivity:
   ```powershell
   uv run python main.py check-env --live-resolve
   ```
4. **Phase 1 — Ingest & Analyze Multi-Track Recording**:
   ```powershell
   uv run python main.py ingest --video "workspace\samples\your_sample.mp4"
   ```
5. **Phase 2 — Transcribe Active Voice Tracks (Silero VAD + faster-whisper)**:
   ```powershell
   uv run python main.py transcribe --video "workspace\samples\your_sample.mp4" --model small
   ```
6. **Phase 3 — Audio Intelligence (Pitch, Vocal Baseline & Acoustic Events)**:
   ```powershell
   uv run python main.py analyze-audio --video "workspace\samples\your_sample.mp4"
   ```
7. **Phase 0 — Isolated DaVinci Resolve 3-Clip Prototype**:
   ```powershell
   uv run python main.py phase0-demo --video "workspace\samples\your_sample.mp4"
   ```

## Documentation

- [Master Project Context](docs/master_project_context.md)
- [Architecture Decisions (ADR-001)](docs/architecture/adr_001_foundation.md)
- [DaVinci Resolve Capability Matrix](docs/architecture/resolve_capability_matrix.md)
- [Project State](docs/project_state.md)
- [Phase 0 Report](docs/phase_reports/phase_0_report.md)
- [Phase 1 Report](docs/phase_reports/phase_1_report.md)
- [Phase 2 Report](docs/phase_reports/phase_2_report.md)
- [Phase 3 Report](docs/phase_reports/phase_3_report.md)
