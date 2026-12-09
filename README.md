# Auto Video Editing AI

A local-first, modular, multimodal AI video editing system that analyzes raw footage (including multi-track audio recordings) and builds editable timelines inside **DaVinci Resolve Studio**.

## Current Status — Stage C In Progress (Phase 6 Implemented)

- **Stage A — Foundation**:
  - **Phase 0 (V0.1)**: Complete — isolated Python 3.14 DaVinci Resolve Studio `19.1.2.3` bridge, multi-track inspection, 3-clip timeline prototype, FCPXML 1.10 spike.
  - **Phase 1**: Complete — FFprobe metadata, two-tier VFR detection & optional non-destructive CFR conform, single-pass multi-track audio extraction, streaming OBS track role & duplicate/full-mix detection, persistent manifest caching.
- **Stage B — Multimodal Video Understanding (V0.2 Complete)**:
  - **Phase 2**: Complete — `faster-whisper` + bundled Silero VAD ONNX on RTX 3050 CUDA `float16` with automatic CPU `int8` fallback, word-level timestamps, multi-track speaker attribution, caching & hardware benchmark.
  - **Phase 3**: Complete — VAD-gated FFT-YIN pitch, 5-minute chunked STFT, personal vocal baselines, rhythmic laughter/scream/excitement/whisper/game-impact detection, cross-track intensity fusion & caching.
  - **Phase 4**: Complete — FFmpeg hardware-accelerated downscaled frame pipe, exact TV-histogram scene cuts, optical-flow motion, 5-zone HUD ROI monitoring, duration-aware selective RapidOCR, pluggable game/tutorial detectors with `do_not_fragment` immersion tags, and privacy-gated VLM hooks.
  - **Phase 5**: Complete — Multimodal Feature Fusion & Ranked Candidate Highlights with 5 configurable YAML profiles (`gameplay`, `immersive_gameplay`, `tutorial`, `commentary`, `shorts`), cross-modal setup/action/payoff synergy, mid-sentence boundary protection, immersion bridging, and trim-zone detection.
- **Stage C — Intelligent Editing**:
  - **Phase 6**: Implemented & live-validated — Offline-first AI Story Director (`keep` / `shorten` / `remove` / `review`, target-duration shaping, hierarchical multi-hour VOD chunking, immersion protection) + model-agnostic zero-SDK adapters for **local Ollama**, Gemini, OpenAI-compatible, and Anthropic APIs with strict privacy guardrails and indexed-ID validation.

## Quick Start (Phases 0–6)

```powershell
uv sync --extra dev
uv run pytest -m unit
uv run python main.py check-env --live-resolve

# Phase 6 AI Story Director (runs Phases 1 -> 5 automatically with caching)
uv run python main.py direct --video "D:\YT Vods\DS2\2026-10-16 02-09-46.mp4" --profile gameplay
uv run python main.py direct --video "D:\YT Vods\DS2\2026-10-16 02-09-46.mp4" --profile gameplay --target-duration 45
uv run python main.py direct --video "D:\YT Vods\DS2\2026-10-16 02-09-46.mp4" --profile immersive_gameplay
uv run python main.py direct --video "D:\YT Vods\DS2\2026-10-16 02-09-46.mp4" --profile shorts

# Optional: 100% Local LLM Directing via Ollama (store models on D: to save C: space)
# setx OLLAMA_MODELS "D:\OllamaModels"
# ollama pull qwen2.5:3b
uv run python main.py direct --video "D:\YT Vods\DS2\2026-10-16 02-09-46.mp4" --profile gameplay --provider ollama

# Individual Stage Commands
uv run python main.py ingest --video "<path>"
uv run python main.py transcribe --video "<path>" --model small
uv run python main.py analyze-audio --video "<path>"
uv run python main.py analyze-visual --video "<path>"
uv run python main.py fuse --video "<path>" --profile gameplay
uv run python main.py phase0-demo --video "<path>"
```

## Documentation

- [Master Project Context](docs/master_project_context.md)
- [Architecture Decisions (ADR-001)](docs/architecture/adr_001_foundation.md)
- [DaVinci Resolve Capability Matrix](docs/architecture/resolve_capability_matrix.md)
- [Project State](docs/project_state.md)
- [Phase 0 Report](docs/phase_reports/phase_0_report.md) | [Phase 1 Report](docs/phase_reports/phase_1_report.md) | [Phase 2 Report](docs/phase_reports/phase_2_report.md) | [Phase 3 Report](docs/phase_reports/phase_3_report.md) | [Phase 4 Report](docs/phase_reports/phase_4_report.md) | [Phase 5 Report](docs/phase_reports/phase_5_report.md) | [Phase 6 Report](docs/phase_reports/phase_6_report.md)
