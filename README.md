# Auto Video Editing AI

A local-first, modular, multimodal AI video editing system that analyzes raw footage (including multi-track audio recordings) and builds editable timelines inside **DaVinci Resolve Studio**.

## Current Status — Stage D In Progress (Phase 8 Live-Verified)

- **Stage A — Foundation (V0.1)**:
  - **Phase 0**: Complete — isolated Python 3.14 DaVinci Resolve Studio `19.1.2.3` bridge, multi-track inspection, 3-clip timeline prototype, FCPXML 1.10 spike.
  - **Phase 1**: Complete — FFprobe metadata, two-tier VFR detection & optional non-destructive CFR conform, single-pass multi-track audio extraction, streaming OBS track role & duplicate/full-mix detection, persistent manifest caching.
- **Stage B — Multimodal Video Understanding (V0.2)**:
  - **Phase 2**: Complete — `faster-whisper` + bundled Silero VAD ONNX on RTX 3050 CUDA `float16` with automatic CPU `int8` fallback, word-level timestamps, multi-track speaker attribution, caching & hardware benchmark.
  - **Phase 3**: Complete — VAD-gated FFT-YIN pitch, 5-minute chunked STFT, personal vocal baselines, rhythmic laughter/scream/excitement/whisper/game-impact detection, cross-track intensity fusion & caching.
  - **Phase 4**: Complete — FFmpeg hardware-accelerated downscaled frame pipe, exact TV-histogram scene cuts, optical-flow motion, 5-zone HUD ROI monitoring, duration-aware selective RapidOCR, pluggable game/tutorial detectors with `do_not_fragment` immersion tags, and privacy-gated VLM hooks.
  - **Phase 5**: Complete — Multimodal Feature Fusion & Ranked Candidate Highlights with 5 configurable YAML profiles (`gameplay`, `immersive_gameplay`, `tutorial`, `commentary`, `shorts`), cross-modal setup/action/payoff synergy, mid-sentence boundary protection, immersion bridging, and trim-zone detection.
- **Stage C — Intelligent Editing (V0.3 Core MVP)**:
  - **Phase 6**: Complete — Offline-first AI Story Director (`keep` / `shorten` / `remove` / `review`, target-duration shaping, hierarchical multi-hour VOD chunking, immersion protection) + model-agnostic zero-SDK adapters for **local Ollama**, Gemini, OpenAI-compatible, and Anthropic APIs.
  - **Phase 7 (V0.3 Core MVP)**: Complete — Frame-accurate Edit Decision Manifest (EDM), deterministic pre-execution validator, overlap resolution, role-named multi-track audio lanes with non-destructive muting of redundant/silent tracks, beat-role timeline markers, Markdown/JSON Cut Reports, optional FCPXML export, and A/V sync + SHA-256 integrity verification.
- **Stage D — Creative Editing**:
  - **Phase 8**: Live-verified on DaVinci Resolve Studio `19.1.2.3` — Intelligent Subtitle Engine with post-cut word timestamp remapping, cut-safe natural segmentation, cross-modal acoustic + lexical keyword highlighting, 4 style presets (`youtube_clean`, `gaming_punchy`, `shorts_dynamic`, `tutorial_clear`), `.srt` / styled `.ass` / Fusion `Text+` `.setting` exports, and live placement onto Resolve's `S1_AI_Subtitles` track.

## Quick Start (Phases 0–8)

```powershell
uv sync --extra dev
uv run pytest -m unit
uv run python main.py check-env --live-resolve

# End-to-End Rough Cut + Attached Subtitles directly in DaVinci Resolve Studio
uv run python main.py rough-cut --video "<path>" --profile gameplay --with-subtitles --subtitle-style gaming_punchy

# Standalone Phase 8 Subtitles (remaps onto rough-cut EDM, exports SRT/ASS/Fusion Text+, optional Resolve import)
uv run python main.py subtitles --video "<path>" --profile gameplay --style gaming_punchy --apply-resolve

# Dry-Run Preview (EDM + Cut Report + FCPXML without touching Resolve)
uv run python main.py rough-cut --video "<path>" --profile gameplay --dry-run --export-fcpxml

# Individual Stage Commands
uv run python main.py ingest --video "<path>"
uv run python main.py transcribe --video "<path>" --model small
uv run python main.py analyze-audio --video "<path>"
uv run python main.py analyze-visual --video "<path>"
uv run python main.py fuse --video "<path>" --profile gameplay
uv run python main.py direct --video "<path>" --profile gameplay
```

## Documentation

- [Master Project Context](docs/master_project_context.md)
- [Architecture Decisions (ADR-001)](docs/architecture/adr_001_foundation.md)
- [DaVinci Resolve Capability Matrix](docs/architecture/resolve_capability_matrix.md)
- [Project State](docs/project_state.md)
- [Phase 0](docs/phase_reports/phase_0_report.md) | [Phase 1](docs/phase_reports/phase_1_report.md) | [Phase 2](docs/phase_reports/phase_2_report.md) | [Phase 3](docs/phase_reports/phase_3_report.md) | [Phase 4](docs/phase_reports/phase_4_report.md) | [Phase 5](docs/phase_reports/phase_5_report.md) | [Phase 6](docs/phase_reports/phase_6_report.md) | [Phase 7](docs/phase_reports/phase_7_report.md) | [Phase 8](docs/phase_reports/phase_8_report.md)
