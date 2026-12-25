# Auto Video Editing AI

A local-first, modular, multimodal AI video editing system that analyzes raw footage (including multi-track audio recordings) and builds editable timelines inside **DaVinci Resolve Studio**.

## Current Status — Stage D In Progress (Phases 0–9 Implemented)

- **Stage A — Foundation (V0.1)**:
  - **Phase 0**: Complete — isolated Python 3.14 DaVinci Resolve Studio `19.1.2.3` bridge, multi-track inspection, 3-clip timeline prototype, FCPXML 1.10 spike.
  - **Phase 1**: Complete — FFprobe metadata, two-tier VFR detection & optional non-destructive CFR conform, single-pass multi-track audio extraction, streaming OBS track role & duplicate/full-mix detection, persistent manifest caching.
- **Stage B — Multimodal Video Understanding (V0.2)**:
  - **Phase 2**: Complete — `faster-whisper` + bundled Silero VAD ONNX on RTX 3050 CUDA `float16` with CPU fallback, word-level timestamps, multi-track speaker attribution.
  - **Phase 3**: Complete — VAD-gated FFT-YIN pitch, 5-minute chunked STFT, personal vocal baselines, laughter/scream/excitement/whisper/game-impact detection.
  - **Phase 4**: Complete — FFmpeg hardware-accelerated downscaled frame pipe, TV-histogram scene cuts, optical-flow motion, 5-zone HUD ROI monitoring, selective RapidOCR, pluggable detectors with `do_not_fragment` immersion tags.
  - **Phase 5**: Complete — Multimodal Feature Fusion & Ranked Candidate Highlights with 5 configurable YAML profiles (`gameplay`, `immersive_gameplay`, `tutorial`, `commentary`, `shorts`).
- **Stage C — Intelligent Editing (V0.3 Core MVP)**:
  - **Phase 6**: Complete — Offline-first AI Story Director + local Ollama & model-agnostic cloud LLM adapters.
  - **Phase 7 (V0.3 Core MVP)**: Complete — Validated Edit Decision Manifest (EDM), Markdown/JSON Cut Reports, multi-track Resolve timeline construction with role-named audio lanes, muted redundant tracks, beat markers, and SHA-256 non-destructive proof.
- **Stage D — Creative Editing**:
  - **Phase 8**: Complete — Intelligent Subtitle Engine with post-cut word remapping, 4 style presets, `.srt` / styled `.ass` / Fusion `Text+` templates, and live Resolve `S1_AI_Subtitles` placement.
  - **Phase 9**: Implemented — Meme & Sound-Effect Intelligence with SQLite + TF-IDF semantic `AssetLibrary`, Taste-Profile frequency/cooldown/restraint rules, YouTube-safe explicit filtering, pack splitter utility (`scripts/split_asset_pack.py`), and dedicated Resolve `A_AI_SFX` / `V_AI_Memes` track placement.

## Quick Start (Phases 0–9)

```powershell
uv sync --extra dev
uv run pytest -m unit
uv run python main.py check-env --live-resolve

# One-Command Rough Cut + Subtitles + Contextual SFX directly in DaVinci Resolve Studio
uv run python main.py rough-cut --video "<path>" --profile gameplay --with-subtitles --with-sfx

# Phase 9 Asset Library & Standalone SFX Placement
uv run python main.py index-assets --search "shocked vine boom"
uv run python main.py add-sfx --video "<path>" --profile gameplay --apply-resolve

# Split a compilation meme/SFX pack into individual Resolve-ready WAV files
uv run python scripts/split_asset_pack.py --source "<pack.mp3>" --timestamps "<timestamps.txt>" --out "<output_dir>"
```

## Documentation

- [Master Project Context](docs/master_project_context.md)
- [Architecture Decisions (ADR-001)](docs/architecture/adr_001_foundation.md)
- [DaVinci Resolve Capability Matrix](docs/architecture/resolve_capability_matrix.md)
- [Project State](docs/project_state.md)
- [Phase 0](docs/phase_reports/phase_0_report.md) | [Phase 1](docs/phase_reports/phase_1_report.md) | [Phase 2](docs/phase_reports/phase_2_report.md) | [Phase 3](docs/phase_reports/phase_3_report.md) | [Phase 4](docs/phase_reports/phase_4_report.md) | [Phase 5](docs/phase_reports/phase_5_report.md) | [Phase 6](docs/phase_reports/phase_6_report.md) | [Phase 7](docs/phase_reports/phase_7_report.md) | [Phase 8](docs/phase_reports/phase_8_report.md) | [Phase 9](docs/phase_reports/phase_9_report.md)
