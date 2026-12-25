# Auto Video Editing AI — V1.0

A **local-first, modular, multimodal AI video editing studio** that analyzes raw gameplay recordings, tutorials, commentary videos, and multi-track OBS VODs—combining acoustic emotion, 3-pass speech recognition + gaming context verification, visual/HUD intelligence, narrative directing, contextual memes & SFX, creative polish, independent QA self-correction, and taste personalization—and builds editable timelines directly inside **DaVinci Resolve Studio**.

> **Non-Destructive Guarantee**: Original video recordings are **never** modified, overwritten, or deleted. All edits, stems, previews, and DaVinci Resolve exports are generated non-destructively inside `workspace/` and isolated Resolve projects.

---

## Release Status — Milestone V1.0 (All Phases 0–14 Complete)

| Stage | Milestone | Phases | Highlights |
| :--- | :---: | :--- | :--- |
| **Stage A — Foundation** | **V0.1** | Phases 0–1 | Isolated DaVinci Resolve Studio `19.1.2.3` bridge, multi-track FFprobe/FFmpeg ingestion, VFR detection, OBS track role & full-mix deduplication |
| **Stage B — Multimodal Understanding** | **V0.2** | Phases 2–5 | 3-pass `faster-whisper` + Silero VAD on RTX 3050 CUDA, vocal pitch/laughter/scream baselines, FFmpeg scene/motion/HUD OCR plugins, 5 YAML editing profiles |
| **Stage C — Intelligent Editing** | **V0.3 MVP** | Phases 6–7 | Offline-first AI Story Director + local Ollama & cloud LLM adapters, validated frame-accurate Edit Decision Manifest (EDM), editable Resolve timelines |
| **Stage D — Creative Editing** | **V0.5** | Phases 8–10 | English Subtitle Verifier + Gaming Context Engine + Ollama `qwen2.5:3b`, 219-SFX SQLite semantic library, 5 creative presets, Fusion `.setting` macros, LUFS audio mixing & auto-ducking |
| **Stage E — Autonomy & Personalization** | **V0.8** | Phases 11–12 | 7-category independent QA auditor + bounded self-correction (`78 → 100` on real 41.6-min VOD), human review queue, SQLite feedback store, EDM diffing, held-out ROC-AUC safety-gated preference ranker |
| **Stage F — Product & Deployment** | **V1.0** | Phases 13–14 | FastAPI + offline dark-mode Studio web UI, checkpointed 7-stage orchestrator with cancel/resume/crash recovery, RTX 3050 telemetry & cache pruning, Windows 1-click launcher |

---

## Hardware & Software Requirements

- **OS**: Windows 10/11 (64-bit)
- **GPU**: NVIDIA RTX 3050 (6 GB VRAM) or better recommended (automatic CPU `int8` fallback supported)
- **RAM**: 16 GB recommended
- **Video Editor**: DaVinci Resolve Studio (tested on `19.1.2.3`)
- **Runtime Tools**: Python `3.12` via [`uv`](https://docs.astral.sh/uv/), FFmpeg/FFprobe on `PATH`, optional local [Ollama](https://ollama.com/) (`qwen2.5:3b`) for offline LLM transcript verification & story directing

---

## Installation & Quick Start (Windows)

### Option 1 — Automated Windows Setup + One-Click Studio Launcher
```powershell
# 1. Install dependencies, verify hardware/Resolve paths, and optionally add a Desktop shortcut
powershell -ExecutionPolicy Bypass -File scripts\install_windows.ps1 -CreateDesktopShortcut

# 2. Double-click Launch_AutoVideoEditingAI_Studio.bat (or run via CLI):
uv run python main.py serve
```
Then open **`http://127.0.0.1:8765`** in your browser.

### Option 2 — Manual Setup & Verification
```powershell
uv sync --extra dev
uv run pytest -m unit -v
uv run python main.py check-env --live-resolve
```

---

## Studio Web Interface (`main.py serve`)

The local **Auto Video Editing AI Studio** provides a zero-code NLE workflow:
1. **Project Management**: Create, save, resume, and delete projects backed by local SQLite (`workspace/cache/projects.sqlite3`).
2. **Local Video Browser & Configuration**: Browse raw recordings (`D:\YT Vods`, `Videos\Testing\Raw`, or any folder), pick Content Profile (`gameplay`, `immersive_gameplay`, `tutorial`, `commentary`, `shorts`), Creative Preset (`subtle`, `balanced`, `hype`, `clean_tutorial`, `shorts_punchy`), Subtitle Style, Target Duration, Effect Intensity (`0.0–1.5`), and **Natural-Language Editing Instructions**.
3. **Checkpointed 7-Stage Progress**: Watch live stage progress, cancel cleanly mid-run, or resume from the last completed checkpoint without re-running Whisper or Vision.
4. **Interactive Review & Overrides**: Approve/cut/extend/shorten clips, approve/reject highlights, resolve Phase 11 Human Review items, and favorite/block SFX—every click updates your edit non-destructively and trains **Phase 12 Personalization**.
5. **Inline Preview & DaVinci Resolve Export**: Render a playable MP4 preview right in the Studio `<video>` player or push the editable timeline straight into an isolated DaVinci Resolve Studio project.

---

## CLI Reference (Phases 0–14)

```powershell
# Launch the Studio Web UI
uv run python main.py serve --host 127.0.0.1 --port 8765

# Verify environment, GPU, FFmpeg, Ollama & DaVinci Resolve
uv run python main.py check-env --live-resolve

# End-to-end rough cut + verified subtitles + contextual SFX directly in Resolve
uv run python main.py rough-cut --video "<raw.mp4>" --profile gameplay --target-duration 600 --with-subtitles --with-sfx

# Creative polish (zooms, freeze frames, chapter transitions, Fusion macros, LUFS mix + preview MP4)
uv run python main.py polish --video "<raw.mp4>" --profile gameplay --preset balanced --render-preview "<out.mp4>"

# Independent Quality Audit & bounded self-correction loop
uv run python main.py audit --video "<raw.mp4>" --profile gameplay --preset balanced --target-duration 600

# Personalization: record feedback, diff AI vs manually edited EDM, train & preview ranker
uv run python main.py feedback --diff-edm "<ai_edm.json>" "<edited_edm.json>" --user-profile default
uv run python main.py personalize --user-profile default --preview-video "<raw.mp4>"

# Hardware benchmarking & safe non-destructive cache management
uv run python main.py benchmark --video "<raw.mp4>" --profile gameplay --save-report docs\audits\hardware_benchmark_v1.json
uv run python main.py cache-prune --max-age-days 30 --keep-recent 3       # dry-run preview
uv run python main.py cache-prune --max-age-days 30 --keep-recent 3 --apply
```

---

## Configuration & Privacy

- Copy `.env.example` to `.env` if you choose to enable optional cloud LLMs (`GEMINI_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`).
- By default (`config/default.yaml`), `privacy.data_egress_mode` is `"local_only"`—no video frames, audio, or transcripts ever leave your machine unless you explicitly opt in.
- Custom paths (Resolve install location, workspace directory, FFmpeg path) can be overridden in `config/local.yaml` without touching tracked files.

---

## Documentation & Audit Trail

- [Master Project Context](docs/master_project_context.md)
- [Project State Tracker](docs/project_state.md)
- [DaVinci Resolve Capability Matrix](docs/architecture/resolve_capability_matrix.md)
- [V1.0 Final Independent Audit](docs/audits/v1_final_audit.md) | [V1.0 Hardware Benchmark JSON](docs/audits/hardware_benchmark_v1.json)
- Phase Reports: [P0](docs/phase_reports/phase_0_report.md) · [P1](docs/phase_reports/phase_1_report.md) · [P2](docs/phase_reports/phase_2_report.md) · [P3](docs/phase_reports/phase_3_report.md) · [P4](docs/phase_reports/phase_4_report.md) · [P5](docs/phase_reports/phase_5_report.md) · [P6](docs/phase_reports/phase_6_report.md) · [P7](docs/phase_reports/phase_7_report.md) · [P8](docs/phase_reports/phase_8_report.md) · [P9](docs/phase_reports/phase_9_report.md) · [P10](docs/phase_reports/phase_10_report.md) · [P11](docs/phase_reports/phase_11_report.md) · [P12](docs/phase_reports/phase_12_report.md) · [P13](docs/phase_reports/phase_13_report.md) · [P14](docs/phase_reports/phase_14_report.md)
