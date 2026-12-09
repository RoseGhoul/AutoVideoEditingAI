# Auto Video Editing AI

A local-first, modular, multimodal AI video editing system that analyzes raw footage (including multi-track audio recordings) and builds editable timelines inside **DaVinci Resolve Studio**.

## Current Status

- **Active Phase**: Phase 0 — Project Foundation and DaVinci Resolve Integration
- **Runtime Architecture (Option B)**:
  - Core application & future AI/ML stack: `uv`-managed **Python 3.12** (`.venv`)
  - DaVinci Resolve execution bridge: isolated subprocess running an official Windows Python.org interpreter (default `C:\Python314\python.exe`) for `fusionscript.dll` compatibility and GPU VRAM isolation.

## Quick Start (Phase 0)

1. Sync the Python 3.12 virtual environment:
   ```powershell
   uv sync --extra dev
   ```
2. Run offline unit tests:
   ```powershell
   uv run pytest -m unit
   ```
3. Check environment and DaVinci Resolve connectivity:
   ```powershell
   uv run python main.py check-env --live-resolve
   ```
4. Run the Phase 0 isolated DaVinci Resolve timeline prototype (requires DaVinci Resolve Studio open with **Preferences → System → General → External scripting using → Local**):
   ```powershell
   uv run python main.py phase0-demo --video "workspace\samples\your_sample.mp4"
   ```

## Documentation

- [Master Project Context](docs/master_project_context.md)
- [Architecture Decisions](docs/architecture/adr_001_foundation.md)
- [DaVinci Resolve Capability Matrix](docs/architecture/resolve_capability_matrix.md)
- [Project State](docs/project_state.md)
