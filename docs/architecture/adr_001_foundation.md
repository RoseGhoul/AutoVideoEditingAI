# ADR-001: Phase 0 Foundation, Python Bridge (Option B), and Hybrid Resolve Strategy

- **Status**: Accepted
- **Date**: 2026-12-09
- **Phase**: Phase 0 — Project Foundation & DaVinci Resolve Integration

## Context

Pre-Phase-0 inspection of the target Windows environment revealed four concrete constraints:
1. **DaVinci Resolve 19.1.2.3 `fusionscript.dll` compatibility**: Live DLL loading tests showed that `uv`'s standalone `cpython-3.12.13` and `cpython-3.13.5` crash with Windows Access Violation (`0xC0000005`) when loading `fusionscript.dll`, whereas the official system-installed `C:\Python314\python.exe` (Python 3.14.5) loads `fusionscript.dll` cleanly (`ExitCode 0`).
2. **ML ecosystem wheel compatibility**: Upcoming local AI libraries (PyTorch CUDA, `faster-whisper`, `WhisperX`, `librosa`, `onnxruntime`) have reliable binary wheels on Python 3.12, not Python 3.14.
3. **Hardware memory headroom**: 16 GB system RAM and 6 GB RTX 3050 VRAM require strict sequential execution and complete VRAM reclamation between local AI stages and DaVinci Resolve operations.
4. **DaVinci Resolve 19.1.2.3 Edit-page API gaps**: While `AppendToTimeline`, `AddTrack`, `GetAudioMapping`, and `ImportTimelineFromFile` (OTIO/FCPXML) are natively supported, Edit-page keyframe animation, transitions, Fairlight volume envelopes, and dynamic captions are not directly exposed via raw Python Edit-page calls.

## Decisions

### 1. Decoupled Subprocess Bridge (Option B)
- Core application, schemas, orchestration, and future ML pipelines run in a **`uv`-managed Python 3.12 `.venv`**.
- All direct DaVinci Resolve `fusionscript.dll` calls run in a **short-lived isolated subprocess** invoked with a configurable official Python interpreter (`C:\Python314\python.exe` by default), receiving structured JSON commands on `stdin` and emitting structured JSON responses on `stdout`.
- Runtime Resolve environment variables (`RESOLVE_SCRIPT_API`, `RESOLVE_SCRIPT_LIB`, `PYTHONPATH`) are injected exclusively into the bridge subprocess environment — **no Resolve installation files or global Windows environment variables are modified**.

### 2. Hybrid Resolve Execution Backbone
- Phase 0 validates both:
  1. Native `MediaPool.AppendToTimeline` (3 predefined source clip ranges + multi-track audio mapping inspection via `GetAudioMapping()`).
  2. `MediaPool.ImportTimelineFromFile` using a minimal standard FCPXML (1.10) or OTIO payload in the isolated test project to confirm interchange readiness for Phases 7–10.

### 3. Multi-Track Audio First-Class Modeling
- Even in Phase 0, Resolve media inspection and timeline validation schemas model multiple embedded audio streams (`embedded_audio_channels`, `track_mapping`, audio track count, per-track names/types) so Phase 1+ multi-track ingestion and routing slot in without breaking schema changes.

### 4. Non-Destructive Verification
- Before and after Resolve import/timeline creation, the Phase 0 runner computes the source media file's SHA-256 hash and file size/mtime to prove original footage was untouched.
- Phase 0 always creates a uniquely named isolated test project (`AVE_Phase0_Test_<timestamp>`) and never modifies existing user projects.

## Consequences

- **Positive**: Clean separation of ML runtime (Python 3.12) and Resolve DLL runtime (Python 3.14); guaranteed OS-level VRAM/memory cleanup across process boundaries; testable JSON contract between core app and Resolve worker; zero risk to Resolve installation.
- **Trade-off**: Bridge worker script must use only Python standard library imports (no third-party packages required inside `C:\Python314`), keeping it lightweight and zero-dependency.
