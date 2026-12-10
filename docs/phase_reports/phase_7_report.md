# Phase 7 Implementation Report — Automatic Rough-Cut Editing (Milestone V0.3 Core MVP)

- **Phase**: Phase 7 — Automatic Rough-Cut Editing (Stage C Complete → **Milestone V0.3: Intelligent Auto Cutter / Core MVP**)
- **Date**: 2026-12-10
- **Status**: `implemented_live_verified`

---

## 1. Phase Objective

Complete the **V0.3 Core MVP** raw-video-to-editable-rough-cut pipeline by:

1. Defining and strictly validating a versioned **Structured Edit Decision Manifest (EDM)** (`schemas/phase7.py`) separating **source coordinates** from **output timeline coordinates** using exact rational frame-rate math and DaVinci Resolve's verified half-open `[start_frame, end_frame)` convention.
2. Resolving overlapping or contiguous editorial decisions cleanly while respecting removed downtime barriers (never bridging back across loading screens).
3. Translating Phase 1 multi-track audio roles into named Resolve audio lanes (`A1_Mic`, `A2_Game`, etc.) and non-destructively muting redundant OBS `full_mix`, duplicate, or `silent_unused` tracks.
4. Executing validated manifests inside isolated **DaVinci Resolve Studio** projects with frame-accurate placement, color-coded beat-role timeline markers, A/V sync verification, and cryptographic SHA-256 non-destructive proof.
5. Generating human-reviewable Markdown and JSON **Cut Reports** (plus optional FCPXML 1.10 interchange export and `--dry-run` preview mode).

---

## 2. Files Created & Modified

### Created
- `schemas/phase7.py` — `AudioTrackPlan`, `EditDecisionClip`, `TimelineMarkerSpec`, `ValidationIssue`, `EditManifestValidationResult`, `EditDecisionManifest`, `RoughCutExecutionReport`.
- `core/timeline_mapper.py` — `seconds_to_frame`, `frame_to_seconds`, `build_audio_track_plan`, `map_source_time_to_output` (Phase 8 subtitle foundation), `build_edit_decision_manifest`.
- `core/validator.py` — `validate_edit_manifest` (pre-execution structural, range, continuity, VFR, and pacing validation).
- `core/edit_planner.py` — `render_cut_report_markdown`, `run_rough_cut_pipeline`, EDM caching & export orchestration.
- `tests/unit/test_phase7_rough_cut.py` — 4 unit tests covering 60 FPS / 29.97 NTSC rational math, overlap merging & audio track routing, source→output remapping, malformed EDM rejection, bridge validation guardrails, and cut-report rendering.
- `tests/integration/test_phase7_rough_cut_live.py` — 2 live integration tests verifying both dry-run + FCPXML export and live DaVinci Resolve Studio rough-cut timeline creation.
- `docs/phase_reports/phase_7_report.md` — This report.

### Modified
- `integrations/davinci/resolve_worker.py` — Added stdlib-only `_handle_rough_cut` action (isolated project creation, FPS & resolution matching, role-named multi-track audio lanes, half-open `AppendToTimeline`, non-destructive `SetTrackEnable` muting of redundant/silent tracks, `AddMarker` beat markers, timeline snapshot & project save).
- `integrations/davinci/bridge.py` — Added `ResolveBridgeClient.execute_rough_cut` with mandatory pre-validation guard, SHA-256 before/after source integrity verification, and multi-track `validate_timeline_sync` audit.
- `main.py` — Added `rough-cut` CLI subcommand (`--profile`, `--target-duration`, `--provider`, `--model`, `--instruction`, `--include-review`, `--no-markers`, `--export-fcpxml`, `--dry-run`, `--project-name`, `--timeline-name`).
- `docs/architecture/resolve_capability_matrix.md` — Recorded `Timeline.SetTrackEnable` and `Timeline.AddMarker` as **Live Verified (Phase 7)** on DaVinci Resolve Studio `19.1.2.3`.
- `docs/project_state.md` & `README.md` — Updated to Milestone V0.3 Core MVP status.

---

## 3. Dependencies Introduced

- **None** — built entirely on existing Python 3.12 `.venv` (`pydantic`, stdlib `fractions`) and the isolated `C:\Python314\python.exe` Resolve bridge.

---

## 4. Architecture Decisions

1. **Dual Coordinate Systems + Deterministic Validation Gate**:
   - Every `EditDecisionClip` stores both source `[source_start_frame, source_end_frame)` and output `[output_start_frame, output_end_frame)` coordinates. `ResolveBridgeClient.execute_rough_cut()` refuses to invoke Resolve unless `edm.validation.is_valid` is `True`.
2. **Non-Destructive Multi-Track Audio Hygiene**:
   - Rather than deleting embedded OBS audio streams, Resolve keeps all embedded tracks synced on the timeline, names them from Phase 1 role classification (`A1_Mic`, `A2_Mic`, `A3_Silent_Unused_MUTED`), and calls `timeline.SetTrackEnable("audio", idx, False)` on redundant/silent tracks so playback is immediately clean while remaining 1-click reversible.
3. **Color-Coded Editorial Markers**:
   - Places beat-role markers (`Red` = climax/hook, `Green` = payoff, `Cyan` = action, `Blue` = setup/explanation) at each clip's 0-based output frame offset so the editor can inspect every AI decision directly on the DaVinci Resolve timeline.
4. **Tail-Frame HEVC Tolerance**:
   - Inside `resolve_worker.py`, if Resolve's observed clip frame count differs by `<= 3` frames from FFprobe's count at the tail of an HEVC stream, the final clip's `end_frame` is clamped gracefully with a warning rather than aborting; larger discrepancies fail safely.

---

## 5. Tests Performed & Actual Results

### 5.1 Automated Offline Unit Tests (`uv run pytest -m unit -v`)
- **Result**: **`59 passed`** (`0 failed`, `4.12s`, including 4 new Phase 7 unit tests).

### 5.2 Live Integration Tests (`uv run pytest tests/integration/test_phase7_rough_cut_live.py -v`)
- **Result**: **`2 passed in 15.24s`**:
  - `test_live_phase7_rough_cut_dry_run_and_fcpxml`: **PASSED** (verified EDM JSON, Markdown Cut Report, and FCPXML 1.10 export).
  - `test_live_phase7_rough_cut_davinci_resolve_studio`: **PASSED** (live isolated project & editable rough-cut timeline built and sync-audited in **DaVinci Resolve Studio `19.1.2.3`**).

### 5.3 Live End-to-End Rough Cut on Real 3-Track Dark Souls 2 Footage (`D:\YT Vods\DS2\2026-10-16 02-09-46.mp4`)

#### A. Live DaVinci Resolve Studio Build (`--profile gameplay --force-direct --export-fcpxml`)
- **Resolve Version**: `DaVinci Resolve Studio 19.1.2.3`
- **Isolated Project**: `AVE_RoughCut_gameplay_20261210_005331`
- **Timeline**: `AVE_gameplay_RoughCut_20261210_005331`
- **Duration**: `138.80s → 79.63s` (`57.4%` kept, `6` clips, both `13.5s` & `23.0s` loading screens cleanly removed)
- **Resolve Frame & Sync Audit**:
  - Video clips placed: **`6 / 6`**
  - Timeline duration: **`4778 / 4778` exact frames** (`match=True`, `0`-frame drift @ `60.0 FPS`)
  - Multi-track A/V alignment: **`av_sync=True`** across all **3 audio tracks** (`{1: 6, 2: 6, 3: 6}`)
  - Timeline markers applied: **`6 / 6`**
  - Non-destructively muted tracks: **`[3]`** (`A3_Silent_Unused_MUTED`)
  - Original source footage SHA-256 unchanged: **`source_untouched=True`**
- **Exports Generated**:
  - EDM JSON: `workspace/exports/rough_cut_gameplay_2edee83a48_20261210_005331_edm.json`
  - Cut Report (MD): `workspace/exports/rough_cut_gameplay_2edee83a48_20261210_005331_report.md`
  - FCPXML 1.10: `workspace/exports/rough_cut_gameplay_2edee83a48_20261210_005331.fcpxml`

#### B. Dry-Run Target-Duration Build (`--profile gameplay --target-duration 45 --dry-run`)
- **Duration**: `138.80s → 45.00s` (`32.4%` kept, `3` clips, exact **`2700` frames @ `60.0 FPS`**, `cuts/min=2.7`, `errors=0, warnings=0`).

---

## 6. Acceptance Criteria Status (Milestone V0.3 Core MVP)

| Criterion | Status |
| --- | --- |
| Structured, versioned Edit Decision Manifest with distinct source & output coordinate systems | **PASS** |
| Pre-execution deterministic validator rejecting malformed/out-of-range/overlapping plans | **PASS** |
| Frame-accurate conversion & conflict/overlap resolution | **PASS** |
| Editable multi-track rough-cut timeline constructed live in DaVinci Resolve Studio | **PASS** (`4778/4778` frames, `6/6` clips, `av_sync=True`) |
| Multi-track audio routing & non-destructive muting of redundant/silent tracks | **PASS** (`SetTrackEnable` live-verified) |
| Editorial beat-role timeline markers & reviewable Markdown/JSON Cut Report | **PASS** (`6/6` markers live-verified) |
| Non-destructive source integrity (SHA-256 before/after) | **PASS** (`source_untouched=True`) |

---

## 7. Known Limitations

- **Single Source Clip Per Rough Cut**: Phase 7 builds rough-cut timelines from one source recording per run (multi-camera / multi-file compilation timelines are deferred to later orchestration phases).
- **Minimal FCPXML Audio Track Export**: Native `AppendToTimeline` preserves all embedded multi-track audio streams cleanly; optional `--export-fcpxml` still uses the minimal Phase 0 FCPXML 1.10 builder (`audioSources="1"`) and will be expanded when creative FCPXML effects/ducking are introduced in Phase 10.
- **No Subtitles, Memes, or Audio Mixing Yet**: Subtitles (Phase 8), Meme & SFX Intelligence (Phase 9), and Creative Effects + Loudness/Ducking (Phase 10) come next in Stage D.

---

## 8. Recommended Next Steps

1. Inspect the generated rough-cut timeline `AVE_gameplay_RoughCut_20261210_005331` directly inside your open **DaVinci Resolve Studio** window!
2. Commit and push **Phase 7 (Milestone V0.3 Core MVP)** to GitHub.
3. Proceed to **Stage D — Creative Editing**, starting with **Phase 8: Intelligent Subtitle Engine** (remapping Phase 2 word-level timestamps through Phase 7's `map_source_time_to_output`, natural caption segmentation, punctuation & keyword highlighting, `.srt` import, and Resolve/Fusion caption workflows).
