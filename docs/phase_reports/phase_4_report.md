# Phase 4 Implementation Report — Visual & Gameplay Intelligence

- **Date**: 2026-12-09
- **Phase**: Phase 4 — Visual and Gameplay Intelligence
- **Status**: Implemented & Live-Validated — **Awaiting Review / Commit**

---

## 1. Phase Objective

Build a coarse-to-fine, memory-efficient visual analysis pipeline that detects scene cuts, optical-flow motion, HUD/scoreboard ROI changes, loading/static screens, cinematic cutscenes (tagged `do_not_fragment` for immersion), selective on-screen OCR text, pluggable game/tutorial detectors, and privacy-gated optional VLM keyframe hooks — producing a cached `VisualIntelligenceManifest` without requiring speech signals.

## 2. Files Created

- **Schemas**:
  - `schemas/phase4.py` (`HudRoiSpec`, `OcrDetection`, `VisualTimelinePoint`, `VisualEvent`, `KeyframeReference`, `VlmAnalysisSummary`, `VisualIntelligenceManifest`)
- **Visual Analyst Package**:
  - `agents/visual_analyst/__init__.py`
  - `agents/visual_analyst/analyzer.py` (2 FPS `cap.grab()` frame sampler, L1-normalized HSV Total Variation scene-cut detector, `160×90` Farneback optical flow, letterbox bar detector, 5-zone HUD ROI differencing, selective OCR/keyframe triggers)
  - `agents/visual_analyst/ocr.py` (lazy-loaded `RapidOCR` ONNX Runtime CPU wrapper with explicit `intra_op_num_threads=4`, `use_angle_cls=False` for hybrid Intel HX CPU stability)
  - `agents/visual_analyst/plugins.py` (`VisualDetectorPlugin` registry + built-in `GenericGameplayPlugin`, `FpsHudPlugin`, and `TutorialScreenPlugin` with `do_not_fragment` immersion protection)
  - `agents/visual_analyst/vlm_client.py` (model-agnostic `VlmProvider` protocol with strict `data_egress_mode` privacy enforcement)
  - `agents/visual_analyst/pipeline.py` (cached Phase 4 orchestrator consuming Phase 1 `working_video_path`)
- **Tests**:
  - `tests/unit/test_phase4_visual_intelligence.py`
  - `tests/integration/test_phase4_visual_live.py`
- **Documentation**:
  - `docs/phase_reports/phase_4_report.md`

## 3. Files Modified

- `docs/master_project_context.md`: Added formal **Immersion & Pacing Guardrails** (`pacing_style`, `min_shot_duration_seconds`, `max_cuts_per_minute`, `bridge_gap_seconds`, `do_not_fragment` continuous-arc protection).
- `pyproject.toml` & `uv.lock`: Added `opencv-python-headless==4.14.0.94` and `rapidocr-onnxruntime==1.4.4` (pure ONNX Runtime CPU OCR; zero PyTorch or external Tesseract installs).
- `config/default.yaml` & `core/config.py`: Added `VisualAnalysisConfig` (sampling rate, analysis/flow resolution, scene/motion/HUD thresholds, selective OCR cooldown & frame cap, plugin list).
- `main.py`: Added `analyze-visual` CLI subcommand (`--video`, `--sample-fps`, `--plugins`, `--no-ocr`, `--extract-keyframes`, `--force`, `--json`).
- `docs/project_state.md` & `README.md`: Updated with Phase 4 deliverables, timing benchmarks, and test evidence.

## 4. Key Engineering Findings Fixed During Validation

1. **OpenCV `NORM_L1` Zero-Histogram Bug**: Unit testing immediately caught that `cv2.normalize(..., alpha=0.0, beta=1.0, norm_type=cv2.NORM_L1)` sets the L1 norm to `alpha=0.0`, zeroing out histograms. Replaced with explicit NumPy L1 normalization + exact Total Variation distance (`0.5 * sum(|h1 - h2|)`).
2. **RapidOCR Hybrid-CPU Threading Stall**: Live validation revealed default `RapidOCR()` (`intra_op_num_threads=-1`, `use_angle_cls=True`) stalled on the 12-thread P/E-core Intel HX CPU under `onnxruntime==1.32.0`. Explicitly setting `det_use_cuda=False, cls_use_cuda=False, rec_use_cuda=False, use_angle_cls=False, intra_op_num_threads=4` plus adding `ocr_min_interval_seconds=3.0` and `ocr_max_frames=20` dropped single-frame OCR to `0.84s` and stabilized full video analysis cleanly.

## 5. Tests Performed & Actual Results

### A. Offline Unit Tests (`uv run pytest -m unit -v`)
- Result: **43 passed in 4.45s** (`13` Phase 0 + `10` Phase 1 + `6` Phase 2 + `7` Phase 3 + `7` new Phase 4 unit tests covering letterbox cutscene vs. dark loading detection, scene cuts + isolated HUD ROI spikes, Farneback optical flow static vs. moving, `GenericGameplayPlugin` + `do_not_fragment` tags, `FpsHudPlugin` + `TutorialScreenPlugin` OCR triggers, VLM `local_only` privacy blocking, and visual manifest caching/invalidation).

### B. Live Phase 4 CLI & Integration Test (`2026-11-08 22-06-45.mp4`, 1920×1080 60 FPS HEVC, 53.30s)
- **`--no-ocr` mode**: `107 frames @ 2.0 FPS (640×360)`, `18` visual events (`7` scene cuts, `2` `[DO_NOT_FRAGMENT]` visual action bursts at `7.0–8.5s` and `10.0–15.5s`, plus `hud_change` in `bottom_left`, `top_right`, `center_banner`), completed in **`16.70s`**.
- **Selective RapidOCR mode**: `107 frames`, `18` visual events, **`334` real HUD OCR detections** including `'Acquired Score'` (`0.97`), `'781,737'` (`0.93`), `'1/8'` (`0.97`), `'107'` (`1.00`), completed in **`101.46s`** (`0 MiB` GPU VRAM used); VLM strictly skipped under default `data_egress_mode='local_only'`.
- **Cache Hit**: Repeat CLI call returned `cache_hit=True` instantaneously.
- **Live Pytest (`tests/integration/test_phase4_visual_live.py`)**: **1 passed** (`104.86s`, cold + cache hit).

## 6. Acceptance Criteria Status

| Phase 4 Objective | Status | Evidence |
| :--- | :--- | :--- |
| Efficient frame sampling | **PASS** | 2 FPS `cap.grab()` skipping @ `640×360` (`16.70s` no-OCR on 1080p60 HEVC) |
| Scene change & motion/visual activity detection | **PASS** | Exact TV histogram scene cuts + `160×90` Farneback optical flow verified live & unit-tested |
| On-screen text extraction via OCR | **PASS** | RapidOCR ONNX extracted `334` HUD text hits at up to `1.00` confidence |
| HUD & scoreboard ROI change detection | **PASS** | 5 normalized ROIs tracked independently (`top_left`, `top_right`, `bottom_left`, `bottom_right`, `center_banner`) |
| Game-specific & tutorial visual plugins | **PASS** | Extensible `PLUGIN_REGISTRY` with `generic_gameplay`, `fps_hud`, `tutorial_screen` + `do_not_fragment` tags |
| Optional VLM hook with privacy enforcement | **PASS** | `VlmProvider` protocol + strict `local_only` egress block unit- & live-verified |

## 7. Known Limitations

- Selective RapidOCR on CPU (~4–5s per dense full-frame HUD image across ~20 frames = ~85s OCR overhead on top of 16.7s OpenCV sampling) can be disabled via `--no-ocr` when rapid visual passes are preferred, or restricted to cropped HUD ROIs in Phase 14 optimization for lengthy 2-hour VODs.
- `rapidocr-onnxruntime` pulled `opencv-python` alongside `opencv-python-headless` as a transitive dependency; both coexist cleanly on Windows.

## 8. Recommended Next Steps

1. Commit and push Phase 4 to `origin/main`.
2. Proceed to **Phase 5: Multimodal Feature Fusion** (synchronizing Phase 2 transcripts + Phase 3 acoustic events/intensity + Phase 4 visual events/HUD/OCR into unified candidate highlights with setup/action/payoff context expansion, configurable YAML profiles including **Immersive Gameplay**, and `do_not_fragment` arc preservation!).
