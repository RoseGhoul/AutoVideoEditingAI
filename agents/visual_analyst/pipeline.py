"""End-to-end Phase 4 visual & gameplay intelligence pipeline with persistent caching."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from pathlib import Path

from agents.visual_analyst.analyzer import sample_and_analyze_video
from agents.visual_analyst.ocr import SelectiveOcrEngine
from agents.visual_analyst.plugins import run_visual_plugins
from agents.visual_analyst.vlm_client import VlmProvider, evaluate_vlm_keyframes
from core.config import AppConfig
from preprocessing.pipeline import ingest_media
from schemas.phase1 import MediaAssetManifest
from schemas.phase4 import VisualIntelligenceManifest

logger = logging.getLogger("ave.visual.pipeline")


def visual_intelligence_cache_path(media_cache_dir: Path) -> Path:
    return media_cache_dir / "visual_intelligence_manifest.json"


def load_cached_visual_intelligence(
    media_cache_dir: Path,
    expected_media_id: str,
    expected_sample_fps: float,
    expected_plugins: list[str],
    expected_ocr_enabled: bool,
) -> VisualIntelligenceManifest | None:
    path = visual_intelligence_cache_path(media_cache_dir)
    if not path.is_file():
        return None
    try:
        manifest = VisualIntelligenceManifest.model_validate_json(path.read_text(encoding="utf-8"))
    except Exception:
        return None

    if (
        manifest.media_id != expected_media_id
        or abs(manifest.sample_fps - expected_sample_fps) > 1e-6
        or sorted(manifest.enabled_plugins) != sorted(expected_plugins)
        or manifest.ocr_enabled != expected_ocr_enabled
    ):
        return None
    return manifest.model_copy(update={"cache_hit": True})


def save_visual_intelligence_manifest(manifest: VisualIntelligenceManifest) -> Path:
    cache_dir = Path(manifest.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = visual_intelligence_cache_path(cache_dir)
    out.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return out


def analyze_visual_intelligence(
    source_path: Path,
    config: AppConfig,
    project_root: Path,
    media_manifest: MediaAssetManifest | None = None,
    sample_fps: float | None = None,
    plugins: list[str] | None = None,
    ocr_enabled: bool | None = None,
    extract_keyframes: bool | None = None,
    vlm_provider: VlmProvider | None = None,
    force: bool = False,
) -> VisualIntelligenceManifest:
    """Run coarse-to-fine Phase 4 visual, HUD, selective OCR, and plugin analysis."""
    manifest_p1 = media_manifest or ingest_media(
        source_path=source_path,
        config=config,
        project_root=project_root,
        force=False,
    )
    media_cache_dir = Path(manifest_p1.cache_dir)

    # Auto-scale visual sampling & OCR budget for long VODs (>15 min) so 45-120 min runs stay fast and catch boss banners
    dur_sec = manifest_p1.duration_seconds
    auto_fps = config.visual_analysis.sample_fps
    auto_ocr_max = config.visual_analysis.ocr_max_frames
    if sample_fps is None and dur_sec > 900.0:
        auto_fps = min(auto_fps, 1.0)
    if dur_sec > 900.0:
        auto_ocr_max = max(auto_ocr_max, min(80, int(dur_sec // 30.0)))

    eff_cfg = config.visual_analysis.model_copy(
        update={
            "sample_fps": sample_fps if sample_fps is not None else auto_fps,
            "ocr_max_frames": auto_ocr_max,
            "enabled_plugins": plugins if plugins is not None else list(config.visual_analysis.enabled_plugins),
            "ocr_enabled": ocr_enabled if ocr_enabled is not None else config.visual_analysis.ocr_enabled,
            "extract_keyframes": (
                extract_keyframes
                if extract_keyframes is not None
                else config.visual_analysis.extract_keyframes
            ),
        }
    )

    if not force:
        cached = load_cached_visual_intelligence(
            media_cache_dir=media_cache_dir,
            expected_media_id=manifest_p1.media_id,
            expected_sample_fps=eff_cfg.sample_fps,
            expected_plugins=eff_cfg.enabled_plugins,
            expected_ocr_enabled=eff_cfg.ocr_enabled,
        )
        if cached is not None:
            logger.info("Visual intelligence cache hit for media_id=%s", cached.media_id)
            return cached

    warnings: list[str] = []
    ocr_engine = (
        SelectiveOcrEngine(min_confidence=eff_cfg.ocr_min_confidence)
        if eff_cfg.ocr_enabled
        else None
    )
    ocr_cb = ocr_engine.extract_from_frame if ocr_engine is not None else None
    kf_dir = (media_cache_dir / "keyframes") if eff_cfg.extract_keyframes else None

    t0 = time.perf_counter()
    logger.info(
        "Running Phase 4 visual analysis (fps=%.2f, ocr=%s, plugins=%s)...",
        eff_cfg.sample_fps,
        eff_cfg.ocr_enabled,
        eff_cfg.enabled_plugins,
    )
    ffmpeg_exe = config.ffmpeg.resolved_paths().get("ffmpeg_executable")
    timeline, ocr_detections, keyframes = sample_and_analyze_video(
        video_path=Path(manifest_p1.working_video_path),
        cfg=eff_cfg,
        source_fps=manifest_p1.video_stream.nominal_fps,
        duration_seconds=manifest_p1.duration_seconds,
        ffmpeg_exe=ffmpeg_exe,
        ocr_callback=ocr_cb,
        keyframe_dir=kf_dir,
    )
    if ocr_engine and ocr_engine.warning:
        warnings.append(ocr_engine.warning)

    events = run_visual_plugins(
        plugin_names=eff_cfg.enabled_plugins,
        timeline=timeline,
        ocr_detections=ocr_detections,
        cfg=eff_cfg,
    )
    vlm_summary = evaluate_vlm_keyframes(
        keyframes=keyframes,
        data_egress_mode=config.privacy.data_egress_mode,
        provider=vlm_provider,
    )
    elapsed = round(time.perf_counter() - t0, 3)

    manifest = VisualIntelligenceManifest(
        media_id=manifest_p1.media_id,
        created_at=datetime.now(timezone.utc).isoformat(),
        source_path=manifest_p1.source_path,
        working_video_path=manifest_p1.working_video_path,
        sample_fps=eff_cfg.sample_fps,
        analysis_resolution=[eff_cfg.analysis_width, eff_cfg.analysis_height],
        enabled_plugins=eff_cfg.enabled_plugins,
        ocr_enabled=eff_cfg.ocr_enabled,
        sampled_frames=len(timeline),
        scene_cut_count=sum(1 for p in timeline if p.is_scene_cut),
        timeline=timeline,
        events=events,
        ocr_detections=ocr_detections,
        keyframes=keyframes,
        vlm_summary=vlm_summary,
        total_events=len(events),
        elapsed_seconds=elapsed,
        cache_dir=str(media_cache_dir.resolve()),
        cache_hit=False,
        warnings=warnings,
    )
    save_visual_intelligence_manifest(manifest)
    logger.info(
        "Phase 4 visual intelligence cached: %s (%d events, %d OCR hits)",
        visual_intelligence_cache_path(media_cache_dir),
        len(events),
        len(ocr_detections),
    )
    return manifest
