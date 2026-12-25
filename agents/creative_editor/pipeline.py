"""End-to-end Phase 10 Creative Editing & Audio Mixing pipeline (Milestone V0.5)."""

from __future__ import annotations

import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from agents.audio_analyst.pipeline import analyze_audio_intelligence
from agents.comedy_director.pipeline import run_creative_sfx_pipeline
from agents.creative_editor.audio_mixer import plan_audio_mix, render_mastered_audio_stems
from agents.creative_editor.fusion_templates import export_all_creative_fusion_templates
from agents.creative_editor.planner import (
    extract_freeze_frame_stills,
    plan_transitions,
    plan_visual_effects,
)
from agents.creative_editor.presets import (
    default_creative_preset_for_profile,
    get_creative_preset,
)
from agents.subtitle_designer.pipeline import generate_subtitles
from agents.subtitle_verifier.pipeline import verify_transcript_pipeline
from agents.transcript_analyst.pipeline import transcribe_media
from agents.visual_analyst.pipeline import analyze_visual_intelligence
from core.config import AppConfig
from core.edit_planner import run_rough_cut_pipeline
from core.profile_loader import load_editing_profile
from integrations.davinci.bridge import ResolveBridgeClient
from integrations.ffmpeg.preview_render import render_edited_preview_mp4
from preprocessing.pipeline import ingest_media
from schemas.phase7 import EditDecisionManifest
from schemas.phase8 import SubtitleManifest, VerifiedTranscriptReport
from schemas.phase9 import CreativePlacementManifest
from schemas.phase10 import CreativeEditManifest, ResolveCreativeEditResult

logger = logging.getLogger("ave.creative.pipeline")


def creative_edit_cache_path(media_cache_dir: Path, profile_name: str, preset_name: str) -> Path:
    safe_p = re.sub(r"[^a-zA-Z0-9_-]+", "_", profile_name.strip().lower())
    safe_pr = re.sub(r"[^a-zA-Z0-9_-]+", "_", preset_name.strip().lower())
    return media_cache_dir / f"creative_edit_{safe_p}_{safe_pr}.json"


def run_creative_edit_pipeline(
    source_path: Path,
    config: AppConfig,
    project_root: Path,
    profile_name: str = "gameplay",
    preset_name: str | None = None,
    intensity_override: float | None = None,
    music_asset_path: Path | None = None,
    edm_override: EditDecisionManifest | None = None,
    verified_report_override: VerifiedTranscriptReport | None = None,
    subtitle_manifest_override: SubtitleManifest | None = None,
    sfx_manifest_override: CreativePlacementManifest | None = None,
    target_duration_seconds: float | None = None,
    render_stems: bool = False,
    apply_to_resolve: bool = False,
    resolve_project_name: str | None = None,
    resolve_timeline_name: str | None = None,
    render_preview_mp4: Path | None = None,
    ocr_enabled: bool | None = None,
    track_role_overrides: dict[int, str] | None = None,
    force: bool = False,
) -> CreativeEditManifest:
    """Plan and execute Phase 10 Creative Editing (zooms, freeze frames, transitions, Fusion macros) & Audio Mixing."""
    t0 = time.perf_counter()
    profile = load_editing_profile(profile_name, project_root)
    eff_preset_name = preset_name or default_creative_preset_for_profile(profile.name)
    preset = get_creative_preset(eff_preset_name, intensity_override=intensity_override)
    warnings: list[str] = []

    # 1. Obtain Phase 1 media manifest & Phase 7 EDM
    media_manifest = ingest_media(
        source_path=source_path,
        config=config,
        project_root=project_root,
        track_role_overrides=track_role_overrides,
        force=False,
    )
    edm = edm_override
    if edm is None:
        edm, _ = run_rough_cut_pipeline(
            source_path=source_path,
            config=config,
            project_root=project_root,
            profile_name=profile.name,
            target_duration_seconds=target_duration_seconds,
            dry_run=True,
            ocr_enabled=ocr_enabled,
            track_role_overrides=track_role_overrides,
        )

    media_cache_dir = Path(edm.cache_dir)
    cache_file = creative_edit_cache_path(media_cache_dir, profile.name, preset.name)

    if (
        not force
        and not apply_to_resolve
        and render_preview_mp4 is None
        and not render_stems
        and cache_file.is_file()
    ):
        try:
            cached = CreativeEditManifest.model_validate_json(cache_file.read_text(encoding="utf-8"))
            if (
                cached.media_id == edm.media_id
                and abs(cached.intensity_scale - preset.intensity_scale) <= 0.01
                and abs(cached.edited_duration_seconds - edm.total_output_seconds) <= 0.1
            ):
                logger.info("Phase 10 creative edit cache hit for media_id=%s", cached.media_id)
                return cached.model_copy(update={"cache_hit": True})
        except Exception:
            pass

    # 2. Load cached multimodal perception + verified context + Phase 9 SFX
    transcript = transcribe_media(
        source_path=source_path,
        config=config,
        project_root=project_root,
        track_role_overrides=track_role_overrides,
        force=False,
    )
    audio = analyze_audio_intelligence(
        source_path=source_path,
        config=config,
        project_root=project_root,
        track_role_overrides=track_role_overrides,
        force=False,
    )
    visual = analyze_visual_intelligence(
        source_path=source_path,
        config=config,
        project_root=project_root,
        plugins=profile.visual_plugins,
        ocr_enabled=ocr_enabled,
        force=False,
    )
    verified = verified_report_override or verify_transcript_pipeline(
        source_path=source_path,
        config=config,
        project_root=project_root,
        transcript_override=transcript,
        audio_override=audio,
        visual_override=visual,
        ocr_enabled=ocr_enabled,
        track_role_overrides=track_role_overrides,
        force=False,
    )
    sfx_manifest = sfx_manifest_override
    if sfx_manifest is None:
        sfx_manifest = run_creative_sfx_pipeline(
            source_path=source_path,
            config=config,
            project_root=project_root,
            profile_name=profile.name,
            edm_override=edm,
            verified_report_override=verified,
            ocr_enabled=ocr_enabled,
            track_role_overrides=track_role_overrides,
            force=False,
        )

    # 3. Export reusable DaVinci Resolve Fusion .setting templates
    fusion_templates = export_all_creative_fusion_templates(
        project_root / "assets" / "fusion_templates",
        zoom_factor=preset.max_zoom_factor,
    )

    # 4. Plan visual effects (zooms, freeze frames, Shorts reframe) & contextual transitions
    visual_effects = plan_visual_effects(
        edm=edm,
        profile=profile,
        preset=preset,
        verified_report=verified,
        audio=audio,
        visual=visual,
        sfx_manifest=sfx_manifest,
        fusion_templates=fusion_templates,
    )
    transitions = plan_transitions(edm=edm, preset=preset)

    ffmpeg_exe = config.ffmpeg.resolved_paths().get("ffmpeg_executable")
    if ffmpeg_exe and any(fx.effect_type == "freeze_frame" for fx in visual_effects):
        visual_effects = extract_freeze_frame_stills(
            edm=edm,
            effects=visual_effects,
            ffmpeg_exe=ffmpeg_exe,
            stills_dir=media_cache_dir / "creative_stills",
        )

    # 5. Measure track loudness and build Phase 10 Audio Mix Plan
    audio_mix = plan_audio_mix(
        edm=edm,
        preset=preset,
        media_manifest=media_manifest,
        transcript=transcript,
        sfx_manifest=sfx_manifest,
        music_asset_path=music_asset_path,
    )

    if (render_stems or apply_to_resolve) and ffmpeg_exe:
        stems = render_mastered_audio_stems(
            edm=edm,
            audio_mix=audio_mix,
            ffmpeg_exe=ffmpeg_exe,
            stems_dir=media_cache_dir / "audio_mix",
        )
        audio_mix = audio_mix.model_copy(update={"processed_stems": stems})

    manifest = CreativeEditManifest(
        created_at=datetime.now(timezone.utc).isoformat(),
        media_id=edm.media_id,
        source_path=edm.source_path,
        profile_name=profile.name,
        preset_name=preset.name,
        intensity_scale=preset.intensity_scale,
        edited_duration_seconds=edm.total_output_seconds,
        visual_effects=visual_effects,
        transitions=transitions,
        audio_mix=audio_mix,
        fusion_templates=fusion_templates,
        elapsed_seconds=round(time.perf_counter() - t0, 3),
        cache_dir=str(media_cache_dir),
        cache_hit=False,
        warnings=warnings,
    )

    # 6. Optional live DaVinci Resolve Studio creative execution
    resolve_res: ResolveCreativeEditResult | None = None
    if apply_to_resolve:
        client = ResolveBridgeClient(config, project_root)
        resolve_res = client.apply_creative_edits(
            creative_manifest=manifest,
            expected_project_name=resolve_project_name,
            expected_timeline_name=resolve_timeline_name,
        )
        warnings.extend(resolve_res.warnings)
        manifest = manifest.model_copy(
            update={
                "resolve_result": resolve_res,
                "warnings": warnings,
                "elapsed_seconds": round(time.perf_counter() - t0, 3),
            }
        )

    # 7. Optional full polished FFmpeg preview MP4 render (cuts + zooms + freeze + dips + subtitles + SFX + mastered audio!)
    if render_preview_mp4 is not None and ffmpeg_exe:
        sub_manifest = subtitle_manifest_override
        if sub_manifest is None:
            sub_manifest = generate_subtitles(
                source_path=source_path,
                config=config,
                project_root=project_root,
                profile_name=profile.name,
                verified_report_override=verified,
                edm_override=edm,
                ocr_enabled=ocr_enabled,
                track_role_overrides=track_role_overrides,
                force=False,
            )
        rendered = render_edited_preview_mp4(
            edm=edm,
            output_mp4=render_preview_mp4,
            ffmpeg_exe=ffmpeg_exe,
            sfx_placements=sfx_manifest.decisions if sfx_manifest else None,
            ass_subtitle_path=Path(sub_manifest.ass_path) if (sub_manifest and sub_manifest.ass_path) else None,
            creative_manifest=manifest,
            sfx_volume=1.0,
            use_nvenc=True,
        )
        manifest = manifest.model_copy(
            update={
                "preview_mp4_path": str(rendered.resolve()),
                "elapsed_seconds": round(time.perf_counter() - t0, 3),
            }
        )

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    logger.info(
        "Phase 10 complete: preset=%s (scale=%.2f) | vfx=%d | transitions=%d | voice=%+.1fdB game=%+.1fdB",
        preset.name,
        preset.intensity_scale,
        len(visual_effects),
        len([tr for tr in transitions if tr.transition_type != "hard_cut"]),
        audio_mix.voice_gain_db,
        audio_mix.game_gain_db,
    )
    return manifest
