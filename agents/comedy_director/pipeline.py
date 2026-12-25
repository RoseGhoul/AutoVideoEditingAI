"""End-to-end Phase 9 Meme & Sound-Effect Intelligence pipeline with caching and Resolve placement."""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path

from agents.audio_analyst.pipeline import analyze_audio_intelligence
from agents.comedy_director.director import extract_comedic_beats, plan_creative_placements
from agents.subtitle_verifier.pipeline import verify_transcript_pipeline
from agents.transcript_analyst.pipeline import transcribe_media
from agents.visual_analyst.pipeline import analyze_visual_intelligence
from core.asset_library import AssetLibrary
from core.config import AppConfig
from core.edit_planner import run_rough_cut_pipeline
from core.profile_loader import load_editing_profile
from integrations.davinci.bridge import ResolveBridgeClient
from schemas.phase7 import EditDecisionManifest
from schemas.phase8 import VerifiedTranscriptReport
from schemas.phase9 import CreativePlacementManifest, ResolveCreativeImportResult

logger = logging.getLogger("ave.comedy.pipeline")


def creative_cache_path(media_cache_dir: Path, profile_name: str) -> Path:
    safe_p = re.sub(r"[^a-zA-Z0-9_-]+", "_", profile_name.strip().lower())
    return media_cache_dir / f"creative_placements_{safe_p}.json"


def sync_project_asset_library(config: AppConfig, project_root: Path) -> AssetLibrary:
    """Initialize SQLite AssetLibrary and index all configured SFX, meme, and music directories."""
    db_path = config.workspace.cache_dir(project_root) / config.assets.sqlite_db_filename
    library = AssetLibrary(db_path)
    sfx_dirs = config.assets.resolve_dirs(config.assets.sfx_dirs, project_root)
    meme_dirs = config.assets.resolve_dirs(config.assets.meme_dirs, project_root)
    music_dirs = config.assets.resolve_dirs(config.assets.music_dirs, project_root)
    indexed = library.sync_directories(sfx_dirs=sfx_dirs, meme_dirs=meme_dirs, music_dirs=music_dirs)
    logger.info("Asset library synced: %d asset(s) indexed in %s", indexed, db_path)
    return library


def run_creative_sfx_pipeline(
    source_path: Path,
    config: AppConfig,
    project_root: Path,
    profile_name: str = "gameplay",
    edm_override: EditDecisionManifest | None = None,
    verified_report_override: VerifiedTranscriptReport | None = None,
    target_duration_seconds: float | None = None,
    youtube_safe_only: bool | None = None,
    apply_to_resolve: bool = False,
    resolve_project_name: str | None = None,
    resolve_timeline_name: str | None = None,
    ocr_enabled: bool | None = None,
    track_role_overrides: dict[int, str] | None = None,
    force: bool = False,
) -> CreativePlacementManifest:
    """Plan context-aware SFX & meme placements on a rough-cut timeline and optionally place them in Resolve."""
    t0 = time.perf_counter()
    profile = load_editing_profile(profile_name, project_root)
    library = sync_project_asset_library(config, project_root)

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

    eff_yt_safe = (
        profile.creative_taste.youtube_safe_only
        if youtube_safe_only is None
        else youtube_safe_only
    )
    media_cache_dir = Path(edm.cache_dir)
    cache_file = creative_cache_path(media_cache_dir, profile.name)

    if not force and not apply_to_resolve and cache_file.is_file():
        try:
            cached = CreativePlacementManifest.model_validate_json(cache_file.read_text(encoding="utf-8"))
            if (
                cached.media_id == edm.media_id
                and cached.youtube_safe_only == eff_yt_safe
                and abs(cached.edited_duration_seconds - edm.total_output_seconds) <= 0.1
            ):
                logger.info("Phase 9 creative placement cache hit for media_id=%s", cached.media_id)
                return cached.model_copy(update={"cache_hit": True})
        except Exception:
            pass

    # Load cached multimodal perception manifests (Phases 2, 3, 4)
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

    # Run/load Subtitle Verifier Agent so SFX placement uses verified game & dialogue context
    verified_report = verified_report_override or verify_transcript_pipeline(
        source_path=source_path,
        config=config,
        project_root=project_root,
        transcript_override=transcript,
        audio_override=audio,
        visual_override=visual,
        ocr_enabled=ocr_enabled,
        track_role_overrides=track_role_overrides,
        force=force,
    )

    beats = extract_comedic_beats(
        edm=edm,
        profile=profile,
        transcript=transcript,
        audio=audio,
        visual=visual,
        verified_report=verified_report,
    )
    manifest = plan_creative_placements(
        beats=beats,
        library=library,
        edm=edm,
        profile=profile,
        youtube_safe_only=eff_yt_safe,
        elapsed_seconds=time.perf_counter() - t0,
    )

    resolve_res: ResolveCreativeImportResult | None = None
    if apply_to_resolve:
        active_placements = [d for d in manifest.decisions if d.action == "place" and d.asset_file_path]
        client = ResolveBridgeClient(config, project_root)
        resolve_res = client.attach_creative_assets(
            placements=active_placements,
            expected_project_name=resolve_project_name,
            expected_timeline_name=resolve_timeline_name,
        )
        manifest = manifest.model_copy(
            update={
                "resolve_import": resolve_res,
                "warnings": [*manifest.warnings, *resolve_res.warnings],
                "elapsed_seconds": round(time.perf_counter() - t0, 3),
            }
        )

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    logger.info(
        "Phase 9 complete: beats=%d placed_sfx=%d placed_memes=%d skipped=%d",
        manifest.candidate_beats_evaluated,
        manifest.placed_sfx_count,
        manifest.placed_meme_count,
        manifest.skipped_beat_count,
    )
    return manifest
