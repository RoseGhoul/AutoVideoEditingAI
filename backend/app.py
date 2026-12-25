"""FastAPI backend for Auto Video Editing AI Studio (Phase 13)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from agents.creative_editor.presets import CREATIVE_PRESETS, default_creative_preset_for_profile
from agents.subtitle_designer.styles import SUBTITLE_STYLES
from core.config import AppConfig, get_project_root, load_config
from core.edit_planner import run_rough_cut_pipeline
from core.orchestrator import (
    PipelineOrchestrator,
    ProjectStore,
    apply_manual_override,
    load_project_artifacts,
)
from core.profile_loader import list_available_profiles
from core.resource_manager import query_nvidia_gpu
from integrations.ffmpeg.preview_render import render_edited_preview_mp4
from integrations.llm.providers import probe_ollama
from learning.pipeline import train_and_evaluate_personal_profile
from learning.profile_manager import list_personal_profiles
from schemas.phase13 import (
    ApplyOverrideRequest,
    CreateProjectRequest,
    ExportActionRequest,
    ProjectRecord,
    RunJobRequest,
    SystemCapabilitiesResponse,
    UpdateProjectConfigRequest,
)

logger = logging.getLogger("ave.backend")

_VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".ts"}


def create_app(
    project_root: Path | None = None,
    config: AppConfig | None = None,
    orchestrator: PipelineOrchestrator | None = None,
) -> FastAPI:
    """Create a configured FastAPI Studio application (injectable orchestrator for fast API tests)."""
    root = (project_root or get_project_root()).resolve()
    cfg = config or load_config(project_root=root)
    orch = orchestrator or PipelineOrchestrator(
        project_root=root,
        config=cfg,
        store=ProjectStore(root / "workspace" / "cache" / "projects.sqlite3"),
    )
    orch.recover_stale_jobs()
    frontend_dir = root / "frontend"

    app = FastAPI(
        title="Auto Video Editing AI — Studio",
        version="1.0.0",
        description="Local-first multimodal AI video editor with DaVinci Resolve Studio integration.",
    )
    app.state.project_root = root
    app.state.config = cfg
    app.state.orchestrator = orch

    if frontend_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def serve_index() -> HTMLResponse:
        idx = frontend_dir / "index.html"
        if not idx.is_file():
            return HTMLResponse("<h1>Auto Video Editing AI Studio</h1><p>Frontend not found.</p>")
        return HTMLResponse(idx.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "version": "1.0.0", "project_count": len(orch.store.list_all())}

    @app.get("/api/capabilities", response_model=SystemCapabilitiesResponse)
    def capabilities() -> SystemCapabilitiesResponse:
        gpu = query_nvidia_gpu()
        ollama_status = probe_ollama(cfg.story_director.ollama_base_url, timeout_seconds=1.2)
        browse_candidates = [
            Path(r"C:\Users\Harsh\OneDrive\Videos\Testing\Raw"),
            Path(r"D:\YT Vods"),
            root / "workspace",
        ]
        existing_dirs = [str(p) for p in browse_candidates if p.is_dir()]
        personal_profs = list_personal_profiles(root)
        if "default" not in personal_profs:
            personal_profs = ["default"] + personal_profs
        return SystemCapabilitiesResponse(
            project_root=str(root),
            profiles=list_available_profiles(root),
            subtitle_styles=sorted(SUBTITLE_STYLES.keys()),
            creative_presets=sorted(CREATIVE_PRESETS.keys()),
            personal_profiles=personal_profs,
            llm_providers=["offline", "ollama", "gemini", "openai", "anthropic"],
            ollama_available=bool(getattr(ollama_status, "reachable", False)),
            ollama_models=list(getattr(ollama_status, "models", [])),
            gpu_name=gpu.name if gpu else None,
            default_browse_dirs=existing_dirs,
        )

    @app.get("/api/browse")
    def browse_files(path: str = Query(default="")) -> dict[str, Any]:
        target = Path(path).expanduser() if path.strip() else root
        if not target.is_dir():
            raise HTTPException(status_code=404, detail=f"Directory not found: {target}")
        dirs: list[dict[str, str]] = []
        videos: list[dict[str, Any]] = []
        try:
            for entry in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
                if entry.name.startswith("."):
                    continue
                if entry.is_dir():
                    dirs.append({"name": entry.name, "path": str(entry)})
                elif entry.is_file() and entry.suffix.lower() in _VIDEO_EXTENSIONS:
                    size_mb = round(entry.stat().st_size / (1024 * 1024), 1)
                    videos.append({"name": entry.name, "path": str(entry), "size_mb": size_mb})
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        parent = str(target.parent) if target.parent != target else None
        return {"current_dir": str(target), "parent_dir": parent, "directories": dirs[:80], "videos": videos[:120]}

    # ------------------------------------------------------------------
    # Project Management CRUD
    # ------------------------------------------------------------------
    @app.get("/api/projects", response_model=list[ProjectRecord])
    def list_projects() -> list[ProjectRecord]:
        return orch.store.list_all()

    @app.post("/api/projects", response_model=ProjectRecord, status_code=201)
    def create_project(req: CreateProjectRequest) -> ProjectRecord:
        return orch.store.create(name=req.name, config=req.config)

    @app.get("/api/projects/{project_id}", response_model=ProjectRecord)
    def get_project(project_id: str) -> ProjectRecord:
        proj = orch.store.get(project_id)
        if proj is None:
            raise HTTPException(status_code=404, detail=f"Project not found: {project_id}")
        return proj

    @app.patch("/api/projects/{project_id}", response_model=ProjectRecord)
    def update_project(project_id: str, req: UpdateProjectConfigRequest) -> ProjectRecord:
        proj = orch.store.get(project_id)
        if proj is None:
            raise HTTPException(status_code=404, detail=f"Project not found: {project_id}")
        if orch.is_running(project_id):
            raise HTTPException(status_code=409, detail="Cannot edit config while pipeline is running.")
        updates: dict[str, Any] = {}
        if req.name is not None:
            updates["name"] = req.name.strip() or proj.name
        if req.config is not None:
            updates["config"] = req.config
        return orch.store.save(proj.model_copy(update=updates))

    @app.delete("/api/projects/{project_id}")
    def delete_project(project_id: str) -> dict[str, Any]:
        if orch.is_running(project_id):
            orch.cancel_job(project_id)
        deleted = orch.store.delete(project_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Project not found: {project_id}")
        return {"deleted": True, "project_id": project_id}

    # ------------------------------------------------------------------
    # Checkpointed Pipeline Execution, Cancellation & Recovery
    # ------------------------------------------------------------------
    @app.post("/api/projects/{project_id}/run", response_model=ProjectRecord)
    def run_project(project_id: str, req: RunJobRequest) -> ProjectRecord:
        try:
            return orch.start_job(
                project_id,
                resume_from_checkpoint=req.resume_from_checkpoint,
                force=req.force,
                synchronous=False,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/cancel", response_model=ProjectRecord)
    def cancel_project(project_id: str) -> ProjectRecord:
        try:
            return orch.cancel_job(project_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # ------------------------------------------------------------------
    # Artifacts Inspection (Highlights, Clips, SFX, Creative FX, QA & Reviews)
    # ------------------------------------------------------------------
    @app.get("/api/projects/{project_id}/artifacts")
    def get_project_artifacts(project_id: str) -> dict[str, Any]:
        proj = orch.store.get(project_id)
        if proj is None:
            raise HTTPException(status_code=404, detail=f"Project not found: {project_id}")
        arts = load_project_artifacts(proj)
        fusion = arts["fusion"]
        edm = arts["edm"]
        sub = arts["subtitles"]
        sfx = arts["sfx"]
        cr = arts["creative"]
        qa = arts["qa"]

        return {
            "project_id": project_id,
            "candidates": [c.model_dump() for c in fusion.candidates[:40]] if fusion else [],
            "clips": [c.model_dump() for c in edm.clips] if edm else [],
            "total_output_seconds": edm.total_output_seconds if edm else 0.0,
            "source_duration_seconds": edm.source_duration_seconds if edm else proj.results.source_duration_seconds,
            "subtitles_preview": [c.model_dump() for c in sub.cues[:40]] if sub else [],
            "sfx_decisions": [d.model_dump() for d in sfx.decisions if d.action == "place"] if sfx else [],
            "visual_effects": [fx.model_dump() for fx in cr.visual_effects] if cr else [],
            "audio_mix": cr.audio_mix.model_dump() if cr else None,
            "qa_summary": {
                "passed": qa.passed,
                "initial_score": qa.initial_quality_score,
                "final_score": qa.final_quality_score,
                "iterations_run": qa.iterations_run,
                "corrective_actions": [a.model_dump() for a in qa.corrective_actions],
                "remaining_findings": [f.model_dump() for f in qa.remaining_findings],
                "human_review_items": [r.model_dump() for r in qa.human_review_items],
            }
            if qa
            else None,
            "overrides": [o.model_dump() for o in proj.overrides],
        }

    # ------------------------------------------------------------------
    # Manual Overrides & Phase 12 Personalization Feedback Loop
    # ------------------------------------------------------------------
    @app.post("/api/projects/{project_id}/overrides")
    def post_override(project_id: str, req: ApplyOverrideRequest) -> dict[str, Any]:
        try:
            updated_proj, ov = apply_manual_override(root, orch.store, project_id, req)
            return {"project": updated_proj.model_dump(), "override": ov.model_dump()}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/personalization/{profile_id}")
    def get_personalization(profile_id: str) -> dict[str, Any]:
        report = train_and_evaluate_personal_profile(
            project_root=root,
            user_profile_id=profile_id,
            min_model_samples=20,
        )
        return report.model_dump()

    # ------------------------------------------------------------------
    # Preview MP4 Rendering & DaVinci Resolve Export
    # ------------------------------------------------------------------
    @app.post("/api/projects/{project_id}/export/preview")
    def render_project_preview(project_id: str) -> dict[str, Any]:
        proj = orch.store.get(project_id)
        if proj is None:
            raise HTTPException(status_code=404, detail=f"Project not found: {project_id}")
        arts = load_project_artifacts(proj)
        edm = arts["edm"]
        if edm is None:
            raise HTTPException(status_code=400, detail="Run the pipeline first to generate an Edit Decision Manifest.")
        out_dir = root / "workspace" / "exports"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_mp4 = out_dir / f"studio_preview_{proj.project_id}.mp4"
        sub = arts["subtitles"]
        sfx_man = arts["sfx"]
        sfx_placed = [d for d in sfx_man.decisions if d.action == "place"] if sfx_man else None
        ffmpeg_exe = cfg.ffmpeg.resolved_paths().get("ffmpeg_executable")
        if ffmpeg_exe is None:
            raise HTTPException(status_code=500, detail="FFmpeg executable not found on system PATH.")
        rendered = render_edited_preview_mp4(
            edm=edm,
            output_mp4=out_mp4,
            ffmpeg_exe=ffmpeg_exe,
            sfx_placements=sfx_placed,
            ass_subtitle_path=Path(sub.ass_path) if (sub and sub.ass_path and Path(sub.ass_path).is_file()) else None,
            creative_manifest=arts["creative"],
        )
        updated = orch.store.save(
            proj.model_copy(update={"results": proj.results.model_copy(update={"preview_mp4_path": str(rendered)})})
        )
        return {
            "preview_mp4_path": str(rendered),
            "stream_url": f"/api/projects/{project_id}/preview.mp4",
            "project": updated.model_dump(),
        }

    @app.get("/api/projects/{project_id}/preview.mp4")
    def stream_preview(project_id: str) -> FileResponse:
        proj = orch.store.get(project_id)
        if proj is None or not proj.results.preview_mp4_path:
            raise HTTPException(status_code=404, detail="No preview MP4 rendered yet for this project.")
        mp4 = Path(proj.results.preview_mp4_path)
        if not mp4.is_file():
            raise HTTPException(status_code=404, detail=f"Preview file missing on disk: {mp4}")
        return FileResponse(str(mp4), media_type="video/mp4", filename=mp4.name)

    @app.post("/api/projects/{project_id}/export/resolve")
    def export_to_resolve(project_id: str, req: ExportActionRequest) -> dict[str, Any]:
        proj = orch.store.get(project_id)
        if proj is None:
            raise HTTPException(status_code=404, detail=f"Project not found: {project_id}")
        video_path = Path(proj.config.source_video_path)
        if not video_path.is_file():
            raise HTTPException(status_code=400, detail=f"Source video not found: {video_path}")
        try:
            _, report = run_rough_cut_pipeline(
                source_path=video_path,
                config=cfg,
                project_root=root,
                profile_name=proj.config.profile_name,
                target_duration_seconds=proj.config.target_duration_seconds,
                user_instruction=proj.config.user_instruction,
                provider_override=proj.config.director_provider,
                dry_run=False,
                project_name=req.project_name or f"AVE_{proj.name[:24]}",
                timeline_name=req.timeline_name or f"AVE_Studio_{proj.config.profile_name}",
                ocr_enabled=False if not proj.config.ocr_enabled else None,
                track_role_overrides=proj.config.track_role_overrides or None,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"DaVinci Resolve export failed: {exc}") from exc

        if not report.success:
            raise HTTPException(status_code=502, detail=report.error or "DaVinci Resolve export failed (ensure Resolve Studio is open).")

        updated = orch.store.save(
            proj.model_copy(
                update={
                    "results": proj.results.model_copy(
                        update={
                            "last_resolve_project": report.project_name,
                            "last_resolve_timeline": report.timeline_name,
                        }
                    )
                }
            )
        )
        return {
            "success": True,
            "project_name": report.project_name,
            "timeline_name": report.timeline_name,
            "project": updated.model_dump(),
        }

    return app
