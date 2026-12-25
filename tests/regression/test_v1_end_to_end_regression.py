"""V1.0 Complete Cross-Phase Regression Suite (Phases 0–14 Invariants)."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agents.creative_editor.presets import CREATIVE_PRESETS
from agents.subtitle_designer.styles import SUBTITLE_STYLES
from backend.app import create_app
from core.config import get_project_root, load_config
from core.orchestrator import PipelineOrchestrator, ProjectStore
from core.profile_loader import list_available_profiles, load_editing_profile
from main import build_parser


@pytest.mark.unit
def test_v1_cli_registers_all_phase_0_to_14_subcommands() -> None:
    parser = build_parser()
    # Extract registered subcommand names from argparse
    sub_actions = [a for a in parser._actions if hasattr(a, "choices") and isinstance(a.choices, dict)]
    assert sub_actions, "No CLI subcommands found"
    cmds = set(sub_actions[0].choices.keys())
    expected = {
        "check-env",
        "phase0-demo",
        "ingest",
        "transcribe",
        "benchmark-whisper",
        "analyze-audio",
        "analyze-visual",
        "fuse",
        "direct",
        "rough-cut",
        "subtitles",
        "verify-subtitles",
        "index-assets",
        "add-sfx",
        "polish",
        "audit",
        "feedback",
        "personalize",
        "serve",
        "benchmark",
        "cache-prune",
    }
    missing = expected - cmds
    assert not missing, f"Missing V1.0 CLI commands: {missing}"


@pytest.mark.unit
def test_v1_all_profiles_presets_styles_and_studio_health(tmp_path: Path) -> None:
    root = get_project_root()
    cfg = load_config(project_root=root)

    profiles = list_available_profiles(root)
    assert {"gameplay", "tutorial", "commentary", "shorts"}.issubset(set(profiles))
    for pname in profiles:
        p = load_editing_profile(pname, root)
        assert p.name == pname

    assert len(CREATIVE_PRESETS) >= 5
    assert len(SUBTITLE_STYLES) >= 4

    orch = PipelineOrchestrator(
        project_root=root,
        config=cfg,
        store=ProjectStore(tmp_path / "reg_projects.sqlite3"),
    )
    app = create_app(project_root=root, config=cfg, orchestrator=orch)
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["version"] == "1.0.0"
        home = client.get("/")
        assert home.status_code == 200
        assert "Auto Video Editing AI" in home.text
