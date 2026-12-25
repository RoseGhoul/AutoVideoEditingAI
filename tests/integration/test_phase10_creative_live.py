"""Integration test for Phase 10 Creative Editing & Audio Mixing on real cached Tricephalos VOD."""

from __future__ import annotations

from pathlib import Path

import pytest

from agents.creative_editor.pipeline import run_creative_edit_pipeline
from core.config import get_project_root, load_config

TRICEPHALOS_RAW = Path(r"C:\Users\Harsh\OneDrive\Videos\Testing\Raw\Tricephalos_base version.mp4")


@pytest.mark.integration
def test_phase10_creative_edit_and_audio_mix_on_real_video() -> None:
    if not TRICEPHALOS_RAW.is_file():
        pytest.skip(f"Sample VOD not present: {TRICEPHALOS_RAW}")

    root = get_project_root()
    config = load_config(project_root=root)

    manifest = run_creative_edit_pipeline(
        source_path=TRICEPHALOS_RAW,
        config=config,
        project_root=root,
        profile_name="gameplay",
        preset_name="balanced",
        target_duration_seconds=600.0,
        track_role_overrides={1: "game_audio", 2: "mic"},
        apply_to_resolve=False,
        force=True,
    )

    assert manifest.preset_name == "balanced"
    assert len(manifest.fusion_templates) == 3
    assert all(Path(p).is_file() for p in manifest.fusion_templates.values())
    assert len(manifest.audio_mix.track_measurements) >= 1
    assert len(manifest.transitions) >= 1
    assert len(manifest.visual_effects) >= 1
