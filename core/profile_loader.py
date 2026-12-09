"""YAML editing profile loader (gameplay, immersive_gameplay, tutorial, commentary, shorts)."""

from __future__ import annotations

from pathlib import Path

import yaml

from schemas.phase5 import EditingProfile


def profiles_dir(project_root: Path) -> Path:
    return project_root.resolve() / "profiles"


def list_available_profiles(project_root: Path) -> list[str]:
    p_dir = profiles_dir(project_root)
    if not p_dir.is_dir():
        return []
    return sorted(p.stem for p in p_dir.glob("*.yaml"))


def load_editing_profile(profile_name_or_path: str, project_root: Path) -> EditingProfile:
    """Load an `EditingProfile` by profile name (in `profiles/`) or explicit YAML file path."""
    candidate = Path(profile_name_or_path)
    if candidate.is_file():
        yaml_path = candidate
    else:
        cleaned = profile_name_or_path.strip().removesuffix(".yaml")
        yaml_path = profiles_dir(project_root) / f"{cleaned}.yaml"

    if not yaml_path.is_file():
        avail = list_available_profiles(project_root)
        raise FileNotFoundError(
            f"Editing profile '{profile_name_or_path}' not found at {yaml_path}. "
            f"Available profiles: {avail}"
        )

    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid YAML profile structure in {yaml_path}")
    return EditingProfile.model_validate(raw)
