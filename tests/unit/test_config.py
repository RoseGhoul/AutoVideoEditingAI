"""Unit tests for configuration loading, overrides, and disk-space checks."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.config import check_disk_space, load_config


@pytest.mark.unit
def test_load_default_config_and_env_overrides(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    (cfg_dir / "default.yaml").write_text(
        """
workspace:
  root_dir: "workspace"
  min_free_gb_warning: 25.0
resolve:
  install_dir: "D:\\\\Apps\\\\DaVinci Resolve"
  python_executable: "D:\\\\Python\\\\python.exe"
logging:
  level: "INFO"
""",
        encoding="utf-8",
    )

    cfg = load_config(
        project_root=tmp_path,
        env={
            "AVE_WORKSPACE_DIR": str(tmp_path / "custom_ws"),
            "AVE_LOG_LEVEL": "debug",
        },
    )

    assert cfg.workspace.resolve_root(tmp_path) == (tmp_path / "custom_ws").resolve()
    assert cfg.logging.level == "DEBUG"
    paths = cfg.resolve.resolved_paths()
    assert paths["install_dir"] == Path(r"D:\Apps\DaVinci Resolve")
    assert paths["script_lib_path"] == Path(r"D:\Apps\DaVinci Resolve\fusionscript.dll")
    assert paths["python_executable"] == Path(r"D:\Python\python.exe")


@pytest.mark.unit
def test_local_yaml_overrides_default_yaml(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    (cfg_dir / "default.yaml").write_text(
        "resolve:\n  bridge_timeout_seconds: 60\n", encoding="utf-8"
    )
    (cfg_dir / "local.yaml").write_text(
        "resolve:\n  bridge_timeout_seconds: 120\n", encoding="utf-8"
    )

    cfg = load_config(project_root=tmp_path, env={})
    assert cfg.resolve.bridge_timeout_seconds == 120


@pytest.mark.unit
def test_check_disk_space_returns_valid_metrics(tmp_path: Path) -> None:
    status = check_disk_space(tmp_path / "nonexistent_subdir", min_free_gb_warning=0.0)
    assert status.total_gb > 0
    assert status.free_gb >= 0
    assert status.is_low_space is False
