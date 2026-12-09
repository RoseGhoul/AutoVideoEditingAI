"""Configuration management with YAML defaults, local overrides, and env-var support."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator


class WorkspaceConfig(BaseModel):
    root_dir: str = "workspace"
    samples_subdir: str = "samples"
    logs_subdir: str = "logs"
    exports_subdir: str = "exports"
    min_free_gb_warning: float = Field(default=25.0, ge=0.0)

    def resolve_root(self, project_root: Path) -> Path:
        path = Path(self.root_dir)
        return path if path.is_absolute() else (project_root / path).resolve()

    def samples_dir(self, project_root: Path) -> Path:
        return self.resolve_root(project_root) / self.samples_subdir

    def logs_dir(self, project_root: Path) -> Path:
        return self.resolve_root(project_root) / self.logs_subdir

    def exports_dir(self, project_root: Path) -> Path:
        return self.resolve_root(project_root) / self.exports_subdir


class ResolveConfig(BaseModel):
    install_dir: str = ""
    script_api_dir: str = ""
    script_lib_path: str = ""
    python_executable: str = ""
    bridge_timeout_seconds: int = Field(default=90, ge=5, le=600)
    isolated_project_prefix: str = "AVE_Phase0_Test_"

    @field_validator("isolated_project_prefix")
    @classmethod
    def _prefix_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("isolated_project_prefix must not be empty")
        return cleaned

    def resolved_paths(self) -> dict[str, Path | None]:
        """Resolve DaVinci Resolve paths with non-hardcoded auto-detection fallbacks."""
        program_data = Path(os.environ.get("PROGRAMDATA", r"C:\ProgramData"))
        program_files = Path(os.environ.get("PROGRAMFILES", r"C:\Program Files"))

        install_dir = (
            Path(self.install_dir)
            if self.install_dir
            else program_files / "Blackmagic Design" / "DaVinci Resolve"
        )
        script_api_dir = (
            Path(self.script_api_dir)
            if self.script_api_dir
            else program_data
            / "Blackmagic Design"
            / "DaVinci Resolve"
            / "Support"
            / "Developer"
            / "Scripting"
        )
        script_lib_path = (
            Path(self.script_lib_path)
            if self.script_lib_path
            else install_dir / "fusionscript.dll"
        )
        python_exe: Path | None = (
            Path(self.python_executable) if self.python_executable else None
        )
        if python_exe is None:
            detected = shutil.which("python")
            python_exe = Path(detected) if detected else None

        return {
            "install_dir": install_dir,
            "resolve_exe": install_dir / "Resolve.exe",
            "script_api_dir": script_api_dir,
            "script_modules_dir": script_api_dir / "Modules",
            "script_lib_path": script_lib_path,
            "python_executable": python_exe,
        }


class LoggingConfig(BaseModel):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_to_file: bool = True
    log_filename: str = "ave.log"


class PrivacyConfig(BaseModel):
    data_egress_mode: Literal[
        "local_only", "transcript_only", "transcript_and_keyframes"
    ] = "local_only"


class AppConfig(BaseModel):
    workspace: WorkspaceConfig = Field(default_factory=WorkspaceConfig)
    resolve: ResolveConfig = Field(default_factory=ResolveConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)


class DiskSpaceStatus(BaseModel):
    path: str
    total_gb: float
    used_gb: float
    free_gb: float
    min_free_gb_warning: float
    is_low_space: bool


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_dotenv_file(dotenv_path: Path) -> dict[str, str]:
    """Read simple KEY=VALUE pairs from a local .env file without mutating os.environ."""
    values: dict[str, str] = {}
    if not dotenv_path.is_file():
        return values
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            values[key] = val
    return values


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def load_config(
    project_root: Path | None = None,
    config_path: Path | None = None,
    env: dict[str, str] | None = None,
) -> AppConfig:
    """Load application configuration from default.yaml, optional local.yaml, .env, and env vars."""
    root = (project_root or get_project_root()).resolve()
    default_file = config_path or (root / "config" / "default.yaml")
    local_file = root / "config" / "local.yaml"

    raw_data: dict[str, Any] = {}
    if default_file.is_file():
        loaded = yaml.safe_load(default_file.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            raw_data = _deep_merge(raw_data, loaded)

    if config_path is None and local_file.is_file():
        loaded_local = yaml.safe_load(local_file.read_text(encoding="utf-8"))
        if isinstance(loaded_local, dict):
            raw_data = _deep_merge(raw_data, loaded_local)

    merged_env = _load_dotenv_file(root / ".env")
    source_env = dict(os.environ) if env is None else dict(env)
    merged_env.update(source_env)

    env_overrides: dict[str, Any] = {"workspace": {}, "resolve": {}, "logging": {}}
    if merged_env.get("AVE_WORKSPACE_DIR"):
        env_overrides["workspace"]["root_dir"] = merged_env["AVE_WORKSPACE_DIR"]
    if merged_env.get("AVE_RESOLVE_INSTALL_DIR"):
        env_overrides["resolve"]["install_dir"] = merged_env["AVE_RESOLVE_INSTALL_DIR"]
    if merged_env.get("AVE_RESOLVE_SCRIPT_API"):
        env_overrides["resolve"]["script_api_dir"] = merged_env["AVE_RESOLVE_SCRIPT_API"]
    if merged_env.get("AVE_RESOLVE_SCRIPT_LIB"):
        env_overrides["resolve"]["script_lib_path"] = merged_env["AVE_RESOLVE_SCRIPT_LIB"]
    if merged_env.get("AVE_RESOLVE_PYTHON_EXE"):
        env_overrides["resolve"]["python_executable"] = merged_env[
            "AVE_RESOLVE_PYTHON_EXE"
        ]
    if merged_env.get("AVE_LOG_LEVEL"):
        env_overrides["logging"]["level"] = merged_env["AVE_LOG_LEVEL"].upper()

    # Drop empty sections so they don't clobber defaults
    cleaned_overrides = {k: v for k, v in env_overrides.items() if v}
    raw_data = _deep_merge(raw_data, cleaned_overrides)

    return AppConfig.model_validate(raw_data)


def check_disk_space(target_path: Path, min_free_gb_warning: float = 25.0) -> DiskSpaceStatus:
    """Measure disk usage for the drive hosting `target_path`."""
    probe = target_path
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    gb = 1024**3
    free_gb = round(usage.free / gb, 2)
    return DiskSpaceStatus(
        path=str(probe),
        total_gb=round(usage.total / gb, 2),
        used_gb=round(usage.used / gb, 2),
        free_gb=free_gb,
        min_free_gb_warning=min_free_gb_warning,
        is_low_space=free_gb < min_free_gb_warning,
    )
