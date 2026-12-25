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
    cache_subdir: str = "cache"
    models_subdir: str = "models"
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

    def cache_dir(self, project_root: Path) -> Path:
        return self.resolve_root(project_root) / self.cache_subdir

    def models_dir(self, project_root: Path) -> Path:
        return self.resolve_root(project_root) / self.models_subdir


def _find_binary(configured: str, binary_name: str) -> Path | None:
    """Locate an executable via explicit config, PATH, or common Windows package locations."""
    if configured:
        return Path(configured)
    on_path = shutil.which(binary_name)
    if on_path:
        return Path(on_path)

    exe_name = binary_name if binary_name.lower().endswith(".exe") else f"{binary_name}.exe"
    local_app_data = os.environ.get("LOCALAPPDATA", "")
    candidates: list[Path] = []
    if local_app_data:
        candidates.append(Path(local_app_data) / "Microsoft" / "WinGet" / "Links" / exe_name)
        winget_pkgs = Path(local_app_data) / "Microsoft" / "WinGet" / "Packages"
        if winget_pkgs.is_dir():
            for match in winget_pkgs.glob(f"*FFmpeg*/**/bin/{exe_name}"):
                candidates.append(match)
    candidates.extend(
        [
            Path(r"C:\ProgramData\chocolatey\bin") / exe_name,
            Path(r"C:\ffmpeg\bin") / exe_name,
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


class FfmpegConfig(BaseModel):
    ffmpeg_executable: str = ""
    ffprobe_executable: str = ""
    timeout_seconds: int = Field(default=600, ge=10, le=7200)

    def resolved_paths(self) -> dict[str, Path | None]:
        return {
            "ffmpeg_executable": _find_binary(self.ffmpeg_executable, "ffmpeg"),
            "ffprobe_executable": _find_binary(self.ffprobe_executable, "ffprobe"),
        }


class PreprocessingConfig(BaseModel):
    analysis_sample_rate: int = Field(default=16000, ge=8000, le=96000)
    vfr_policy: Literal["warn", "conform"] = "warn"
    vfr_packet_sample_seconds: int = Field(default=30, ge=5, le=300)
    vfr_header_mismatch_pct: float = Field(default=0.5, ge=0.05, le=50.0)
    vfr_jitter_threshold_pct: float = Field(default=1.5, ge=0.1, le=50.0)
    full_hash_max_mb: int = Field(default=256, ge=1, le=10240)
    audio_chunk_seconds: int = Field(default=30, ge=5, le=300)
    track_role_overrides: dict[int, str] = Field(default_factory=dict)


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


class TranscriptionConfig(BaseModel):
    model_size: str = "medium"
    device: Literal["auto", "cuda", "cpu"] = "auto"
    compute_type: str = "int8_float16"
    min_cuda_free_vram_mb: int = Field(default=1800, ge=512, le=24576)
    cpu_threads: int = Field(default=8, ge=1, le=64)
    task: Literal["translate", "transcribe"] = "translate"
    language: str = "auto"
    extraction_passes: int = Field(default=3, ge=1, le=3)
    beam_size: int = Field(default=5, ge=1, le=10)
    word_timestamps: bool = True
    vad_filter: bool = True
    vad_threshold: float = Field(default=0.5, ge=0.05, le=0.95)
    vad_min_speech_duration_ms: int = Field(default=250, ge=50, le=5000)
    vad_min_silence_duration_ms: int = Field(default=500, ge=100, le=10000)
    vad_speech_pad_ms: int = Field(default=200, ge=0, le=2000)
    condition_on_previous_text: bool = False
    no_speech_threshold: float = Field(default=0.6, ge=0.0, le=1.0)
    hallucination_silence_threshold: float = Field(default=0.0, ge=0.0, le=10.0)
    initial_prompt: str = ""
    english_gaming_prompt: str = (
        "Gaming commentary in English and Hindi translated to natural English. "
        "Terms: boss, attack power, lightning attack power, holy attack power, fire damage, "
        "staff, sword, shield, HP, parry, dodge, flask, heal, revive, ultimate, clutch, one-shot, TPing."
    )


class AudioAnalysisConfig(BaseModel):
    timeline_step_seconds: float = Field(default=0.5, ge=0.1, le=5.0)
    pitch_min_hz: float = Field(default=75.0, ge=40.0, le=300.0)
    pitch_max_hz: float = Field(default=650.0, ge=250.0, le=1200.0)
    pitch_frame_ms: int = Field(default=40, ge=20, le=100)
    pitch_hop_ms: int = Field(default=20, ge=10, le=50)
    yin_threshold: float = Field(default=0.15, ge=0.05, le=0.5)
    energy_z_excitement: float = Field(default=1.5, ge=0.5, le=5.0)
    energy_z_scream: float = Field(default=2.2, ge=1.0, le=6.0)
    pitch_semitones_excitement: float = Field(default=2.5, ge=0.5, le=12.0)
    pitch_semitones_scream: float = Field(default=5.0, ge=1.5, le=18.0)
    laughter_mod_threshold: float = Field(default=0.55, ge=0.1, le=1.0)
    game_impact_flux_z: float = Field(default=2.5, ge=1.0, le=8.0)
    game_action_intensity_threshold: float = Field(default=0.62, ge=0.2, le=0.95)
    min_event_duration_seconds: float = Field(default=0.4, ge=0.1, le=5.0)
    merge_event_gap_seconds: float = Field(default=0.75, ge=0.0, le=5.0)


class VisualAnalysisConfig(BaseModel):
    sample_fps: float = Field(default=2.0, ge=0.25, le=10.0)
    analysis_width: int = Field(default=640, ge=160, le=1920)
    analysis_height: int = Field(default=360, ge=90, le=1080)
    flow_width: int = Field(default=160, ge=64, le=640)
    flow_height: int = Field(default=90, ge=36, le=360)
    scene_cut_hist_threshold: float = Field(default=0.42, ge=0.05, le=1.0)
    scene_cut_diff_threshold: float = Field(default=0.18, ge=0.02, le=1.0)
    static_diff_threshold: float = Field(default=0.012, ge=0.001, le=0.2)
    static_min_duration_seconds: float = Field(default=3.0, ge=0.5, le=60.0)
    action_motion_threshold: float = Field(default=0.45, ge=0.1, le=1.0)
    hud_change_threshold: float = Field(default=0.10, ge=0.01, le=1.0)
    ocr_enabled: bool = True
    ocr_min_confidence: float = Field(default=0.55, ge=0.1, le=1.0)
    ocr_min_interval_seconds: float = Field(default=3.0, ge=0.5, le=60.0)
    ocr_checkpoint_interval_seconds: float = Field(default=10.0, ge=1.0, le=120.0)
    ocr_max_frames: int = Field(default=20, ge=1, le=500)
    extract_keyframes: bool = False
    max_keyframes: int = Field(default=12, ge=1, le=100)
    enabled_plugins: list[str] = Field(
        default_factory=lambda: ["generic_gameplay", "fps_hud"]
    )


class StoryDirectorConfig(BaseModel):
    provider: Literal["offline", "ollama", "gemini", "openai", "anthropic"] = "offline"
    model: str = ""
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_default_model: str = "qwen2.5:3b"
    openai_base_url: str = "https://api.openai.com/v1"
    timeout_seconds: int = Field(default=90, ge=5, le=600)
    chunk_minutes: float = Field(default=10.0, ge=1.0, le=60.0)
    review_confidence_threshold: float = Field(default=0.52, ge=0.0, le=1.0)
    temperature: float = Field(default=0.2, ge=0.0, le=1.5)


class SubtitleVerifierConfig(BaseModel):
    provider: Literal["auto", "offline", "ollama", "gemini", "openai", "anthropic"] = "auto"
    model: str = "qwen2.5:3b"
    batch_size: int = Field(default=14, ge=4, le=40)
    timeout_seconds: int = Field(default=120, ge=10, le=600)


class AssetsConfig(BaseModel):
    sfx_dirs: list[str] = Field(default_factory=lambda: ["meme/meme_library", "assets/sound_effects"])
    meme_dirs: list[str] = Field(default_factory=lambda: ["assets/memes", "assets/overlays"])
    music_dirs: list[str] = Field(default_factory=lambda: ["assets/music"])
    sqlite_db_filename: str = "asset_library.sqlite3"
    youtube_safe_default: bool = True

    def resolve_dirs(self, raw_dirs: list[str], project_root: Path) -> list[Path]:
        resolved: list[Path] = []
        for entry in raw_dirs:
            p = Path(entry)
            resolved.append(p if p.is_absolute() else (project_root / p).resolve())
        return resolved


class AppConfig(BaseModel):
    workspace: WorkspaceConfig = Field(default_factory=WorkspaceConfig)
    ffmpeg: FfmpegConfig = Field(default_factory=FfmpegConfig)
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    transcription: TranscriptionConfig = Field(default_factory=TranscriptionConfig)
    audio_analysis: AudioAnalysisConfig = Field(default_factory=AudioAnalysisConfig)
    visual_analysis: VisualAnalysisConfig = Field(default_factory=VisualAnalysisConfig)
    story_director: StoryDirectorConfig = Field(default_factory=StoryDirectorConfig)
    subtitle_verifier: SubtitleVerifierConfig = Field(default_factory=SubtitleVerifierConfig)
    assets: AssetsConfig = Field(default_factory=AssetsConfig)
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

    env_overrides: dict[str, Any] = {
        "workspace": {},
        "ffmpeg": {},
        "preprocessing": {},
        "transcription": {},
        "story_director": {},
        "resolve": {},
        "logging": {},
        "privacy": {},
    }
    if merged_env.get("AVE_WORKSPACE_DIR"):
        env_overrides["workspace"]["root_dir"] = merged_env["AVE_WORKSPACE_DIR"]
    if merged_env.get("AVE_FFMPEG_EXE"):
        env_overrides["ffmpeg"]["ffmpeg_executable"] = merged_env["AVE_FFMPEG_EXE"]
    if merged_env.get("AVE_FFPROBE_EXE"):
        env_overrides["ffmpeg"]["ffprobe_executable"] = merged_env["AVE_FFPROBE_EXE"]
    if merged_env.get("AVE_VFR_POLICY"):
        env_overrides["preprocessing"]["vfr_policy"] = merged_env["AVE_VFR_POLICY"].lower()
    if merged_env.get("AVE_WHISPER_MODEL"):
        env_overrides["transcription"]["model_size"] = merged_env["AVE_WHISPER_MODEL"]
    if merged_env.get("AVE_WHISPER_LANGUAGE"):
        env_overrides["transcription"]["language"] = merged_env["AVE_WHISPER_LANGUAGE"].lower()
    if merged_env.get("AVE_WHISPER_DEVICE"):
        env_overrides["transcription"]["device"] = merged_env["AVE_WHISPER_DEVICE"].lower()
    if merged_env.get("AVE_LLM_PROVIDER"):
        env_overrides["story_director"]["provider"] = merged_env["AVE_LLM_PROVIDER"].lower()
    if merged_env.get("AVE_LLM_MODEL"):
        env_overrides["story_director"]["model"] = merged_env["AVE_LLM_MODEL"]
    if merged_env.get("AVE_OLLAMA_BASE_URL"):
        env_overrides["story_director"]["ollama_base_url"] = merged_env["AVE_OLLAMA_BASE_URL"]
    if merged_env.get("AVE_DATA_EGRESS_MODE"):
        env_overrides["privacy"]["data_egress_mode"] = merged_env["AVE_DATA_EGRESS_MODE"].lower()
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
