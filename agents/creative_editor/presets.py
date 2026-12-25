"""Creative editing & audio mixing presets with user-controllable intensity scaling (Phase 10)."""

from __future__ import annotations

from schemas.phase10 import CreativePresetConfig, CreativePresetName

CREATIVE_PRESETS: dict[CreativePresetName, CreativePresetConfig] = {
    "subtle": CreativePresetConfig(
        name="subtle",
        display_name="Subtle / Immersive",
        description="Minimalist polish: clean dialogue loudness balance and gentle dip transitions across major chapter jumps; zero intrusive freeze frames.",
        intensity_scale=0.65,
        allow_zooms=True,
        allow_freeze_frames=False,
        allow_transitions=True,
        allow_emphasis_vignette=False,
        allow_background_music=True,
        max_zooms_per_minute=0.4,
        max_freeze_frames_per_video=0,
        zoom_cooldown_seconds=60.0,
        max_zoom_factor=1.10,
        dip_transition_min_source_gap_seconds=240.0,
        dip_transition_duration_seconds=0.45,
        target_integrated_lufs=-14.0,
        dialogue_target_lufs=-16.0,
        game_bed_offset_db=-6.0,
        music_bed_offset_db=-20.0,
        duck_depth_db=-4.5,
    ),
    "balanced": CreativePresetConfig(
        name="balanced",
        display_name="Balanced YouTube Gaming",
        description="Tasteful punch-in zooms on shock/clutch peaks, rare comedic freeze frames, clean chapter transitions, and broadcast dialogue-over-game audio balance.",
        intensity_scale=1.0,
        allow_zooms=True,
        allow_freeze_frames=True,
        allow_transitions=True,
        allow_emphasis_vignette=True,
        allow_background_music=True,
        max_zooms_per_minute=0.9,
        max_freeze_frames_per_video=2,
        zoom_cooldown_seconds=35.0,
        max_zoom_factor=1.18,
        freeze_duration_seconds=0.70,
        dip_transition_min_source_gap_seconds=180.0,
        dip_transition_duration_seconds=0.40,
        target_integrated_lufs=-14.0,
        dialogue_target_lufs=-16.0,
        game_bed_offset_db=-8.0,
        music_bed_offset_db=-18.0,
        duck_depth_db=-6.0,
    ),
    "hype": CreativePresetConfig(
        name="hype",
        display_name="High-Energy Highlight",
        description="Punchier zooms, higher-frequency impact emphasis, dramatic freeze frames, and strong SFX/music ducking for montage & reaction edits.",
        intensity_scale=1.25,
        allow_zooms=True,
        allow_freeze_frames=True,
        allow_transitions=True,
        allow_emphasis_vignette=True,
        allow_background_music=True,
        max_zooms_per_minute=1.8,
        max_freeze_frames_per_video=4,
        zoom_cooldown_seconds=18.0,
        max_zoom_factor=1.26,
        freeze_duration_seconds=0.80,
        dip_transition_min_source_gap_seconds=90.0,
        dip_transition_duration_seconds=0.35,
        target_integrated_lufs=-13.5,
        dialogue_target_lufs=-15.0,
        game_bed_offset_db=-9.0,
        music_bed_offset_db=-16.0,
        duck_depth_db=-7.5,
    ),
    "clean_tutorial": CreativePresetConfig(
        name="clean_tutorial",
        display_name="Clean Tutorial & Guide",
        description="Zero gimmicks or freeze frames; crisp voice loudness normalization, strong background music ducking, and subtle cross-dissolves across section jumps.",
        intensity_scale=0.5,
        allow_zooms=False,
        allow_freeze_frames=False,
        allow_transitions=True,
        allow_emphasis_vignette=False,
        allow_background_music=True,
        max_zooms_per_minute=0.0,
        max_freeze_frames_per_video=0,
        zoom_cooldown_seconds=90.0,
        max_zoom_factor=1.0,
        dip_transition_min_source_gap_seconds=120.0,
        dip_transition_duration_seconds=0.35,
        target_integrated_lufs=-14.0,
        dialogue_target_lufs=-15.5,
        game_bed_offset_db=-12.0,
        music_bed_offset_db=-22.0,
        duck_depth_db=-8.0,
    ),
    "shorts_punchy": CreativePresetConfig(
        name="shorts_punchy",
        display_name="Vertical Shorts / Reels",
        description="Fast retention-focused punch-ins, 9:16 vertical reframe support, punchy dialogue loudness, and tight SFX ducking.",
        intensity_scale=1.2,
        allow_zooms=True,
        allow_freeze_frames=True,
        allow_transitions=False,
        allow_emphasis_vignette=True,
        allow_background_music=True,
        max_zooms_per_minute=2.5,
        max_freeze_frames_per_video=2,
        zoom_cooldown_seconds=12.0,
        max_zoom_factor=1.24,
        freeze_duration_seconds=0.60,
        dip_transition_min_source_gap_seconds=3600.0,
        dip_transition_duration_seconds=0.25,
        target_integrated_lufs=-13.5,
        dialogue_target_lufs=-15.0,
        game_bed_offset_db=-9.0,
        music_bed_offset_db=-17.0,
        duck_depth_db=-7.0,
    ),
}


def default_creative_preset_for_profile(profile_name: str) -> CreativePresetName:
    mapping: dict[str, CreativePresetName] = {
        "gameplay": "balanced",
        "immersive_gameplay": "subtle",
        "tutorial": "clean_tutorial",
        "commentary": "balanced",
        "shorts": "shorts_punchy",
    }
    return mapping.get((profile_name or "").strip().lower(), "balanced")


def get_creative_preset(
    preset_name: str,
    intensity_override: float | None = None,
) -> CreativePresetConfig:
    key = (preset_name or "balanced").strip().lower()
    if key not in CREATIVE_PRESETS:
        raise ValueError(
            f"Unknown creative preset '{preset_name}'. Valid presets: {sorted(CREATIVE_PRESETS.keys())}"
        )
    preset = CREATIVE_PRESETS[key]  # type: ignore[index]
    if intensity_override is not None:
        scale = max(0.0, min(1.5, float(intensity_override)))
        # Scale zoom factor above 1.0 proportionally while honoring 0.0 == effects disabled
        zoom_excess = (preset.max_zoom_factor - 1.0) * scale
        return preset.model_copy(
            update={
                "intensity_scale": round(scale, 2),
                "allow_zooms": preset.allow_zooms and scale > 0.0,
                "allow_freeze_frames": preset.allow_freeze_frames and scale >= 0.4,
                "allow_emphasis_vignette": preset.allow_emphasis_vignette and scale >= 0.4,
                "max_zoom_factor": round(min(1.50, 1.0 + zoom_excess), 3),
                "max_zooms_per_minute": round(preset.max_zooms_per_minute * scale, 2),
            }
        )
    return preset
