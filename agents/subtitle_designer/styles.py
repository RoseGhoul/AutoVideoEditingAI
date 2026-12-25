"""Configurable subtitle style presets for YouTube, gaming, shorts, and tutorials."""

from __future__ import annotations

from schemas.phase8 import SubtitleStyleName, SubtitleStylePreset

SUBTITLE_STYLES: dict[SubtitleStyleName, SubtitleStylePreset] = {
    "youtube_clean": SubtitleStylePreset(
        name="youtube_clean",
        display_name="YouTube Clean",
        font_family="Segoe UI",
        font_size=50,
        primary_color_hex="#FFFFFF",
        highlight_color_hex="#FFD43B",
        outline_color_hex="#000000",
        outline_width=2.5,
        shadow_depth=2.0,
        max_chars_per_line=42,
        max_lines=2,
        max_words_per_cue=12,
        min_cue_duration_seconds=0.85,
        max_cue_duration_seconds=4.8,
        pause_split_seconds=0.50,
        max_chars_per_second=22.0,
        uppercase_emphasis=False,
        show_speaker_prefix=False,
        margin_v=65,
    ),
    "gaming_punchy": SubtitleStylePreset(
        name="gaming_punchy",
        display_name="Gaming Punchy",
        font_family="Impact",
        font_size=58,
        primary_color_hex="#FFFFFF",
        highlight_color_hex="#FFEA00",
        outline_color_hex="#000000",
        outline_width=4.0,
        shadow_depth=3.0,
        max_chars_per_line=28,
        max_lines=2,
        max_words_per_cue=6,
        min_cue_duration_seconds=0.60,
        max_cue_duration_seconds=3.2,
        pause_split_seconds=0.40,
        max_chars_per_second=24.0,
        uppercase_emphasis=True,
        show_speaker_prefix=True,
        margin_v=85,
    ),
    "shorts_dynamic": SubtitleStylePreset(
        name="shorts_dynamic",
        display_name="Shorts Dynamic",
        font_family="Montserrat",
        font_size=68,
        primary_color_hex="#FFFFFF",
        highlight_color_hex="#00FF9D",
        outline_color_hex="#000000",
        outline_width=4.5,
        shadow_depth=3.0,
        max_chars_per_line=18,
        max_lines=2,
        max_words_per_cue=4,
        min_cue_duration_seconds=0.45,
        max_cue_duration_seconds=2.2,
        pause_split_seconds=0.35,
        max_chars_per_second=26.0,
        uppercase_emphasis=True,
        show_speaker_prefix=False,
        margin_v=220,
    ),
    "tutorial_clear": SubtitleStylePreset(
        name="tutorial_clear",
        display_name="Tutorial Clear",
        font_family="Consolas",
        font_size=46,
        primary_color_hex="#F8F9FA",
        highlight_color_hex="#4DABF7",
        outline_color_hex="#111111",
        outline_width=2.0,
        shadow_depth=1.5,
        max_chars_per_line=46,
        max_lines=2,
        max_words_per_cue=14,
        min_cue_duration_seconds=1.0,
        max_cue_duration_seconds=5.5,
        pause_split_seconds=0.55,
        max_chars_per_second=20.0,
        uppercase_emphasis=False,
        show_speaker_prefix=False,
        margin_v=55,
    ),
}


def get_subtitle_style(style_name: str) -> SubtitleStylePreset:
    key = style_name.strip().lower()
    if key not in SUBTITLE_STYLES:
        raise ValueError(
            f"Unknown subtitle style '{style_name}'. Available: {sorted(SUBTITLE_STYLES)}"
        )
    return SUBTITLE_STYLES[key]  # type: ignore[index]


def default_style_for_profile(profile_name: str) -> SubtitleStyleName:
    mapping: dict[str, SubtitleStyleName] = {
        "gameplay": "gaming_punchy",
        "immersive_gameplay": "youtube_clean",
        "tutorial": "tutorial_clear",
        "commentary": "youtube_clean",
        "shorts": "shorts_dynamic",
    }
    return mapping.get(profile_name.strip().lower(), "youtube_clean")
