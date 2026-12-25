"""Exporters for Phase 8 subtitles: standard SRT, styled ASS (keyword highlighting), and Fusion Text+ templates."""

from __future__ import annotations

import re
from pathlib import Path

from schemas.phase8 import SubtitleCue, SubtitleStylePreset


def _fmt_srt_time(seconds: float) -> str:
    total_ms = int(round(max(0.0, seconds) * 1000))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    s = total_s % 60
    m = (total_s // 60) % 60
    h = total_s // 3600
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _fmt_ass_time(seconds: float) -> str:
    total_cs = int(round(max(0.0, seconds) * 100))
    cs = total_cs % 100
    total_s = total_cs // 100
    s = total_s % 60
    m = (total_s // 60) % 60
    h = total_s // 3600
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _hex_to_ass_bgr(hex_color: str, alpha_hex: str = "00") -> str:
    """Convert `#RRGGBB` to ASS `&HAABBGGRR` format."""
    cleaned = hex_color.lstrip("#").strip()
    if len(cleaned) != 6:
        cleaned = "FFFFFF"
    rr, gg, bb = cleaned[0:2], cleaned[2:4], cleaned[4:6]
    return f"&H{alpha_hex.upper()}{bb.upper()}{gg.upper()}{rr.upper()}"


def _hex_to_rgb_unit(hex_color: str) -> tuple[float, float, float]:
    cleaned = hex_color.lstrip("#").strip()
    if len(cleaned) != 6:
        return 1.0, 1.0, 1.0
    return (
        round(int(cleaned[0:2], 16) / 255.0, 4),
        round(int(cleaned[2:4], 16) / 255.0, 4),
        round(int(cleaned[4:6], 16) / 255.0, 4),
    )


def export_srt(cues: list[SubtitleCue], output_path: Path) -> Path:
    """Write standard UTF-8 SubRip (.srt) subtitle file."""
    blocks: list[str] = []
    for idx, cue in enumerate(cues, start=1):
        body = "\n".join(cue.lines) if cue.lines else cue.text
        blocks.append(
            f"{idx}\n"
            f"{_fmt_srt_time(cue.start_seconds)} --> {_fmt_srt_time(cue.end_seconds)}\n"
            f"{body}\n"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(blocks), encoding="utf-8")
    return output_path


def export_per_track_srts(
    cues: list[SubtitleCue],
    exports_dir: Path,
    base_stem: str,
) -> dict[int, str]:
    """Export separate per-track .srt files (e.g. Track 1 HOST, Track 2 TEAMMATE) for multi-track editing."""
    by_track: dict[int, list[SubtitleCue]] = {}
    for cue in cues:
        by_track.setdefault(cue.track_index, []).append(cue)
    if len(by_track) <= 1:
        return {}
    out: dict[int, str] = {}
    for track_idx, track_cues in sorted(by_track.items()):
        speaker = re.sub(r"[^A-Za-z0-9_-]+", "_", (track_cues[0].speaker_label or f"T{track_idx}"))
        path = export_srt(track_cues, exports_dir / f"{base_stem}_track{track_idx}_{speaker}.srt")
        out[track_idx] = str(path)
    return out


def _highlight_ass_line(
    line: str,
    highlighted_words: list[str],
    highlight_bgr: str,
    uppercase_emphasis: bool,
) -> str:
    """Apply ASS inline color overrides (`{\\c&HBBGGRR&}...{\\r}`) to emphasized words."""
    if not highlighted_words:
        return line
    hl_set = {re.sub(r"[^\w'-]+", "", w, flags=re.UNICODE).lower() for w in highlighted_words}
    hl_set.discard("")
    if not hl_set:
        return line

    styled_tokens: list[str] = []
    for tok in line.split(" "):
        bare = re.sub(r"[^\w'-]+", "", tok, flags=re.UNICODE).lower()
        if bare in hl_set:
            disp = tok.upper() if (uppercase_emphasis and tok.isascii()) else tok
            styled_tokens.append(f"{{\\c{highlight_bgr}\\b1}}{disp}{{\\r}}")
        else:
            styled_tokens.append(tok)
    return " ".join(styled_tokens)


def export_ass(
    cues: list[SubtitleCue],
    style: SubtitleStylePreset,
    width: int,
    height: int,
    output_path: Path,
) -> Path:
    """Write styled Advanced SubStation Alpha (.ass) subtitles with per-track speaker lanes & keyword highlighting."""
    prim = _hex_to_ass_bgr(style.primary_color_hex)
    hl_bgr = _hex_to_ass_bgr(style.highlight_color_hex, alpha_hex="")
    outl = _hex_to_ass_bgr(style.outline_color_hex)
    back = "&H80000000"

    # Distinct speaker styles & stacked vertical lanes when 2+ audio tracks speak simultaneously
    distinct_tracks = sorted({c.track_index for c in cues})
    multi_track = len(distinct_tracks) > 1
    track_palette = [
        ("Default", prim, style.margin_v),
        ("Speaker2", _hex_to_ass_bgr("#7DD3FC"), style.margin_v + int(round(style.font_size * 1.45))),
        ("Speaker3", _hex_to_ass_bgr("#86EFAC"), style.margin_v + int(round(style.font_size * 2.90))),
    ]
    track_style_map: dict[int, str] = {}
    style_lines: list[str] = []
    for pos, (st_name, st_col, st_margin_v) in enumerate(track_palette):
        style_lines.append(
            f"Style: {st_name},{style.font_family},{style.font_size},{st_col},{st_col},{outl},{back},"
            f"1,0,0,0,100,100,0,0,1,{style.outline_width:.1f},{style.shadow_depth:.1f},2,60,60,{st_margin_v},1"
        )
        if pos < len(distinct_tracks):
            track_style_map[distinct_tracks[pos]] = st_name

    header = [
        "[Script Info]",
        "Title: Auto Video Editing AI Subtitles",
        "ScriptType: v4.00+",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        *style_lines,
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    events: list[str] = []
    for cue in cues:
        raw_lines = cue.lines if cue.lines else [cue.text]
        stripped_text = cue.text.strip()
        cue_style = track_style_map.get(cue.track_index, "Default") if multi_track else "Default"
        if stripped_text.startswith("[") and stripped_text.endswith("]") and len(stripped_text) <= 20:
            ass_text = f"{{\\i1\\b0\\c&HE5D6C8&}}{stripped_text}{{\\r}}"
        else:
            styled_lines = [
                _highlight_ass_line(ln, cue.highlighted_words, hl_bgr, style.uppercase_emphasis)
                for ln in raw_lines
            ]
            ass_text = "\\N".join(styled_lines)
        events.append(
            f"Dialogue: 0,{_fmt_ass_time(cue.start_seconds)},{_fmt_ass_time(cue.end_seconds)},"
            f"{cue_style},{cue.speaker_label},0,0,0,,{ass_text}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(header + events) + "\n", encoding="utf-8")
    return output_path


def export_fusion_textplus_template(
    style: SubtitleStylePreset,
    output_path: Path,
) -> Path:
    """Write a reusable DaVinci Resolve Fusion `Text+` `.setting` template matching the style preset."""
    r, g, b = _hex_to_rgb_unit(style.primary_color_hex)
    or_, og, ob = _hex_to_rgb_unit(style.outline_color_hex)
    # Normalize font_size (46-68px at 1080p) into Fusion Text+ normalized height (~0.055-0.085)
    fusion_size = round(max(0.04, min(0.12, style.font_size / 850.0)), 4)
    y_pos = round(max(0.10, min(0.40, style.margin_v / 600.0)), 4)
    thickness = round(max(0.02, min(0.20, style.outline_width * 0.025)), 4)

    lua_setting = f"""{{
\tTools = ordered() {{
\t\tAVE_Subtitle_{style.name} = TextPlus {{
\t\t\tCtrlWZoom = false,
\t\t\tInputs = {{
\t\t\t\tGlobalOut = Input {{ Value = 1800, }},
\t\t\t\tWidth = Input {{ Value = 1920, }},
\t\t\t\tHeight = Input {{ Value = 1080, }},
\t\t\t\tCenter = Input {{ Value = {{ 0.5, {y_pos} }}, }},
\t\t\t\tStyledText = Input {{ Value = "AVE Subtitle Template ({style.display_name})", }},
\t\t\t\tFont = Input {{ Value = "{style.font_family}", }},
\t\t\t\tStyle = Input {{ Value = "Bold", }},
\t\t\t\tSize = Input {{ Value = {fusion_size}, }},
\t\t\t\tRed1 = Input {{ Value = {r}, }},
\t\t\t\tGreen1 = Input {{ Value = {g}, }},
\t\t\t\tBlue1 = Input {{ Value = {b}, }},
\t\t\t\tEnabled2 = Input {{ Value = 1, }},
\t\t\t\tThickness2 = Input {{ Value = {thickness}, }},
\t\t\t\tRed2 = Input {{ Value = {or_}, }},
\t\t\t\tGreen2 = Input {{ Value = {og}, }},
\t\t\t\tBlue2 = Input {{ Value = {ob}, }},
\t\t\t\tEnabled3 = Input {{ Value = 1, }},
\t\t\t\tOpacity3 = Input {{ Value = 0.65, }},
\t\t\t\tOffset3 = Input {{ Value = {{ 0.004, -0.006 }}, }},
\t\t\t}},
\t\t\tViewInfo = OperatorInfo {{ Pos = {{ 220, 49.5 }} }},
\t\t}},
\t}},
\tActiveTool = "AVE_Subtitle_{style.name}"
}}
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(lua_setting, encoding="utf-8")
    return output_path
