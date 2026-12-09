"""Minimal FCPXML 1.10 builder for Phase 0 interchange capability validation."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree as ET

from schemas.phase0 import ClipRange


def fps_to_frame_duration(fps: float) -> Fraction:
    """Convert common video frame rates to exact rational FCPXML frameDuration."""
    standard_rates: list[tuple[float, Fraction]] = [
        (23.976, Fraction(1001, 24000)),
        (24.0, Fraction(1, 24)),
        (25.0, Fraction(1, 25)),
        (29.97, Fraction(1001, 30000)),
        (30.0, Fraction(1, 30)),
        (50.0, Fraction(1, 50)),
        (59.94, Fraction(1001, 60000)),
        (60.0, Fraction(1, 60)),
    ]
    for nominal, frac in standard_rates:
        if abs(fps - nominal) < 0.05:
            return frac
    if fps <= 0:
        return Fraction(1, 30)
    return Fraction(1, round(fps))


def format_fcpxml_time(frames: int, frame_duration: Fraction) -> str:
    """Format an integer frame count as an exact FCPXML rational time string (e.g., '3003/30000s')."""
    if frames == 0:
        return "0s"
    total = Fraction(frames) * frame_duration
    return f"{total.numerator}/{total.denominator}s"


def build_minimal_fcpxml(
    source_media_path: Path,
    ranges: list[ClipRange],
    fps: float,
    total_source_frames: int,
    width: int = 1920,
    height: int = 1080,
    timeline_name: str = "AVE_Phase0_FCPXML_Validation",
    audio_channels: int = 2,
    audio_rate: int = 48000,
) -> str:
    """Generate a valid FCPXML 1.10 document containing the specified source clip ranges."""
    frame_dur = fps_to_frame_duration(fps)
    frame_dur_str = f"{frame_dur.numerator}/{frame_dur.denominator}s"
    asset_dur_str = format_fcpxml_time(max(total_source_frames, 1), frame_dur)

    total_timeline_frames = sum(r.duration_frames for r in ranges)
    seq_dur_str = format_fcpxml_time(total_timeline_frames, frame_dur)

    fcpxml = ET.Element("fcpxml", {"version": "1.10"})
    resources = ET.SubElement(fcpxml, "resources")

    ET.SubElement(
        resources,
        "format",
        {
            "id": "r1",
            "name": f"FFVideoFormat{height}p{round(fps)}",
            "frameDuration": frame_dur_str,
            "width": str(width),
            "height": str(height),
        },
    )

    asset_attrs = {
        "id": "r2",
        "name": source_media_path.name,
        "start": "0s",
        "duration": asset_dur_str,
        "hasVideo": "1",
        "format": "r1",
    }
    if audio_channels > 0:
        asset_attrs["hasAudio"] = "1"
        asset_attrs["audioSources"] = "1"
        asset_attrs["audioChannels"] = str(audio_channels)
        asset_attrs["audioRate"] = str(audio_rate)

    asset = ET.SubElement(resources, "asset", asset_attrs)
    ET.SubElement(
        asset,
        "media-rep",
        {
            "kind": "original-media",
            "src": source_media_path.resolve().as_uri(),
        },
    )

    library = ET.SubElement(fcpxml, "library")
    event = ET.SubElement(library, "event", {"name": "AVE Phase 0 Validation"})
    project = ET.SubElement(event, "project", {"name": timeline_name})
    sequence = ET.SubElement(
        project,
        "sequence",
        {
            "format": "r1",
            "duration": seq_dur_str,
            "tcStart": "0s",
            "tcFormat": "NDF",
            "audioLayout": "stereo",
            "audioRate": "48k",
        },
    )
    spine = ET.SubElement(sequence, "spine")

    timeline_cursor_frames = 0
    for idx, clip_range in enumerate(ranges, start=1):
        ET.SubElement(
            spine,
            "asset-clip",
            {
                "name": clip_range.label or f"Clip_{idx}",
                "ref": "r2",
                "offset": format_fcpxml_time(timeline_cursor_frames, frame_dur),
                "start": format_fcpxml_time(clip_range.start_frame, frame_dur),
                "duration": format_fcpxml_time(clip_range.duration_frames, frame_dur),
            },
        )
        timeline_cursor_frames += clip_range.duration_frames

    ET.indent(fcpxml, space="  ")
    xml_body = ET.tostring(fcpxml, encoding="unicode")
    return f'<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n{xml_body}\n'


def write_minimal_fcpxml(
    output_path: Path,
    source_media_path: Path,
    ranges: list[ClipRange],
    fps: float,
    total_source_frames: int,
    width: int = 1920,
    height: int = 1080,
    timeline_name: str = "AVE_Phase0_FCPXML_Validation",
    audio_channels: int = 2,
    audio_rate: int = 48000,
) -> Path:
    """Write a minimal FCPXML 1.10 document to `output_path`."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    xml_text = build_minimal_fcpxml(
        source_media_path=source_media_path,
        ranges=ranges,
        fps=fps,
        total_source_frames=total_source_frames,
        width=width,
        height=height,
        timeline_name=timeline_name,
        audio_channels=audio_channels,
        audio_rate=audio_rate,
    )
    output_path.write_text(xml_text, encoding="utf-8")
    return output_path
