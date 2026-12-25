"""Reusable DaVinci Resolve Fusion `.setting` macro exporters for Phase 10 creative effects."""

from __future__ import annotations

from pathlib import Path


def export_punch_zoom_template(output_path: Path, zoom_factor: float = 1.18) -> Path:
    """Export a reusable DaVinci Resolve Fusion Transform punch-in zoom `.setting` macro."""
    zf = round(max(1.02, min(1.50, zoom_factor)), 3)
    lua = f"""{{
\tTools = ordered() {{
\t\tAVE_PunchZoom = MacroOperator {{
\t\t\tInputs = ordered() {{
\t\t\t\tMainInput1 = InstanceInput {{
\t\t\t\t\tSourceOp = "AVE_ZoomXform",
\t\t\t\t\tSource = "Input",
\t\t\t\t}},
\t\t\t\tZoomAmount = InstanceInput {{
\t\t\t\t\tSourceOp = "AVE_ZoomXform",
\t\t\t\t\tSource = "Size",
\t\t\t\t\tDefault = {zf},
\t\t\t\t}},
\t\t\t}},
\t\t\tOutputs = {{
\t\t\t\tMainOutput1 = InstanceOutput {{
\t\t\t\t\tSourceOp = "AVE_ZoomXform",
\t\t\t\t\tSource = "Output",
\t\t\t\t}},
\t\t\t}},
\t\t\tTools = ordered() {{
\t\t\t\tAVE_ZoomXform = Transform {{
\t\t\t\t\tCtrlWZoom = false,
\t\t\t\t\tInputs = {{
\t\t\t\t\t\tSize = Input {{ Value = {zf}, }},
\t\t\t\t\t\tEdges = Input {{ Value = 1, }},
\t\t\t\t\t}},
\t\t\t\t}},
\t\t\t}},
\t\t}},
\t}},
\tActiveTool = "AVE_PunchZoom"
}}
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(lua, encoding="utf-8")
    return output_path


def export_freeze_emphasis_template(output_path: Path, saturation: float = 0.25, zoom_factor: float = 1.08) -> Path:
    """Export a reusable Fusion dramatic freeze-frame emphasis macro (desaturate + slight zoom)."""
    sat = round(max(0.0, min(1.0, saturation)), 3)
    zf = round(max(1.0, min(1.4, zoom_factor)), 3)
    lua = f"""{{
\tTools = ordered() {{
\t\tAVE_FreezeEmphasis = MacroOperator {{
\t\t\tInputs = ordered() {{
\t\t\t\tMainInput1 = InstanceInput {{
\t\t\t\t\tSourceOp = "AVE_FreezeGrade",
\t\t\t\t\tSource = "Input",
\t\t\t\t}},
\t\t\t}},
\t\t\tOutputs = {{
\t\t\t\tMainOutput1 = InstanceOutput {{
\t\t\t\t\tSourceOp = "AVE_FreezeXform",
\t\t\t\t\tSource = "Output",
\t\t\t\t}},
\t\t\t}},
\t\t\tTools = ordered() {{
\t\t\t\tAVE_FreezeGrade = ColorCorrector {{
\t\t\t\t\tInputs = {{
\t\t\t\t\t\tWheelSaturation1 = Input {{ Value = {sat}, }},
\t\t\t\t\t\tMasterRGBContrast = Input {{ Value = 1.12, }},
\t\t\t\t\t}},
\t\t\t\t}},
\t\t\t\tAVE_FreezeXform = Transform {{
\t\t\t\t\tInputs = {{
\t\t\t\t\t\tInput = Input {{ SourceOp = "AVE_FreezeGrade", Source = "Output", }},
\t\t\t\t\t\tSize = Input {{ Value = {zf}, }},
\t\t\t\t\t}},
\t\t\t\t}},
\t\t\t}},
\t\t}},
\t}},
\tActiveTool = "AVE_FreezeEmphasis"
}}
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(lua, encoding="utf-8")
    return output_path


def export_impact_vignette_template(output_path: Path, gain: float = 0.65) -> Path:
    """Export a reusable Fusion dramatic vignette emphasis `.setting` macro."""
    g = round(max(0.2, min(0.95, gain)), 3)
    lua = f"""{{
\tTools = ordered() {{
\t\tAVE_ImpactVignette = MacroOperator {{
\t\t\tInputs = ordered() {{
\t\t\t\tMainInput1 = InstanceInput {{
\t\t\t\t\tSourceOp = "AVE_VignetteCC",
\t\t\t\t\tSource = "Input",
\t\t\t\t}},
\t\t\t}},
\t\t\tOutputs = {{
\t\t\t\tMainOutput1 = InstanceOutput {{
\t\t\t\t\tSourceOp = "AVE_VignetteCC",
\t\t\t\t\tSource = "Output",
\t\t\t\t}},
\t\t\t}},
\t\t\tTools = ordered() {{
\t\t\t\tAVE_VignetteMask = EllipseMask {{
\t\t\t\t\tInputs = {{
\t\t\t\t\t\tInvert = Input {{ Value = 1, }},
\t\t\t\t\t\tSoftEdge = Input {{ Value = 0.25, }},
\t\t\t\t\t\tWidth = Input {{ Value = 0.85, }},
\t\t\t\t\t\tHeight = Input {{ Value = 0.85, }},
\t\t\t\t\t}},
\t\t\t\t}},
\t\t\t\tAVE_VignetteCC = ColorCorrector {{
\t\t\t\t\tInputs = {{
\t\t\t\t\t\tEffectMask = Input {{ SourceOp = "AVE_VignetteMask", Source = "Mask", }},
\t\t\t\t\t\tMasterRGBGain = Input {{ Value = {g}, }},
\t\t\t\t\t}},
\t\t\t\t}},
\t\t\t}},
\t\t}},
\t}},
\tActiveTool = "AVE_ImpactVignette"
}}
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(lua, encoding="utf-8")
    return output_path


def export_all_creative_fusion_templates(templates_dir: Path, zoom_factor: float = 1.18) -> dict[str, str]:
    """Export all reusable Phase 10 Fusion `.setting` templates and return `{name: path}`."""
    templates_dir.mkdir(parents=True, exist_ok=True)
    return {
        "punch_zoom": str(export_punch_zoom_template(templates_dir / "ave_punch_zoom.setting", zoom_factor=zoom_factor)),
        "freeze_emphasis": str(export_freeze_emphasis_template(templates_dir / "ave_freeze_emphasis.setting")),
        "impact_vignette": str(export_impact_vignette_template(templates_dir / "ave_impact_vignette.setting")),
    }
