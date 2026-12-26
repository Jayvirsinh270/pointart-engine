"""Milestone 1 demo: nested RETR_TREE contour extraction -> cubic Bezier mm fabrication SVG."""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.export import export_fabrication_svg
from engine.geometry import extract_mask_contours

SVG_NS = "{http://www.w3.org/2000/svg}"


def build_nested_logo_mask(size: int = 320) -> np.ndarray:
    """Create a 4-level nested logo mask: outer frame -> hole -> ring island -> center hole."""
    mask = np.zeros((size, size), dtype=np.uint8)
    # Depth 0: outer rounded/rectangular badge
    cv2.rectangle(mask, (20, 20), (300, 300), 255, thickness=-1)
    # Depth 1: cutout inside badge
    cv2.rectangle(mask, (55, 55), (265, 265), 0, thickness=-1)
    # Depth 2: circular island inside cutout ("O" logo)
    cv2.circle(mask, (160, 160), 75, 255, thickness=-1)
    # Depth 3: hole inside "O" logo
    cv2.circle(mask, (160, 160), 38, 0, thickness=-1)
    return mask


def main() -> None:
    mask = build_nested_logo_mask()
    result = extract_mask_contours(mask, min_area=50.0, flip_y=True, use_tree_hierarchy=True)

    output_path = Path("fabrication_logo_100mm.svg")
    export_fabrication_svg(
        {"CUT": result.shapes},
        output_path,
        target_width_mm=100.0,
        padding_mm=2.0,
        fit_bezier=True,
        bezier_tolerance_mm=0.25,
        calibration_square_mm=10.0,
    )

    root = ET.parse(output_path).getroot()
    paths = root.findall(f".//{SVG_NS}path")
    total_beziers = sum(p.attrib["d"].count("C ") for p in paths)
    print(f"Wrote: {output_path.resolve()}")
    print(f"Retrieval mode: {result.metadata['retrieval_mode']}")
    print(f"Extracted shapes: {len(result.shapes)} (depths={[s.metadata['hierarchy_depth'] for s in result.shapes]})")
    print(f"SVG dimensions: {root.attrib['width']} x {root.attrib['height']} (viewBox='{root.attrib['viewBox']}')")
    print(f"Cubic Bezier 'C' segments: {total_beziers}")
    print(f"Groups: {[g.attrib['id'] for g in root.findall(f'{SVG_NS}g')]}")


if __name__ == "__main__":
    main()
