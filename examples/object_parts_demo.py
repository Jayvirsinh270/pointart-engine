"""Phase 9 demo: hierarchical object-part selection, editing, and independent SVG export."""

from __future__ import annotations

import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.generation import generate_grid_points
from engine.procedural import build_scene_from_prompt


def main() -> None:
    """Demonstrate bird & human object-part hierarchies and independent part export."""
    grid = generate_grid_points(count=3600, bounds=(0.0, 0.0, 16.0, 9.0))

    for obj_name, root_part, sub_part in (
        ("bird", "body", "head"),
        ("human", "torso", "arm_right"),
    ):
        scene = build_scene_from_prompt(obj_name, grid)
        descendants = [s.shape_id for s in scene.get_descendants(root_part)]
        print(f"[{obj_name}] root='{root_part}' -> descendants={descendants}")

        edited = (
            scene.select_part(sub_part)
            .update_part_style(sub_part, {"fill": "#ff006e"})
            .translate_part(sub_part, dx=0.4, dy=0.2, include_children=True)
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            part_svg = edited.export_part_svg(
                sub_part,
                Path(tmp_dir) / f"{obj_name}_{sub_part}.svg",
                include_children=True,
            )
            root = ET.parse(part_svg).getroot()
            exported_ids = [
                el.attrib.get("id")
                for el in root.findall(".//{http://www.w3.org/2000/svg}path")
            ]
            print(f"[{obj_name}] exported part '{sub_part}' independently -> SVG paths={exported_ids}")


if __name__ == "__main__":
    main()
