"""Scene data model with hierarchical object-part organization."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from shapely import affinity

from engine.data.point_set import PointSet
from engine.data.shape import Shape


@dataclass(frozen=True)
class Scene:
    """Immutable container for a PointArt scene with hierarchical object parts.

    Preserves ``original_point_set`` and produces new ``Scene`` instances on edits
    such as selecting, restyling, or translating individual parts.

    Attributes:
        shapes: Tuple of ``Shape`` objects with unique non-empty ``shape_id``s.
        original_point_set: Optional original input ``PointSet``.
        derived_point_sets: Named derived ``PointSet``s (e.g. clustered or sampled).
        selected_part_id: Currently selected ``shape_id``, or None.
        settings: Processing settings used to reproduce the scene.
        metadata: Additional scene-level metadata.
    """

    shapes: tuple[Shape, ...] = ()
    original_point_set: PointSet | None = None
    derived_point_sets: dict[str, PointSet] = field(default_factory=dict)
    selected_part_id: str | None = None
    settings: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        shapes_tuple = tuple(self.shapes)
        seen_ids: set[str] = set()
        for shape in shapes_tuple:
            if not isinstance(shape, Shape):
                raise TypeError(f"Expected Shape instances, got {type(shape).__name__}.")
            if not shape.shape_id or not shape.shape_id.strip():
                raise ValueError("Every Shape in a Scene must have a non-empty shape_id.")
            if shape.shape_id in seen_ids:
                raise ValueError(f"Duplicate shape_id in Scene: '{shape.shape_id}'.")
            seen_ids.add(shape.shape_id)

        if self.selected_part_id is not None and self.selected_part_id not in seen_ids:
            raise ValueError(
                f"selected_part_id '{self.selected_part_id}' does not exist in Scene."
            )

        object.__setattr__(self, "shapes", shapes_tuple)
        object.__setattr__(self, "derived_point_sets", dict(self.derived_point_sets))
        object.__setattr__(self, "settings", dict(self.settings))
        object.__setattr__(self, "metadata", dict(self.metadata))

    def get_shape(self, shape_id: str) -> Shape:
        """Return the Shape matching ``shape_id`` or raise KeyError."""
        for shape in self.shapes:
            if shape.shape_id == shape_id:
                return shape
        raise KeyError(f"Shape '{shape_id}' not found in Scene.")

    def get_children(self, parent_id: str | None) -> list[Shape]:
        """Return direct child Shapes whose ``parent_id`` matches."""
        return [shape for shape in self.shapes if shape.parent_id == parent_id]

    def get_descendants(self, parent_id: str) -> list[Shape]:
        """Return all descendant Shapes under ``parent_id`` in breadth-first order."""
        self.get_shape(parent_id)
        descendants: list[Shape] = []
        queue = [parent_id]
        visited = {parent_id}
        while queue:
            current = queue.pop(0)
            for child in self.get_children(current):
                if child.shape_id not in visited:
                    visited.add(child.shape_id)
                    descendants.append(child)
                    queue.append(child.shape_id)
        return descendants

    def select_part(self, shape_id: str | None) -> Scene:
        """Return a new Scene with ``selected_part_id`` updated."""
        return Scene(
            shapes=self.shapes,
            original_point_set=self.original_point_set,
            derived_point_sets=self.derived_point_sets,
            selected_part_id=shape_id,
            settings=self.settings,
            metadata=self.metadata,
        )

    def update_part_style(self, shape_id: str, style_updates: dict[str, Any]) -> Scene:
        """Return a new Scene with updated style attributes on ``shape_id``."""
        self.get_shape(shape_id)
        updated_shapes: list[Shape] = []
        for shape in self.shapes:
            if shape.shape_id == shape_id:
                new_style = dict(shape.style)
                new_style.update(style_updates)
                updated_shapes.append(
                    Shape(
                        geometry=shape.geometry,
                        shape_id=shape.shape_id,
                        shape_type=shape.shape_type,
                        boundary_points=shape.boundary_points,
                        parent_id=shape.parent_id,
                        child_ids=shape.child_ids,
                        style=new_style,
                        metadata=shape.metadata,
                    )
                )
            else:
                updated_shapes.append(shape)

        return Scene(
            shapes=tuple(updated_shapes),
            original_point_set=self.original_point_set,
            derived_point_sets=self.derived_point_sets,
            selected_part_id=self.selected_part_id,
            settings=self.settings,
            metadata=self.metadata,
        )

    def translate_part(
        self,
        shape_id: str,
        dx: float,
        dy: float,
        *,
        include_children: bool = True,
    ) -> Scene:
        """Return a new Scene with ``shape_id`` (and optionally its children) translated."""
        target = self.get_shape(shape_id)
        target_ids = {target.shape_id}
        if include_children:
            target_ids.update(child.shape_id for child in self.get_descendants(shape_id))

        updated_shapes: list[Shape] = []
        for shape in self.shapes:
            if shape.shape_id in target_ids:
                moved_geom = affinity.translate(shape.geometry, xoff=float(dx), yoff=float(dy))
                moved_boundary = None
                if shape.boundary_points is not None:
                    shifted_pts = shape.boundary_points.points.copy()
                    shifted_pts[:, 0] += float(dx)
                    shifted_pts[:, 1] += float(dy)
                    moved_boundary = PointSet(
                        points=shifted_pts,
                        point_ids=shape.boundary_points.point_ids,
                        coordinate_system=shape.boundary_points.coordinate_system,
                        attributes=shape.boundary_points.attributes,
                        metadata=shape.boundary_points.metadata,
                    )
                updated_shapes.append(
                    Shape(
                        geometry=moved_geom,
                        shape_id=shape.shape_id,
                        shape_type=shape.shape_type,
                        boundary_points=moved_boundary,
                        parent_id=shape.parent_id,
                        child_ids=shape.child_ids,
                        style=shape.style,
                        metadata=shape.metadata,
                    )
                )
            else:
                updated_shapes.append(shape)

        return Scene(
            shapes=tuple(updated_shapes),
            original_point_set=self.original_point_set,
            derived_point_sets=self.derived_point_sets,
            selected_part_id=self.selected_part_id,
            settings=self.settings,
            metadata=self.metadata,
        )

    def to_layer_dict(self) -> dict[str, list[Shape]]:
        """Group Scene shapes into named layers for structured SVG export."""
        layers: dict[str, list[Shape]] = {}
        for shape in self.shapes:
            layer_name = str(shape.metadata.get("layer", shape.shape_type or "default"))
            layers.setdefault(layer_name, []).append(shape)
        return layers

    def export_part_svg(
        self,
        shape_id: str,
        output_path: str | Path,
        *,
        include_children: bool = True,
    ) -> Path:
        """Export a single part (and optionally its child parts) to SVG."""
        from engine.export.svg_exporter import export_shapes_to_svg

        root_shape = self.get_shape(shape_id)
        part_shapes = [root_shape]
        if include_children:
            part_shapes.extend(self.get_descendants(shape_id))
        return export_shapes_to_svg({shape_id: part_shapes}, output_path)

    def export_scene_svg(self, output_path: str | Path) -> Path:
        """Export the entire Scene with preserved layers to SVG."""
        from engine.export.svg_exporter import export_shapes_to_svg

        return export_shapes_to_svg(self.to_layer_dict(), output_path)
