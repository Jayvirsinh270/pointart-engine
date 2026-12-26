"""Single-line centerline tracing via topological skeletonization and graph traversal."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree

_NEIGHBORS_8: tuple[tuple[int, int], ...] = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
)


@dataclass(frozen=True)
class CenterlineStroke:
    """Single ordered open or closed centerline polyline (no double-traced walls)."""

    stroke_id: str
    points: NDArray[np.float64]
    closed: bool = False
    layer: str = "SCORE"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        arr = np.asarray(self.points, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 2 or len(arr) < 2:
            raise ValueError(f"points must have shape (N >= 2, 2), got {arr.shape}.")
        copy = arr.copy()
        copy.flags.writeable = False
        object.__setattr__(self, "points", copy)
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def arc_length(self) -> float:
        diffs = np.diff(self.points, axis=0)
        total = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))
        if self.closed and len(self.points) > 2:
            total += float(
                np.hypot(
                    self.points[0, 0] - self.points[-1, 0],
                    self.points[0, 1] - self.points[-1, 1],
                )
            )
        return total


@dataclass(frozen=True)
class CenterlineResult:
    """Output of skeletonization and graph-based centerline tracing."""

    strokes: list[CenterlineStroke] = field(default_factory=list)
    skeleton_mask: NDArray[np.uint8] = field(
        default_factory=lambda: np.empty((0, 0), dtype=np.uint8)
    )
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def _edge_key(a: tuple[int, int], b: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
    return (a, b) if a <= b else (b, a)


def _polyline_length(pixels: list[tuple[int, int]], *, closed: bool = False) -> float:
    if len(pixels) < 2:
        return 0.0
    total = 0.0
    for (r0, c0), (r1, c1) in zip(pixels[:-1], pixels[1:]):
        total += math.hypot(r1 - r0, c1 - c0)
    if closed and len(pixels) > 2:
        total += math.hypot(pixels[0][0] - pixels[-1][0], pixels[0][1] - pixels[-1][1])
    return total


def _build_skeleton_graph(
    skel_bool: NDArray[np.bool_],
) -> dict[tuple[int, int], list[tuple[int, int]]]:
    """Build an 8-connected adjacency graph over non-zero skeleton pixels."""
    coords = np.argwhere(skel_bool)
    pixel_set = {(int(r), int(c)) for r, c in coords}
    adj: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    height, width = skel_bool.shape
    for r, c in pixel_set:
        neighbors: list[tuple[int, int]] = []
        # Prefer orthogonal 4-neighbors first to reduce stair-step diagonal shortcuts.
        for dr, dc in _NEIGHBORS_8:
            nr, nc = r + dr, c + dc
            if 0 <= nr < height and 0 <= nc < width and (nr, nc) in pixel_set:
                neighbors.append((nr, nc))
        if neighbors:
            adj[(r, c)] = neighbors
    return adj


def _bridge_nearby_open_endpoints(
    chains: list[tuple[list[tuple[int, int]], bool]],
    bridge_gap_px: float,
) -> list[tuple[list[tuple[int, int]], bool]]:
    """Join open stroke endpoints within ``bridge_gap_px`` using SciPy cKDTree."""
    if bridge_gap_px <= 0.0 or len(chains) < 2:
        return chains

    active = [[list(pts), closed] for pts, closed in chains]
    merged_any = True
    while merged_any:
        merged_any = False
        endpoints: list[tuple[float, float]] = []
        refs: list[tuple[int, int]] = []  # (chain_idx, end_flag: 0=start, 1=end)
        for idx, (pts, closed) in enumerate(active):
            if closed or len(pts) < 2:
                continue
            endpoints.append((float(pts[0][0]), float(pts[0][1])))
            refs.append((idx, 0))
            endpoints.append((float(pts[-1][0]), float(pts[-1][1])))
            refs.append((idx, 1))

        if len(endpoints) < 2:
            break

        tree = cKDTree(np.asarray(endpoints, dtype=np.float64))
        pairs = sorted(tree.query_pairs(r=float(bridge_gap_px)))
        for i_a, i_b in pairs:
            c_a, end_a = refs[i_a]
            c_b, end_b = refs[i_b]
            if c_a == c_b:
                continue
            pts_a = active[c_a][0]
            pts_b = active[c_b][0]
            if end_a == 0:
                pts_a = list(reversed(pts_a))
            if end_b == 1:
                pts_b = list(reversed(pts_b))
            active[c_a] = [pts_a + pts_b, False]
            active.pop(c_b)
            merged_any = True
            break

    return [(pts, closed) for pts, closed in active]


def trace_skeleton_strokes(
    binary_mask: ArrayLike,
    *,
    min_spur_px: float = 6.0,
    min_stroke_px: float = 8.0,
    bridge_gap_px: float = 0.0,
    flip_y: bool = True,
    layer: str = "SCORE",
) -> CenterlineResult:
    """Thin a binary mask to a 1-px skeleton and trace ordered open/closed strokes.

    Unlike ``cv2.findContours`` (which traces both sides of a stroke as a closed loop),
    this uses topological skeletonization (Lee's method) plus undirected-edge graph
    traversal so intersections (``T`` / ``X``) and single strokes stay clean.
    """
    from skimage.morphology import skeletonize

    mask_arr = np.asarray(binary_mask)
    if mask_arr.ndim != 2 or mask_arr.size == 0:
        raise ValueError(f"binary_mask must be a non-empty 2D array, got shape {mask_arr.shape}.")

    height = int(mask_arr.shape[0])
    binary_bool = mask_arr > 0
    if not np.any(binary_bool):
        return CenterlineResult(
            strokes=[],
            skeleton_mask=np.zeros_like(mask_arr, dtype=np.uint8),
            warnings=["No foreground pixels found for centerline tracing."],
            metadata={"stroke_count": 0},
        )

    skel_bool = skeletonize(binary_bool, method="lee")
    skel_uint8 = (skel_bool.astype(np.uint8)) * 255
    adj = _build_skeleton_graph(skel_bool)

    visited_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    raw_chains: list[tuple[list[tuple[int, int]], bool, bool]] = []  # (pts, closed, is_spur)

    def _walk_from(
        start: tuple[int, int],
        first_next: tuple[int, int],
    ) -> tuple[list[tuple[int, int]], bool]:
        chain = [start, first_next]
        visited_edges.add(_edge_key(start, first_next))
        prev, curr = start, first_next
        while True:
            nbrs = adj.get(curr, [])
            if len(nbrs) != 2:
                return chain, False
            nxt = nbrs[0] if nbrs[1] == prev else nbrs[1]
            ek = _edge_key(curr, nxt)
            if ek in visited_edges:
                return chain, nxt == start
            visited_edges.add(ek)
            chain.append(nxt)
            prev, curr = curr, nxt
            if curr == start:
                return chain, True

    # 1. Start from endpoints (deg == 1) and junctions (deg >= 3)
    terminal_nodes = [node for node, nbrs in adj.items() if len(nbrs) != 2]
    for node in terminal_nodes:
        for nbr in adj[node]:
            if _edge_key(node, nbr) in visited_edges:
                continue
            pts, is_closed = _walk_from(node, nbr)
            deg_start = len(adj[pts[0]])
            deg_end = len(adj[pts[-1]])
            is_spur = (
                not is_closed
                and ((deg_start == 1 and deg_end >= 3) or (deg_end == 1 and deg_start >= 3))
                and _polyline_length(pts) < float(min_spur_px)
            )
            raw_chains.append((pts, is_closed, is_spur))

    # 2. Trace pure closed cycles (every node has degree 2, e.g. circles / 'O')
    for node, nbrs in adj.items():
        if len(nbrs) != 2:
            continue
        for nbr in nbrs:
            if _edge_key(node, nbr) in visited_edges:
                continue
            pts, is_closed = _walk_from(node, nbr)
            if is_closed and len(pts) > 2 and pts[-1] == pts[0]:
                pts = pts[:-1]
            raw_chains.append((pts, is_closed, False))

    kept_chains: list[tuple[list[tuple[int, int]], bool]] = []
    for pts, is_closed, is_spur in raw_chains:
        if is_spur:
            continue
        if len(pts) < 2:
            continue
        kept_chains.append((pts, is_closed))

    if bridge_gap_px > 0.0:
        kept_chains = _bridge_nearby_open_endpoints(kept_chains, float(bridge_gap_px))

    strokes: list[CenterlineStroke] = []
    for pts, is_closed in kept_chains:
        if _polyline_length(pts, closed=is_closed) < float(min_stroke_px):
            continue
        xy = np.asarray(
            [
                (float(c), float((height - 1) - r) if flip_y else float(r))
                for r, c in pts
            ],
            dtype=np.float64,
        )
        strokes.append(
            CenterlineStroke(
                stroke_id=f"score_{len(strokes)}",
                points=xy,
                closed=is_closed,
                layer=layer,
            )
        )

    warnings: list[str] = []
    if not strokes:
        warnings.append("All skeleton strokes were shorter than min_stroke_px.")

    return CenterlineResult(
        strokes=strokes,
        skeleton_mask=skel_uint8,
        warnings=warnings,
        metadata={
            "method": "lee_skeleton_graph",
            "stroke_count": len(strokes),
            "raw_chain_count": len(raw_chains),
            "pruned_spurs": sum(1 for _, _, s in raw_chains if s),
            "junction_count": sum(1 for _, nbrs in adj.items() if len(nbrs) >= 3),
            "image_size": [int(mask_arr.shape[1]), int(mask_arr.shape[0])],
        },
    )


def extract_sketch_centerlines(
    image_or_path: str | Path | ArrayLike,
    *,
    max_dimension: int = 800,
    use_adaptive_lighting: bool = True,
    dark_foreground: bool = True,
    min_spur_px: float = 6.0,
    min_stroke_px: float = 10.0,
    bridge_gap_px: float = 4.0,
    layer: str = "SCORE",
) -> CenterlineResult:
    """Convert a line-art sketch or photo of a drawing into single-line centerlines."""
    if isinstance(image_or_path, (str, Path)):
        from engine.image.preprocessing import load_sketch_image

        rgb = load_sketch_image(image_or_path)
    else:
        arr = np.asarray(image_or_path)
        if arr.ndim == 2:
            rgb = np.stack((arr, arr, arr), axis=-1).astype(np.uint8, copy=False)
        elif arr.ndim == 3 and arr.shape[2] in (3, 4):
            rgb = arr[:, :, :3].astype(np.uint8, copy=False)
        else:
            raise ValueError(f"Expected 2D/3D RGB(A) image, got shape {arr.shape}.")

    if use_adaptive_lighting:
        from ai.segmentation import AdaptiveSketchSegmenter

        segmenter = AdaptiveSketchSegmenter(
            dark_foreground=dark_foreground,
            max_dimension=max_dimension,
        )
        mask = segmenter.segment_foreground(rgb).mask
    else:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        h, w = gray.shape[:2]
        if max(h, w) > max_dimension:
            scale = max_dimension / float(max(h, w))
            gray = cv2.resize(
                gray,
                (max(16, int(round(w * scale))), max(16, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        flag = cv2.THRESH_BINARY_INV if dark_foreground else cv2.THRESH_BINARY
        _, mask = cv2.threshold(gray, 0, 255, flag + cv2.THRESH_OTSU)

    # Remove tiny 1-2px dust specks before skeletonizing.
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)
    return trace_skeleton_strokes(
        mask,
        min_spur_px=min_spur_px,
        min_stroke_px=min_stroke_px,
        bridge_gap_px=bridge_gap_px,
        flip_y=True,
        layer=layer,
    )


def extract_detail_score_strokes(
    rgb: NDArray[np.uint8],
    fg_mask: NDArray[np.uint8],
    *,
    exclude_mask: NDArray[np.uint8] | None = None,
    min_spur_px: float = 4.0,
    min_stroke_px: float = 8.0,
    bridge_gap_px: float = 4.0,
) -> list[CenterlineStroke]:
    """Extract thin interior detail lines (smiles, noses, fingers, lashes) as SCORE strokes.

    Uses HSV Value with mild DoG so bright saturated colors (e.g. red suits) stay clean
    while subtle pencil/anime lines remain sharp. Excludes solid ``ENGRAVE`` fills so
    dark hair/ink outlines are not double-scored.
    """
    val_f = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 2].astype(np.float32)
    fine = cv2.GaussianBlur(val_f, (0, 0), sigmaX=0.8)
    coarse = cv2.GaussianBlur(val_f, (0, 0), sigmaX=2.8)
    dog = coarse - fine
    line_mask = ((dog > 5.0).astype(np.uint8)) * 255

    # Minimal 1px trim instead of 5x5 erosion so helmet/wing/edge details stay continuous.
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    allowed = cv2.erode(fg_mask, k_erode, iterations=1)
    if exclude_mask is not None:
        k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        excluded = cv2.dilate(exclude_mask, k_dil, iterations=1)
        allowed = cv2.bitwise_and(allowed, cv2.bitwise_not(excluded))

    masked_lines = cv2.bitwise_and(line_mask, allowed)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    masked_lines = cv2.morphologyEx(masked_lines, cv2.MORPH_CLOSE, k_close, iterations=1)

    res = trace_skeleton_strokes(
        masked_lines,
        min_spur_px=min_spur_px,
        min_stroke_px=min_stroke_px,
        bridge_gap_px=bridge_gap_px,
        flip_y=True,
        layer="SCORE",
    )
    return res.strokes
