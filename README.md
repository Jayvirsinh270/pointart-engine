# PointArt Engine

A local-first, Python-based **procedural 2D graphics and point-driven image editing engine** with a **PySide6** desktop interface.

Instead of editing flat pixels or generating uneditable flattened images, **PointArt Engine** converts 2D images, sketches, and point distributions into **structured, point-anchored geometry**—so every curve, outline, and region can be inspected, reshaped by moving points, exported as layered **SVG**, or extruded into **3D `.obj` meshes**.

---

## Why PointArt Engine?

- **Edit Images Using Points, Not Just Pixels**: Turn photos and character art into smooth point-interpolated shading + **editable cubic Bézier outline dots** (`•──•──•`), or drag proportional **Warp Radius** brushes to reshape hair, contours, and proportions cleanly.
- **Inspect Every Geometry Stage**: Toggle individual layers (**Points**, **Neighbor Edges**, **Clusters & Noise**, **Shape Boundaries**, **Point Mesh**) to see exactly how raw points become finished vector art.
- **Clean Layered Architecture**: The core geometry engine (`engine/`) and optional intelligence layer (`ai/`) are completely independent of the `PySide6` desktop UI (`app/`).
- **100% Local & Privacy-First**: Runs offline on a standard Windows 11 laptop (no cloud API keys or subscriptions required).

---

## Key Capabilities

- **Smooth Shading + Bézier Outlines (`Import 2D Image (Smooth + Bezier Outlines)...`)**: Combines Gouraud barycentric point-color interpolation with sharp Catmull-Rom cubic Bézier edge outlines.
- **Editable Vector Outlines (`Import 2D Image (Vector Outlines)...`)**: Quantizes color regions and extracts DoG + CIELAB fine-detail strokes as ordered dots. Includes **Lock Edit to Nearest Outline**, **Draw New Hair / Detail**, **`Ctrl+Z` Undo**, and **Reset**.
- **Detail-Aware Point Mesh (`Import 2D Image (Point Mesh)...`)**: Places points densely along CIELAB edges and high-variance regions (with optional **ML Face/Subject Priority**), triangulates with `scipy.spatial.Delaunay`, and supports real-time proportional point warping.
- **Procedural Object Builder**: Type `house`, `bird`, `tree`, `car`, `boat`, `star`, `fish`, `human`, or multi-object prompts (e.g. `house and tree`) to build dot-snapped multi-part shapes on a structured grid.
- **Layered SVG & 3D `.obj` Export**: Export clean `<g>`-layered SVGs (with `evenodd` hole support and cubic Bézier curves) or extrude closed 2D parts with authored depth into watertight 3D triangle meshes.

---

## Quick Start (Windows / Python 3.13)

> **Note**: Python **3.13** is recommended because `PySide6` / `shiboken6` prebuilt wheels are not yet available for Python 3.15.

```powershell
# 1. Create and activate virtual environment
py -3.13 -m venv .venv

# 2. Install pinned dependencies
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. Launch the desktop application
.\.venv\Scripts\python.exe -m app.main
```

### Run Tests & Examples

```powershell
# Run the full test suite (97 tests)
.\.venv\Scripts\python.exe -m pytest -v

# Example CLI scripts
.\.venv\Scripts\python.exe examples\image_to_outlines_demo.py
.\.venv\Scripts\python.exe examples\image_to_point_mesh_demo.py
.\.venv\Scripts\python.exe examples\extrude_3d_demo.py --prompt bird
.\.venv\Scripts\python.exe examples\eval_segmentation.py
```

---

## Project Structure

```text
PointArt_Engine/
├── app/                         # PySide6 desktop UI (canvas, layers, controls)
├── engine/                      # GUI-independent core geometry engine
│   ├── data/                    # PointSet, Shape, Scene
│   ├── generation/              # Grid, Uniform, Poisson-disk sampling
│   ├── spatial/                 # cKDTree neighbors & DBSCAN clustering
│   ├── geometry/                # Concave hulls, outlines, Delaunay PointMesh, 3D extrusion
│   ├── image/                   # Sketch loading, normalization, foreground masks
│   ├── procedural/              # Dot-snapped multi-part object builders
│   ├── pipeline/                # End-to-end processing pipelines
│   ├── export/                  # Layered SVG & PointMesh/Outline exporters
│   └── visualization/           # Matplotlib debug plotting helpers
├── ai/                          # Optional ML segmentation, priority maps & benchmarks
├── examples/                    # Runnable CLI & visualization demos
├── tests/                       # Pytest unit & offscreen UI smoke tests
├── PointArtEngine_Documentation/ # Architecture, roadmap & coding standards
├── requirements.txt
└── work_log.md
```

---

## License

This project is free for **personal, educational, and non-commercial use** (including viewing and modifying the source code) under the **PolyForm Noncommercial License 1.0.0** (`PolyForm-Noncommercial-1.0.0`).

Commercial use is **not** free and requires a separate commercial license.
- **Commercial Licensing Inquiries**: [Submit Commercial License Request Form](YOUR_GOOGLE_FORM_LINK) *(replace with your Google Form URL)*
