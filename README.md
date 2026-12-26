# PointArt Engine

A local-first Python + **PySide6** desktop studio that converts photos, illustrations, logos, and hand-drawn sketches into **verified, fabrication-ready vector files (`SVG` / `DXF`)** for laser cutters, Cricut/vinyl cutters, CNC routers, and pen plotters — plus **watertight Binary `STL` files** for 3D printing.

Runs **100% locally** on your computer (no cloud API keys, subscriptions, or per-image credits).

---

## Core Workflow (2 Simple Steps)

### Step 1 — Open Image or Sketch
1. **Photo Cutout (Laser / Sticker)**: Removes backgrounds automatically using optional local ONNX **Smart AI Cutout** (`isnet-general-use` for photos, `isnet-anime` for anime/dark-on-dark characters, `u2net` classic) with a hardened zero-dependency **CIELAB + GrabCut** fallback. Outputs separated **`CUT`** (`#000000`), **`ENGRAVE`** (`#0000ff`, HSV-V ink separation so bright colors don't fuse into black), and fine single-line **`SCORE`** (`#ff0000`) layers.
2. **B&W Logo / Sketch**: Uses `cv2.RETR_TREE` even-odd hierarchy to preserve arbitrary nesting depths (outer frame → hole → island → inner hole) with automatic `shapely.make_valid()` repair and a **White-on-Dark (Invert)** option.
3. **Single-Line Sketch (Plotter / Score)**: Topological thinning (`skimage.morphology.skeletonize`, Lee's method) + graph traversal so strokes never double-trace around intersections (`T` / `X` junctions), with spur pruning and `cKDTree` gap bridging.
4. **Wood Plaque / Halftone (Wallpapers)**: Balances shadows and bright highlights with **CLAHE**, generates staggered 120-column circular halftone dots (exported as native SVG `<circle>` and DXF `CIRCLE` entities) + sharp edge `SCORE` lines inside a rounded plaque frame with optional hanging hole.

*(Additional artistic/dot-geometry modes — Smooth + Bézier Outlines, Vector Outlines, Low-Poly Point Mesh, and procedural dot templates — remain tucked cleanly under **More Modes**.)*

### Step 2 — Preflight & Export Ready Files
- **Fabrication SVG (`mm`)**: Exact `width="...mm" height="...mm"` + matching `viewBox`, corner-preserving **Schneider cubic Bézier (`C`) curves**, `fill-rule="evenodd"`, LightBurn layer colors (`CUT` / `SCORE` / `ENGRAVE` / `CALIBRATION`), rounded outward **Sticker Cut Margin (`mm`)** slider, and optional `10 mm` scale-check square.
- **Fabrication DXF (`mm`, `R2010`)**: `$INSUNITS = 4` (mm) with named CAD layers, native `CIRCLE` entities for halftone dots, inside-out `CUT` order, and optimized `SCORE` order.
- **Preflight Check & Path Optimizer**: Detects duplicate/overlapping segments (double-burn risk), strips tiny specks, auto-closes tiny gaps, flags thin fragile walls (`< 0.8 mm`), cuts inner holes **before** outer perimeters, and sorts/reverses open strokes to slash pen-up/laser travel time.
- **Watertight Binary STL (`mm`, 3D Print)**: Pure-NumPy writer for **Keychain / Embossed Sign** (base plate + keyring hole + raised relief for filament color swap), **Cookie Cutter** (`1.2 mm` blade + `3.5 mm` handle flange), and **Flat Extrusion**.

---

## Quick Start (Windows / Python 3.13)

```powershell
# 1. Create virtual environment
py -3.13 -m venv .venv

# 2. Install core dependencies
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. (Optional) Enable local ONNX Smart AI Cutout (one-time model download)
.\.venv\Scripts\python.exe -m pip install onnxruntime rembg

# 4. Launch the desktop app
.\.venv\Scripts\python.exe -m app.main
```

### Tests & CLI Demos

```powershell
# Run full test suite (129 tests)
.\.venv\Scripts\python.exe -m pytest -v

# Nested 4-level logo -> 100mm LightBurn SVG
.\.venv\Scripts\python.exe examples\fabrication_svg_demo.py

# Photo/Anime cutout -> CUT + ENGRAVE + SCORE SVG (+ sticker margin & laser preview)
.\.venv\Scripts\python.exe examples\photo_cutout_demo.py path\to\image.jpg --model isnet-anime --cut-margin-mm 3.0 --laser-preview preview.png

# Full-frame wallpaper -> halftone Wood Plaque SVG + preview
.\.venv\Scripts\python.exe examples\plaque_demo.py path\to\wallpaper.jpg --width-mm 150 --cols 120 --hole --preview plaque.png

# Preflight + path ordering + R2010 mm DXF export
.\.venv\Scripts\python.exe examples\preflight_dxf_demo.py

# Photo/Cartoon -> watertight Keychain Sign & Cookie Cutter STLs
.\.venv\Scripts\python.exe examples\fabrication_3d_demo.py path\to\image.png --model isnet-anime --width-mm 70
```

---

## Architecture

```text
PointArt_Engine/
├── app/                   # PySide6 desktop UI (guided 2-step sidebar, canvas, previews)
├── engine/                # Strictly GUI-independent geometry & fabrication core
│   ├── data/              # PointSet, Shape, Scene
│   ├── generation/        # Grid, Uniform, Poisson-disk sampling
│   ├── spatial/           # cKDTree neighbors & DBSCAN clustering
│   ├── geometry/          # RETR_TREE contours, Bezier fit, centerline, preflight,
│   │                      # path ordering, Delaunay PointMesh, 3D extrusion & presets
│   ├── image/             # Preprocessing, GrabCut/cutout, Wood Plaque halftones
│   ├── procedural/        # Dot-snapped multi-part shape templates
│   ├── pipeline/          # Orchestrated background pipelines
│   └── export/            # Fabrication mm SVG, R2010 mm DXF, Binary STL exporters
├── ai/                    # Optional lazy-loaded ONNX cutout & PyTorch segmentation
├── examples/              # Runnable CLI demos
├── tests/                 # 129 unit & headless Qt UI tests
├── .github/workflows/     # Windows + Linux headless pytest CI
└── pyproject.toml
```

---

## License

This project is licensed under the **PolyForm Noncommercial License 1.0.0** (`PolyForm-Noncommercial-1.0.0`) — see [LICENSE](LICENSE) for full terms.

Free for personal, educational, and non-commercial use. Commercial use requires a separate commercial license from the author.
