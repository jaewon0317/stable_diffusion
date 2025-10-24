# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Flask web application for AI-powered photo transformations using Stable Diffusion models. Users upload photos (typically with green screen backgrounds), select a style (pixel art or sketch), and receive 4 AI-generated variations. Selected images can be downloaded via QR code bundles.

## Prerequisites

- Python 3.10+
- **Dual NVIDIA GPUs** with CUDA 12.1 (models distributed across GPU 0 and GPU 1)
- Model files manually placed in `models/` directory:
  - `pixelArtDiffusionXL_spriteShaper.safetensors` (SDXL for pixel style)
  - `slatePencilMix_v10.safetensors` (SD1.5 for sketch style)

## Development Commands

### Environment Setup
```bash
# Create virtual environment
python -m venv .venv

# Activate virtual environment (Windows)
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Running the Application
```bash
python app.py
```
Server runs at `http://0.0.0.0:5000` (accessible via `http://192.168.137.1:5000` on local network)

## Architecture

### Backend (app.py)

**Multi-GPU Pipeline Management:**
- Two Stable Diffusion pipelines loaded at startup via `preload_models()`, each pinned to separate GPU:
  - `pixel`: SDXL on `cuda:0` using `StableDiffusionXLImg2ImgPipeline` + DPMSolverMultistepScheduler (Karras)
  - `sketch`: SD1.5 on `cuda:1` using `StableDiffusionControlNetImg2ImgPipeline` + EulerAncestralDiscreteScheduler
- Models loaded from local `.safetensors` via `from_single_file()`
- Memory optimizations: VAE tiling enabled, xFormers (with fallback to attention slicing)

**Image Processing Flow (`/transform-image`):**
1. Receives: `{imageData: base64, style: 'pixel'|'sketch', num: 1-4, seed?: int, preprocessor?: string}`
2. Green screen removal via `remove_green_bg()` using HSV chroma keying (35-85 hue range)
   - Morphological operations clean mask noise
   - Returns subject composited on white background + alpha mask
3. Resize to style-specific dimensions:
   - **Pixel**: 1024x1024 (SDXL optimal)
   - **Sketch**: 512x512 (SD1.5 optimal)
4. ControlNet preprocessing (sketch only):
   - Default: HED (soft edge) via `HEDdetector` from `lllyasviel/Annotators`
   - Alternatives: `canny` (CannyDetector) or `lineart` (LineartDetector)
   - Control image passed to pipeline with configurable weight/start/end params
5. Batch generation with per-image seed offsets (4 variations by default)
6. Alpha mask re-applied to final outputs, composited on white background
7. Returns: `{images: [base64 JPEG...], seed_base: int, seeds: [int...], meta: {...}}`

**Style-Specific Parameters:**
- **Pixel** (app.py:328-341):
  - Prompt: "pixel art, 16-bit, upper body, normal-sized eyes..."
  - Steps: 44, Strength: 0.50, CFG: 5.0
  - No ControlNet used
- **Sketch** (app.py:343-361):
  - Prompt: "pencil portrait, close up, croquis, light hatching..."
  - Steps: 30, Strength: 0.50, CFG: 5.0
  - ControlNet weight: 1.15, active from 0.0 to 0.55 of denoising
  - HED preprocessor from `lllyasviel/sd-controlnet-hed`

**QR Bundle System (`/bundle/create`, `/make-download`):**
- Creates time-limited download bundles (1 hour TTL) in `bundles/<token>/`
- Accepts up to 12 base64 images, saves as files with metadata
- Generates QR code pointing to bundle page (`/b/<token>`)
- Routes:
  - `/b/<token>`: Gallery page with individual image previews
  - `/b/<token>/files/<fname>`: Individual image download
  - `/b/<token>/zip`: Download all images as ZIP
- Automatic cleanup of expired bundles via `_cleanup_expired_bundles()`

**Network Configuration:**
- Hardcoded base URL: `http://192.168.137.1:5000` (for LAN access/QR generation)
- Set via `PUBLIC_BASE` environment variable or hardcoded in `bundle_url` (app.py:495)

### Frontend

**Structure:**
- `templates/index.html`: Single-page app with Font Awesome icons
- `static/script.js`: ES6 class `PhotoStyleConverter` (manages state, API calls, multi-selection)
- `static/style.css`: Custom grid layout with CSS variables

**Key Features:**
- Drag-and-drop image upload with visual feedback
- Style selection chips (sketch/pixel)
- Generates 4 candidate images in horizontal grid (640px tiles)
- Multi-select candidates (click to toggle selection with outline)
- QR modal displays download bundle QR + link
- Loading states with spinner overlays

**API Communication:**
- Transform: `POST ${API_BASE}/transform-image` with `{imageData, style, num: 4}`
- Bundle: `POST ${API_BASE}/make-download` with `{images: [base64...], style}`
- Response: QR data URL + bundle URL

**UI Layout (static/style.css):**
- Left panel: 760px fixed (original image + controls)
- Right panel: Flexible (4-column candidate grid with 640px tiles, 16px gap)
- Grid width: `calc((640px * 4) + (16px * 3))` = 2608px total
- Horizontal scroll enabled if viewport too narrow

## Important Notes

- **GPU pinning critical**: Pixel style expects `cuda:0`, sketch expects `cuda:1` (app.py:209, 222)
- Chroma key thresholds tuned for green screen (app.py:140-141): HSV [35,40,40] to [85,255,255]
- Preprocessing options per style (app.py:360): `softedge` (HED default), `lineart`, `canny`
- xFormers may fail on Windows (Triton dependency); fallback to attention slicing (app.py:254-259)
- Model files gitignored; must be obtained separately
- Korean UI text throughout
- Bundle TTL: 1 hour (configurable via `BUNDLE_TTL_HOURS` in app.py:36)
- CORS enabled for cross-origin requests
