# Img2Img Diffusions Flask App

This is a simple Flask web application that uses the `diffusers` library to perform image-to-image transformations using Stable Diffusion models.

## Setup

### 1. Prerequisites
- Python 3.10+
- An NVIDIA GPU with CUDA installed.

### 2. Download Models
This project requires two model files. Create a `models` folder in the project root and place the following files inside it:

- `pixelArtDiffusionXL_spriteShaper.safetensors`
- `slatePencilMix_v10.safetensors`

**Important:** These large model files should not be committed to Git.

### 3. Installation

1.  Create and activate a virtual environment:
    ```bash
    python -m venv .venv
    # On Windows
    .venv\Scripts\activate
    # On macOS/Linux
    source .venv/bin/activate
    ```

2.  Install the required packages:
    ```bash
    pip install -r requirements.txt
    ```

### 4. Running the Application

```bash
python app.py
```

The application will be available at `http://127.0.0.1:5000`.
