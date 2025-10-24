import torch
# ControlNet과 Canny 전처리를 위한 클래스 import
from diffusers import (
    StableDiffusionImg2ImgPipeline,
    StableDiffusionXLImg2ImgPipeline,
    StableDiffusionControlNetImg2ImgPipeline,
    ControlNetModel,
    EulerAncestralDiscreteScheduler,
    DPMSolverMultistepScheduler
)
from controlnet_aux import CannyDetector
import numpy as np
from PIL import Image
import base64
from io import BytesIO
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS

import time
import cv2  # ← opencv-python-headless 설치돼 있어야 함

from PIL import Image

# === QR/Bundle dependencies ===
import os, re, json, base64, io, zipfile, secrets, datetime
from flask import send_file, send_from_directory, url_for, abort, render_template_string
import qrcode

# === Bundle storage config ===
# === Public base URL (for QR) ===
# 예) set PUBLIC_BASE=http://192.168.137.1:5000
PUBLIC_BASE = os.environ.get("PUBLIC_BASE", "").strip() or None
BUNDLES_DIR = os.path.join(os.path.dirname(__file__), "bundles")
os.makedirs(BUNDLES_DIR, exist_ok=True)

BUNDLE_TTL_HOURS = 1  # 다운로드 링크 유효 시간 (시간)

def _now_utc():
    return datetime.datetime.utcnow()

def _is_token(s: str) -> bool:
    # URL-safe 토큰만 허용
    return bool(re.fullmatch(r"[A-Za-z0-9_\-]{10,64}", s))

def _gen_token() -> str:
    # 추측 어려운 URL-safe 토큰
    return secrets.token_urlsafe(16).replace("-", "_")

def _bundle_dir(token: str) -> str:
    return os.path.join(BUNDLES_DIR, token)

def _load_meta(token: str):
    meta_path = os.path.join(_bundle_dir(token), "meta.json")
    if not os.path.exists(meta_path):
        return None
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)

def _save_meta(token: str, meta: dict):
    meta_path = os.path.join(_bundle_dir(token), "meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

def _dataurl_to_bytes(dataurl: str):
    # data:image/png;base64,xxxx → (bytes, ext)
    if not dataurl.startswith("data:"):
        raise ValueError("not a data URL")
    header, b64 = dataurl.split(",", 1)
    mime = header.split(";")[0][5:]  # "image/png"
    ext = {
        "image/png": ".png",
        "image/jpeg": ".jpg",
        "image/jpg": ".jpg",
        "image/webp": ".webp",
    }.get(mime, ".png")
    return base64.b64decode(b64), ext

def _bundle_expired(meta: dict) -> bool:
    if not meta or "expires_at" not in meta:
        return True
    try:
        expires = datetime.datetime.fromisoformat(meta["expires_at"])
    except Exception:
        return True
    return _now_utc() > expires

def _make_qr_png_data(url: str, box_size=10, border=4, error='M'):
    err = {"L": qrcode.constants.ERROR_CORRECT_L,
           "M": qrcode.constants.ERROR_CORRECT_M,
           "Q": qrcode.constants.ERROR_CORRECT_Q,
           "H": qrcode.constants.ERROR_CORRECT_H}[error]
    qr = qrcode.QRCode(version=None, error_correction=err, box_size=box_size, border=border)
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white").convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()

def _cleanup_expired_bundles():
    # 간단한 수동 청소 함수 (원하면 스케줄러로 주기 호출)
    for token in os.listdir(BUNDLES_DIR):
        d = _bundle_dir(token)
        meta = _load_meta(token)
        if _bundle_expired(meta):
            try:
                # 안전하게 디렉토리 제거
                for root, dirs, files in os.walk(d, topdown=False):
                    for name in files:
                        os.remove(os.path.join(root, name))
                    for name in dirs:
                        os.rmdir(os.path.join(root, name))
                os.rmdir(d)
            except Exception:
                pass


def _to_pil_from_any(x):
    """controlnet_aux 출력이 PIL이든 ndarray든 안전하게 PIL.Image로 변환"""
    if isinstance(x, Image.Image):
        return x.convert("RGB")
    return Image.fromarray(np.asarray(x)).convert("RGB")


def make_generator(device, seed=None):
    if seed is None:
        seed = int(time.time())
    g = torch.Generator(device=device).manual_seed(seed)
    return g, seed

def remove_green_bg(pil_img):
    """
    단순 크로마키 제거. 반환: (subject_on_white_RGB, alpha_mask_PIL)
    alpha는 흰색(255)=사람, 검정(0)=배경
    """
    img = np.array(pil_img.convert("RGB"))
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)

    # 녹색 범위(필요하면 숫자 조금씩 조정)
    lower = np.array([35, 40, 40])   # H,S,V
    upper = np.array([85, 255, 255])

    mask = cv2.inRange(hsv, lower, upper)      # 녹색=255
    mask_inv = cv2.bitwise_not(mask)           # 사람/의상=255

    # 노이즈 정리
    kernel = np.ones((5,5), np.uint8)
    mask_inv = cv2.morphologyEx(mask_inv, cv2.MORPH_OPEN, kernel)
    mask_inv = cv2.morphologyEx(mask_inv, cv2.MORPH_DILATE, kernel, iterations=1)

    # 흰 배경 합성 (파이프라인 입력용)
    white_bg = np.full_like(img, 255)
    subject_on_white = cv2.bitwise_and(img, img, mask=mask_inv)
    bg = cv2.bitwise_and(white_bg, white_bg, mask=cv2.bitwise_not(mask_inv))
    comp = cv2.add(subject_on_white, bg)  # RGB

    # 알파 마스크(PIL)
    alpha = Image.fromarray(mask_inv)  # 0~255
    comp_pil = Image.fromarray(comp)
    return comp_pil, alpha


def hires_fix(pipe, img, prompt, negative_prompt, cfg, device):
    upscale_ratio = cfg.get('upscale_ratio', 1.5)
    w = (int(img.width * upscale_ratio) // 8) * 8
    h = (int(img.height * upscale_ratio) // 8) * 8
    up = img.resize((w, h), Image.Resampling.LANCZOS)

    gen, _ = make_generator(device, cfg.get('seed'))
    out = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        image=up,
        strength=cfg.get('second_strength', 0.22),
        guidance_scale=cfg.get('guidance_scale', 5.0),
        num_inference_steps=max(18, cfg.get('num_inference_steps', 36)//2),
        generator=gen
    ).images[0]
    return out

app = Flask(__name__, template_folder='templates', static_folder='static')
CORS(app)

# --- ControlNet 전처리기 초기화 ---
# Canny Edge 감지를 위한 객체를 미리 생성해 둡니다.
canny_detector = CannyDetector()

# 모델 경로 설정 (프로젝트 내부 'models' 폴더를 보도록 수정)
model_paths = {
    'pixel': r'models/pixelArtDiffusionXL_spriteShaper.safetensors',
    'sketch': r'models/slatePencilMix_v10.safetensors'
}

# 파이프라인 캐시
pipelines = {}

def load_pipeline(style):
    """특정 스타일의 파이프라인을 로드하고 반환"""
    print(f"Loading model for style: {style}")

    common_pipe_kwargs = {
        "torch_dtype": torch.float16,
        "use_safetensors": True,
        "safety_checker": None,     # 전시 용도: 과검열 방지
        "feature_extractor": None,
    }

    if style == 'pixel':
        device = "cuda:0"
        torch.cuda.set_device(0)
        pipe = StableDiffusionXLImg2ImgPipeline.from_single_file(
            model_paths[style],
            **common_pipe_kwargs
        )
        # SDXL 권장: DPM++ Karras
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            pipe.scheduler.config, use_karras_sigmas=True
        )

    # --- SKETCH PIPELINE ---
    elif style == 'sketch':
        device = "cuda:1"
        torch.cuda.set_device(1)

        # ★ ControlNet: lineart(v1.1) - SD1.5 호환
        controlnet = ControlNetModel.from_pretrained(
            "lllyasviel/sd-controlnet-hed",  # ← SD1.5용 HED
            torch_dtype=torch.float16
        )

        pipe = StableDiffusionControlNetImg2ImgPipeline.from_single_file(
            model_paths[style],  # 네가 쓰는 SD1.5 스케치 체크포인트
            controlnet=controlnet,
            torch_dtype=torch.float16,
            use_safetensors=True,
            safety_checker=None,
            feature_extractor=None,
        )
        pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)

    else:
        raise ValueError(f"Unknown style: {style}")

    if torch.cuda.is_available():
        pipe.to(device)
        print(f"Model loaded on {device}")
    else:
        pipe.to("cpu")
        print("CUDA not available, using CPU")

    # 안정화/메모리
    pipe.enable_vae_tiling()

    try:
        pipe.enable_xformers_memory_efficient_attention()
        print("xFormers memory efficient attention enabled.")
    except Exception as e:
        print(f"xFormers/Triton not available: {e}")
        pipe.enable_attention_slicing()

    return pipe

def get_pipeline(style):
    """캐시된 파이프라인 반환"""
    return pipelines.get(style)

def preload_models():
    """앱 시작 시 모든 모델을 각 GPU에 미리 로드"""
    print("=" * 60)
    print("Starting model preloading...")
    print("=" * 60)

    for style in ['pixel', 'sketch']:
        try:
            pipelines[style] = load_pipeline(style)
            print(f"✓ {style} model loaded successfully")
        except Exception as e:
            print(f"✗ Failed to load {style} model: {e}")
            raise

    print("=" * 60)
    print("All models loaded successfully!")
    print("=" * 60)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/transform-image', methods=['POST'])
def transform_image():
    """
    입력: { imageData: dataURL, style: 'pixel'|'sketch', num?: 1~4, seed?: int, preprocessor?: 'softedge'|'lineart'|'canny' }
    출력: { images: [base64png,...], seed_base, seeds:[...], meta:{...} }
    """
    # ---------- 0) 입력 파싱/검증 ----------
    data = request.json or {}
    image_data = data.get('imageData')
    style = data.get('style')
    num = int(data.get('num', 4))
    num = max(1, min(4, num))  # 안전 가드

    if not image_data or not style:
        return jsonify({'error': 'imageData/style is required'}), 400

    try:
        b64 = image_data.split(';base64,', 1)[1]
        init_image_raw = Image.open(BytesIO(base64.b64decode(b64))).convert("RGB")
    except Exception as e:
        return jsonify({'error': f'Invalid image data: {e}'}), 400

    # ---------- 1) 파이프라인 확보 ----------
    pipe = get_pipeline(style)
    if pipe is None:
        return jsonify({'error': f'Pipeline for style "{style}" is not loaded'}), 500

    # ---------- 2) 공통 네거티브 ----------
    negative_prompt = (
        "realistic, photo, hyperrealistic, skin pores, blur, low quality, "
        "jpeg artifacts, extra fingers, extra limbs, disfigured, beard, mustache, stubble"
    )

    # ---------- 3) 크로마키 제거 → 흰 배경 합성 ----------
    subject_white, alpha_mask = remove_green_bg(init_image_raw)
    subject_white = subject_white.convert("RGB")  # 안전 가드
    control_image = None

    # ---------- 4) 스타일별 설정 ----------
    if style == 'pixel':
        device = "cuda:0"
        # SDXL는 큰 해상도가 안정적. 배치 속도를 위해 896~1024 권장
        subject_white = subject_white.resize((1024, 1024), Image.Resampling.LANCZOS)
        prompt = (
            "pixel art, 16-bit, upper body, normal-sized eyes, proportional eyes, "
            "clean outline, limited palette, crisp dithering, plain background"
        )
        params = {
            'num_inference_steps': 44,
            'strength': 0.50,
            'guidance_scale': 5.0,
            'use_hires': False,  # ★ 배치 속도 위해 후보단계에서는 끔(선택 후에만 켜는 게 좋음)
        }

    elif style == 'sketch':
        device = "cuda:1"
        # SD1.5 + ControlNet 권장 입력
        subject_white = subject_white.resize((512, 512), Image.Resampling.LANCZOS)
        prompt = (
            "pencil portrait, close up, croquis, light hatching, cross-hatching, paper grain, "
            "monochrome, korean face, looking at viewer, soft lighting, normal-sized eyes"
        )
        negative_prompt += ", cartoon, painting, illustration, heavy shading, smudging, blurred, depth of field, dof"

        params = {
            "num_inference_steps": 30,
            "strength": 0.50,
            "guidance_scale": 5.0,
            "control_weight": 1.15,
            "control_start": 0.0,
            "control_end": 0.55,
            "preprocessor": data.get("preprocessor", "softedge")  # 'softedge'|'lineart'|'canny'
        }

        # ControlNet 전처리 생성
        try:
            np_img = np.array(subject_white)
            pre = params["preprocessor"]
            if pre == "canny":
                out = canny_detector(np_img, low_threshold=100, high_threshold=200, output_type="pil")
                control_image = _to_pil_from_any(out)
            elif pre == "lineart":
                from controlnet_aux import LineartDetector
                det = LineartDetector.from_pretrained("lllyasviel/Annotators")
                control_image = _to_pil_from_any(det(np_img))
            else:  # softedge (HED)
                from controlnet_aux import HEDdetector
                det = HEDdetector.from_pretrained("lllyasviel/Annotators")
                control_image = _to_pil_from_any(det(np_img))
            control_image = control_image.resize(subject_white.size, Image.NEAREST).convert("RGB")
        except Exception as e:
            print(f"[WARN] control_image build failed: {e}")
            control_image = None
    else:
        return jsonify({'error': f'Unknown style: {style}'}), 400

    # ---------- 5) 시드(배치 다양성) ----------
    seed_base = int(data.get('seed', int(time.time())))
    # 배치 다양성: 시드 목록 생성 (Diffusers는 같은 seed로도 배치 다양하지만 확실히 다르게 하려면 리스트 사용)
    gens = [torch.Generator(device=device).manual_seed(seed_base + i) for i in range(num)]

    # ---------- 6) 파이프라인 호출 ----------
    try:
        pipe_args = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "image": subject_white,
            "num_inference_steps": params['num_inference_steps'],
            "strength": params['strength'],
            "guidance_scale": params['guidance_scale'],
            "num_images_per_prompt": 1,  # generator 리스트를 쓰니 1씩 반복 호출
        }
        if style == "sketch":
            pipe_args["eta"] = 0.0
            if control_image is not None:
                pipe_args["control_image"] = control_image
                pipe_args["controlnet_conditioning_scale"] = params["control_weight"]
                pipe_args["control_guidance_start"] = params["control_start"]
                pipe_args["control_guidance_end"] = params["control_end"]

        # 배치 생성: 시드/제너레이터 각각으로 1장씩 생성
        pil_results = []
        for g in gens:
            pipe_args["generator"] = g
            out = pipe(**pipe_args)
            pil_results.append(out.images[0])

        # (선택) 픽셀 스타일의 후보단계에서는 고급 후처리 생략. 선택 후 1장에만 하이레스/팔레트 권장.
        # ---------- 7) 흰 배경 합성 + base64 인코딩 ----------
        b64_list = []
        for im in pil_results:
            # 1) 원본을 RGB로
            im_rgb = im.convert("RGB")
            # 2) 크로마키에서 만든 알파 마스크를 이미지 크기에 맞춤
            am = alpha_mask.resize(im_rgb.size, Image.Resampling.LANCZOS)
            # 3) 흰 배경 캔버스 생성
            white_bg = Image.new("RGB", im_rgb.size, (255, 255, 255))
            # 4) 흰 배경 위에 사람 부분만 덮어쓰기(마스크로 합성)
            white_bg.paste(im_rgb, mask=am)
            # 5) JPG(또는 알파 없는 PNG)로 인코딩
            buf = BytesIO()
            # JPG 저장 (용량 작고 브라우저 호환성 좋음)
            white_bg.save(buf, format="JPEG", quality=95)
            b64_list.append("data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8"))


    except Exception as e:
        print(f"Error during image generation: {e}")
        return jsonify({'error': f'Image generation failed: {e}'}), 500

    # ---------- 8) 응답 ----------
    return jsonify({
        'images': b64_list,
        'seed_base': seed_base,
        'seeds': [seed_base + i for i in range(num)],
        'meta': {
            'style': style,
            'steps': params['num_inference_steps'],
            'strength': params['strength'],
            'guidance': params['guidance_scale'],
            'control_weight': params.get('control_weight'),
            'preprocessor': params.get('preprocessor'),
        }
    })

@app.route("/bundle/create", methods=["POST"])
def bundle_create():
    """
    Body(JSON): {
      "images": ["data:image/png;base64,....", ...]   # 1~8장 권장
    }
    """
    try:
        payload = request.get_json(force=True)
        imgs = payload.get("images", []) if payload else []
        if not imgs:
            return jsonify({"error": "no images"}), 400
        if len(imgs) > 12:
            return jsonify({"error": "too many images (max 12)"}), 400
    except Exception as e:
        return jsonify({"error": f"bad payload: {e}"}), 400

    token = _gen_token()
    out_dir = _bundle_dir(token)
    os.makedirs(out_dir, exist_ok=True)

    saved_files = []
    for i, dataurl in enumerate(imgs, start=1):
        try:
            raw, ext = _dataurl_to_bytes(dataurl)
        except Exception:
            return jsonify({"error": f"invalid data URL at index {i-1}"}), 400
        fname = f"img_{i:02d}{ext}"
        with open(os.path.join(out_dir, fname), "wb") as f:
            f.write(raw)
        saved_files.append(fname)

    expires_at = (_now_utc() + datetime.timedelta(hours=BUNDLE_TTL_HOURS)).isoformat()
    meta = {
        "created_at": _now_utc().isoformat(),
        "expires_at": expires_at,
        "files": saved_files
    }
    _save_meta(token, meta)

    # 번들 URL & QR 생성
    bundle_url = f"http://192.168.137.1:5000{url_for('bundle_page', token=token)}"
    qr_png = _make_qr_png_data(bundle_url, box_size=10, border=4, error="H")
    qr_b64 = base64.b64encode(qr_png).decode("utf-8")
    qr_dataurl = f"data:image/png;base64,{qr_b64}"

    # 필요 시 만료된 번들 청소 (가벼운 수동 호출)
    _cleanup_expired_bundles()

    return jsonify({
        "token": token,
        "url": bundle_url,
        "qr": qr_dataurl,
        "expires_at": expires_at,
        "count": len(saved_files)
    })

@app.route("/b/<token>")
def bundle_page(token):
    if not _is_token(token):
        abort(404)
    meta = _load_meta(token)
    if not meta or _bundle_expired(meta):
        return render_template_string("""
        <!doctype html><meta charset="utf-8">
        <style>body{font-family:system-ui;padding:40px;text-align:center}</style>
        <h2>링크가 만료되었거나 존재하지 않습니다.</h2>
        """), 404

    files = meta.get("files", [])
    zip_url = url_for("bundle_zip", token=token)
    file_urls = [url_for("bundle_file", token=token, fname=f) for f in files]
    expires = meta.get("expires_at", "-")

    return render_template_string("""
    <!doctype html><meta charset="utf-8">
    <style>
      body{font-family:system-ui;margin:0;padding:24px 16px;background:#fafafa}
      .wrap{max-width:980px;margin:0 auto}
      header{display:flex;justify-content:space-between;align-items:center;margin-bottom:12px}
      .grid{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(220px,1fr))}
      .card{background:#fff;border:1px solid #eee;border-radius:12px;padding:10px;text-align:center}
      img{max-width:100%;border-radius:8px}
      .toolbar{display:flex;gap:10px;justify-content:center;margin:18px 0}
      .btn{padding:9px 14px;border:1px solid #ddd;border-radius:999px;background:#fff;cursor:pointer;text-decoration:none;color:#222}
      .small{color:#666;font-size:12px}
    </style>
    <div class="wrap">
      <header>
        <h3>사진 {{count}}장</h3>
        <div class="small">만료: {{expires}}</div>
      </header>

      <div class="toolbar">
        <a class="btn" href="{{zip_url}}">모두 ZIP으로 받기</a>
      </div>

      <section class="grid">
        {% for u in file_urls %}
        <div class="card">
          <a href="{{u}}" download>
            <img src="{{u}}" alt="photo">
          </a>
          <div class="small" style="margin-top:6px">탭/클릭하여 저장</div>
        </div>
        {% endfor %}
      </section>
    </div>
    """, file_urls=file_urls, count=len(files), zip_url=zip_url, expires=expires)

@app.route("/b/<token>/files/<path:fname>")
def bundle_file(token, fname):
    if not _is_token(token):
        abort(404)
    meta = _load_meta(token)
    if not meta or _bundle_expired(meta):
        abort(404)
    d = _bundle_dir(token)
    fp = os.path.join(d, fname)
    if not os.path.isfile(fp):
        abort(404)
    # 이미지 직접 보기/저장 모두 허용
    return send_from_directory(d, fname, as_attachment=False)

@app.route("/b/<token>/zip")
def bundle_zip(token):
    if not _is_token(token):
        abort(404)
    meta = _load_meta(token)
    if not meta or _bundle_expired(meta):
        abort(404)

    files = meta.get("files", [])
    d = _bundle_dir(token)

    mem = io.BytesIO()
    with zipfile.ZipFile(mem, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fn in files:
            fp = os.path.join(d, fn)
            if os.path.isfile(fp):
                zf.write(fp, arcname=fn)
    mem.seek(0)

    return send_file(
        mem,
        mimetype="application/zip",
        as_attachment=True,
        download_name=f"photos_{token}.zip"
    )

@app.route("/make-download", methods=["POST"])
def make_download():
    # 프런트가 /make-download 로 치면 내부적으로 /bundle/create 로 처리
    return bundle_create()


if __name__ == '__main__':
    # 앱 시작 전 모든 모델 로드
    preload_models()
    app.run(host="0.0.0.0", port=5000, debug=False)