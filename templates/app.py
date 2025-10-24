import time
import cv2
import torch
from controlnet_aux import CannyDetector
import numpy as np
from PIL import Image
import math
# ===== 아바타 유틸 =====
import math
import mediapipe as mp
mp_face = mp.solutions.face_detection

def face_square_crop(pil_img, expand=1.5, fallback_center=True):
    """
    mediapipe로 얼굴 박스 → 정사각 크롭.
    expand: 얼굴 박스 대비 여유 비율(어깨 약간 포함)
    """
    img = np.array(pil_img.convert("RGB"))
    h, w = img.shape[:2]
    with mp_face.FaceDetection(model_selection=1, min_detection_confidence=0.5) as fd:
        res = fd.process(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    if not res.detections and fallback_center:
        # 얼굴 실패 시 중앙 정사각
        side = min(h, w)
        cx, cy = w//2, h//2
        x0 = max(0, cx - side//2); y0 = max(0, cy - side//2)
        crop = img[y0:y0+side, x0:x0+side]
        return Image.fromarray(crop)

    det = res.detections[0]
    bb = det.location_data.relative_bounding_box
    x, y, bw, bh = bb.xmin*w, bb.ymin*h, bb.width*w, bb.height*h
    cx, cy = x + bw/2, y + bh/2
    size = max(bw, bh) * expand
    # 정사각 좌표
    x0 = int(max(0, cx - size/2)); y0 = int(max(0, cy - size/2))
    x1 = int(min(w, cx + size/2)); y1 = int(min(h, cy + size/2))
    crop = img[y0:y1, x0:x1]
    # 패딩(가장자리 부족 시)
    if crop.size == 0:
        side = min(h, w)
        cx, cy = w//2, h//2
        x0 = max(0, cx - side//2); y0 = max(0, cy - side//2)
        crop = img[y0:y0+side, x0:x0+side]
    # 정사각 리사이즈(비율 유지 후 패딩)
    ch, cw = crop.shape[:2]
    side = max(ch, cw)
    canvas = np.full((side, side, 3), 255, dtype=np.uint8)
    y_off = (side - ch)//2; x_off = (side - cw)//2
    canvas[y_off:y_off+ch, x_off:x_off+cw] = crop
    return Image.fromarray(canvas)

def circle_alpha(size):
    """정사각 RGBA 이미지에 쓸 원형 알파 마스크 생성"""
    mask = Image.new("L", (size, size), 0)
    draw = Image.fromarray(np.array(mask))
    # PIL draw 없이 numpy로 원형 생성
    yy, xx = np.ogrid[:size, :size]
    r = size/2 - 1
    cx = cy = size/2
    circle = ((xx - cx)**2 + (yy - cy)**2) <= r**2
    arr = np.zeros((size, size), dtype=np.uint8)
    arr[circle] = 255
    return Image.fromarray(arr, mode="L")

def nn_pixel_up(image_pil, base=192, target=512):
    """내부 다운샘플 → NN 업스케일로 큼지막한 픽셀 블록"""
    small = image_pil.resize((base, base), Image.NEAREST)
    return small.resize((target, target), Image.NEAREST)

def quantize_palette(image_pil, colors=32, dither=False):
    """팔레트 제한으로 레트로 감. 알파 유지."""
    if image_pil.mode != "RGBA":
        img = image_pil.convert("RGBA")
    else:
        img = image_pil.copy()
    rgb = img.convert("RGB")
    method = Image.FLOYDSTEINBERG if dither else Image.NONE
    pal = rgb.quantize(colors=colors, method=Image.FASTOCTREE, dither=method)
    out = pal.convert("RGB").convert("RGBA")
    out.putalpha(img.split()[-1])
    return out


def to_pil_from_any(x):
    # controlnet_aux가 PIL.Image를 직접 반환할 수도, np.ndarray를 반환할 수도 있음
    if isinstance(x, Image.Image):
        return x.convert("RGB")
    elif isinstance(x, np.ndarray):
        return Image.fromarray(x)
    else:
        # 일부 버전은 dict나 torch.Tensor를 돌려줄 수 있으니 예외 처리
        try:
            return Image.fromarray(np.array(x))
        except Exception as e:
            raise TypeError(f"Unsupported control image type: {type(x)} - {e}")

def make_generator(device, seed=None):
    if seed is None:
        seed = int(time.time())
    g = torch.Generator(device=device).manual_seed(seed)
    return g, seed

def nn_pixel_up(image_pil: Image.Image, base: int = 128, target: int = 512) -> Image.Image:
    """
    낮은 해상도로 재샘플 → Nearest-Neighbor로 키워 큰 픽셀 블록 연출
    base: 내부 다운샘플 크기 (96~160 권장), target: 최종 출력 크기
    """
    small = image_pil.resize((base, base), Image.NEAREST)
    return small.resize((target, target), Image.NEAREST)

def quantize_palette(image_pil: Image.Image, colors: int = 16, dither=True) -> Image.Image:
    """
    팔레트 수를 줄여 레트로 감성 강화. RGBA도 처리.
    """
    if image_pil.mode != "RGBA":
        img = image_pil.convert("RGBA")
    else:
        img = image_pil.copy()
    # 알파 분리
    rgb = img.convert("RGB")
    method = Image.FLOYDSTEINBERG if dither else Image.NONE
    pal = rgb.quantize(colors=colors, method=Image.FASTOCTREE, dither=method)
    out = pal.convert("RGB").convert("RGBA")
    out.putalpha(img.split()[-1])
    return out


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

def hires_fix(pipe, img, prompt, negative_prompt, cfg, device, control_image=None, control_weight=None):
    """
    SDXL 2단계 업스케일 보정. ControlNet 파이프라인이면 control_image도 함께 넘겨준다.
    """
    upscale_ratio = cfg.get('upscale_ratio', 1.5)
    w = (int(img.width * upscale_ratio) // 8) * 8
    h = (int(img.height * upscale_ratio) // 8) * 8
    up = img.resize((w, h), Image.Resampling.LANCZOS)

    # ControlNet이면 힌트도 같은 크기로
    cn_up = None
    if control_image is not None and hasattr(pipe, "controlnet"):
        cn_up = control_image.resize((w, h), Image.Resampling.LANCZOS).convert("RGB")

    gen, _ = make_generator(device, cfg.get('seed'))

    pipe_args = dict(
        prompt=prompt,
        negative_prompt=negative_prompt,
        image=up,
        strength=cfg.get('second_strength', 0.22),
        guidance_scale=cfg.get('guidance_scale', 5.0),
        num_inference_steps=max(18, cfg.get('num_inference_steps', 36)//2),
        generator=gen
    )
    if cn_up is not None:
        pipe_args["control_image"] = cn_up
        if control_weight is not None:
            pipe_args["controlnet_conditioning_scale"] = control_weight

    out = pipe(**pipe_args).images[0]
    return out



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

        from diffusers import (
            ControlNetModel,
            StableDiffusionXLImg2ImgPipeline,
            StableDiffusionXLControlNetImg2ImgPipeline,
            DPMSolverMultistepScheduler,
        )
        import inspect

        # 1) ControlNet 로드
        controlnet_pixel = ControlNetModel.from_pretrained(
            "diffusers/controlnet-canny-sdxl-1.0",
            torch_dtype=torch.float16
        )

        # 2) 베이스 SDXL Img2Img (단일 파일)
        base_pipe = StableDiffusionXLImg2ImgPipeline.from_single_file(
            model_paths[style],
            torch_dtype=torch.float16,
            use_safetensors=True,
            safety_checker=None,
            feature_extractor=None,  # 여기 설정은 base_pipe 로딩용이라 괜찮음
        )
        base_pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            base_pipe.scheduler.config, use_karras_sigmas=True
        )

        # 3) 컴포넌트 필터링: ControlNet 파이프라인이 받을 수 있는 키만 남기기
        comps = dict(base_pipe.components)

        # (A) 지원 안 되는 것으로 알려진 키들 먼저 제거
        for k in ["image_encoder", "watermarker", "requires_safety_checker", "feature_extractor"]:
            comps.pop(k, None)

        # (B) 시그니처 기반으로 최종 필터
        sig = inspect.signature(StableDiffusionXLControlNetImg2ImgPipeline.__init__)
        allowed = set(sig.parameters.keys()) - {"self"}
        comps = {k: v for k, v in comps.items() if k in allowed}

        # 4) ControlNet 파이프라인 구성
        pipe = StableDiffusionXLControlNetImg2ImgPipeline(
            **comps,
            controlnet=controlnet_pixel
        )



    elif style == 'sketch':
        device = "cuda:1"
        torch.cuda.set_device(1)

        from diffusers import (
            ControlNetModel,
            StableDiffusionXLImg2ImgPipeline,
            StableDiffusionXLControlNetImg2ImgPipeline,
            DPMSolverMultistepScheduler,
        )

        print("Loading ControlNet model: lllyasviel/sd-controlnet-canny")
        controlnet = ControlNetModel.from_pretrained(
            "lllyasviel/sd-controlnet-canny",
            torch_dtype=torch.float16
        )

        pipe = StableDiffusionControlNetImg2ImgPipeline.from_single_file(
            model_paths[style],
            controlnet=controlnet,
            **common_pipe_kwargs
        )
        # SD1.5 + ControlNet: Euler A로 시작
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
    data = request.json
    image_data = data.get('imageData')
    style = data.get('style')  # 'pixel' | 'sketch'
    control_image = None

    # ---------- 0) 입력 이미지 복원 ----------
    try:
        if not image_data or ';base64,' not in image_data:
            return jsonify({'error': 'imageData missing or invalid format'}), 400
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
       " photographic, realistic, photo, hyperrealistic, smooth gradient, glossy, "
    "skin pores,  acne, blemish, wrinkles, blur, low quality, jpeg artifacts, blur, low quality, jpeg artifacts, extra fingers, extra limbs, "
    "disfigured, beard, mustache, stubble"
    )

    # ---------- 3) 크로마키 제거 → 흰 배경 합성 ----------
    subject_white, alpha_mask = remove_green_bg(init_image_raw)
    # 안전: 강제 PIL+RGB
    subject_white = subject_white.convert("RGB")

    # ---------- 4) 스타일별 설정 ----------
    if style == 'pixel':  # ★ 이제 'pixel'은 "얼굴 아바타" 파이프라인
        device = "cuda:0"

        # 얼굴 크롭
        face_sq = face_square_crop(init_image_raw, expand=1.8, fallback_center=True)

        # ★ 크롭 영역의 초록 배경을 흰색으로 교체(간단 크로마키)
        face_sq_white, _ = remove_green_bg(face_sq)  # 이미 있는 함수 재사용
        face_sq_white = face_sq_white.convert("RGB")

        # 생성 입력(낮은 해상도 시작)
        base_side = 384  # 320→384로 살짝 올려 눈/입 보존
        subject = face_sq_white.resize((base_side, base_side), Image.Resampling.LANCZOS)

        # 프롬프트: 아바타/레트로 초상화
        prompt = (
            "pixel art portrait, 16-bit, sprite portrait, retro game UI, big chunky pixels, "
            "clean thick outline, flat cel shading, limited 28 colors, crisp ordered dithering, "
            "upper body, no background, defined eyes, clear pupils, tiny nose, distinct lip line, soft cheek shading"
        )

        params = {
            'num_inference_steps': 36,
            'strength': 0.5,  # 0.50~0.60 탐색
            'guidance_scale': 5.5,  # 5.0~6.0
            'control_weight': 1.0,  # 얼굴 고정↑
        }

        print("[AVATAR] face_sq:", face_sq.size)
        print("[AVATAR] subject:", subject.size)

        control_image = None
        if hasattr(pipe, "controlnet"):
            #print("[AVATAR] control_image:", control_image.size)
            # ★ 라인아트 전처리: 얼굴 중심
            from controlnet_aux import LineartDetector
            det = LineartDetector.from_pretrained("lllyasviel/Annotators")
            out = det(np.array(subject))
            control_image = to_pil_from_any(out)
            control_image = control_image.resize(subject.size, Image.NEAREST).convert("RGB")
            print(f"[AVATAR] preproc=lineart, ctrl_size={control_image.size}")

    elif style == 'sketch':
        device = "cuda:1"
        # SD1.5 ControlNet 512 권장(64배수)
        subject_white = subject_white.resize((512, 512), Image.Resampling.LANCZOS)

        prompt = (
            "pencil sketch, quick croquis, loose lines, minimal shading, upper body, korean face, "
            "plain background, no background, transparent background,"
            "defined eyes, clear pupils, small highlight on eyes, distinct lips line"
        )
        params = {
            'num_inference_steps': 24,
            'strength': 0.35,
            'guidance_scale': 4.5,
            'control_weight': 0.9,
            'preprocessor': data.get('preprocessor', 'softedge')  # 'canny'|'softedge'|'lineart'
        }

        # ControlNet 전처리(스케치)
        np_img = np.array(subject_white)
        pre = params['preprocessor']
        try:
            if pre == 'canny':
                out = canny_detector(np_img, low_threshold=100, high_threshold=200, output_type="pil")
                control_image = to_pil_from_any(out)
            elif pre == 'lineart':
                from controlnet_aux import LineartDetector
                det = LineartDetector.from_pretrained("lllyasviel/Annotators")
                control_image = to_pil_from_any(det(np_img))
            else:  # softedge(HED)
                from controlnet_aux import HEDdetector
                det = HEDdetector.from_pretrained("lllyasviel/Annotators")
                control_image = to_pil_from_any(det(np_img))
        except Exception as e:
            print(f"[sketch] control image build failed: {e}")
            control_image = None

        if control_image is not None:
            control_image = control_image.resize(subject_white.size, Image.Resampling.LANCZOS).convert("RGB")

    else:
        return jsonify({'error': f'Unknown style: {style}'}), 400

    # ---------- 5) 시드 ----------
    seed = data.get('seed')
    gen, seed = make_generator(device, seed)

    # ---------- 6) 호출 파라미터 구성 ----------
    if style == 'pixel':
        print(f"[AVATAR] using face crop. subject size={subject.size}, pipe_has_cn={hasattr(pipe, 'controlnet')}")
        base_image_for_pipe = subject
    else:
        base_image_for_pipe = subject_white  # 스케치 기존 로직

    pipe_args = {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "image": base_image_for_pipe,
        "num_inference_steps": params['num_inference_steps'],
        "strength": params['strength'],
        "guidance_scale": params['guidance_scale'],
        "generator": gen
    }
    if control_image is not None and hasattr(pipe, "controlnet"):
        pipe_args["control_image"] = control_image
        pipe_args["controlnet_conditioning_scale"] = params.get('control_weight', 1.0)

    # ---------- 7) 호출 + 후처리 ----------
    try:
        # 디버그: 타입/사이즈 확인
        print(f"[DEBUG] style={style}, img={type(subject_white)}, size={subject_white.size}, "
              f"has_cn={hasattr(pipe,'controlnet')}, cn_img={type(control_image) if control_image is not None else None}")

        generated_image = pipe(**pipe_args).images[0]

        if style == 'pixel':
            # (a) 팔레트 제한
            generated_image = quantize_palette(generated_image.convert("RGBA"), colors=28, dither=False)
            # (b) NN 픽셀 업스케일
            generated_image = nn_pixel_up(generated_image, base=192, target=512)

            # (c) 원형 알파 + 흰 매트
            circ = circle_alpha(generated_image.size[0])  # 여백 8~12px 권장 → 16 픽셀 사용 예
            gen_rgba = generated_image.convert("RGBA")
            gen_rgba.putalpha(circ)
            white_circle = Image.new("RGBA", gen_rgba.size, (255, 255, 255, 255))
            white_circle.putalpha(circ)
            gen_rgba = Image.alpha_composite(white_circle, gen_rgba)  # 흰 원을 아래에

            # (d) ★ 라인 얇게 오버레이 — 여기에 붙이세요
            from PIL import ImageOps
            edge = control_image.resize(gen_rgba.size, Image.NEAREST).convert("L")  # lineart 힌트 재사용
            edge = ImageOps.invert(edge)  # 검은 선 만들기
            edge = edge.point(lambda v: 0 if v < 220 else 255)  # 가는 선만 남김(임계값 필요시 210~230 탐색)
            line_rgba = Image.new("RGBA", gen_rgba.size, (0, 0, 0, 0))
            line_rgba.putalpha(edge.point(lambda v: 64 if v == 255 else 0))  # 불투명 약 25% (48~96 사이로 조정)
            gen_rgba = Image.alpha_composite(gen_rgba, line_rgba)

        else:
            # 스케치 분기: 기존 알파 마스크
            gen_rgba = generated_image.convert("RGBA")
            am = alpha_mask.resize((gen_rgba.width, gen_rgba.height), Image.Resampling.LANCZOS)
            gen_rgba.putalpha(am)

    except Exception as e:
        print(f"Error during image generation: {e}")
        return jsonify({'error': f'Image generation failed: {e}'}), 500

    # ---------- 8) 응답 ----------
    buffered = BytesIO()
    gen_rgba.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")

    return jsonify({
        'imageUrl': f'data:image/png;base64,{img_str}',
        'seed': seed,
        'meta': {
            'style': style,
            'steps': params['num_inference_steps'],
            'strength': params['strength'],
            'guidance': params['guidance_scale'],
            'control_weight': params.get('control_weight'),
            'preprocessor': (params.get('preprocessor') or params.get('pixel_preprocessor'))
        }
    })

if __name__ == '__main__':
    # 앱 시작 전 모든 모델 로드
    preload_models()
    app.run(port=5000, debug=True)