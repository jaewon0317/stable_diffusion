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

def get_pipeline(style):
    if style not in pipelines:
        print(f"Loading model for style: {style}")

        # --- 공통 최적화 설정 ---
        common_pipe_kwargs = {
            "torch_dtype": torch.float16,
            "use_safetensors": True,
        }

        if style == 'pixel':
            pipe = StableDiffusionXLImg2ImgPipeline.from_single_file(
                model_paths[style],
                **common_pipe_kwargs
            )
        elif style == 'sketch':
            # --- ControlNet 모델 로드 ---
            # Hugging Face Hub에서 Canny ControlNet 모델을 자동으로 다운로드합니다.
            # VRAM 사용량을 줄이기 위해 float16으로 로드합니다.
            print("Loading ControlNet model: lllyasviel/sd-controlnet-canny")
            controlnet = ControlNetModel.from_pretrained(
                "lllyasviel/sd-controlnet-canny",
                torch_dtype=torch.float16
            )

            # --- ControlNet 파이프라인 로드 ---
            # 기본 모델과 ControlNet 모델을 결합하여 파이프라인을 생성합니다.
            pipe = StableDiffusionControlNetImg2ImgPipeline.from_single_file(
                model_paths[style],
                controlnet=controlnet,
                **common_pipe_kwargs
            )
        else:
            raise ValueError(f"Unknown style: {style}")

        pipe.to("cuda" if torch.cuda.is_available() else "cpu")
        pipe.enable_model_cpu_offload()
        
        # --- xFormers / Triton 호환성 문제 해결 ---
        try:
            pipe.enable_xformers_memory_efficient_attention()
            print("xFormers memory efficient attention enabled.")
        except Exception as e:
            # xformers/triton 호환성 문제 발생 시(주로 Windows), 안정적인 attention slicing으로 대체
            if "triton" in str(e).lower() or "xformers" in str(e).lower():
                print(f"xFormers/Triton not available or compatible: {e}")
                print("Falling back to attention slicing for compatibility.")
                pipe.enable_attention_slicing()
            else:
                # 다른 종류의 에러는 그대로 발생시킴
                print(f"An unexpected error occurred while enabling xFormers: {e}")
                print("Falling back to attention slicing.")
                pipe.enable_attention_slicing()


        pipelines[style] = pipe
    return pipelines[style]

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/transform-image', methods=['POST'])
def transform_image():
    data = request.json
    image_data = data['imageData']
    style = data['style']
    control_image = None # ControlNet 이미지를 담을 변수

    try:
        image_data = image_data.split(';base64,')[1]
        init_image = Image.open(BytesIO(base64.b64decode(image_data))).convert("RGB")
    except Exception as e:
        return jsonify({'error': f'Invalid image data: {e}'}), 400

    try:
        pipe = get_pipeline(style)
    except Exception as e:
        print(f"Error getting pipeline: {e}")
        return jsonify({'error': f'Failed to load model pipeline: {e}'}), 500

    # --- 입력 이미지 표준화 ---
    # 모든 스타일에 대해 모델이 안정적으로 처리할 수 있도록 512x512 크기로 조정합니다.
    init_image = init_image.resize((512, 512), Image.Resampling.LANCZOS)

    # 프롬프트 및 파라미터 설정
    if style == 'pixel':
        pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
        prompt = 'pixel art,16bit style'
        params = {
            'num_inference_steps': 60,
            'strength': 0.6,
            'guidance_scale': 3.0,
        }
        # 리사이즈 코드는 위로 이동했음

    else: # sketch with ControlNet
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
        prompt = 'sketch, korean face'
        params = {
            'num_inference_steps': 50,
            'strength': 0.7,
            'guidance_scale': 5.5,
        }
        # --- ControlNet을 위한 Canny 전처리 ---
        # 표준화된 크기의 이미지를 numpy 배열로 변환
        np_image = np.array(init_image)
        # Canny Edge 감지
        control_image = canny_detector(np_image, low_threshold=100, high_threshold=200, output_type="pil")


    try:
        # 파이프라인 실행 인자 구성
        pipe_args = {
            "prompt": prompt,
            "image": init_image,
            "num_inference_steps": params['num_inference_steps'],
            "strength": params['strength'],
            "guidance_scale": params['guidance_scale'],
        }
        # sketch 스타일일 경우 control_image 추가
        if style == 'sketch' and control_image is not None:
            pipe_args['control_image'] = control_image

        generated_image = pipe(**pipe_args).images[0]

    except Exception as e:
        print(f"Error during image generation: {e}")
        return jsonify({'error': f'Image generation failed: {e}'}), 500

    buffered = BytesIO()
    generated_image.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")

    return jsonify({'imageUrl': f'data:image/png;base64,{img_str}'})


if __name__ == '__main__':
    app.run(port=5000, debug=True)
