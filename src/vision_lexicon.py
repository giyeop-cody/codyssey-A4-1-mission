"""비전 확장 실험의 개념 사전 — 수집(scripts/fetch_vision.py)과 정답 집합(src/vision.py)이 같은 정의를 쓴다.

개념마다 '같은 뜻의 서로 다른 표현'을 적는다. 정답 집합은 "이 표현 중 하나라도 초록에 있는 비전 논문"이다.
여러 단어로 된 표현은 단어 경계로, 하이픈은 공백과 같게 맞춘다(super-resolution == super resolution).
단어 하나짜리 표현(canny·sobel·sift·keypoint)은 그 분야에서 거의 다른 뜻이 없는 것만 넣었다.
"""
from __future__ import annotations

CONCEPTS: dict[str, list[str]] = {
    "edge": ["edge detection", "edge detector", "canny", "sobel", "boundary detection", "contour detection"],
    "denoise": ["image denoising", "noise removal", "noise reduction", "speckle"],
    "segmentation": ["semantic segmentation", "image segmentation", "scene parsing", "pixel-wise classification"],
    "matching": ["feature matching", "keypoint", "local descriptor", "interest point", "sift"],
    "superres": ["super-resolution", "image upscaling", "resolution enhancement"],
    "calibration": ["camera calibration", "intrinsic parameters", "lens distortion", "extrinsic calibration"],
}

# 다의어 표본 — '같은 철자, 다른 뜻'이 실제로 사는 분류에서 그 단어를 쓰는 논문을 더 받는다.
POLYSEMY_FETCH: list[tuple[str, str]] = [
    ("cs.OS", "kernel"), ("stat.ML", "kernel"), ("cs.CV", "kernel"), ("cs.SE", "feature"),
]

# 다의어 실험 대상: 단어 → {분류: 그 분류에서의 뜻}
POLYSEMY: dict[str, dict[str, str]] = {
    # 뜻 이름은 그림 라벨에도 쓰이므로 영어로 둔다(conv filter = 합성곱 커널, OS kernel = 운영체제 커널,
    # kernel method = SVM·GP 의 커널 함수, image feature = 특징점·특징맵, software feature = 소프트웨어 기능,
    # input variable = 통계·ML 의 입력 변수).
    "kernel": {"cs.CV": "conv filter", "eess.IV": "conv filter", "cs.OS": "OS kernel", "stat.ML": "kernel method"},
    "feature": {"cs.CV": "image feature", "eess.IV": "image feature", "cs.SE": "software feature",
                "stat.ML": "input variable"},
}
