"""공통 도구 — 경로·시드·저장 헬퍼.

규칙: 시드 리터럴은 이 파일의 `SEED` 한 곳에만 있다(tests/test_repo_shape.py::시드_상수).
미션 studylog `docs/07` 은 "random_state=42 가 코드에 리터럴로 존재"를 요구하는데, 두 요구는
`SEED = 42` + `scripts/check_requirements.py` 의 상수 검사로 동시에 만족한다.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REP = ROOT / "reports"
FIG = ROOT / "figures"

SEED = 42                    # 유일한 시드 리터럴 (요구 4: random_state 고정)
TEST_SIZE = 0.2              # 요구 4: Train/Test 8:2

# ── 원문 조항이 요구하는 최소치 ───────────────────────────────────────────────
MIN_DOCS = 500               # 요구 1: 최소 500개 이상 문서
MAX_TFIDF_ERR = 1e-6         # 요구 2: sklearn 대비 오차 1e-6 이내
MAX_COSINE_ERR = 1e-10       # 학습맵 P4: 코사인은 1e-10
TOPK = 5                     # 요구 3: 유사도 상위 5개
MIN_MISCLASSIFIED = 5        # 요구 4: 오분류 5개 이상 원인 분석


def ensure_dirs() -> None:
    for p in (DATA, REP, FIG):
        p.mkdir(parents=True, exist_ok=True)


def write_json(name: str, obj) -> pathlib.Path:
    ensure_dirs()
    path = REP / name
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=_fallback) + "\n", encoding="utf-8")
    return path


def read_json(name: str):
    path = REP / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _fallback(o):
    import numpy as np
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if isinstance(o, pathlib.Path):
        return str(o)
    return str(o)


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


FONT_USED = None


def setup_fonts() -> str | None:
    """그림에 한글 라벨이 깨지지 않게(Noto CJK) 폰트를 등록한다. 없으면 DejaVu 로 간다(라벨은 영문 유지)."""
    global FONT_USED
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager, rcParams
    for f in sorted(pathlib.Path("/usr/share/fonts").rglob("*CJK*")):
        try:
            font_manager.fontManager.addfont(str(f))
        except Exception:
            pass
    prefer = ["Noto Sans CJK KR", "Noto Sans CJK JP", "Noto Serif CJK KR", "DejaVu Sans"]
    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in prefer:
        if name in have:
            rcParams["font.family"] = "sans-serif"
            rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            FONT_USED = name
            return name
    FONT_USED = "DejaVu Sans(한글 glyf 없음)"
    return FONT_USED


def env_info(morph_note: str | None = None) -> dict:
    import numpy as np
    info = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "실행환경": "이 레포가 실제로 돌린 환경(가상화·다운로드 여부까지 포함)",
    }
    try:
        import sklearn
        info["scikit-learn"] = sklearn.__version__
    except Exception as exc:                                   # pragma: no cover
        info["scikit-learn"] = f"없음({type(exc).__name__})"
    if morph_note:
        info["한국어형태소"] = morph_note
    return info
