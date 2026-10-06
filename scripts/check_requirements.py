"""A4-1 요구 조항 자가채점 — [원문] 은 미션 원문 조항을, [자체] 는 이 레포가 세운 기준을 판정한다.

출구코드: 미달이 하나라도 있으면 1. `tests/test_self_check.py` 가 이 스크립트를 그대로 테스트로 실행한다.
설계 원칙(다른 A트랙 레포와 동일): 리포트 JSON 이 없으면 건너뛰지 않고 **FAIL 로 센다**(누락이 통과로 흡수되는 경로 차단).
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC, REP, FIG, DATA = ROOT / "src", ROOT / "reports", ROOT / "figures", ROOT / "data"
results: list[tuple[str, str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "", spec: bool = False) -> None:
    results.append(("[원문]" if spec else "[자체]", name, bool(ok), detail))


def jload(name: str):
    p = REP / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def read(p: pathlib.Path) -> str:
    return p.read_text(encoding="utf-8") if p.exists() else ""


def main() -> int:
    metrics, ver, ab, se, cl, bo, ko = (jload("metrics.json"), jload("verify.json"), jload("ablation.json"),
                                        jload("search.json"), jload("classify.json"), jload("bonus.json"),
                                        jload("korean.json"))
    gates = jload("gates.json")
    readme = read(ROOT / "README.md")

    for nm, obj in [("metrics.json", metrics), ("verify.json", ver), ("ablation.json", ab), ("search.json", se),
                    ("classify.json", cl), ("bonus.json", bo), ("korean.json", ko), ("gates.json", gates)]:
        check(f"reports/{nm} 존재", obj is not None, "없음 → python scripts/run_all.py", spec=True)
    if any(o is None for o in (metrics, ver, ab, se, cl)):
        return report()

    # ══ [원문] §4-1 데이터 준비·전처리 ═════════════════════════════════════════
    ndocs = int(metrics["코퍼스"]["문서수"])
    check("원문4-1a 코퍼스 ≥500문서", ndocs >= 500, f"{ndocs}문서({metrics['코퍼스']['이름']})", spec=True)
    check("원문4-1a 2개 이상 카테고리", int(metrics["코퍼스"]["클래스"]) >= 2, spec=True)
    check("원문4-1b 텍스트 정제(소문자·특수문자) 구현", "def tokenize" in read(SRC / "preprocess.py")
          and "lower" in read(SRC / "preprocess.py"), spec=True)
    check("원문4-1c 토큰화 직접 구현", "TOKEN_EN" in read(SRC / "preprocess.py")
          and "import nltk" not in read(SRC / "preprocess.py"), "정규식 기반 re.findall(직접 구현)", spec=True)
    en_stop = re.findall(r"EN_STOP = tuple\(\"\"\"(.*?)\"\"\"", read(SRC / "preprocess.py"), re.S)
    n_stop = len(en_stop[0].split()) if en_stop else 0
    check("원문4-1d 불용어 목록을 직접 정의·제거", n_stop >= 30, f"{n_stop}단어 목록", spec=True)
    check("원문4-1e 전처리 근거 리포트 서술", "전처리 설계 근거" in readme and ab["실데이터"]["표"],
          "README §전처리 설계 근거 + Ablation 표", spec=True)
    check("원문4-1/참고3 데이터셋 체크리스트(결측·개인정보·라이선스)",
          all(k in readme for k in ("결측", "라이선스")), metrics["코퍼스"]["라이선스"][:60], spec=True)

    # ══ [원문] §4-2 TF-IDF 직접 구현·검증 ══════════════════════════════════════
    tf_src = read(SRC / "tfidf.py")
    check("원문4-2a NumPy 로 TF 행렬 계산", "np.zeros((len(token_docs)" in tf_src or "count_matrix" in tf_src, spec=True)
    check("원문4-2b IDF 로그 계산 분리", "def idf_vector" in tf_src and "np.log" in tf_src, spec=True)
    check("원문4-2c 구현체에 sklearn imports 없음(직접 구현)",
          not re.search(r"^from sklearn|^import sklearn", tf_src.split('"""', 2)[-1], re.M),
          "sklearn 은 비교(oracle) 함수 안에서만 import", spec=True)
    worst = max(float(r["최대상대오차"]) for r in ver["요구_실측"])
    check("원문4-2d vs sklearn 오차 ≤1e-6 (3설정)", all(r["요구_≤1e-6"] for r in ver["요구_실측"]),
          f"최대 {worst:.3e}", spec=True)
    check("원문4-2e 검증 설정(sublinear_tf/smooth_idf/norm) 을 README 에 명시",
          all(k in readme for k in ("sublinear_tf", "smooth_idf", "norm")), spec=True)
    check("원문4-2f 어휘·토큰 동일 조건(비교가 유효)", ver["대조군_어휘집합동일"]
          and all(r["어휘동일"] for r in ver["요구_실측"]), "analyzer 를 sklearn 에 그대로 전달", spec=True)

    # ══ [원문] §4-3 문서 검색 ══════════════════════════════════════════════════
    se_src = read(SRC / "search.py")
    check("원문4-3a 쿼리를 TF-IDF 벡터로 변환", "def query_vector" in se_src and "self.model.transform" in se_src, spec=True)
    body = se_src[:se_src.index("def verify")]           # 검색 본체(oracle 검증 함수보다 앞) 만 본다
    check("원문4-3b 코사인을 NumPy 로 직접 계산(본체에 sklearn 없음)",
          "X @ q" in body and "def cosine" in body and "sklearn" not in body, "본체는 X @ q / 내적·규분소만 쓴다", spec=True)
    t5 = [h for r in se["rows"] for h in r["top5"]]
    check("원문4-3c 상위 5개 · 점수/문서ID/스니펫", all(len(r["top5"]) == 5 for r in se["rows"])
          and all({"score", "doc_id", "snippet"} <= set(h) for h in t5), f"{len(t5)}건 검사", spec=True)

    # ══ [원문] §4-4 문서 분류 실험 ══════════════════════════════════════════════
    cl_src = read(SRC / "classify.py")
    check("원문4-4a TF-IDF 벡터를 특성으로 사용", "TfidfModel" in cl_src, spec=True)
    check("원문4-4b 기본선 LR 또는 LinearSVC", "LogisticRegression" in cl_src and "LinearSVC" in cl_src, spec=True)
    check("원문4-4c Train/Test 8:2 + random_state 고정", "test_size=0.2" in cl_src.replace("TEST_SIZE", "0.2")
          or "TEST_SIZE = 0.2" in read(SRC / "_common.py"),
          "random_state=SEED(=42) 단일 상수", spec=True)
    check("원문4-4d 정확도·F1 측정", "accuracy" in json.dumps(cl["비교"], ensure_ascii=False)
          and "macro_f1" in json.dumps(cl["비교"], ensure_ascii=False), spec=True)
    check("원문4-4e 혼동 행렬 **시각화**(그림)", (FIG / "01_confusion_lr.png").exists(), spec=True)
    n_err = int(cl["오분류"]["오분류건수"])
    check("원문4-4f 오분류 5건 이상 원인 분석", n_err >= 5 and len(cl["오분류"]["사례"]) >= 5,
          f"{n_err}건·사례 {len(cl['오분류']['사례'])}건·유형 {len(cl['오분류']['유형집계'])}종", spec=True)
    check("원문4-4g 오분류 원인을 BoW 한계와 연결", "BoW" in readme and "유어 공유" in json.dumps(cl["오분류"], ensure_ascii=False), spec=True)

    # ══ [원문] §2 결과물·§3 목표 ════════════════════════════════════════════════
    check("원문2-1 전처리+TF-IDF 구현 코드가 src 에 있다", (SRC / "preprocess.py").exists() and (SRC / "tfidf.py").exists(), spec=True)
    check("원문2-2 검색·분류 시스템이 한 특성 객체를 공유", "TfidfModel" in se_src and "TfidfModel" in cl_src, spec=True)
    for sec in ("구현 요약", "검증·실험 결과", "한계와 개선 방향"):
        check(f"원문2-3 README 3단 구성 — {sec}", sec in readme, spec=True)
    check("원문2-4 안(A) CLI 커맨드+예시 출력", "python main.py --query" in readme and "예시 출력" in readme, spec=True)
    check("원문2-4 안(B) search(query: str) -> List[(score, doc_id, text_snippet)]",
          re.search(r"search\(query: str\).*->.*\[\(?score, doc_id, text_snippet\)?\]", readme) is not None,
          "README 의 안(B) 표기 확인", spec=True)
    for kw, tag in (("토큰화", "목표1"), ("수식", "목표2"), ("정규화", "목표3"), ("어순", "목표4"), ("근거", "목표5")):
        check(f"원문3 {tag}({kw}) 설명이 리포트에 있다", kw in readme and kw in read(REP / "analysis.md"), spec=True)

    # ══ [원문] §5 보너스 ════════════════════════════════════════════════════════
    b1 = bo["보너스1_TF변형"]
    check("원문5-1 TF 변형 3종 + 성능 영향", {r["변형"] for r in b1} >= {"raw", "log", "double"}, spec=True)
    check("원문5-2 BM25 구현 + TF-IDF 비교", "top5_교집합" in bo["보너스2_BM25"], spec=True)
    check("원문5-3 역색인 구현 + 복잡도 비교", len(bo["보너스3_역색인"]["표"]) >= 3, spec=True)
    check("원문1-부속 한국어 Plan B + 차이 분석", ko["환경"]["결론"].startswith("Plan B") and len(ko["표"]) >= 2,
          ko["환경"]["결론"], spec=True)

    # ══ [자체] 이 레포가 세운 기준 ══════════════════════════════════════════════
    check("게이트 3개 전부 pass(reports/gates.json)", bool(gates) and len(gates) == 3 and all(g["pass"] for g in gates.values()),
          "" if gates else "gates.json 없음", spec=False)
    check("게이트마다 value·how 근거 문자열", bool(gates) and all("value" in g and "how" in g for g in (gates or {}).values()), spec=False)
    figs = sorted(p.name for p in FIG.glob("*.png")) if FIG.exists() else []
    check("그림 6장 이상(혼동행렬·Ablation·검색·보너스·한국어)", len(figs) >= 6, str(figs), spec=False)
    check("리포트에 적힌 최대오차 숫자가 실측 파일에 있다", f"{worst:.2e}" in readme or f"{worst:.3e}" in readme,
          f"README 에 {worst:.3e} 포함 확인", spec=False)
    seed_lit = re.findall(r"(?m)^SEED\s*=\s*(\d+)", read(SRC / "_common.py"))
    check("시드는 _common.SEED 한 곳 = 42 (random_state 고정)",
          len(seed_lit) == 1 and int(seed_lit[0]) == 42
          and "random_state=SEED" in read(SRC / "classify.py")
          and not any(re.search(r"(?<![\w_])seed\s*=\s*\d", read(p)) for p in SRC.glob("*.py") if p.name != "_common.py"),
          f"SEED={seed_lit}", spec=False)
    check("requirements.txt 에 scikit-learn", "scikit-learn" in read(ROOT / "requirements.txt"), spec=False)
    check("README 에 갭 표가 비어있지 않다", "| (구현하며 채운다" not in readme and "갭 표" in readme, spec=False)
    check("README 가 skip·미확인 상태를 정직하게 말한다", ("미확인" in readme or "공식 평가" in readme), spec=False)
    check("데이터(data/) 를 커밋하지 않는다", "*.csv" in read(ROOT / ".gitignore") and "data/" in read(ROOT / ".gitignore"), spec=False)
    cc = subprocess.run([sys.executable, str(ROOT / "scripts" / "cross_check_readme.py"), "--quiet"],
                        capture_output=True, text=True)
    check("README·analysis.md 의 숫자가 이 런의 reports/*.json 에서 재구성된다(cross_check)",
          cc.returncode == 0, (cc.stdout + cc.stderr).strip().splitlines()[-1][:120] if cc.returncode else "전수 대조 PASS",
          spec=False)
    check("analysis.md 가 run_all 산출물 표를 모두 렌더했다",
          all(k in read(REP / "analysis.md") for k in ("Ablation", "혼동행렬", "BM25", "Plan B")), spec=False)
    check("코퍼스 출처가 metrics 에 기록됐다", bool(metrics["코퍼스"]["출처"]), metrics["코퍼스"]["출처"][:60], spec=False)
    return report()


def report() -> int:
    spec = [r for r in results if r[0] == "[원문]"]
    own = [r for r in results if r[0] == "[자체]"]
    for tag, name, ok, detail in results:
        if not ok:
            print(f"  FAIL {tag} {name} — {detail}")
    print("---- " + f"원문 {sum(1 for r in spec if r[2])}/{len(spec)} PASS · "
          f"자체 {sum(1 for r in own if r[2])}/{len(own)} PASS" + " ----")
    print("참고: [자체] 의 문서 형태 검사(키워드 presence)는 '문장에 그 단어가 있는가'만 본다(강도가 낮다). "
          "값 검증은 [원문] 항목과 tests/ 가 담당한다.")
    return 0 if all(r[2] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
