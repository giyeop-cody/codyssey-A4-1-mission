#!/usr/bin/env python3
"""README·analysis.md 가 인용한 숫자를 **전수 대조**한다 — 리포트 규칙 1("숫자는 이 레포가 만든 파일에서만 복사한다")을 검사로 만든 것.

동기는 실제 사고다. 전처리 목록을 고쳐 재실행한 뒤 README의 몇 줄을 안 고쳤고(역색인 ms, 백분위,
오분류 사례의 클래스와 단어), 그 숫자는 전부 **지난 런의 파일**에 있었다. 사람은 새 숫자에만 눈이 가고
바뀐 숫자를 못 본다. 그래서 기계에게 시킨다.

재구성 허용 규칙 (리포트 토큰 x ):
  1. reports/*.json 의 값 p 와 표기가 일치 (0~6자리 라운딩, 천 단위 콤마, e 표기 포함)
  2. 같은 표(같은 리스트) 안의 두 값에서 파생: |p-q| · 100|p-q|(=%p) · p/q · 100p/q · p+q · p·q
     — **같은 표 안**이라는 조건이 중요하다. 전체 값 941×941 로 파생 만들면 아무 숫자나 '재구성'돼서
       검사가 구분력을 잃는다(그건 검사라고 할 수 없다).
  3. 아래 ALLOW 에 '이유'와 함께 등록한 구조 상수(명세 요구값·설계 상수·개수)
출처가 없는 숫자는 실패다. --self-test 는 지어낸 숫자를 넣어 **이 검사가 실제로 붉어지는지** 확인한다.

사용: python3 scripts/cross_check_readme.py [--quiet] [--self-test] [--files a.md b.md]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from _common import REP, ROOT  # noqa: E402

# 구조 상수: 측정값이 아니라 명세·설계가 고정한 수. 각 항목에 '왜 여기 있는가'를 적는다.
ALLOW = {
    "500": "미션 요구 최소 문서수", "60": "정제 기준 min_chars(설계값)", "0.85": "max_df 설정",
    "1e-6": "요구 2 허용오차", "1e-10": "요구 3 허용오차", "0.3": "b 규칙의 임계",
    "2000": "max_features 캡", "8000": "예산 통제 상한", "42": "random_state(명세)",
    "10": "눈검 문장 수·기준 월", "6": "ablation 변형 수", "5": "topk·설정·그림 수",
    "4": "4클래스·4개 규모", "3": "게이트 3·설정 3·혼선 3", "2": "안(A)(B)·8:2·교집합 2",
    "1": "요구 번호·단일 시드", "8": "run_all 산출물 종수·그림 장수", "7": "analysis.md §7",
    "11": "[자체] 항목 수·T1..T11", "12": "[자체] 항목 수(cross_check 포함)", "47": "[원문] 조항 수",
    "200": "벤치마크 반복수", "2026": "기준 연도", "06": "기준 일", "1.0000": "쉬운 코퍼스의 만점",
    "3.13": "python 3.13",
    # 과거값 — 정정 기록·한계 절이 '전에는 이랬다'를 적으려고 일부러 남긴 숫자. 지금 reports 에는 없어야 정상이다.
    "0.9088": "불용어 교정 전 기본 accuracy(정정 5·16)", "1e-16": "부동소수 오차 규모를 말하는 표현",
    "4.78": "앞선 런의 전체스캔 증가배율(측정 흔들림 근거)", "7.78": "앞선 런의 전체스캔 증가배율(측정 흔들림 근거)",
}
SKIP_MARK = "검수:예외"
NUM = re.compile(r"(?<![\w.§-])(\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?)(?![\w-])")
INLINE = re.compile(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?")


def fmts(v: float) -> set:
    import math
    if not math.isfinite(v):
        return set()  # overflowed derived formatting is not numeric evidence
    out = {f"{v:.{d}f}" for d in range(0, 7)} | {f"{v:,.{d}f}" for d in range(0, 4)}
    out |= {f"{v:.1e}", f"{v:.2e}", f"{v:.3e}", f"{v:.4e}"}
    if abs(v - round(v)) < 1e-12:
        out |= {str(int(round(v))), f"{int(round(v)):,}"}
    return out


def numbers_in(obj, acc):
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        import math
        if not math.isfinite(float(obj)):
            raise ValueError("non-finite numeric report value")
        acc.append(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            numbers_in(v, acc)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            numbers_in(v, acc)
    elif isinstance(obj, str):
        if re.fullmatch(r"[0-9a-fA-F]{40,64}", obj):
            return  # source/commit SHA is an identifier, not a measurement
        for m in INLINE.finditer(obj):
            try:
                import math
                value = float(m.group())
                if math.isfinite(value):
                    acc.append(value)
            except ValueError:
                pass


def harvest(obj, direct, derived, groups):
    """direct: 표기 집합 / derived: 같은 표 안 파생값 / groups: 리스트별 숫자 모음."""
    if isinstance(obj, dict):
        for v in obj.values():
            harvest(v, direct, derived, groups)
        return
    if isinstance(obj, (list, tuple)):
        acc = []
        numbers_in(obj, acc)
        if acc:
            groups.append(acc)
        for v in obj:
            harvest(v, direct, derived, groups)
        return
    if isinstance(obj, str):
        acc = []
        numbers_in(obj, acc)
        direct.update(x for a in acc for x in fmts(a))
        return
    if isinstance(obj, (int, float)) and not isinstance(obj, bool):
        direct.update(fmts(float(obj)))


def build_pools():
    direct, derived, groups = set(), set(), []
    nfiles = 0
    for f in sorted(REP.glob("*.json")):
        harvest(json.loads(f.read_text(encoding="utf-8")), direct, derived, groups)
        nfiles += 1
    for acc in groups:                     # 표 단위 파생 (차·%p·비·%비·합·곱)
        if len(acc) > 64:
            pairs = list(zip(acc, acc[1:]))
        else:
            pairs = [(a, b) for a in acc for b in acc]
        for a, b in pairs:
            for cand in (abs(a - b), abs(a - b) * 100.0, (a / b if b else 0.0),
                         (a / b * 100.0 if b else 0.0), a + b, a * b):
                for d in range(0, 5):
                    derived.add(round(cand, d))
    return direct, derived, nfiles, sum(len(g) for g in groups)


# ── 머리값 대조: 핵심 수치는 '파일의 어느 키'에서 왔는지 명시적으로 묶는다 ────
# 전수 대조는 표기가 달라지면(라운드·%p 환산) 느슨해진다. 그래서 리포트의 얼굴인 값들은
# 경로로 박아 두고, 포맷까지 함께 검사한다. README 를 고르고 이 목록이 붉으면 **README 가 낡은 것**이다.
KEY_SPECS = [
    ("G1 오차 1", "verify", ["요구_실측", 0, "최대상대오차"], ".3e"),
    ("G1 오차 2", "verify", ["요구_실측", 1, "최대상대오차"], ".3e"),
    ("G1 오차 3", "verify", ["요구_실측", 2, "최대상대오차"], ".3e"),
    ("코사인 오차", "search", ["최대오차"], ".3e"),
    ("LR acc", "classify", ["비교", 0, "accuracy"], ".4f"),
    ("LR F1", "classify", ["비교", 0, "macro_f1"], ".4f"),
    ("SVC acc", "classify", ["비교", 1, "accuracy"], ".4f"),
    ("오분류 건수", "classify", ["오분류", "오분류건수"], "d"),
    ("sci.space F1", "classify", ["클래스별_LR", 2, "f1"], ".4f"),
    ("혼선 1", "classify", ["상위_혼선3_LR", 0, "count"], "d"),
    ("기본 acc", "ablation", ["실데이터", "표", 0, "accuracy"], ".4f"),
    ("구두점 acc", "ablation", ["실데이터", "표", 2, "accuracy"], ".4f"),
    ("bigram acc", "ablation", ["실데이터", "표", 4, "accuracy"], ".4f"),
    ("어휘수 캡이전", "ablation", ["실데이터", "표", 0, "어휘수_캡이전"], ","),
    ("예산 8000 uni", "ablation", ["특성예산_대조", "표", 2, "accuracy"], ".4f"),
    ("TF log acc", "bonus", ["보너스1_TF변형", 1, "accuracy"], ".4f"),
    ("TF double acc", "bonus", ["보너스1_TF변형", 2, "accuracy"], ".4f"),
    ("BM25 순위이동", "bonus", ["보너스2_BM25", "평균순위이동"], ".2f"),
    ("BM25 CV", "bonus", ["보너스2_BM25", "문서길이", "CV"], ".3f"),
    ("길이 p50", "bonus", ["보너스2_BM25", "문서길이", "p10_p50_p90", 1], "d"),
    ("역색인 배율", "bonus", ["보너스3_역색인", "표", 3, "배율"], ".2f"),
    ("한국어 PlanB acc", "korean", ["표", 0, "accuracy"], ".4f"),
    ("한국어 축약 acc", "korean", ["표", 1, "accuracy"], ".4f"),
    ("문서수", "metrics", ["코퍼스", "문서수"], "d"),
    ("그림 수", "metrics", ["그림"], "len"),
    ("소요초", "metrics", ["소요초"], ".1f"),
]


def dig(obj, path):
    cur = obj
    for k in path:
        cur = cur[k]
    return cur


def key_check(readme_text: str, verbose: bool = True):
    bad = []
    for label, name, path, fmt in KEY_SPECS:
        try:
            v = dig(json.loads((REP / f"{name}.json").read_text(encoding="utf-8")), path)
        except Exception as exc:                       # 키 drift = 리포트가 낡았다는 신호
            bad.append(f"{label}: {name}.json 경로 {path} 를 못 읽음 ({type(exc).__name__})")
            continue
        want = str(len(v)) if fmt == "len" else (f"{v:,}" if fmt == "," else f"{v:{fmt}}")
        if want not in readme_text:
            bad.append(f"{label}: README 에 '{want}' 없음 (출처 {name}.json{'/'.join(map(str, path))})")
    if verbose:
        print(f"[cross_check] 머리값 대조 {len(KEY_SPECS) - len(bad)}/{len(KEY_SPECS)} 일치")
    return bad


def reconciles(tok, direct, derived):
    if tok in direct:
        return True
    try:
        x = float(tok.replace(",", ""))
    except ValueError:
        return False
    return x in derived or -x in derived


def check_file(path, direct, derived):
    out = []
    fence = False                       # ``` 안은 '실행 전사' 영역 → 이 검사는 바깥의 서술을 본다
    lines = pathlib.Path(path).read_text(encoding="utf-8").splitlines()
    skip_marks = sum(1 for l in lines if SKIP_MARK in l)
    for ln, line in enumerate(lines, 1):
        if SKIP_MARK in line:           # '지난 런의 값'을 인용하는 문장(정정 기록)은 예외. 줄 마지막에 마크를 박는다.
            continue
        if line.lstrip().startswith("```"):
            fence = not fence
            continue
        if fence or line.lstrip().startswith("    $"):
            continue
        for m in NUM.finditer(line):
            tok = m.group(1)
            if tok in ALLOW:
                continue
            if re.fullmatch(r"\d{1,3}(,\d{3})+", tok):      # 31,851 → 천 단위 콤마(단일 수치)
                if not reconciles(tok, direct, derived):
                    out.append(f"{pathlib.Path(path).name}:{ln}: {tok} ← …{line.strip()[:96]}")
                continue
            if "," in tok:                                   # [165,3,12,4] → 요소마다
                parts = [s for s in tok.split(",") if s]
                missing = [s for s in parts if s not in ALLOW and not reconciles(s, direct, derived)]
                if not missing:
                    continue
                out.append(f"{pathlib.Path(path).name}:{ln}: {tok} ← 리스트 요소 없음 {missing}")
                continue
            if "." not in tok and "e" not in tok.lower() and abs(float(tok)) < 100:
                continue                                     # 100 미만 맨 정수는 번호·구조
            if not reconciles(tok, direct, derived):
                out.append(f"{pathlib.Path(path).name}:{ln}: {tok} ← …{line.strip()[:96]}")
    return out


def cli_block_check(readme_text: str, verbose: bool = True) -> list:
    """README 의 안(A) '예시 출력' 블록(코드블록이라 위 검사가 스캔하지 않는다)을 search.json 과 대조한다.

    예시 출력은 리포트에서 유일하게 '사람이 터미널에서 옮겨 붙인' 영역이다. 그래서 가장 낡기 쉬운 곳이기도
    하다(재실행해서 출력이 바뀌면 아무도 모른다). 질의 문장까지 함께 대조해 '같은 질의의 같은 런'인지 확인한다.
    """
    if "안(A) CLI" not in readme_text or "예시 출력" not in readme_text:
        return ["안(A) 예시 출력 블록이 README 에 없다(요구: 실행 방법 + 예시 출력)"]
    seg = readme_text.split("안(A) CLI", 1)[1]
    seg = seg.split("```", 3)
    body = next((s for s in seg if "score=" in s), "")
    m_q = re.search(r'\$ python main\.py --query "([^"]+)"', body)
    pairs = [(float(a), int(b)) for a, b in re.findall(r"score=([\d.]+)\s+doc_id=(\d+)", body)]
    if not m_q or not pairs:
        return ["안(A) 블록에서 질의 또는 (score, doc_id) 를 읽지 못했다"]
    sj = json.loads((REP / "search.json").read_text(encoding="utf-8"))
    row = next((r for r in sj["rows"] if r["쿼리"] == m_q.group(1)), None)
    if row is None:
        return [f"README 예시의 질의 '{m_q.group(1)}' 가 search.json 에 없다(예시는 리포트에 있는 질의로 쓴다)"]
    want = [(h["score"], h["doc_id"]) for h in row["top5"]]
    if want != pairs:
        return [f"안(A) 예시 출력이 search.json 과 다름\n     파일: {want}\n     README: {pairs}"]
    if verbose:
        print(f"[cross_check] 안(A) 예시 출력: 질의 일치 ✓ · 상위 {len(pairs)}건 (score, doc_id) 일치 ✓")
    return []


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="README 인용 숫자 전수 대조")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--self-test", action="store_true",
                    help="지어낸 숫자로 이 검사가 붉어지는지 확인(구분력 검증)")
    ap.add_argument("--files", nargs="*", default=None)
    args = ap.parse_args(argv)
    direct, derived, nfiles, nvals = build_pools()
    rc = 0

    if args.self_test:
        # 구분력 검사: 실제 값에서 맨 앞 숫자 하나를 바꿔 쓴 '거의 맞아 보이는 README' 가 붉어져야 한다.
        real = (ROOT / "README.md").read_text(encoding="utf-8")
        truth = dig(json.loads((REP / "verify.json").read_text(encoding="utf-8")), KEY_SPECS[0][2])
        tampered = real.replace(f"{truth:.3e}", "0.000e+00", 1)
        assert tampered != real, "self-test: tamper 실패(원본에 값이 없다)"
        hit = bool(key_check(tampered, verbose=False))
        print(f"[cross_check] self-test: G1 오차를 0.000e+00 으로 바꾸면 → "
              + ("잡는다(구분력 있음)" if hit else "** 못 잡는다: 검사를 고쳐라**"))
        rc = 0 if hit else 1

    targets = [pathlib.Path(f) for f in args.files] if args.files else [ROOT / "README.md", REP / "analysis.md"]
    bad = [h for f in targets for h in check_file(f, direct, derived)]
    print(f"[cross_check] reports {nfiles}개·수치 {nvals}개·표기 {len(direct)}종·파생 {len(derived)}종 · "
          f"대상 {[pathlib.Path(t).name for t in targets]} · 출처 없음 {len(bad)}건")
    for h in bad[:40]:
        print("  " + h)
    if len(bad) > 40:
        print(f"  … 외 {len(bad) - 40}건")
    rtext = "\n".join(pathlib.Path(f).read_text(encoding="utf-8") for f in targets)
    kbad = key_check(rtext) if (ROOT / "README.md").exists() else []
    for h in kbad[:40]:
        print("  [key] " + h)
    # 안(A) '예시 출력' 은 코드블록이라 전수 대조가 스캔하지 않는다 → 리포트와 따로 대조한다(가장 낡기 쉬운 곳).
    clibad = cli_block_check(rtext) if (ROOT / "README.md").exists() else []
    for h in clibad[:4]:
        print("  [안(A)] " + h)
    if bad or kbad or clibad:
        print("→ reports 의 값으로 고치거나(기본), 파생 계산이면 ALLOW 에 이유를 적어 등록한다.")
        print("  hint: `run_all.py` 를 다시 돌리면 `소요초`·ms·배율은 반드시 바뀐다(같은 컴퓨터가 아니다).")
        print("        그 경우 정석은 README 를 새 런의 표로 다시 쓰는 것이다(숫자만 손으로 맞추지 말 것).")
    if not bad and not kbad and not clibad:
        print("→ PASS: 리포트의 모든 숫자(안(A) 예시 출력 포함)가 이 런의 reports/*.json 에서 재구성된다")
    return rc or (1 if (bad or kbad or clibad) else 0)


if __name__ == "__main__":
    raise SystemExit(main())
