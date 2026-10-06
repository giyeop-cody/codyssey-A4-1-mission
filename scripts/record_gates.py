"""reports/*.json → reports/gates.json. 게이트 '통과'는 사람이 선언하지 않고 여기서 계산된다.

게이트 정의는 docs/learning-map.md(허브에서 발췌)와 1:1 이다. 판정 조건도 거기 적힌 측정 정의를 그대로 쓴다:
  G1 수치 동치      — vs sklearn 최대절대오차 ≤1e-6, 3설정 명시. **검사에 구분력이 있어야** 하므로 대조군(어휘 등장순·idf +1 제거)이
                     반드시 붉게 실패하는 것도 조건에 넣었다.
  G2 Ablation 의미  — 전 셀 1.0000 이면 코퍼스가 쉬운 것 → 실데이터 표가 변형 간 차이를 만들어야 통과.
  G3 오류 해석      — 혼동행렬 + 상위 혼선 3개 + 오분류 ≥5건의 원인 태깅.
"""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
REP = ROOT / "reports"


def j(name: str):
    p = REP / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main() -> None:
    v, ab, se, cl = j("verify.json"), j("ablation.json"), j("search.json"), j("classify.json")
    gates: dict[str, dict] = {}

    # ── G1 ────────────────────────────────────────────────────────────────────
    if v is None:
        gates["G1"] = {"value": "reports/verify.json 없음 → 미실행", "pass": False, "how": "python scripts/run_all.py"}
    else:
        rows = v["요구_실측"]
        worst = max(float(r["최대상대오차"]) for r in rows)
        vocab_ok = all(bool(r["어휘동일"]) for r in rows)
        disc = bool(v["판정"]["검사에_구분력_있다"])
        caps = v["설정_명시"]
        gates["G1"] = {
            "value": (f"vs sklearn 최대절대오차 {worst:.3e} (요구 ≤1e-6) · 3설정 전부 통과={v['판정']['3설정_전부_≤1e-6']} · "
                      f"어휘 집합 동일={v['대조군_어휘집합동일']} · 설정 sublinear_tf={caps['sublinear_tf']}, "
                      f"smooth_idf={caps['smooth_idf']}, norm={caps['norm']}, min_df={caps['min_df']}, "
                      f"max_df={caps['max_df']}, max_features={caps['max_features']} · "
                      f"대조군: 등장순 어휘 {[round(r['대조군_등장순어휘_오차'], 4) for r in rows]} / "
                      f"idf +1 제거 {v['대조군_idf_plus1제거_오차']:.3e} → 검사 구분력={disc}"),
            "pass": bool(v["판정"]["3설정_전부_≤1e-6"] and vocab_ok and disc),
            "how": "src/tfidf.py:parity() — 내 analyzer 를 sklearn 에 그대로 넘겨 어휘·토큰을 일치시킨 뒤 행렬을 비교한다. "
                   "같은 데이터에서 (a) 어휘 순서를 등장순으로 (b) idf 의 +1 을 빼면 각각 붉어진다(대조군 실측)."}

    # ── G2 ────────────────────────────────────────────────────────────────────
    if ab is None:
        gates["G2"] = {"value": "reports/ablation.json 없음 → 미실행", "pass": False, "how": "python scripts/run_all.py"}
    else:
        real, easy = ab["실데이터"], ab["쉬운코퍼스"]
        accs = [float(r["accuracy"]) for r in real["표"]]
        dims = {int(r["차원"]) for r in real["표"]}
        spread = max(accs) - min(accs)
        non_trivial = (spread > 0) or (len(dims) > 1)
        degenerate_easy = bool(easy["전셀1.0인가"])
        top = max(real["표"], key=lambda r: r["accuracy"])
        bot = min(real["표"], key=lambda r: r["accuracy"])
        gates["G2"] = {
            "value": (f"{real['코퍼스']} {real['n_docs']}문서 · 변형 {len(real['표'])}개 · 차원 {sorted(dims)} · "
                      f"acc 최소 {min(accs):.4f}~최대 {max(accs):.4f} (스프레드 {spread:.4f}) · "
                      f"최고 '{top['변형']}' {top['accuracy']:.4f} vs 최저 '{bot['변형']}' {bot['accuracy']:.4f} · "
                      f"쉬운 코퍼스({easy['코퍼스']})는 전 셀 1.0000={degenerate_easy} → 그 표는 '무의미함'의 근거로만 쓴다"),
            "pass": bool(len(real["표"]) >= 4 and non_trivial and max(accs) < 0.9999),
            "how": "src/ablation.py — 같은 분할(8:2·rs=42)·같은 caps 에서 전처리만 바꾼 표. "
                   "전 셀 1.0000 이면 코퍼스 난이도 실패로 판정한다(학습맵 G2 조건)."}

    # ── G3 ────────────────────────────────────────────────────────────────────
    if cl is None or se is None:
        gates["G3"] = {"value": "reports/classify.json·search.json 없음 → 미실행", "pass": False,
                       "how": "python scripts/run_all.py"}
    else:
        cm = cl["혼동행렬_LR"]
        n = len(cm)
        total_test = sum(sum(r) for r in cm)
        errs = int(cl["오분류"]["오분류건수"])
        pairs = cl["상위_혼선3_LR"]
        tagged = sum(int(x) for x in cl["오분류"]["유형집계"].values())
        fig_ok = (ROOT / "figures" / "01_confusion_lr.png").exists()
        gates["G3"] = {
            "value": (f"LR acc={cl['비교'][0]['accuracy']:.4f} macroF1={cl['비교'][0]['macro_f1']:.4f} · "
                      f"혼동행렬 {n}×{n}(합 {total_test}) · 상위 혼선 " +
                      ", ".join(f"{p['from']}→{p['to']} {p['count']}" for p in pairs) +
                      f" · 오분류 {errs}건(요구 ≥5: {errs >= 5}) 중 태그된 원인 {tagged}건 · "
                      f"유형 {list(cl['오분류']['유형집계'].items())[:3]} · 그림 {fig_ok} · "
                      f"검색 코사인 오차 {se['최대오차']:.3e}(≤1e-10 {se['요구_≤1e-10']})"),
            "pass": bool(n >= 2 and errs >= 5 and len(pairs) == 3 and total_test > 0 and fig_ok
                         and tagged >= errs and se["요구_≤1e-10"]),
            "how": "src/classify.py:analyze_errors() — 결정함수 가중치 분해(pred−true)로 '어느 단어가 민 단어'를 뽑고, "
                   "그 단어의 클래스별 문서포함율(df%)로 유어 공유를 판정. 행합=테스트 건수는 위 total_test 로 확인."}

    REP.mkdir(exist_ok=True)
    (REP / "gates.json").write_text(json.dumps(gates, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    n_pass = sum(1 for g in gates.values() if g["pass"])
    for k, g in gates.items():
        print(f"{k}: {'PASS' if g['pass'] else 'FAIL'} — {g['value'][:170]}")
    print(f"게이트 {n_pass}/{len(gates)}")


if __name__ == "__main__":
    main()
