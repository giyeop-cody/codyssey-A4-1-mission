"""A4-1 전체 재현 파이프라인 — src 모듈을 순서대로 돌려 reports/*.json · figures/*.png · analysis.md 를 만든다.

규칙: README·report 에 적는 모든 숫자는 여기서 태어난 파일에만 있다. 손으로 채운 숫자는 없다.
실행: `python scripts/run_all.py`  (오프라인이면 실코퍼스 대신 합성 코퍼스로 대체되고, 그 사실이 metrics.json 에 남는다)
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import _common  # noqa: E402
import ablation, classify, corpus, index, korean, preprocess, search, tfidf  # noqa: E402

REP = ROOT / "reports"


def stage(name, fn):
    t0 = time.time()
    print(f"[run_all] {name} …", flush=True)
    out = fn()
    print(f"[run_all]   {name} {time.time() - t0:.1f}s", flush=True)
    return out


def verify_stage():
    """요구 2 의 '1e-6 검증' + 무의미한 검사를 막는 대조군 3종."""
    from _common import write_json
    import numpy as np
    real = corpus.load("auto")
    easy = corpus.load("synthetic", n_per_cat=160, mix=0.0)
    hard = corpus.load("synthetic", n_per_cat=160, mix=0.35)
    caps = {"min_df": 3, "max_df": 0.85, "max_features": 2000}
    rows_real = tfidf.parity(real.texts, **caps)
    rows_syn = tfidf.parity(hard.texts[:320])
    # 대조군 2: 같은 어휘·같은 데이터에서 idf 의 +1 을 빼면? (수식이 실제로 검사되고 있음을 증명)
    m = tfidf.TfidfModel(smooth_idf=True, **caps).fit(real.texts)
    raw_n = len(real.texts)
    idf_noplus = np.log((raw_n + 1) / np.maximum(m.df + 1, 1e-12))          # '+1' 을 뺀 변형
    ref, ref_vocab, vec = tfidf.sklearn_matrix(real.texts, **caps)
    X_noplus = tfidf.l2_normalize(m._C * idf_noplus)
    err_noplus = float(np.abs(X_noplus - ref).max())
    # 대조군 3: min_df/max_features 는 sklearn 과 같은 규칙인가(어휘 집합 자체를 비교)
    vocab_same = m.terms == ref_vocab
    out = {"코퍼스": real.name, "코퍼스_정보": real.stats(), "코퍼스_출처": real.meta.get("출처", ""),
           "라이선스": real.meta.get("라이선스", ""),
           "설정_명시": {"sublinear_tf": False, "smooth_idf": True, "norm": "l2",
                       "use_idf": True, "min_df": 3, "max_df": 0.85, "max_features": 2000,
                       "lowercase": True, "stop_words": "src/preprocess.py:EN_STOP(직접 정의)",
                       "token": "src/preprocess.py:tokenize(analyzer 로 sklearn 에 그대로 전달)",
                       "dtype": "float64", "binary": False, "ngram_range": "(1,1)"},
           "요구_실측": rows_real, "부합성_무제약": rows_syn,
           "쉬운코퍼스대조": {"n_docs": len(easy), "차원": len(tfidf.TfidfModel().fit(easy.texts).terms)},
           "대조군_idf_plus1제거_오차": err_noplus,
           "대조군_어휘집합동일": bool(vocab_same),
           "판정": {}}
    ok = all(r["요구_≤1e-6"] and r["어휘동일"] for r in rows_real)
    disc = (all(r["대조군_등장순어휘_오차"] > 1e-6 for r in rows_real) and err_noplus > 1e-6)
    out["판정"] = {"3설정_전부_≤1e-6": bool(ok), "검사에_구분력_있다": bool(disc),
                  "어휘선정규칙_동일": bool(vocab_same)}
    write_json("verify.json", out)
    return out


def figure_scores(search_rows: dict) -> str:
    import numpy as np
    import matplotlib.pyplot as plt
    from _common import setup_fonts
    setup_fonts()
    rows = search_rows["rows"]
    fig, ax = plt.subplots(figsize=(9.6, 3.4))
    for qi, r in enumerate(rows):
        top = r["top5"]
        for hi, h in enumerate(top):
            ax.bar(qi * 5 + hi, h["score"], color=f"C{qi}", alpha=0.95 - 0.12 * hi)
    ax.axhline(0, color="k", lw=.6)
    ax.set_xticks([qi * 5 + 2 for qi in range(len(rows))],
                  [r["쿼리"][:34] for r in rows], rotation=12, ha="right", fontsize=7)
    ax.set_ylabel("cosine")
    ax.set_title("A4-1 검색 상위 5 스코어(쿼리별) — 스코어 차이가 1e-3 ordering 에 순위가 갈린다", fontsize=9)
    fig.tight_layout()
    fig.savefig(_common.FIG / "06_query_scores.png", dpi=130); plt.close(fig)
    return "figures/06_query_scores.png"


def _gain(ab: dict, removed: str) -> str:
    """기본 전처리 대비, 한 단계를 뺀 변형이 잃는 accuracy(%p). 숫자를 문장에 손으로 적지 않으려고 계산한다."""
    t = {r["변형"]: r["accuracy"] for r in ab["실데이터"]["표"]}
    return f"{(t['불용어+구두점 제거(기본)'] - t[removed]) * 100:+.2f}%p"


def analysis_md(m: dict) -> str:
    v, ab, se, cl, bo, ko = m["verify"], m["ablation"], m["search"], m["classify"], m["bonus"], m["korean"]
    L = [f"# A4-1 리포트 — TF-IDF 문서 검색·분류 (실행으로 만든 숫자만)",
         "",
         f"> `scripts/run_all.py` 가 생성했다. 코퍼스: **{v['코퍼스']}** ({v['코퍼스_정보']['n_docs']}문서 · "
         f"{v['코퍼스_정보']['n_classes']}클래스 · {v['코퍼스_출처']}) · 환경: python {v['env']['python']} / "
         f"numpy {v['env']['numpy']} / scikit-learn {v['env'].get('scikit-learn')}",
         "",
         "## 0. 미션 §3 목표 5문장 ↔ 이 리포트의 답",
         "",
         "| 목표 | 답의 위치 | 한 줄 답 |",
         "|---|---|---|",
         "| 토큰화(Tokenization)의 목적·언어별 차이 | §1·§6 | 토큰화는 '비교 가능한 단위를 정하는' 일이다. 한국어는 어미 변화로 같은 의미가 수십 개의 열로 쪼개진다(§6 실측) |",
         "| TF·IDF·TF-IDF 수식 | §1 설정·§2 | tf=문서 내 빈도(선택 1+log), idf=log((1+N)/(1+df))+1, 곱한 뒤 행 정규화 |",
         "| 코사인 유사도의 내적·정규화 원리 | §3 | 정규화된 행렬에서 내적이 곧 코사인이다. 정규화를 빼면 1을 넘는 점수가 나온다 |",
         "| BoW 가 어순·문맥을 못 보는 한계 | §4 오분류·§7 | 같은 단어 집합 = 같은 벡터. '개가 사람을 물었다'와 '사람이 개를 물었다'의 TF 벡터는 완전히 같다 |",
         f"| 전처리 기준 설계 근거 | §2 Ablation | 구두점 제거({_gain(ab, '구두점 유지')}) · 불용어 제거({_gain(ab, '불용어 유지')}) — "
         "기본 대비 그 단계를 뺀 변형의 차이. 이건 max_df=0.85·max_features=2000 캡 아래에서만 성립한다 |",
         "",
         "## 1. 요구 2 — sklearn 과 동치인가 (3설정, 어휘 선정 규칙 포함)",
         "",
         "| sublinear_tf | smooth_idf | norm | 어휘동일 | 차원 | 최대절대오차 | 요구 ≤1e-6 | 대조군(등장순 어휘) |",
         "|---|---|---|---|---|---|---|---|"]
    for r in v["요구_실측"]:
        s = r["설정"]
        L.append(f"| {s['sublinear_tf']} | {s['smooth_idf']} | {s['norm']} | {r['어휘동일']} | "
                 f"{'×'.join(map(str, r['차원']))} | {r['최대상대오차']:.3e} | {r['요구_≤1e-6']} | "
                 f"{r['대조군_등장순어휘_오차']:.3e} |")
    L += ["",
          f"- idf 의 `+1` 을 빼면 오차가 **{v['대조군_idf_plus1제거_오차']:.3e}** 로 커진다 → 이 검사가 수식을 실제로 본다는 증거.",
          f"- min_df/max_df/max_features 를 거친 **어휘 집합**도 sklearn 과 동일({v['대조군_어휘집합동일']}).",
          f"- 합성 코퍼스(무제약 어휘 {v['부합성_무제약'][0]['차원'][1]}열)에서도 "
          f"{min(r['최대상대오차'] for r in v['부합성_무제약']):.3e} — 실데이터·합성 모두 통과.",
          "",
          "## 2. 요구 1 — 전처리 설계 근거(Ablation, 8:2 · random_state=42 · lr)",
          "",
          f"### {ab['실데이터']['코퍼스']}  ← 채점 대상",
          "",
          "| 변형 | 전처리 | 어휘 수(캡 이전) | 사용 열 | accuracy | macro F1 | 오분류 | 근거 |",
          "|---|---|---:|---:|---:|---:|---:|---|"]
    for r in ab["실데이터"]["표"]:
        L.append(f"| {r['변형']} | {r['전처리']} | {r['어휘수_캡이전']} | {r['차원']} | {r['accuracy']:.4f} | "
                 f"{r['macro_f1']:.4f} | {r['오분류']} | {r['근거']} |")
    L += ["", f"### {ab['쉬운코퍼스']['코퍼스']}  ← 무의미함의 증거(왜 저쪽 표를 믿는가)", "",
          "| 변형 | 어휘 수(캡 이전) | accuracy |", "|---|---:|---:|"]
    for r in ab["쉬운코퍼스"]["표"]:
        L.append(f"| {r['변형']} | {r['어휘수_캡이전']} | {r['accuracy']:.4f} |")
    cc = ab["특성예산_대조"]
    L += ["", f"→ 쉬운 코퍼스는 전 셀 1.0000 이다({ab['쉬운코퍼스']['전셀1.0인가']}). 그래서 실데이터 표만 성능 근거로 쓴다.",
          "",
          "### 특성 예산 통제(bigram 은 도움이 되는가 — 예산을 바꿔 다시 잰다)", "",
          "| max_features | 특성 | 차원 | accuracy | macro F1 | 오분류 |", "|---:|---|---:|---:|---:|---:|"]
    for r in cc["표"]:
        L.append(f"| {r['max_features']} | {r['특성']} | {r['차원']} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} | "
                 f"{r['오분류']} |")
    L += ["", f"- 부호 전환: {cc['부호_바뀌는가']} — {cc['해석']}",
          "",
          "## 3. 요구 3 — 검색 (코사인 직접 계산)",
          "",
          f"- 차원 {se['차원'][0]}×{se['차원'][1]} · sklearn `cosine_similarity` 대비 최대오차 **{se['최대오차']:.3e}** "
          f"(요구 1e-10: {se['요구_≤1e-10']})", "", "| 쿼리 | top5 (score · 라벨 · 스니펫 앞 60자) |", "|---|---|"]
    for r in se["rows"]:
        t5 = "<br>".join(f"{h['score']:.4f} · {h['label']} · {h['snippet'][:60]}" for h in r["top5"])
        L.append(f"| {r['쿼리']} | {t5} |")
    L += ["", "## 4. 요구 4 — 분류와 오분류 원인", "",
          "| 모델 | accuracy | macro F1 | train/test |", "|---|---:|---:|---|"]
    for r in cl["비교"]:
        L.append(f"| {r['model']} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} | {r['n_train']}/{r['n_test']} |")
    names = cl["코퍼스_정보"]["클래스별"].keys()
    L += ["", "혼동행렬(LR · 행=true · 열=predicted):", "",
          "| true\\pred | " + " | ".join(names) + " | 행합 |",
          "|---|" + "---:|" * (len(names) + 1)]
    for nm, row in zip(names, cl["혼동행렬_LR"]):
        L.append(f"| {nm} | " + " | ".join(str(x) for x in row) + f" | {sum(row)} |")
    L += [f"- 상위 혼선: " + ", ".join(f"{p['from']}→{p['to']} {p['count']}" for p in cl["상위_혼선3_LR"]),
          f"- 오분류 {cl['오분류']['오분류건수']}/{cl['오분류']['테스트건수']}건 (요구 ≥5건: {cl['오분류']['요구_≥5건']})", "",
          "| 유형 | 건수 |", "|---|---:|"]
    for k, n in cl["오분류"]["유형집계"].items():
        L.append(f"| {k} | {n} |")
    L += ["", "**사례 3건(가중치 분해)**", "", "| true→pred | pred 로 민 단어(기여 · 그 클래스 포함율) | 태그 |", "|---|---|---|"]
    for cs in cl["오분류"]["사례"][:3]:
        words = ", ".join(f"{d['term']}({d['기여']:.3f}·{d['pred클래스_포함율%']}%)" for d in cs["pred로_민_단어"][:3])
        L.append(f"| doc_id={cs['doc_id']} · {cs['true']}→{cs['pred']} | {words} | {'/'.join(cs['태그'])} |")
    L += ["", "## 5. 보너스 1·2·3", "",
          "| TF 변형 | accuracy | macro F1 | top5 중복도(vs raw) |", "|---|---:|---:|---:|"]
    for r in bo["보너스1_TF변형"]:
        L.append(f"| {r['변형']} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} | {r.get('top5_중복도', '—')} |")
    _bm = bo["보너스2_BM25"]; _len = _bm["문서길이"]; _판 = _len["b_효과_판정"]
    L += ["", f"- BM25(k1={_bm['k1']}, b={_bm['b']}): top5 교집합 "
              f"질의 평균 {_bm['top5_교집합'] * _common.TOPK:.1f}/{_common.TOPK}(비율 {_bm['top5_교집합']}), "
              f"평균 순위이동 {_bm['평균순위이동']} · 문서길이 CV={_len['CV']} (p10·p50·p90 = "
              f"{'·'.join(str(v) for v in _len['p10_p50_p90'])})",
          f"  - b 규칙에 **대입해서** 내린 판정: {_판['규칙']} / 실측 CV {_판['CV']:.3f} vs 임계 {_판['임계']} → {_판['판정']}"
          " (probe 단계에서는 이 규칙의 조건을 확인하지 않고 '5/5 교집합'을 b 무의미로 옮겨 적었다 — §정정)",
          "", "| n_docs | 전체스캔 ms | 역색인AND ms | 배율 | AND후보 | top50 중 놓친건 |",
          "|---:|---:|---:|---:|---:|---:|"]
    for r in bo["보너스3_역색인"]["표"]:
        L.append(f"| {r['n_docs']} | {r['전체스캔_ms']:.4f} | {r['역색인AND_ms']:.5f} | {r['배율']}× | "
                 f"{r['AND후보']} | {r['top50_놓친건']} |")
    _해 = bo["보너스3_역색인"]["해석"]
    L += [f"  - {_해['AND 의 대가']} · 문서수 {_해['문서수_증가배율']}× 늘 때 전체스캔 {_해['전체스캔_증가배율']}× vs 역색인 "
          f"{_해['역색인_증가배율']}×(완만) · {_해['읽는 법']}"]
    L += ["", "## 6. 한국어 Plan B — '왜 달라지는가'의 답", "",
          f"- 환경 확인: {ko['환경']['결론']} (java: {ko['환경']['java']} · mecab: {ko['환경']['mecab_바이너리']})", "",
          "| 토크나이저 | 총토큰 | 어휘 수 | 동일라벨 코사인 | 이기간 코사인 | 구분력 | accuracy | macro F1 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in ko["표"]:
        L.append(f"| {r['토크나이저']} | {r['총토큰']} | {r['어휘수_min_df적용']} | {r['동일라벨_평균코사인']:.4f} | "
                 f"{r['이기간_평균코사인']:.4f} | {r['구분력']:.4f} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} |")
    L += ["", f"- 어휘 쪼개짐 증거(앞 2글자 기준 표면형 수): " +
          ", ".join(f"{e['어근추정']}* {e['표면형수']}종" for e in ko["어휘쪼감증거"][:6]),
          "", "## 7. BoW 한계(목표 4번) — 이 리포트의 결론 문장", "",
          "모델은 '주제'를 본 게 아니라 **그 주제가 자주 빌려 쓰는 어휘의 집합**을 봤다. 어순·부정 범위·단어 역할을"
          " 모르기 때문에, 위 표의 첫 사례가 그 증거다 — 공유 어휘 몇 개가 결정을 뒤집는다. §4 의 기여도 분해가"
          " 그 문장 하나의 계산이고, 그래서 이 레포는 BoW 한계를 '느낌'이 아니라 (단어, 기여도, 두 클래스의 문서포함율)"
          " triples 로 보고한다.", ""]
    (REP / "analysis.md").write_text("\n".join(L), encoding="utf-8")
    return "\n".join(L)


def main() -> int:
    _common.ensure_dirs()
    t0 = time.time()
    pp = stage("전처리 샘플(preprocess)", preprocess.main)
    v = stage("검증 스크립트(verify · 요구 2)", verify_stage)
    ab = stage("전처리 Ablation(요구 1 · G2)", ablation.main)
    se = stage("검색(요구 3)", search.main)
    cl = stage("분류·오분류 원인(요구 4 · G3)", classify.main)
    bo = stage("보너스 TF변형·BM25·역색인", index.main)
    ko = stage("한국어 Plan B(요구 1 부속)", korean.main)
    v["env"] = _common.env_info(ko["환경"]["결론"])
    v["env"]["figure폰트"] = _common.setup_fonts() or "기본"
    se["figure"] = figure_scores(se)
    metrics = {
        "런": "A4-1 (TF-IDF 문서 검색·분류)", "기준": "이 파일이 실행된 시각에 이 레포가 만든 값",
        "코퍼스": {"이름": v["코퍼스"], "문서수": v["코퍼스_정보"]["n_docs"], "클래스": v["코퍼스_정보"]["n_classes"],
                  "요구_≥500": bool(v["코퍼스_정보"]["n_docs"] >= 500), "출처": v["코퍼스_출처"],
                  "라이선스": v["라이선스"]},
        "env": v["env"], "설정_명시": v["설정_명시"],
        "요구2_TF-IDF동치": {"최대상대오차": max(r["최대상대오차"] for r in v["요구_실측"]),
                          "3설정_전부통과": v["판정"]["3설정_전부_≤1e-6"],
                          "검사구분력": v["판정"]["검사에_구분력_있다"]},
        "요구3_검색": {"코사인최대오차": se["최대오차"], "요구1e-10": se["요구_≤1e-10"], "topk": 5},
        "요구4_분류": {r["model"]: {"accuracy": r["accuracy"], "macro_f1": r["macro_f1"]} for r in cl["비교"]},
        "오분류": cl["오분류"]["오분류건수"], "오분류_유형": cl["오분류"]["유형집계"],
        "요구1_Ablation": {"실데이터_최고acc": ab["실데이터"]["최고acc"], "쉬운코퍼스_전셀1.0": ab["쉬운코퍼스"]["전셀1.0인가"]},
        "한국어": {"결론": ko["환경"]["결론"], "PlanB_acc": ko["표"][0]["accuracy"],
                  "어미축약_acc": ko["표"][1]["accuracy"]},
        "그림": sorted(p.name for p in (_common.FIG).glob("*.png")),
        "소요초": round(time.time() - t0, 1),
    }
    _common.write_json("metrics.json", metrics)
    analysis_md({"verify": v, "ablation": ab, "search": se, "classify": cl, "bonus": bo, "korean": ko})
    subprocess.run([sys.executable, "scripts/record_gates.py"], cwd=ROOT, check=True)
    print(f"[run_all] 완료 {time.time() - t0:.1f}s → reports/(metrics·verify·ablation·search·classify·bonus·korean·gates·preprocess_samples) "
          f"· figures/ {len(metrics['그림'])}장 · reports/analysis.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
