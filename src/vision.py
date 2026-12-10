"""A4-1 추가 실험 — 비전 코퍼스에서 BoW(TF-IDF)의 두 한계를 재고, 고치는 방법이 얼마나 되돌리는지 잰다.

기준 문서: docs/vision-extension.md. 데이터: scripts/fetch_vision.py 가 만든 data/vision_*.json (커밋 안 함).

실험 V1 동의어(표기 차이) — "edge detection / canny / sobel" 처럼 같은 개념의 다른 표현으로 질의했을 때
    ① 그 개념 논문을 얼마나 찾나(R-precision) ② **질의 표현이 없는** 같은 개념 논문을 얼마나 찾나(교차 재현율)
    ③ 표현만 바꾼 질의끼리 상위 20건이 얼마나 겹치나(Jaccard). 방법 3개: TF-IDF / PRF(Rocchio) / LSA.
실험 V2 다의어 — 'kernel'·'feature' 한 열이 분류별로 다른 뜻을 한데 섞는 정도(뜻 순도)와,
    bigram 열(convolution_kernel, linux_kernel …)이 뜻을 얼마나 갈라내는지. 질의 뜻 정밀도(top-20).
실험 V3 분류 — 5개 arXiv 분류(cs.CV·eess.IV·cs.OS·cs.SE·stat.ML), LR 8:2 · random_state 고정, 오분류 원인 태깅.
V1 감사 — 정답(개념 사전)이 맞는지, 따로 판정한 관련성(src/vision_judgments.py, Claude 1차 판정·작성자 검수)과 대조한다.
실험 V4 한국어·교차언어 — 위키백과 ko/en 문서로 '경계 검출' ↔ 'edge detection' 이 만나는지(별도 함수).
"""
from __future__ import annotations

import json
import re
from collections import Counter

import numpy as np

from _common import DATA, FIG, SEED, ensure_dirs, write_json
from preprocess import PreprocConfig, tokenize
from search import cosine
from tfidf import TfidfModel, l2_normalize
from vision_lexicon import CONCEPTS, POLYSEMY
from vision_judgments import AUDIT_MISS, AUDIT_QUERIES, AUDIT_TOP, JUDGE, JUDGE_META

VISION = ("cs.CV", "eess.IV")
CATS = ["cs.CV", "eess.IV", "cs.OS", "cs.SE", "stat.ML"]
CAPS = {"min_df": 2, "max_df": 0.85, "max_features": 5000}
PRF_TOP, PRF_BETA = 10, 0.75          # Rocchio: q' = q + β·mean(상위 10건)
LSA_K = 200
JACCARD_K = 20
SENSE_K = 20

# 다의어 질의 — 의도한 뜻(분류 집합)과 함께. 맨 단어 질의는 '뜻 분포'만 본다.
SENSE_QUERIES = {
    "kernel": [("kernel", None),
               ("convolution kernel size", ("cs.CV", "eess.IV")),
               ("linux kernel scheduler", ("cs.OS",)),
               ("kernel methods gaussian process", ("stat.ML",))],
    "feature": [("feature", None),
                ("image feature extraction", ("cs.CV", "eess.IV")),
                ("feature requests from users", ("cs.SE",))],
}


# ── 공통 ──────────────────────────────────────────────────────────────────────
def norm_text(t: str) -> str:
    """구절 포함 판정용: 소문자 + 영숫자 외는 공백 → ' super resolution ' 처럼 양끝 공백."""
    return " " + re.sub(r"[^a-z0-9]+", " ", t.lower()).strip() + " "


def has_phrase(normed: str, phrase: str) -> bool:
    return norm_text(phrase) in normed


def load_arxiv(path=None) -> tuple[list[str], np.ndarray, list[dict]]:
    p = path or DATA / "vision_arxiv.json"
    docs = json.loads(p.read_text(encoding="utf-8"))["docs"]
    docs = [d for d in docs if d["primary"] in CATS]
    texts = [d["title"] + ". " + d["abstract"] for d in docs]
    y = np.array([CATS.index(d["primary"]) for d in docs])
    return texts, y, docs


def rocchio(q: np.ndarray, X: np.ndarray, top: int = PRF_TOP, beta: float = PRF_BETA) -> np.ndarray:
    """의사 연관 피드백: 1차 상위 `top` 건의 평균 벡터를 질의에 더한다. 사전 없이 '함께 나오는 단어'를 끌어온다."""
    s = cosine(q, X)
    if not np.any(s > 0):
        return q
    idx = np.argsort(-s, kind="stable")[:top]
    return q + beta * X[idx].mean(axis=0)


def ranks(scores: np.ndarray) -> np.ndarray:
    return np.argsort(-scores, kind="stable")


def sense_purity(cat_counts: Counter, sense_of: dict[str, str]) -> tuple[float, dict]:
    """열 하나가 가진 문서들을 '뜻'으로 묶었을 때 가장 큰 뜻의 비율(1.0 = 한 뜻만)."""
    senses = Counter()
    for c, n in cat_counts.items():
        senses[sense_of.get(c, "other")] += n
    tot = sum(senses.values())
    return (max(senses.values()) / tot if tot else 0.0), dict(senses.most_common())


# ── V1 동의어 ─────────────────────────────────────────────────────────────────
def synonym_experiment(texts, y, model: TfidfModel, X: np.ndarray) -> dict:
    from sklearn.decomposition import TruncatedSVD
    normed = [norm_text(t) for t in texts]
    vision = np.isin(y, [CATS.index(c) for c in VISION])
    svd = TruncatedSVD(n_components=LSA_K, random_state=SEED).fit(X)
    Z = l2_normalize(svd.transform(X))

    def score(method: str, q: np.ndarray) -> np.ndarray:
        if method == "tfidf":
            return cosine(q, X)
        if method == "prf":
            return cosine(rocchio(q, X), X)
        return cosine(svd.transform(q.reshape(1, -1))[0], Z)

    methods = ("tfidf", "prf", "lsa")
    rows, concepts = [], {}
    for concept, phrases in CONCEPTS.items():
        gold = np.array([vision[i] and any(has_phrase(normed[i], p) for p in phrases) for i in range(len(texts))])
        G = int(gold.sum())
        tops = {m: [] for m in methods}
        for ph in phrases:
            q = l2_normalize(model.transform([ph]))[0]
            toks = tokenize(ph, model.cfg)
            contains = np.array([has_phrase(n, ph) for n in normed])
            other = gold & ~contains                      # 같은 개념인데 '이 표현'은 안 쓴 논문
            row = {"개념": concept, "질의": ph, "정답수": G, "질의표현_포함_정답": int((gold & contains).sum()),
                   "교차정답수": int(other.sum()),
                   "어휘밖_질의토큰": [t for t in toks if t not in model.index]}
            for m in methods:
                r = ranks(score(m, q))
                topR, top10 = r[:G], r[:10]
                row[m] = {"R_precision": round(float(gold[topR].mean()), 4),
                          "P_at_10": round(float(gold[top10].mean()), 4),
                          "교차재현율_at_R": round(float(other[topR].sum() / max(other.sum(), 1)), 4)}
                tops[m].append(set(r[:JACCARD_K].tolist()))
            rows.append(row)
        jac = {}
        for m in methods:
            pairs = [len(a & b) / len(a | b) for i, a in enumerate(tops[m]) for b in tops[m][i + 1:]]
            jac[m] = round(float(np.mean(pairs)), 4)
        concepts[concept] = {"정답수": G, "표현수": len(phrases), f"표현간_top{JACCARD_K}_Jaccard": jac}

    def avg(m, k):
        return round(float(np.mean([r[m][k] for r in rows])), 4)
    summary = {m: {"R_precision": avg(m, "R_precision"), "P_at_10": avg(m, "P_at_10"),
                   "교차재현율_at_R": avg(m, "교차재현율_at_R"),
                   f"표현간_top{JACCARD_K}_Jaccard": round(float(np.mean(
                       [c[f"표현간_top{JACCARD_K}_Jaccard"][m] for c in concepts.values()])), 4)}
               for m in methods}
    return {"설정": {"PRF": f"Rocchio α=1 β={PRF_BETA} 상위 {PRF_TOP}건", "LSA": f"TruncatedSVD k={LSA_K}",
                   "검색 범위": "전체 코퍼스(비전 외 분류 포함)", "정답": "비전 분류 논문 중 개념 사전 표현을 하나라도 포함"},
            "평균": summary, "개념별": concepts, "질의별": rows}


# ── V1 감사: 사전 정답 vs 따로 판정한 관련성 ─────────────────────────────────
def judged_audit(texts, y, docs, model: TfidfModel, X: np.ndarray) -> dict:
    """사전 정답이 틀리는 두 방향을 잰다. ① 정밀도: 사전이 '정답'이라 한 상위 문서 중 판정도 1 인 비율.
    ② 누락: PRF 상위 R 에서 사전이 '오답'이라 한 문서 중 판정은 1 인 것. 풀은 vision_judgments 의 규칙대로 다시 만든다."""
    normed = [norm_text(t) for t in texts]
    vision = np.isin(y, [CATS.index(c) for c in VISION])
    ids = [d["id"] for d in docs]
    rows, missing = [], []
    agg = {"사전정답_판정1": 0, "사전정답_수": 0, "사전오답_판정1": 0, "사전오답_수": 0}
    for concept, ph in AUDIT_QUERIES:
        gold = np.array([vision[i] and any(has_phrase(normed[i], p) for p in CONCEPTS[concept]) for i in range(len(texts))])
        q = l2_normalize(model.transform([ph]))[0]
        r_t, r_p = ranks(cosine(q, X)), ranks(cosine(rocchio(q, X), X))
        miss = [i for i in r_p[:int(gold.sum())] if not gold[i]][:AUDIT_MISS]
        pool = list(dict.fromkeys([*r_t[:AUDIT_TOP], *r_p[:AUDIT_TOP], *miss]))
        lab = JUDGE[concept]
        missing += [f"{concept}:{ids[i]}" for i in pool if ids[i] not in lab]

        def judged_p(idx):
            js = [lab[ids[i]] for i in idx if ids[i] in lab]
            return round(float(np.mean(js)), 4) if js else None
        in_gold = [i for i in pool if gold[i]]
        g1 = sum(lab.get(ids[i], 0) for i in in_gold)
        m1 = sum(lab.get(ids[i], 0) for i in miss)
        agg["사전정답_판정1"] += g1; agg["사전정답_수"] += len(in_gold)
        agg["사전오답_판정1"] += m1; agg["사전오답_수"] += len(miss)
        rows.append({"개념": concept, "질의": ph, "풀": len(pool),
                     "판정_P@10": {"tfidf": judged_p(r_t[:AUDIT_TOP]), "prf": judged_p(r_p[:AUDIT_TOP])},
                     "사전_P@10": {"tfidf": round(float(gold[r_t[:AUDIT_TOP]].mean()), 4),
                                  "prf": round(float(gold[r_p[:AUDIT_TOP]].mean()), 4)},
                     "사전정답중_판정1": f"{g1}/{len(in_gold)}",
                     "사전오답후보중_판정1": f"{m1}/{len(miss)}",
                     "사전오답후보_PRF순위": [int(np.where(r_p == i)[0][0]) + 1 for i in miss]})
    return {"판정": JUDGE_META, "풀_규칙": f"질의별 TF-IDF 상위 {AUDIT_TOP} ∪ PRF 상위 {AUDIT_TOP} ∪ PRF 상위 R 의 사전 오답 첫 {AUDIT_MISS}건",
            "질의별": rows, "판정없는_풀문서": missing,
            "사전정답_정밀도": round(agg["사전정답_판정1"] / max(agg["사전정답_수"], 1), 4),
            "사전정답_수": agg["사전정답_수"],
            "사전오답후보_실제관련": f"{agg['사전오답_판정1']}/{agg['사전오답_수']}"}


# ── V2 다의어 ─────────────────────────────────────────────────────────────────
def polysemy_experiment(texts, y, docs_tok_uni, docs_tok_bi, model_uni, X_uni, model_bi, X_bi) -> dict:
    out = {}
    for word, senses in POLYSEMY.items():
        uni = Counter(CATS[y[i]] for i, toks in enumerate(docs_tok_uni) if word in set(toks))
        p_uni, dist_uni = sense_purity(uni, senses)
        bi_cols = Counter()
        bi_cat: dict[str, Counter] = {}
        for i, toks in enumerate(docs_tok_bi):
            for t in set(toks):
                if "_" in t and word in t.split("_"):
                    bi_cols[t] += 1
                    bi_cat.setdefault(t, Counter())[CATS[y[i]]] += 1
        frequent = [(t, n) for t, n in bi_cols.most_common() if n >= 5]
        bi_rows = []
        for t, n in frequent[:15]:
            p, dist = sense_purity(bi_cat[t], senses)
            bi_rows.append({"열": t, "문서수": n, "뜻순도": round(p, 4), "뜻분포": dist})
        w_pur = (sum(r["뜻순도"] * r["문서수"] for r in bi_rows) / sum(r["문서수"] for r in bi_rows)) if bi_rows else 0.0
        qrows = []
        for q, intended in SENSE_QUERIES[word]:
            row = {"질의": q, "의도한_분류": list(intended) if intended else None}
            for tag, m, X in (("unigram", model_uni, X_uni), ("bigram", model_bi, X_bi)):
                qv = l2_normalize(m.transform([q]))[0]
                top = ranks(cosine(qv, X))[:SENSE_K]
                cats = Counter(CATS[y[i]] for i in top)
                row[tag] = {"top20_분류분포": dict(cats.most_common())}
                if intended:
                    row[tag]["뜻정밀도"] = round(sum(cats[c] for c in intended) / SENSE_K, 4)
            qrows.append(row)
        idf = float(model_uni.idf[model_uni.index[word]]) if word in model_uni.index else None
        out[word] = {"뜻": senses, "unigram_열": {"문서수": sum(uni.values()), "분류분포": dict(uni.most_common()),
                                                 "뜻순도": round(p_uni, 4), "뜻분포": dist_uni,
                                                 "idf": round(idf, 4) if idf else None},
                     "bigram_열": bi_rows, "bigram_가중평균_뜻순도": round(w_pur, 4), "질의": qrows}
    return out


# ── V3 분류 ───────────────────────────────────────────────────────────────────
def classify_experiment(texts, y, model, X, tok_docs, Xbi) -> dict:
    from classify import analyze_errors, plot, train_eval
    r = train_eval(X, y, model="lr", label_names=CATS)
    rb = train_eval(Xbi, y, model="lr", label_names=CATS)
    err = analyze_errors(terms=model.terms, X=X, y=y, texts=texts, tok_docs=tok_docs, est=r["_est"],
                         tr=r["_tr"], te=r["_te"], pred=r["_pred"], label_names=CATS, max_cases=100)
    fig = plot(np.array(r["혼동행렬"]), r["클래스별"], CATS, r["accuracy"], "vision_lr")
    te, pred = r["_te"], r["_pred"]
    est = r["_est"]
    poly = {}
    for w in POLYSEMY:
        has = np.array([w in set(tok_docs[i]) for i in te])
        ok = pred == y[te]
        coef = {CATS[c]: round(float(est.coef_[c, model.index[w]]), 4) for c in range(len(CATS))} if w in model.index else {}
        poly[w] = {"테스트_포함문서": int(has.sum()), "포함문서_acc": round(float(ok[has].mean()), 4) if has.any() else None,
                   "미포함문서_acc": round(float(ok[~has].mean()), 4), "LR_가중치_클래스별": coef}
    keep = ("accuracy", "macro_f1", "n_train", "n_test", "상위_혼선3", "클래스별", "혼동행렬")
    return {"unigram_LR": {k: r[k] for k in keep}, "bigram_LR": {k: rb[k] for k in ("accuracy", "macro_f1")},
            "오분류": err, "다의어_포함문서_정확도": poly, "figure": fig}


# ── V4 한국어·교차언어(위키백과) ───────────────────────────────────────────────
# (한국어 질의, 영어 질의, 한국어 정답 문서명 후보, 영어 정답 문서명) — 정답 문서는 수집된 것만 쓴다.
CROSS = [
    ("윤곽선 검출", "edge detection", ["윤곽선 검출"], "Edge detection"),
    ("캐니 윤곽선 검출", "canny edge detector", ["캐니 윤곽선 검출"], "Canny edge detector"),
    ("영상 분할", "image segmentation", ["영상 분할"], "Image segmentation"),
    ("허프 변환", "hough transform", ["허프 변환"], "Hough transform"),
    ("히스토그램 평탄화", "histogram equalization", ["히스토그램 평탄화"], "Histogram equalization"),
    ("광학 흐름", "optical flow", ["광학 흐름"], "Optical flow"),
    ("수학적 형태학", "mathematical morphology", ["수학적 형태학"], "Mathematical morphology"),
    ("가우시안 블러", "gaussian blur", ["가우시안 블러"], "Gaussian blur"),
    ("척도 불변 특징 변환", "scale-invariant feature transform", ["척도 불변 특징 변환"], "Scale-invariant feature transform"),
    ("초해상도", "super-resolution imaging", ["초해상도"], "Super-resolution imaging"),
    ("템플릿 매칭", "template matching", ["템플릿 매칭"], "Template matching"),
    ("중간값 필터", "median filter", ["중간값 필터"], "Median filter"),
]
# 한국어 안의 동의 표기 — 같은 문서('윤곽선 검출')를 다른 한국어 표현으로 찾을 수 있나
KO_SYNONYM_QUERIES = ("윤곽선 검출", ["경계 검출", "에지 검출", "엣지 검출", "가장자리 검출", "윤곽선 검출"])
KO_SYNONYMS = [("경계 검출", "에지 검출", "엣지 검출", "윤곽선 검출"), ("영상 분할", "이미지 분할"),
               ("잡음 제거", "노이즈 제거", "잡음제거")]


def load_wiki(path=None):
    p = path or DATA / "vision_wiki.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    docs = d["ko"] + d["en"]
    return [x["title"] + ". " + x["text"] for x in docs], docs


def crosslingual_experiment(path=None) -> dict:
    texts, docs = load_wiki(path)
    titles = [d["title"] for d in docs]
    langs = [d["lang"] for d in docs]
    out = {"문서수": {"ko": langs.count("ko"), "en": langs.count("en")}, "토크나이저": {}}
    latin = re.compile(r"[A-Za-z]{3,}")
    ko_idx = [i for i, l in enumerate(langs) if l == "ko"]
    out["한국어문서_라틴토큰_포함율"] = round(float(np.mean([bool(latin.search(texts[i])) for i in ko_idx])), 4)
    for tag, cfg in (("공백+정규식(Plan B)", PreprocConfig(language="ko")),
                     ("+ 어미 1글자 축약", PreprocConfig(language="ko", trim_ko_tail=1))):
        m = TfidfModel(cfg=cfg, min_df=1, max_df=0.85)
        X = m.fit_transform(texts)
        rows = []
        for ko_q, en_q, ko_titles, en_title in CROSS:
            ko_t = next((t for t in ko_titles if t in titles), None)
            en_t = en_title if en_title in titles else None
            if not ko_t and not en_t:
                continue
            row = {"한국어질의": ko_q, "영어질의": en_q, "한국어정답": ko_t, "영어정답": en_t}
            for qlab, q in (("ko질의", ko_q), ("en질의", en_q)):
                qv = l2_normalize(m.transform([q]))[0]
                s = cosine(qv, X)
                order = ranks(s)
                pos = {int(i): k + 1 for k, i in enumerate(order)}
                res = {}
                for tlab, t in (("ko정답_순위", ko_t), ("en정답_순위", en_t)):
                    if t:
                        i = titles.index(t)
                        res[tlab] = pos[i] if s[i] > 0 else None    # 점수 0 = 공유 단어 없음(만날 수 없음)
                res["어휘밖_질의토큰"] = [w for w in tokenize(q, cfg) if w not in m.index]
                row[qlab] = res
            rows.append(row)
        target, qs = KO_SYNONYM_QUERIES
        ti = titles.index(target) if target in titles else None
        syn_q = []
        for q in qs:
            qv = l2_normalize(m.transform([q]))[0]
            sc = cosine(qv, X)
            order = ranks(sc)
            syn_q.append({"질의": q, "정답순위": (int(np.where(order == ti)[0][0]) + 1) if ti is not None and sc[ti] > 0 else None,
                          "어휘밖_질의토큰": [w for w in tokenize(q, cfg) if w not in m.index]})

        def hit(lab, key, k=5):
            v = [r[lab].get(key) for r in rows if r[lab].get(key, "x") != "x"]
            return {"대상": len(v), "top5": sum(1 for x in v if x and x <= k), "점수0": sum(1 for x in v if x is None)}
        out["토크나이저"][tag] = {"어휘수": len(m.terms), "쌍": rows, f"동의표기_질의→{target}": syn_q,
                               "같은언어_top5": {"ko→ko": hit("ko질의", "ko정답_순위"), "en→en": hit("en질의", "en정답_순위")},
                               "교차언어_top5": {"ko→en": hit("ko질의", "en정답_순위"), "en→ko": hit("en질의", "ko정답_순위")}}
    # 한국어 안의 동의 표기: 표현별로 '그 표현을 쓴 한국어 문서' 집합이 얼마나 겹치나
    normed = [re.sub(r"\s+", " ", texts[i]) for i in ko_idx]
    syn = []
    for group in KO_SYNONYMS:
        sets = {g: {i for i, t in zip(ko_idx, normed) if g in t} for g in group}
        union = set().union(*sets.values())
        syn.append({"표현": {g: len(s) for g, s in sets.items()}, "합집합": len(union),
                    "한_표현만_쓴_문서_비율": round(sum(1 for i in union if sum(i in s for s in sets.values()) == 1)
                                            / max(len(union), 1), 4)})
    out["한국어_동의표기"] = syn
    return out


# ── 그림 ──────────────────────────────────────────────────────────────────────
def plot_synonym(rep: dict) -> str:
    import matplotlib.pyplot as plt
    from _common import setup_fonts
    setup_fonts(); ensure_dirs()
    concepts = list(rep["개념별"])
    methods = [("tfidf", "TF-IDF", "#8a8f98"), ("prf", "TF-IDF + PRF", "#3b6ea5"), ("lsa", "LSA k=200", "#c1553f")]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    xs = np.arange(len(concepts)); w = 0.26
    for k, (m, lab, col) in enumerate(methods):
        cr = [np.mean([r[m]["교차재현율_at_R"] for r in rep["질의별"] if r["개념"] == c]) for c in concepts]
        rp = [np.mean([r[m]["R_precision"] for r in rep["질의별"] if r["개념"] == c]) for c in concepts]
        ax[0].bar(xs + (k - 1) * w, rp, w, label=lab, color=col)
        ax[1].bar(xs + (k - 1) * w, cr, w, label=lab, color=col)
    for a, t in ((ax[0], "R-precision (all concept papers)"),
                 (ax[1], "cross-vocabulary recall@R (papers without the query phrase)")):
        a.set_xticks(xs, concepts, rotation=15); a.set_ylim(0, 1); a.set_title(t, fontsize=10)
        a.spines[["top", "right"]].set_visible(False)
    ax[0].legend(fontsize=8, frameon=False)
    fig.suptitle("A4-1 vision extension · V1 synonyms: same concept, different words", fontsize=11)
    fig.tight_layout(); path = FIG / "07_vision_synonym.png"; fig.savefig(path, dpi=130); plt.close(fig)
    return "figures/07_vision_synonym.png"


def plot_polysemy(rep: dict) -> str:
    import matplotlib.pyplot as plt
    from _common import setup_fonts
    setup_fonts(); ensure_dirs()
    fig, axes = plt.subplots(1, len(rep), figsize=(11, 4.6))
    palette = ["#3b6ea5", "#c1553f", "#4c8c4a", "#b08a2e", "#8a8f98"]
    for ax, (word, r) in zip(axes, rep.items()):
        senses = list(dict.fromkeys(list(r["뜻"].values()) + ["other"]))
        cols = [(f"{word} (unigram)", r["unigram_열"]["뜻분포"], r["unigram_열"]["문서수"])]
        cols += [(b["열"], b["뜻분포"], b["문서수"]) for b in r["bigram_열"][:7]]
        ys = np.arange(len(cols))
        left = np.zeros(len(cols))
        for k, s in enumerate(senses):
            vals = np.array([c[1].get(s, 0) / max(c[2], 1) for c in cols])
            if vals.sum() == 0:
                continue
            ax.barh(ys, vals, left=left, color=palette[k % len(palette)], label=s, height=0.7)
            left += vals
        ax.set_yticks(ys, [f"{c[0]}  (n={c[2]})" for c in cols], fontsize=8); ax.invert_yaxis()
        ax.set_xlim(0, 1); ax.set_title(f"'{word}': share of each sense per column", fontsize=10)
        ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.08), ncol=4)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("A4-1 vision extension · V2 polysemy: one unigram column mixes senses, bigrams split them", fontsize=11)
    fig.tight_layout(); fig.savefig(FIG / "08_vision_polysemy.png", dpi=130); plt.close(fig)
    return "figures/08_vision_polysemy.png"


def main() -> dict:
    import time
    t0 = time.time()
    texts, y, docs = load_arxiv()
    uni = TfidfModel(cfg=PreprocConfig(), **CAPS)
    X = uni.fit_transform(texts)
    bi = TfidfModel(cfg=PreprocConfig(ngram=2), **CAPS)
    Xb = bi.fit_transform(texts)
    tok_uni = [uni.tokenize(t) for t in texts]
    tok_bi = [bi.tokenize(t) for t in texts]
    lex_oov = sorted({w for ps in CONCEPTS.values() for p in ps for w in tokenize(p) if w not in uni.index})
    rep = {"코퍼스": {"출처": "arXiv 초록(제목+초록) — reports/vision-sources.json", "문서수": len(texts),
                    "분류별": {c: int((y == i).sum()) for i, c in enumerate(CATS)},
                    "평균토큰": round(float(np.mean([len(t) for t in tok_uni])), 1)},
           "TF-IDF설정": {**CAPS, "sublinear_tf": False, "smooth_idf": True, "norm": "l2",
                         "차원_unigram": list(X.shape), "차원_bigram": list(Xb.shape)},
           "개념사전_어휘밖단어": lex_oov}
    rep["V1_동의어"] = synonym_experiment(texts, y, uni, X)
    rep["V1_판정감사"] = judged_audit(texts, y, docs, uni, X)
    rep["V2_다의어"] = polysemy_experiment(texts, y, tok_uni, tok_bi, uni, X, bi, Xb)
    # V3 분류만은 어휘·idf 를 학습 분할로만 맞춘다(검색 V1·V2 는 전체 컬렉션 색인이 맞다)
    from classify import fit_on_train
    uni_c = TfidfModel(cfg=PreprocConfig(), **CAPS)
    Xc = fit_on_train(uni_c, texts, y)
    Xbc = fit_on_train(TfidfModel(cfg=PreprocConfig(ngram=2), **CAPS), texts, y)
    rep["V3_분류"] = classify_experiment(texts, y, uni_c, Xc, tok_uni, Xbc)
    wiki = DATA / "vision_wiki.json"
    rep["V4_교차언어"] = crosslingual_experiment(wiki) if wiki.exists() else {"상태": "data/vision_wiki.json 없음"}
    rep["그림"] = [plot_synonym(rep["V1_동의어"]), plot_polysemy(rep["V2_다의어"]),
                 rep["V3_분류"]["figure"]["confusion"], rep["V3_분류"]["figure"]["metrics"]]
    rep["소요초"] = round(time.time() - t0, 1)
    write_json("vision.json", rep)
    s = rep["V1_동의어"]["평균"]
    print(f"[vision] {len(texts)}문서 · V1 교차재현율 tfidf={s['tfidf']['교차재현율_at_R']} "
          f"prf={s['prf']['교차재현율_at_R']} lsa={s['lsa']['교차재현율_at_R']} · "
          f"V3 acc={rep['V3_분류']['unigram_LR']['accuracy']} · {rep['소요초']}s")
    return rep


if __name__ == "__main__":
    main()
