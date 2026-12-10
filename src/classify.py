"""문서 분류 실험(요구 4) — TF-IDF 특성 + Logistic Regression / LinearSVC, Train/Test 8:2, random_state 고정.

산출물: 정확도·macro F1·클래스별 P/R/F1·혼동행렬(숫자+그림)·상위 혼선 3개·오분류 사례와 **원인 태깅**.
원인은 감이 아니라 가중치에서 뽑는다: `score(pred) − score(true)` 를 단어 단위로 분해해
'어느 단어가 Pred 클래스로 밀었나' 를 실측하고, 그 단어가 그 클래스 문서에 얼마나 흔한지(df%)와 짝지어 판정한다.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from _common import FIG, MIN_MISCLASSIFIED, SEED, TEST_SIZE, ensure_dirs, write_json
from tfidf import TfidfModel

MODEL_DEFAULT = "lr"
MODEL_SRC = {"lr": "LogisticRegression(max_iter=5000, random_state=SEED)",
             "linearsvc": "LinearSVC(C=1.0, max_iter=5000, random_state=SEED)"}


def split_indices(y: np.ndarray, test_size: float = TEST_SIZE, seed: int = SEED):
    from sklearn.model_selection import train_test_split
    tr, te = train_test_split(np.arange(len(y)), test_size=test_size, random_state=seed, stratify=y)
    return np.sort(tr), np.sort(te)


def fit_on_train(model: TfidfModel, texts: list[str], y: np.ndarray) -> np.ndarray:
    """누수 방지: 어휘·df·idf 는 **학습 분할로만** 맞추고, 전체 문서는 그 어휘·idf 로 변환한다.

    분할은 라벨(y)과 SEED 로만 정해지므로 `train_eval` 이 다시 나눠도 같은 tr/te 가 나온다.
    전체로 fit 하면 라벨은 안 쓰더라도 테스트 문서의 단어 분포가 어휘 선택과 idf 에 들어간다(정정 기록 17).
    """
    tr, _ = split_indices(y)
    model.fit([texts[i] for i in tr])
    return model.transform(texts)


def make_model(name: str = MODEL_DEFAULT):
    if name == "lr":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(max_iter=5000, random_state=SEED)
    if name == "linearsvc":
        from sklearn.svm import LinearSVC
        return LinearSVC(C=1.0, max_iter=5000, random_state=SEED)
    raise ValueError(name)


def per_class(y_true, y_pred, n: int) -> list[dict]:
    out = []
    for c in range(n):
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        out.append({"클래스": c, "support": tp + fn, "precision": round(p, 4), "recall": round(r, 4),
                    "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0, "FP": fp, "FN": fn})
    return out


def label_of(label_names, i: int):
    return label_names[i] if label_names else int(i)


def analyze_errors(*, terms, X, y, texts, tok_docs, est, tr, te, pred, label_names, max_cases=12) -> dict:
    """오분류 문서를 '가중치 분해'로 태깅한다. 태그는 모두 실측 값과 함께 나온다."""
    W = np.asarray(est.coef_, dtype=np.float64)
    idx = {t: i for i, t in enumerate(terms)}
    n_cls = int(y.max()) + 1
    class_df = np.zeros((n_cls, len(terms)), dtype=np.float64)   # 학습셋에서만 세는 클래스별 문서 포함율
    for i in tr:
        class_df[int(y[i]), np.nonzero(X[i])[0]] += 1.0
    n_class = np.array([int((y[tr] == c).sum()) for c in range(n_cls)], dtype=np.float64)
    tok_counts = [Counter(toks) for toks in tok_docs]
    lengths = np.array([sum(c.values()) for c in tok_counts], dtype=np.float64)
    topq = np.quantile(W, 0.95, axis=1)                     # 클래스별 '강하게 밀어주는' 상위 5% 가중치 임계값
    p90_len = float(np.quantile(lengths[te], 0.9))
    err = np.nonzero(pred != y[te])[0]
    cases, tags = [], Counter()
    for j in err:
        gi = int(te[j])
        true, p = int(y[gi]), int(pred[j])
        delta = W[p] - W[true]
        w = delta * X[gi]
        top = [i for i in np.argsort(-w)[:8] if w[i] > 0]
        driving = [{"term": terms[i], "기여": round(float(w[i]), 4), "tfidf": round(float(X[gi, i]), 4),
                    "pred클래스_포함율%": round(100 * class_df[p, i] / max(n_class[p], 1), 1),
                    "true클래스_포함율%": round(100 * class_df[true, i] / max(n_class[true], 1), 1)}
                   for i in top]
        uniq = set(tok_docs[gi])
        hit_pred = sum(1 for t in uniq if t in idx and W[p][idx[t]] >= topq[p])
        hit_true = sum(1 for t in uniq if t in idx and W[true][idx[t]] >= topq[true])
        oov = 1.0 - (sum(1 for t in uniq if t in idx) / max(len(uniq), 1))
        repeat = int(max(tok_counts[gi].values())) if tok_counts[gi] else 0
        shared = [d for d in driving if d["true클래스_포함율%"] >= 15.0]
        t: list[str] = []
        if shared:
            t.append("유어 공유(주제 어휘가 두 클래스에 동시에 흔함)")
        if hit_pred >= 2 and hit_true >= 2:
            t.append("라벨 경계(두 클래스 대표 어휘를 각 2개 이상 포함)")
        if oov >= 0.5:
            t.append("드문 어휘 편중(어휘 밖 토큰 ≥50%)")
        if lengths[gi] >= p90_len:
            t.append("긴 문서(길이 상위 10% · BoW 는 길이를 모른다)")
        if repeat >= 4:
            t.append("단어 반복(max ≥4회 · BoW 는 어순·역할을 모름)")
        if not t:
            t.append("단일 유어 주도(몇 개 단어가 결정을 뒤집음)")
        for x in t:
            tags[x] += 1
        cases.append({"doc_id": gi, "true": label_of(label_names, true), "pred": label_of(label_names, p),
                      "태그": t, "max반복": repeat, "어휘밖토큰율": round(oov, 3),
                      "pred대표어휘수": hit_pred, "true대표어휘수": hit_true,
                      "pred로_민_단어": driving[:5],
                      "true로_민_단어": [terms[i] for i in np.argsort(w)[:3] if w[i] < 0],
                      "문서_앞160자": " ".join(texts[gi].split())[:160]})
    return {"오분류건수": int(len(err)), "테스트건수": int(len(te)),
            "요구_≥5건": bool(len(err) >= MIN_MISCLASSIFIED),
            "유형집계": dict(tags.most_common()), "사례": cases[:max_cases], "사례전체": len(cases)}


def train_eval(X: np.ndarray, y: np.ndarray, *, model: str = MODEL_DEFAULT, test_size: float = TEST_SIZE,
               seed: int = SEED, label_names: list[str] | None = None) -> dict:
    from sklearn.metrics import accuracy_score, f1_score
    tr, te = split_indices(y, test_size, seed)
    est = make_model(model).fit(X[tr], y[tr])
    pred = est.predict(X[te])
    n = int(y.max()) + 1
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y[te], pred, labels=list(range(n)))
    names = label_names or [str(i) for i in range(n)]
    pairs = sorted(((int(cm[i, j]), names[i], names[j]) for i in range(n) for j in range(n) if i != j),
                   reverse=True)[:3]
    return {"model": model, "model 정의": MODEL_SRC[model], "test_size": test_size, "random_state": seed,
            "stratify": True, "n_train": int(len(tr)), "n_test": int(len(te)),
            "accuracy": round(float(accuracy_score(y[te], pred)), 4),
            "macro_f1": round(float(f1_score(y[te], pred, average="macro")), 4),
            "클래스별": per_class(y[te], pred, n), "혼동행렬": cm.tolist(),
            "상위_혼선3": [{"from": a, "to": b, "count": c} for c, a, b in pairs],
            "_tr": tr, "_te": te, "_pred": pred, "_est": est}


def plot(cm: np.ndarray, per: list[dict], names: list[str], acc: float, tag: str) -> dict:
    import matplotlib.pyplot as plt
    from _common import setup_fonts
    setup_fonts()
    ensure_dirs()
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.4))
    for a, m, title in ((ax[0], cm, "count"), (ax[1], norm, "row-normalized (recall)")):
        im = a.imshow(m, cmap="magma")
        a.set_xticks(range(len(names)), names, rotation=25, ha="right")
        a.set_yticks(range(len(names)), names)
        a.set_xlabel("predicted"); a.set_ylabel("true")
        a.set_title(f"A4-1 confusion · {tag} · {title}")
        for i in range(len(names)):
            for j in range(len(names)):
                v = float(m[i, j])
                a.text(j, i, f"{v:.2f}" if title != "count" else f"{int(v)}", ha="center", va="center",
                       color="w" if v > m.max() * 0.55 else "k", fontsize=8)
        fig.colorbar(im, ax=a, fraction=0.046)
    fig.tight_layout(); fig.savefig(FIG / f"01_confusion_{tag}.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    xs = np.arange(len(per)); wdt = 0.26
    for k, off, col in (("precision", -wdt, "#3b6ea5"), ("recall", 0.0, "#c1553f"), ("f1", wdt, "#4c8c4a")):
        ax.bar(xs + off, [p[k] for p in per], width=wdt, label=k, color=col)
    ax.set_xticks(xs, names); ax.set_ylim(0, 1.0); ax.set_title(f"A4-1 {tag} per-class · acc={acc:.4f}")
    ax.legend(ncol=3, fontsize=8); fig.tight_layout(); fig.savefig(FIG / f"02_metrics_{tag}.png", dpi=130)
    plt.close(fig)
    return {"confusion": f"figures/01_confusion_{tag}.png", "metrics": f"figures/02_metrics_{tag}.png"}


def main(corpus_name: str = "auto", save: bool = True, **caps) -> dict:
    """같은 TF-IDF 특성 위에서 LR·LinearSVC 를 비교하고 오분류 원인을 태깅한다.

    save=False 면 reports/·figures/ 를 쓰지 않는다 — CLI(`main.py --classify`)가 커밋된 리포트를 덮어쓰지 않게.
    """
    import corpus as corpus_mod
    c = corpus_mod.load(corpus_name)
    m = TfidfModel(**{"min_df": 3, "max_df": 0.85, "max_features": 2000, **caps})
    X = fit_on_train(m, c.texts, c.labels)
    tok_docs = [m.tokenize(t) for t in c.texts]
    runs, out = {}, {"코퍼스": c.name, "코퍼스_정보": c.stats(), "코퍼스_출처": c.meta.get("출처", ""),
                    "설정": {**m.describe(), "fit_범위": "학습 분할만(어휘·idf) — 테스트 문서는 transform 만"}, "차원": list(X.shape), "비교": []}
    for name in ("lr", "linearsvc"):
        r = train_eval(X, y=c.labels, model=name, label_names=c.label_names)
        runs[name] = r
        out["비교"].append({k: r[k] for k in ("model", "accuracy", "macro_f1", "n_train", "n_test", "상위_혼선3")})
    lr = runs["lr"]
    out["클래스별_LR"] = lr["클래스별"]
    out["상위_혼선3_LR"] = lr["상위_혼선3"]
    out["혼동행렬_합"] = int(sum(sum(x) for x in lr["혼동행렬"]))
    out["혼동행렬_LR"] = lr["혼동행렬"]
    out["혼동행렬_LinearSVC"] = runs["linearsvc"]["혼동행렬"]
    out["오분류"] = analyze_errors(terms=m.terms, X=X, y=c.labels, texts=c.texts, tok_docs=tok_docs,
                                 est=lr["_est"], tr=lr["_tr"], te=lr["_te"], pred=lr["_pred"],
                                 label_names=c.label_names)
    if not save:
        return out
    out["figure_LR"] = plot(np.array(lr["혼동행렬"]), lr["클래스별"], c.label_names, lr["accuracy"], "lr")
    out["figure_linearsvc"] = plot(np.array(runs["linearsvc"]["혼동행렬"]), runs["linearsvc"]["클래스별"],
                                   c.label_names, runs["linearsvc"]["accuracy"], "linearsvc")
    write_json("classify.json", out)
    for row in out["비교"]:
        print(f"  {row['model']:10s} acc={row['accuracy']:.4f} macroF1={row['macro_f1']:.4f} "
              f"오분류유형={list(out['오분류']['유형집계'])[:2]}")
    return out


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    main()
