"""전처리 Ablation — '설계 근거'를 숫자로 증명한다(요구 1 마지막 항목 · 게이트 G2).

쉬운 코퍼스에서는 모든 변형이 1.0000 이 나와 표가 아무 말도 하지 않는다(합성 코퍼스로 실측해 대조로 병기).
그래서 **두 코퍼스를 나란히** 싣는다: 합성(mix=0, 어휘가 클래스 간 불교차) vs 실데이터(20ng).
"""
from __future__ import annotations

import numpy as np

from _common import FIG, SEED, ensure_dirs, write_json
from preprocess import PreprocConfig, EN_STOP
from tfidf import TfidfModel
from classify import fit_on_train, split_indices

BASE = {"min_df": 3, "max_df": 0.85, "max_features": 2000}   # 어휘·idf 는 학습 분할로만 맞춘다(classify.fit_on_train)

VARIANTS: list[tuple[str, dict, str]] = [
    ("불용어+구두점 제거(기본)", dict(), "선정 기준: 기능어는 df 가 높아 차원만 늘리고 주제 정보를 안 싣는다"),
    ("불용어 유지", dict(drop_stop=False), "차원 증가·idf 하위 어휘 오염을 본다"),
    ("구두점 유지", dict(strip_punct=False), "don't·pp.·3-d 가 토큰으로 남는다 — 제거 범위 설계의 대조군"),
    ("그대로(lower 만)", dict(drop_stop=False, strip_punct=False), "하한선 대조군"),
    ("여기에 bigram", dict(ngram=2), "어순 정보를 인접 2그람으로 부분 회복 — BoW 한계에 대한 실험적 답"),
    ("sklearn 내장 불용어 목록", dict(stop_source="sklearn"), "내 목록 주장의 대조군 — 목록 자체를 바꾸면 성능이 얼마나 움직이나"),
]


def _train_eval(X: np.ndarray, y: np.ndarray) -> tuple[float, float, np.ndarray]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
    tr, te = split_indices(y)
    est = LogisticRegression(max_iter=5000, random_state=SEED).fit(X[tr], y[tr])
    pred = est.predict(X[te])
    return float(accuracy_score(y[te], pred)), float(f1_score(y[te], pred, average="macro")), \
        confusion_matrix(y[te], pred)


def table(corpus_obj, *, title: str) -> dict:
    rows = []
    for name, kw, why in VARIANTS:
        cfg = PreprocConfig(**kw)
        m = TfidfModel(cfg=cfg, **BASE)
        X = fit_on_train(m, corpus_obj.texts, corpus_obj.labels)
        acc, f1, cm = _train_eval(X, corpus_obj.labels)
        # max_features 로 자르기 **전** 어휘 수 — '불용어 제거가 차원을 줄인다'는 주장의 실제 근거 열(학습 분할 기준)
        tr, _ = split_indices(corpus_obj.labels)
        pre = len(TfidfModel(cfg=cfg, min_df=BASE["min_df"], max_df=BASE["max_df"])
                  .fit([corpus_obj.texts[i] for i in tr]).terms)
        rows.append({"변형": name, "전처리": cfg.label(), "차원": int(X.shape[1]), "어휘수_캡이전": pre,
                     "accuracy": round(acc, 4), "macro_f1": round(f1, 4),
                     "오분류": int((cm.sum() - np.trace(cm))), "근거": why})
    accs = [r["accuracy"] for r in rows]
    return {"코퍼스": title, "n_docs": len(corpus_obj), "표": rows,
            "판정_무의미하지않음": bool(max(accs) - min(accs) > 0 or len({r['어휘수_캡이전'] for r in rows}) > 1),
            "최고acc": round(max(accs), 4), "최저acc": round(min(accs), 4),
            "전셀1.0인가": bool(all(a >= 0.9999 for a in accs))}


def cap_control(corpus_obj) -> dict:
    """'bigram 이 성능을 깎는다' 의 함정: 특성 예산(2000)을_shared_하면 어순 정보가 아니라 예산이 줄어든 것이다.
    같은 비교를 예산을 4배로 늘려 다시 재고, unigram/bigram 차이의 부호가 바뀌는지 본다(bigram 이 도움이 되는가는 예산에 달린 질문이다)."""
    rows = []
    for cap in (2000, 8000):
        for name, kw in (("unigram", dict()), ("bigram", dict(ngram=2))):
            cfg = PreprocConfig(**kw)
            m = TfidfModel(cfg=cfg, min_df=BASE["min_df"], max_df=BASE["max_df"], max_features=cap)
            X = fit_on_train(m, corpus_obj.texts, corpus_obj.labels)
            acc, f1, cm = _train_eval(X, corpus_obj.labels)
            rows.append({"max_features": cap, "특성": name, "차원": int(X.shape[1]),
                         "accuracy": round(acc, 4), "macro_f1": round(f1, 4), "오분류": int(cm.sum() - np.trace(cm))})
    by = {(r["max_features"], r["특성"]): r for r in rows}
    return {"표": rows, "부호_바뀌는가": bool((by[(2000, "bigram")]["accuracy"] - by[(2000, "unigram")]["accuracy"])
                                        * (by[(8000, "bigram")]["accuracy"] - by[(8000, "unigram")]["accuracy"]) < 0),
            "해석": "비교는 '같은 예산' 에서만 의미가 있다. 예산을 고정하면 새 특성 유형은 기존 특성을 밀어낸다."}


def main() -> dict:
    import json
    import matplotlib.pyplot as plt
    from _common import setup_fonts
    setup_fonts()
    import corpus as corpus_mod

    ensure_dirs()
    real = corpus_mod.load("auto")
    easy = corpus_mod.load("synthetic", n_per_cat=160, mix=0.0)
    t_real, t_easy = table(real, title=f"{real.name}(실데이터)"), table(easy, title="synthetic mix=0(쉬운 코퍼스)")
    out = {"설정": BASE, "실데이터": t_real, "쉬운코퍼스": t_easy, "특성예산_대조": cap_control(real),
           "해석": {"쉬운 코퍼스가 전부 1.0000 인가": t_easy["전셀1.0인가"],
                    "그래서 어느 표를 믿는가": "실데이터 표만 채점 대상. 쉬운 코퍼스 표는 '무의미함'의 증거다."}}
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    rows = t_real["표"]
    xs = np.arange(len(rows))
    dim_max = max(r["차원"] for r in rows) or 1
    ax.bar(xs - 0.18, [r["accuracy"] for r in rows], 0.36, label="accuracy", color="#3b6ea5")
    ax.bar(xs + 0.18, [r["macro_f1"] for r in rows], 0.36, label="macro F1", color="#c1553f")
    ax.plot(xs, [r["차원"] / dim_max for r in rows], "o--", color="#555", label="차원(최대 대비)")
    ax.set_xticks(xs, [r["변형"].replace("(", "\n(") for r in rows], fontsize=7, rotation=12, ha="right")
    ax.set_ylim(0.5, 1.02); ax.legend(fontsize=8)
    ax.set_title(f"A4-1 전처리 Ablation · {real.name} · n={len(real)}")
    fig.tight_layout(); fig.savefig(FIG / "03_ablation.png", dpi=130); plt.close(fig)
    out["figure"] = "figures/03_ablation.png"
    write_json("ablation.json", out)
    for t in (t_real, t_easy):
        print(f"  [{t['코퍼스']}] 최고={t['최고acc']} 최저={t['최저acc']} 전셀1.0={t['전셀1.0인가']}")
    return out


if __name__ == "__main__":
    main()
