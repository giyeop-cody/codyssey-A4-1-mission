"""한국어 토큰화 — 미션이 허용한 Plan B 와, 그 **"성능이 왜 달라지는지"의 실측 답**(요구 1 마지막 항목).

미션 문장: "한국어 형태소 분석기 설치가 어려운 환경의 경우, 공백 토큰화를 대안으로 사용하되
성능이 왜 달라지는지를 리포트에 분석한다." → 대안만 제시하면 요구 불충족이다. 그래서
① 형태소 분석기를 실제로 시도하고(설치·Java·Mecab 3단 확인) ② 실패하면 Plan B 로 3종 토크나이저를
비교한다(공백 / 어미2글자 축약 / 형태소-가능시). 비교 축은 어휘 수·idf 범위·동일라벨 코사인·분류 acc/F1.
"""
from __future__ import annotations

import importlib
import shutil
import subprocess

import numpy as np

from _common import FIG, SEED, ensure_dirs, write_json
from preprocess import PreprocConfig
from tfidf import TfidfModel

BASE = {"min_df": 3, "max_df": 0.85, "max_features": 2000}
TRIORS = ("kkma", "konlpy.tag.Okt", "soynlp")


def morph_probe() -> dict:
    """형태소 분석기를 **실제로** 시도한 기록. 안 된다는 주장이 아니라 확인 결과여야 한다."""
    rep = {"java": None, "시도": {}}
    try:
        r = subprocess.run(["java", "-version"], capture_output=True, text=True, timeout=20)
        lines = [l for l in (r.stderr or r.stdout or "").strip().splitlines() if not l.startswith("Picked up")]  # JAVA_TOOL_OPTIONS 알림(프록시 설정)은 버전이 아니다
        rep["java"] = lines[0] if lines else "출력없음"
    except Exception as exc:
        rep["java"] = f"실패({type(exc).__name__})"
    for name in ("kkma", "soynlp", "eunjeon"):
        try:
            importlib.import_module(name)
            rep["시도"][name] = "설치됨"
        except Exception as exc:
            rep["시도"][name] = f"ImportError({exc})".split("\n")[0][:80]
    try:
        from konlpy.tag import Okt                                   # noqa: F401
        rep["시도"]["konlpy.Okt"] = "설치됨"
    except Exception as exc:
        rep["시도"]["konlpy.Okt"] = f"{type(exc).__name__}: {exc}"[:100]
    rep["mecab_바이너리"] = shutil.which("mecab") or "없음"
    rep["결론"] = ("형태소 사용" if any(v == "설치됨" for v in rep["시도"].values()) and rep["mecab_바이너리"] != "없음"
                  else "Plan B(공백+정규식) 사용 — 미션이 명시적으로 허용, 단 차이를 측정해야 한다")
    return rep


def try_konlpy_lemmatize(texts: list[str]) -> list[list[str]] | None:
    try:
        from konlpy.tag import Okt
        okt = Okt()
        return [okt.morphs(t, norm=True, stem=True) for t in texts]
    except Exception:
        return None


def metrics_for(texts, y, *, cfg, name: str, forced_tokens=None) -> dict:
    m = TfidfModel(cfg=cfg, **BASE)
    X = m.fit_transform(texts)
    tok_docs = forced_tokens if forced_tokens is not None else [m.tokenize(t) for t in texts]
    vocab = set(m.terms)
    per_doc = [set(t) for t in tok_docs]
    tot = sum(len(t) for t in tok_docs)
    covered = sum(1 for d in per_doc for t in d if t in vocab)
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    from classify import split_indices
    tr, te = split_indices(y)
    est = LogisticRegression(max_iter=5000, random_state=SEED).fit(X[tr], y[tr])
    pred = est.predict(X[te])
    rng = np.random.default_rng(SEED)
    same, diff = [], []
    for _ in range(400):
        i, j = rng.integers(0, len(X), 2)
        if i == j:
            continue
        s = float(X[i] @ X[j] / ((np.linalg.norm(X[i]) or 1) * (np.linalg.norm(X[j]) or 1)))
        (same if y[i] == y[j] else diff).append(s)
    return {"토크나이저": name, "전처리": cfg.label(), "총토큰": int(tot), "평균토큰수": round(tot / len(tok_docs), 1),
            "어휘수_min_df적용": len(m.terms), "커버리지": round(covered / max(sum(len(d) for d in per_doc), 1), 3),
            "idf_범위": [round(float(m.idf.min()), 3), round(float(m.idf.max()), 3)],
            "동일라벨_평균코사인": round(float(np.mean(same)), 4), "이기간_평균코사인": round(float(np.mean(diff)), 4),
            "구분력": round(float(np.mean(same) - np.mean(diff)), 4),
            "accuracy": round(float(accuracy_score(y[te], pred)), 4),
            "macro_f1": round(float(f1_score(y[te], pred, average="macro")), 4)}


def main() -> dict:
    import json
    import matplotlib.pyplot as plt
    from _common import setup_fonts
    setup_fonts()
    import corpus as corpus_mod
    ensure_dirs()
    c = corpus_mod.load("nsmc")
    probe = morph_probe()
    rows = [metrics_for(c.texts, c.labels, cfg=PreprocConfig(language="ko"), name="공백+정규식(Plan B)"),
            metrics_for(c.texts, c.labels, cfg=PreprocConfig(language="ko", trim_ko_tail=2), name="Plan B + 어미2글자축약"),
            metrics_for(c.texts, c.labels, cfg=PreprocConfig(language="ko", drop_stop=False), name="불용어 유지(대조)")]
    okt = try_konlpy_lemmatize(c.texts)
    if okt is not None:
        rows.append(metrics_for(c.texts, c.labels, cfg=PreprocConfig(language="ko", drop_stop=False),
                                name="konlpy Okt(형태소)", forced_tokens=okt))
    # '좋다' 계열이 몇 개의 열로 쪼개지는지 — Plan B 가 잃는 것이 바로 이것이다
    surf: dict[str, set] = {}
    for txt in c.texts:                      # '어근추정 = 앞 2글자' 로 모으면 쪼개진 표면형이 보인다
        for w in _tok_plain(txt):
            if w.endswith(("다", "요", "았", "었", "게", "은", "는")):
                surf.setdefault(w[:2], set()).add(w)
    split_evidence = sorted(((k, len(v), sorted(v)[:6]) for k, v in surf.items() if len(v) >= 4),
                            key=lambda x: -x[1])[:8]
    out = {"코퍼스": c.name, "n_docs": len(c), "라이선스": c.meta.get("라이선스", ""),
           "환경": probe, "표": rows,
           "어휘쪼감증거": [{"어근추정": k, "표면형수": n, "예시": ex} for k, n, ex in split_evidence],
           "설정": BASE}
    out["해석"] = {
        "Plan B 가 잃는 것": f"'좋다/좋아요/좋았어' 처럼 어미만 다른 표면형이 서로 다른 열이 된다. "
                        f"측정된 어근 {len(split_evidence)}개에서 표면형이 평균 "
                        f"{np.mean([e[1] for e in split_evidence]):.1}개로 쪼개진다" if split_evidence else "샘플 작음",
        "그래서 뭐가 달라지나": "어휘 수가 늘고(idf 분포가 오른쪽으로 밀리고) 동일라벨 문서 간 코사인이 낮아진다. "
                          "차이는 위 표의 '어휘수·idf_범위·구분력·accuracy' 네 열로 확인한다.",
    }
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.3))
    labels = [r["토크나이저"] for r in rows]
    for a, key, ttl in ((ax[0], "어휘수_min_df적용", "어휘 수(많으면 산재)"), (ax[1], "구분력", "동일라벨−이기간 코사인"),
                        (ax[2], "accuracy", "LR accuracy")):
        a.bar(range(len(rows)), [r[key] for r in rows], color=["#3b6ea5", "#c1553f", "#4c8c4a"][: len(rows)])
        a.set_xticks(range(len(rows)), [l.split("(")[0] for l in labels], rotation=18, ha="right", fontsize=7)
        a.set_title(ttl, fontsize=9)
    fig.suptitle(f"A4-1 한국어 토큰화 Plan B 비교 · {c.name} n={len(c)} · {probe['결론']}", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "05_korean_planb.png", dpi=130); plt.close(fig)
    out["figure"] = "figures/05_korean_planb.png"
    write_json("korean.json", out)
    print(json.dumps(rows, ensure_ascii=False, indent=1)[:1400])
    return out


def _tok_plain(text: str) -> list[str]:
    import re
    return re.findall(r"[가-힣]+|[0-9a-z]+", (text or "").lower())


if __name__ == "__main__":
    main()
