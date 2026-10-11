"""코사인 유사도 문서 검색 — 요구 3.

- 쿼리 → TF-IDF 벡터: 문서와 **동일한** 어휘·idf 를 재사용한다. 쿼리 전용 어휘를 세우면 열이 어긋난다.
- 코사인은 NumPy 로 직접 계산: l2 정규화된 X 에 대해 `X @ q` 가 곧 코사인이다( defensively 다시 나눈다).
- 반환 `[(score, doc_id, text_snippet)]` — 미션 안(B) 의 서명을 그대로 쓴다.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from _common import TOPK
from preprocess import PreprocConfig, tokenize
from tfidf import TfidfModel, l2_normalize


@dataclass
class Hit:
    score: float
    doc_id: int
    snippet: str
    label: int | None = None
    label_name: str | None = None


def cosine(q: np.ndarray, X: np.ndarray) -> np.ndarray:
    """X 의 행과 q 의 코사인. X 가 정규화되어 있어도 분모를 다시 계산해 0 벡터·미정규 입력을 안전처리한다."""
    qn = float(np.linalg.norm(q))
    if qn == 0:
        return np.zeros(X.shape[0])
    Xn = np.linalg.norm(X, axis=1)
    return (X @ q) / np.where(Xn == 0, 1.0, Xn) / qn


def make_snippet(text: str, terms: list[str], width: int = 150) -> str:
    """쿼리 단어가 처음 등장하는 지점 중심으로 잘라 '왜 이 문서가 걸렸나'를 보이게 한다."""
    low = (text or "").lower()
    pos = min((low.find(t) for t in terms if low.find(t) >= 0), default=-1)
    if pos < 0:
        return low[:width].strip() + ("…" if len(low) > width else "")
    start = max(0, pos - width // 3)
    return ("…" if start else "") + low[start:start + width].strip() + ("…" if start + width < len(low) else "")


class Searcher:
    """코퍼스를 한 번 fit 하고 질의마다 transform + 코사인만 수행한다."""

    def __init__(self, texts: list[str], *, labels: np.ndarray | None = None,
                 label_names: list[str] | None = None, cfg: PreprocConfig | None = None,
                 model: TfidfModel | None = None, **tfidf_kw):
        self.texts = list(texts)
        self.labels = labels
        self.label_names = label_names
        self.model = model or TfidfModel(cfg=cfg, **tfidf_kw)
        self.X = self.model.fit_transform(self.texts)
        self.cfg = self.model.cfg

    def query_vector(self, query: str) -> np.ndarray:
        return self.model.transform([query])[0]

    def hits(self, query: str, topk: int = TOPK) -> list[Hit]:
        q = l2_normalize(self.query_vector(query).reshape(1, -1))[0]
        s = cosine(q, self.X)
        order = np.argsort(-s, kind="stable")[:topk]
        terms = tokenize(query, self.cfg)
        out = []
        for i in order:
            lab = None if self.labels is None else int(self.labels[i])
            name = None if (self.label_names is None or lab is None) else self.label_names[lab]
            out.append(Hit(score=float(s[i]), doc_id=int(i), snippet=make_snippet(self.texts[i], terms),
                           label=lab, label_name=name))
        return out

    def search(self, query: str, topk: int = TOPK) -> list[tuple[float, int, str]]:
        """미션 안(B): search(query: str) -> List[(score, doc_id, text_snippet)]"""
        return [(h.score, h.doc_id, h.snippet) for h in self.hits(query, topk)]


DEFAULT_TFIDF = {"min_df": 3, "max_df": 0.85, "max_features": 2000}
_DEFAULT: Searcher | None = None


def build(corpus: str = "auto", **tfidf_kw) -> Searcher:
    import corpus as corpus_mod
    c = corpus_mod.load(corpus)
    return Searcher(c.texts, labels=c.labels, label_names=c.label_names, **{**DEFAULT_TFIDF, **tfidf_kw})


def search(query: str, topk: int = TOPK) -> list[tuple[float, int, str]]:
    """모듈 레벨 편의 함수(README 안(B)). 첫 호출 때 기본 코퍼스를 fit 한다."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = build()
    return _DEFAULT.search(query, topk)


def verify(s: Searcher, queries: list[str]) -> dict:
    """내 코사인 vs sklearn cosine_similarity(요구 1e-10) + 스니펫·순위 형식 검사."""
    from sklearn.metrics.pairwise import cosine_similarity
    rows, worst = [], 0.0
    for q in queries:
        v = l2_normalize(s.query_vector(q).reshape(1, -1))
        mine = cosine(v[0], s.X)
        ref = cosine_similarity(v, s.X).ravel()
        err = float(np.abs(mine - ref).max())
        worst = max(worst, err)
        hits = s.hits(q, TOPK)
        rows.append({"쿼리": q, "오차_vs_sklearn": err, "요구_≤1e-10": bool(err <= 1e-10),
                     "top5": [{"score": round(h.score, 4), "doc_id": h.doc_id, "label": h.label_name,
                               "snippet": h.snippet[:96]} for h in hits],
                     "스니펫_모두_비어있지않음": all(h.snippet.strip() for h in hits),
                     "내림차순": all(hits[i].score >= hits[i + 1].score - 1e-15 for i in range(len(hits) - 1))})
    return {"queries": len(queries), "최대오차": worst, "요구_≤1e-10": bool(worst <= 1e-10), "rows": rows}


def main() -> dict:
    import json
    from _common import write_json
    s = build()
    qs = ["the team won the championship in overtime",
          "rocket launch to the international space station",
          "graphics card memory bandwidth for rendering",
          "company reported quarterly earnings above expectations",
          "gun control legislation debate in congress"]
    out = {"n_docs": len(s.texts), "차원": list(s.X.shape), "설정": s.model.describe(), **verify(s, qs)}
    write_json("search.json", out)
    print(json.dumps(out, ensure_ascii=False, indent=2)[:1200])
    return out


if __name__ == "__main__":
    main()
