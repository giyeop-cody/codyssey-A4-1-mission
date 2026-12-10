"""TF-IDF 직접 구현(NumPy) — 요구 2.

sklearn 과 **동일 조건**으로 비교하기 위해 어휘 선정 규칙까지 sklearn 의 것을 그대로 재현한다
(`CountVectorizer.fit_transform` → `_sort_features` / `_limit_features` 순서, scikit-learn 1.6.1 소스 확인):

  1) 토큰을 훑며 vocabulary 를 만들고 카운트·df·tf 를 세는다.
  2) `max_features` 가 있으면 **사전순 정렬을 먼저** 하고 df 필터·빈도 상위 k 절단을 그 순서로 적용한다.
     없으면 절한 **뒤에** 정렬한다(sklearn 도 그렇게 한다 — 두 경로가 달라 여기서 어긋나면 비교가 무의미해진다).
  3) idf = log((n+smooth)/(df+smooth)) + 1, smooth = 1(smooth_idf=True) / 0(False)
  4) sublinear_tf 는 **0이 아닌 칸에만** 1+log(cnt) 를 적용하고, 그 뒤에 idf 를 곱한 뒤 행 정규화한다.

함정 2개(실제로 겪어 실패가 리포트에 있다): 어휘를 등장순으로 두면 열이 통째로 섞여 오차 ~4.9,
`+1` 을 빼면 smooth_idf=True 설정만 우연히 맞고 나머지가 붉다.
"""
from __future__ import annotations

import json
from collections import Counter

import numpy as np

from preprocess import PreprocConfig, tokenize

__all__ = ["tokenize_docs", "vocab_terms", "count_matrix", "idf_vector", "l2_normalize",
           "TfidfModel", "sklearn_matrix", "parity"]


# ── 어휘 · 카운트 ─────────────────────────────────────────────────────────────
def tokenize_docs(texts: list[str], cfg: PreprocConfig) -> list[list[str]]:
    return [tokenize(t, cfg) for t in texts]


def vocab_terms(token_docs: list[list[str]], *, min_df: int | float = 1,
                max_df: int | float = 1.0, max_features: int | None = None) -> list[str]:
    """sklearn CountVectorizer 의 어휘 선정 규칙 재현 — 최종 어휘는 항상 **사전순**이다.

    sklearn 은 `max_features` 가 있으면 정렬→절단, 없으면 절단→정렬 한다(text.py fit_transform).
    df 필터는 순서와 무관하고 **빈도 상위 k 의 동률 처리**만 순서에 민감하므로, 여기서는 사전순 배열에서
    상한을 적용한다. 카운트·df·tf 는 dict 로 세고 밀 행렬은 최종 어휘에 대해서만 만든다 — 무제약
    어휘의 밀 행렬은 수백 MB 다(학습 분할 기준 11,246열을 전체 3,618건에 만들면 float64 ≈ 325MB). 개발 샌드박스에서는
    메모리 초과가 났고 2GB 환경에서는 적합했다(규모 문제). 코퍼스 규모가 커지면 sparse 구조가 필요한 이유다.
    """
    n_docs = len(token_docs)
    df: Counter = Counter()
    tf: Counter = Counter()
    for toks in token_docs:
        c = Counter(toks)
        for t, k in c.items():
            df[t] += 1
            tf[t] += k
    if not df:
        return []
    terms = sorted(df)
    dfa = np.fromiter((df[t] for t in terms), dtype=np.float64, count=len(terms))
    tfa = np.fromiter((tf[t] for t in terms), dtype=np.float64, count=len(terms))
    high = max_df if isinstance(max_df, int) else max_df * n_docs
    low = min_df if isinstance(min_df, int) else min_df * n_docs
    mask = (dfa <= high) & (dfa >= low)
    if max_features is not None and int(mask.sum()) > max_features:
        keep = np.where(mask)[0]
        chosen = keep[np.argsort(-tfa[mask])[:max_features]]
        new = np.zeros(len(terms), dtype=bool)
        new[chosen] = True
        mask = new
    return [t for t, m in zip(terms, mask) if m]


def count_matrix(token_docs: list[list[str]], vocab: list[str] | dict[str, int]) -> np.ndarray:
    index = vocab if isinstance(vocab, dict) else {t: i for i, t in enumerate(vocab)}
    C = np.zeros((len(token_docs), len(index)), dtype=np.float64)
    for i, toks in enumerate(token_docs):
        c = Counter(toks)
        terms = [t for t in c if t in index]
        if terms:
            C[i, [index[t] for t in terms]] = [c[t] for t in terms]
    return C


def idf_vector(df: np.ndarray, n_docs: int, smooth: bool = True) -> np.ndarray:
    """log(n/df)+1 계열. sklearn 은 smooth_idf=False 여도 끝에 +1 을 더한다(0 idf 억제)."""
    n = float(n_docs) + (1.0 if smooth else 0.0)
    d = np.asarray(df, dtype=np.float64) + (1.0 if smooth else 0.0)
    return np.log(n / np.maximum(d, 1e-12)) + 1.0


def l2_normalize(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.where(n == 0, 1.0, n)


# ── 구현체 ────────────────────────────────────────────────────────────────────
class TfidfModel:
    """fit(texts) → (X, terms). 검색·분류가 같은 객체를 공유하게 transform 을 지원한다."""

    def __init__(self, *, cfg: PreprocConfig | None = None, sublinear_tf: bool = False,
                 smooth_idf: bool = True, norm: str | None = "l2", use_idf: bool = True,
                 min_df: int | float = 1, max_df: int | float = 1.0, max_features: int | None = None,
                 sort_vocab: bool = True, tf_mode: str = "raw"):
        self.cfg = cfg or PreprocConfig()
        self.sublinear_tf, self.smooth_idf, self.norm, self.use_idf = sublinear_tf, smooth_idf, norm, use_idf
        self.min_df, self.max_df, self.max_features = min_df, max_df, max_features
        self.sort_vocab = sort_vocab          # False = '등장순 어휘' 함정 재현용(대조군)
        self.tf_mode = tf_mode                # 보너스1: raw | log | double
        self.terms: list[str] = []
        self.index: dict[str, int] = {}
        self.idf: np.ndarray | None = None
        self.df: np.ndarray | None = None

    def tokenize(self, text: str) -> list[str]:
        return tokenize(text, self.cfg)

    def fit(self, texts: list[str]) -> "TfidfModel":
        tok = tokenize_docs(texts, self.cfg)
        self.terms = vocab_terms(tok, min_df=self.min_df, max_df=self.max_df, max_features=self.max_features)
        if not self.sort_vocab:
            # 대조군: 어휘 **집합**은 같고 순서만 등장순으로 둔다(열이 섞여 오차가 폭발해야 한다).
            seen: dict[str, int] = {}
            for toks in tok:
                for t in toks:
                    seen.setdefault(t, len(seen))
            kept = set(self.terms)
            self.terms = [t for t in seen if t in kept]
        self.index = {t: i for i, t in enumerate(self.terms)}
        self._C = count_matrix(tok, self.index)
        self.df = (self._C > 0).sum(axis=0).astype(np.float64)
        self.idf = idf_vector(self.df, len(texts), self.smooth_idf) if self.use_idf else np.ones(len(self.terms))
        return self

    def _tf(self, C: np.ndarray) -> np.ndarray:
        if self.tf_mode == "log" or self.sublinear_tf:        # sklearn 의 sublinear_tf 와 같은 식
            return np.where(C > 0, 1.0 + np.log(np.maximum(C, 1e-12)), 0.0)
        if self.tf_mode == "double":                          # 보너스1: 0.5+0.5*cnt/max(cnt)
            m = C.max(axis=1, keepdims=True)
            return np.where(m > 0, 0.5 + 0.5 * C / np.where(m == 0, 1.0, m), 0.0)
        return C

    def _tfidf(self, C: np.ndarray) -> np.ndarray:
        X = self._tf(C) * self.idf
        if self.norm == "l2":
            X = l2_normalize(X)
        elif self.norm == "l1":
            s = X.sum(axis=1, keepdims=True)
            X = X / np.where(s == 0, 1.0, s)
        return X

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        return self._tfidf(self.fit(texts)._C)

    def transform(self, texts: list[str]) -> np.ndarray:
        return self._tfidf(count_matrix(tokenize_docs(texts, self.cfg), self.index))

    def describe(self) -> dict:
        return {"sublinear_tf": bool(self.sublinear_tf), "smooth_idf": bool(self.smooth_idf),
                "norm": self.norm, "use_idf": bool(self.use_idf), "min_df": self.min_df,
                "max_df": self.max_df, "max_features": self.max_features, "tf_mode": self.tf_mode}


# ── sklearn oracle ────────────────────────────────────────────────────────────
def sklearn_matrix(texts: list[str], cfg: PreprocConfig | None = None, *, sublinear_tf: bool = False,
                   smooth_idf: bool = True, norm: str | None = "l2", min_df: int | float = 1,
                   max_df: int | float = 1.0, max_features: int | None = None):
    """토크나이저로 **내 tokenize 를 그대로** 넘긴다 → 차이는 TF/IDF/norm 계산에서만 남는다."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    c = cfg or PreprocConfig()
    vec = TfidfVectorizer(analyzer=lambda t: tokenize(t, c), lowercase=False, stop_words=None,
                          ngram_range=(1, 1), dtype=np.float64, use_idf=True, min_df=min_df, max_df=max_df,
                          max_features=max_features, smooth_idf=smooth_idf, sublinear_tf=sublinear_tf, norm=norm)
    X = vec.fit_transform(list(texts))
    return X.toarray(), list(vec.get_feature_names_out()), vec


SETTINGS = ((False, True, "l2"), (True, True, "l2"), (False, False, None))


def parity(texts: list[str], cfg: PreprocConfig | None = None, settings: tuple[tuple, ...] = SETTINGS,
           control_n: int = 400, **caps) -> list[dict]:
    """3설정 검증(요구 2). caps = min_df/max_df/max_features.

    대조군은 전체 코퍼스로 돌리면 어휘가 밀 행렬을 못 버티므로 앞 `control_n` 문서만 쓴다
    (검사의 구분력을 보여주는 목적이라 부분 표본이 목적에 맞다).
    """
    sub_texts = texts[:control_n]
    out = []
    for sub, smooth, norm in settings:
        mine = TfidfModel(cfg=cfg, sublinear_tf=sub, smooth_idf=smooth, norm=norm, **caps)
        X = mine.fit_transform(texts)
        ref, ref_vocab, _ = sklearn_matrix(texts, cfg, sublinear_tf=sub, smooth_idf=smooth, norm=norm, **caps)
        same_vocab = mine.terms == ref_vocab
        err = float(np.abs(X - ref).max()) if same_vocab else float("inf")

        wrong = TfidfModel(cfg=cfg, sublinear_tf=sub, smooth_idf=smooth, norm=norm, sort_vocab=False,
                           min_df=1, max_df=1.0).fit_transform(sub_texts)
        ref_w, _, _ = sklearn_matrix(sub_texts, cfg, sublinear_tf=sub, smooth_idf=smooth, norm=norm,
                                     min_df=1, max_df=1.0)
        err_w = float(np.abs(wrong - ref_w).max()) if wrong.shape == ref_w.shape else float("nan")

        out.append({"설정": {"sublinear_tf": bool(sub), "smooth_idf": bool(smooth), "norm": norm,
                             **{k: v for k, v in caps.items() if v is not None}},
                    "어휘동일": bool(same_vocab), "차원": list(X.shape),
                    "최대상대오차": err, "요구_≤1e-6": bool(err <= 1e-6),
                    "대조군_표본": len(sub_texts), "대조군_등장순어휘_오차": err_w,
                    "대조군_열수동일": bool(wrong.shape == ref_w.shape),
                    "idf_범위": [round(float(mine.idf.min()), 6), round(float(mine.idf.max()), 6)]})
    return out


def main() -> dict:
    import corpus
    c = corpus.load("auto")
    rows = parity(c.texts, min_df=3, max_df=0.85, max_features=2000)
    print(json.dumps({"corpus": c.name, "rows": rows}, ensure_ascii=False, indent=2))
    return {"rows": rows}


if __name__ == "__main__":
    main()
