"""요구 2 'Scikit-learn 결과와의 검증'을 오프라인에서도 도는 테스트로 박았다(설계 원칙: 검증이 먼저).

합성 코퍼스(결정론적)만 쓰므로 네트워크·캐시가 없어도 돈다. 실데이터 위 검증은 `scripts/run_all.py` 가
reports/verify.json 에 남기고, 게이트 G1 이 그 파일을 판정한다.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from preprocess import PreprocConfig, tokenize            # noqa: E402
from tfidf import SETTINGS, TfidfModel, parity, sklearn_matrix  # noqa: E402


@pytest.fixture(scope="module")
def docs() -> list[str]:
    import corpus
    return corpus.load("synthetic", n_per_cat=40, mix=0.35).texts


@pytest.mark.parametrize("sub,smooth,norm", SETTINGS)
def test_tfidf_rows_match_sklearn(sub, smooth, norm, docs):
    """3설정 모두 최대절대오차 ≤1e-6 (미션 요구. 실측은 1e-16 수준이다)."""
    mine = TfidfModel(sublinear_tf=sub, smooth_idf=smooth, norm=norm).fit_transform(docs)
    ref, ref_vocab, _ = sklearn_matrix(docs, sublinear_tf=sub, smooth_idf=smooth, norm=norm)
    assert mine.shape == ref.shape, "차원이 다르면 비교가 성립하지 않는다"
    assert np.abs(mine - ref).max() <= 1e-6


@pytest.mark.parametrize("sub,smooth,norm", SETTINGS)
def test_vocab_is_alphabetical_and_equal(sub, smooth, norm, docs):
    """열 순서가 어긋나면 행렬은 완전히 다른 벡터가 된다 — 실제로 처음에 여기서 4.9 가 났다."""
    m = TfidfModel(sublinear_tf=sub, smooth_idf=smooth, norm=norm).fit(docs)
    _, ref_vocab, _ = sklearn_matrix(docs, sublinear_tf=sub, smooth_idf=smooth, norm=norm)
    assert m.terms == ref_vocab == sorted(ref_vocab)


def test_control_wrong_order_is_caught(docs):
    """검사에 구분력이 있어야 한다: 어휘를 등장순으로 두면 위 검사가 반드시 붉어진다."""
    rows = parity(docs, control_n=len(docs))
    assert all(r["대조군_등장순어휘_오차"] > 1e-6 for r in rows), "대조군이 통과하면 검사가 무의미하다"


def test_transform_reuses_fitted_vocab(docs):
    """검색·분류가 같은 객체를 쓴다: transform 은 fit 에서 고정한 어휘·idf 를 재사용한다."""
    m = TfidfModel().fit(docs)
    X = m.transform(docs[:5] + ["zzz qqq never-seen-token"])
    assert X.shape == (6, len(m.terms))
    assert not np.isnan(X).any()
    assert float(np.abs(X[-1]).max()) == 0.0, "어휘 밖 단어만 있으면 0 벡터여야 한다(NaN 금지)"


def test_query_parity_with_sklearn_transform(docs):
    """문서뿐 아니라 **쿼리 변환**도 sklearn 과 같아야 검색이 검증된다."""
    m = TfidfModel().fit(docs)
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(analyzer=m.tokenize, lowercase=False, stop_words=None, dtype=np.float64,
                          use_idf=True, min_df=m.min_df, max_df=m.max_df, max_features=m.max_features,
                          smooth_idf=True, sublinear_tf=False, norm="l2").fit(docs)
    q = "the company reported quarterly earnings"
    assert np.abs(m.transform([q])[0] - vec.transform([q]).toarray()[0]).max() <= 1e-6


def test_cosine_direct_matches_sklearn_pairwise(docs):
    from search import Searcher
    from sklearn.metrics.pairwise import cosine_similarity
    s = Searcher(docs)
    v = s.query_vector("the team won the championship in overtime")
    mine = s.X @ (v / np.linalg.norm(v))
    ref = cosine_similarity(s.X, (v / np.linalg.norm(v)).reshape(1, -1)).ravel()
    assert np.abs(mine - ref).max() <= 1e-10


def test_search_signature(docs):
    """미션 안(B) 서명 그대로: search(query) → [(score, doc_id, text_snippet)] · 상위 5."""
    from search import Searcher
    s = Searcher(docs)
    out = s.search("database cluster sharded writes")
    assert len(out) == 5 and all(len(t) == 3 for t in out)
    score, doc_id, snip = out[0]
    assert isinstance(score, float) and isinstance(doc_id, int) and isinstance(snip, str) and snip
    assert all(out[i][0] >= out[i + 1][0] - 1e-15 for i in range(4))


def test_tokenizer_rules(docs):
    """전처리 규칙이 문서화된 대로 동작하는지(요구 1)."""
    cfg = PreprocConfig()
    # 'd' 는 축약 조각(I'd)으로 불용어 — 3-D 의 d 도 함께 지워진다. 부정 조각 don/t 는 남는다.
    assert tokenize("Don't panic!! 3-D printing", cfg) == ["don", "t", "panic", "3", "printing"]
    assert "with" not in tokenize("rocket with fuel", cfg), "기능어 규칙: 전치사 with 는 불용어"
    assert "the" not in tokenize("the ball and the bat", cfg)
    assert "not" in tokenize("it is not clear", cfg), "not 은 내용어로 유지한다(설계 근거)"
    big = tokenize("the ball bat", PreprocConfig(ngram=2))
    assert "ball_bat" in big


def test_tfidf_fit_on_train_only():
    """분류의 TF-IDF 는 학습 분할로만 맞춘다(정정 기록 17): 테스트 문서에만 있는 단어는 어휘에 없어야 하고,
    idf 는 학습 문서만으로 계산한 값과 같아야 한다. 커밋된 classify.json 도 그 범위를 밝힌다."""
    import json
    import corpus
    from classify import fit_on_train, split_indices
    c = corpus.load("synthetic", n_per_cat=40, mix=0.35)
    tr, te = split_indices(c.labels)
    texts = list(c.texts)
    for i in te[:3]:
        texts[i] += " zzleakonly"
    m = TfidfModel()
    X = fit_on_train(m, texts, c.labels)
    assert "zzleakonly" not in m.index
    ref = TfidfModel().fit([texts[i] for i in tr])
    assert m.terms == ref.terms and np.array_equal(m.idf, ref.idf)
    assert X.shape == (len(texts), len(m.terms))
    rep = json.loads((ROOT / "reports" / "classify.json").read_text(encoding="utf-8"))
    assert rep["설정"]["fit_범위"].startswith("학습 분할만")
