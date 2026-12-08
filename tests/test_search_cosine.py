import sys,pathlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/"src"))
import numpy as np
from search import Searcher, verify

def test_search_is_cosine_without_normalized_tfidf():
    docs = ['rocket orbit space', 'rocket '*20+'recipe kitchen', 'baking recipe kitchen']
    a, b = Searcher(docs, norm=None), Searcher(docs, norm='l2')
    for q in ['rocket orbit','kitchen recipe','zzzz']:
        ah, bh = a.hits(q), b.hits(q)
        assert [h.doc_id for h in ah] == [h.doc_id for h in bh]
        assert np.allclose([h.score for h in ah],[h.score for h in bh])
    assert verify(a, ['rocket orbit','kitchen'])['요구_≤1e-10']
