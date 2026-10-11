"""Independent sklearn TF-IDF/cosine oracle on real external corpora."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from corpus import load, NG_LICENSE
from preprocess import PreprocConfig, tokenize
from tfidf import TfidfModel
from search import cosine

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', choices=['20ng', 'nsmc', 'both'], default='both')
    args = parser.parse_args()
    reports = []
    for name in (['20ng', 'nsmc'] if args.corpus == 'both' else [args.corpus]):
        corpus = load(name)
        if corpus.name != name or len(corpus) < 500:
            raise RuntimeError('External corpus unavailable; synthetic fallback is not verification.')
        cfg = PreprocConfig()
        queries = (['space orbit satellite', 'baseball pitcher game', 'computer graphics image', 'gun control law', 'unseenwordzzzz']
                   if name == '20ng' else ['영화 배우 연기', '재미 감동', '스토리 지루', '음악 감독', 'unseenwordzzzz'])
        checks = []
        for norm in ['l2', None]:
            model = TfidfModel(cfg=cfg, norm=norm, min_df=3, max_df=.85, max_features=2000)
            mine = model.fit_transform(corpus.texts)
            reference = TfidfVectorizer(analyzer=lambda t: tokenize(t, cfg), norm=norm,
                                       min_df=3, max_df=.85, max_features=2000)
            ref = reference.fit_transform(corpus.texts)
            assert model.terms == list(reference.get_feature_names_out())
            matrix_error = float(np.max(np.abs(mine - ref.toarray())))
            assert matrix_error <= 1e-6
            for query in queries:
                actual = cosine(model.transform([query])[0], mine)
                expected = cosine_similarity(reference.transform([query]), ref)[0]
                error = float(np.max(np.abs(actual - expected)))
                matches = np.array_equal(np.argsort(-actual, kind='stable')[:5], np.argsort(-expected, kind='stable')[:5])
                assert error <= 1e-6 and matches, query
                checks.append(dict(norm=norm, query=query, tfidf_max_error=matrix_error,
                                   cosine_max_error=error, top5_matches=bool(matches)))
        report = dict(source=corpus.meta, document_count=len(corpus), checks=checks,
                      scope='New current-platform external corpus oracle; historical report retained.')
        if name == '20ng':
            report['license_annotation'] = NG_LICENSE
        destination = ROOT / 'reports' / f'{name}-current-corpus-audit.json'
        destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        reports.append(dict(corpus=name, documents=len(corpus), checks=len(checks)))
    print(json.dumps(reports, ensure_ascii=False))

if __name__ == '__main__':
    main()
