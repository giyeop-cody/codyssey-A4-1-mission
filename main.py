#!/usr/bin/env python3
"""A4-1 CLI — 미션 §2-4 안(A): `python main.py --query "..." --topk 5`.

  python main.py --query "rocket launch to the space station" --topk 5
  python main.py --query "gpu memory bandwidth" --json                 # 기계가 읽는 출력
  python main.py --classify                                             # LR·LinearSVC 8:2 지표 + 혼동행렬
  python main.py --verify                                               # sklearn 동치 검증(3설정)
  python main.py --corpus synthetic --query "..."                       # 오프라인·합성 코퍼스
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="A4-1 TF-IDF 문서 검색·분류(직접 구현)")
    ap.add_argument("--query", type=str, default=None, help="검색어(비우면 예시 질의 3건)")
    ap.add_argument("--topk", type=int, default=5, help="상위 몇 개 문서(요구 3: 5)")
    ap.add_argument("--corpus", default="auto", choices=["auto", "20ng", "synthetic"], help="코퍼스 출처")
    ap.add_argument("--json", action="store_true", help="JSON 출력")
    ap.add_argument("--classify", action="store_true", help="분류 지표·혼동행렬 출력")
    ap.add_argument("--verify", action="store_true", help="sklearn 대비 최대절대오차(3설정)")
    ap.add_argument("--min-df", type=int, default=3)
    ap.add_argument("--max-df", type=float, default=0.85)
    ap.add_argument("--max-features", type=int, default=2000)
    a = ap.parse_args(argv)
    caps = {"min_df": a.min_df, "max_df": a.max_df, "max_features": a.max_features}

    import corpus as corpus_mod
    if a.verify:
        import tfidf
        c = corpus_mod.load(a.corpus)
        rows = tfidf.parity(c.texts, **caps)
        print(f"[data] {c.name} {len(c)}문서 · {c.label_names}")
        for r in rows:
            s = r["설정"]
            print(f"  sublinear_tf={s['sublinear_tf']} smooth_idf={s['smooth_idf']} norm={s['norm']} "
                  f"| 어휘동일={r['어휘동일']} | 차원={'×'.join(map(str, r['차원']))} "
                  f"| 최대절대오차={r['최대상대오차']:.3e} → {'PASS' if r['요구_≤1e-6'] else 'FAIL'} (요구 ≤1e-6)")
        return 0 if all(r["요구_≤1e-6"] for r in rows) else 1

    if a.classify:
        import classify
        out = classify.main(a.corpus, save=False, **caps)   # 출력만 — 커밋된 reports/ 를 덮어쓰지 않는다
        print(json.dumps({"비교": out["비교"], "상위_혼선3": out["상위_혼선3_LR"],
                          "오분류건수": out["오분류"]["오분류건수"], "유형집계": out["오분류"]["유형집계"]},
                         ensure_ascii=False, indent=2))
        return 0

    import search as search_mod
    c = corpus_mod.load(a.corpus)
    s = search_mod.Searcher(c.texts, labels=c.labels, label_names=c.label_names, **caps)
    queries = [a.query] if a.query else ["rocket launch to the international space station",
                                        "the team won the championship in overtime",
                                        "company reported quarterly earnings above expectations"]
    res = {q: [(h.score, h.doc_id, h.label_name, h.snippet) for h in s.hits(q, a.topk)] for q in queries}
    if a.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    print(f"[index] {c.name} · {len(c)}문서 · 어휘 {len(s.model.terms)}열 (min_df={a.min_df}, "
          f"max_df={a.max_df}, max_features={a.max_features})")
    for q, hits in res.items():
        print(f"\n질의: {q!r}")
        for rank, (score, doc_id, label, snip) in enumerate(hits, 1):
            print(f"  [{rank}] score={score:.4f}  doc_id={doc_id:<5} label={label}")
            print(f"      {snip[:140]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
