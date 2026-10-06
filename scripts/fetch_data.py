"""데이터 준비(선택): 원시 데이터를 내려받아 data/ 캐시로 정제·저장한다.

`scripts/run_all.py` 도 캐시가 없으면 이 모듈과 같은 경로를 타지만, 따로 두는 이유가 있다 —
다운로드는 네트워크가 필요한 유일한 단계라 **처음 한 번만** 붙잡으면 이후엔 전부 오프라인으로 돈다.
커밋 대상은 캐시도 원시 파일도 아니다(`.gitignore` 가 `data/` 전체를 제외한다).

    python scripts/fetch_data.py            # 20ng + NSMC
    python scripts/fetch_data.py --only 20ng
"""
from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import _common                     # noqa: E402
import corpus as corpus_mod        # noqa: E402


def _report(name: str, c) -> dict:
    st = c.stats()                                  # 키 이름은 corpus.Corpus.stats() 를 그대로 쓴다
    out = {"코퍼스": name, "문서수": st["n_docs"], "클래스": st["n_classes"],
           "요구_≥500": st["n_docs"] >= _common.MIN_DOCS, "평균토큰": st["평균토큰"],
           "클래스별": st["클래스별"],
           "출처": c.meta.get("출처", "?"), "라이선스": c.meta.get("라이선스", "?"),
           "캐시": str(_common.DATA / f"{name}.json")}
    for k, v in out.items():
        print(f"  {k:<10} {v}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="A4-1 데이터 준비(캐시 생성)")
    ap.add_argument("--only", choices=["20ng", "nsmc"], help="하나만 받는다")
    ap.add_argument("--n-docs", type=int, default=None, help="표본 상한(기본: 모듈 상수)")
    args = ap.parse_args(argv)
    _common.ensure_dirs()
    kw = {} if args.n_docs is None else {"n_docs": args.n_docs}
    rows, bad = [], 0
    for name in ([args.only] if args.only else ["20ng", "nsmc"]):
        print(f"[fetch_data] {name}")
        try:
            loader = corpus_mod.load_20ng if name == "20ng" else corpus_mod.load_nsmc
            rows.append(_report(name, loader(**kw)))
        except Exception as exc:                       # 오프라인·차단 → 죽이지 않고 원인을 남긴다
            bad += 1
            print(f"  실패 {type(exc).__name__}: {exc}")
            print("  → `run_all.py` 는 이 경우 합성 코퍼스로 내려가지만, 리포트의 '코퍼스.출처'에 그 사실이 찍힌다.")
    _common.write_json(_common.REP / "fetch_data.json", {"코퍼스": rows, "실패": bad})
    print(f"[fetch_data] 완료 · 실패 {bad}건 → reports/fetch_data.json")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
