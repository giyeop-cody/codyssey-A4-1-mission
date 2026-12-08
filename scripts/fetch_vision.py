"""비전 확장 실험(A4-1 추가 실험)용 코퍼스 수집 — 기준 문서: docs/vision-extension.md

두 출처만 쓴다. 둘 다 원문 텍스트는 data/ (gitignore) 캐시에만 두고, 레포에는 **식별자·URL·라이선스·해시**만
남긴다(reports/vision-sources.json). 교재·서적 본문은 저작권 때문에 수집하지 않는다(기준 문서 §2).

1. arXiv 초록 — export.arxiv.org API (Atom). 메타데이터(제목·초록)는 arXiv 가 CC0 1.0 으로 공개한다.
   API 이용 규칙대로 요청 사이 3초 이상 쉰다. "Thank you to arXiv for use of its open access interoperability."
   · 배경 표본: 5개 분류의 최신 논문(주분류 = 라벨)
   · 주제 표본: 비전 개념 6개의 표현별 질의(동의어 실험의 정답 집합이 비지 않게)
   · 다의어 표본: 'kernel' 을 쓰는 cs.OS / stat.ML / cs.CV 논문
2. 위키백과 — ko/en MediaWiki API. 본문은 CC BY-SA 4.0 → 재배포하지 않고 캐시만, 문서명·revid·URL 로 출처 표시.
   · 한국어 '컴퓨터 비전' · '영상 처리' 분류 문서 + 그 영어판(langlinks)

    python scripts/fetch_vision.py              # 둘 다
    python scripts/fetch_vision.py --only arxiv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import _common  # noqa: E402

UA = "A4-1-coursework-tfidf-experiment/0.1 (educational, non-commercial)"
ARXIV = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
ARXIV_DELAY = 3.2

# 분류(라벨) — 비전 2개 + '다의어가 사는 곳' 3개
CATEGORIES = ["cs.CV", "eess.IV", "cs.OS", "cs.SE", "stat.ML"]
BACKGROUND_N = 400

# 비전 개념 사전 — 수집 질의와 '정답 집합' 정의에 같이 쓰인다(src/vision.py 의 CONCEPTS 와 동일 객체).
from vision_lexicon import CONCEPTS, POLYSEMY_FETCH  # noqa: E402

PER_PHRASE = 40
WIKI_DELAY = 2.0                 # 위키 API 는 짧은 간격 연속 요청에 429 를 준다


def _get(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001 — 네트워크 재시도(429 는 Retry-After 를 따른다)
            if attempt == 5:
                raise
            wait = 20 * (attempt + 1)
            ra = getattr(e, "headers", None) and e.headers.get("Retry-After")
            if ra and str(ra).isdigit():
                wait = max(wait, int(ra))
            print(f"  retry {attempt + 1} in {wait}s: {e}")
            time.sleep(wait)
    raise RuntimeError("unreachable")


def arxiv_query(search: str, n: int, sort: str = "relevance") -> list[dict]:
    q = urllib.parse.urlencode({"search_query": search, "start": 0, "max_results": n,
                                "sortBy": sort, "sortOrder": "descending"})
    root = ET.fromstring(_get(f"{ARXIV}?{q}"))
    time.sleep(ARXIV_DELAY)
    out = []
    for e in root.findall("a:entry", NS):
        aid = e.findtext("a:id", "", NS).rsplit("/abs/", 1)[-1]
        prim = e.find("x:primary_category", NS)
        out.append({"id": aid, "title": " ".join(e.findtext("a:title", "", NS).split()),
                    "abstract": " ".join(e.findtext("a:summary", "", NS).split()),
                    "primary": prim.get("term") if prim is not None else None,
                    "published": e.findtext("a:published", "", NS)[:10]})
    return out


def fetch_arxiv() -> dict:
    docs: dict[str, dict] = {}
    log = []

    def add(rows, how):
        new = 0
        for r in rows:
            if r["primary"] not in CATEGORIES or len(r["abstract"]) < 200:
                continue
            if r["id"] not in docs:
                r["수집"] = how
                docs[r["id"]] = r
                new += 1
        log.append({"질의": how, "반환": len(rows), "신규": new})
        print(f"  {how:<60} 반환 {len(rows):>4} · 신규 {new}")

    for cat in CATEGORIES:                                         # 배경 표본(최신순)
        rows = [r for r in arxiv_query(f"cat:{cat}", BACKGROUND_N * 2, sort="submittedDate")
                if r["primary"] == cat][:BACKGROUND_N]
        add(rows, f"background cat:{cat}")
    vision = "(cat:cs.CV OR cat:eess.IV)"
    for concept, phrases in CONCEPTS.items():                      # 주제 표본
        for ph in phrases:
            add(arxiv_query(f'{vision} AND abs:"{ph}"', PER_PHRASE), f"concept {concept}: {ph}")
    for cat, ph in POLYSEMY_FETCH:                                 # 다의어 표본
        add(arxiv_query(f'cat:{cat} AND abs:"{ph}"', 120), f"polysemy cat:{cat} {ph}")
    return {"docs": list(docs.values()), "log": log}


def fetch_arxiv_ids(ids: list[str], how: dict[str, str]) -> dict:
    """출처 목록(reports/vision-sources.json)의 ID 로 같은 문서를 다시 받는다 — '최신 논문' 표본의 시점 의존을 없앤다."""
    docs = []
    for i in range(0, len(ids), 100):
        q = urllib.parse.urlencode({"id_list": ",".join(ids[i:i + 100]), "max_results": 100})
        root = ET.fromstring(_get(f"{ARXIV}?{q}"))
        time.sleep(ARXIV_DELAY)
        for e in root.findall("a:entry", NS):
            aid = e.findtext("a:id", "", NS).rsplit("/abs/", 1)[-1]
            prim = e.find("x:primary_category", NS)
            docs.append({"id": aid, "title": " ".join(e.findtext("a:title", "", NS).split()),
                         "abstract": " ".join(e.findtext("a:summary", "", NS).split()),
                         "primary": prim.get("term") if prim is not None else None,
                         "published": e.findtext("a:published", "", NS)[:10], "수집": how.get(aid, "manifest")})
        print(f"  id_list {min(i + 100, len(ids))}/{len(ids)}")
    order = {a: k for k, a in enumerate(ids)}               # API 는 요청 순서를 지키지 않는다 → 목록 순서로 되돌린다
    docs.sort(key=lambda x: order.get(x["id"], len(ids)))
    return {"docs": docs, "log": [{"질의": "id_list(manifest)", "반환": len(docs), "신규": len(docs)}]}


def _wiki(lang: str, params: dict) -> dict:
    params = {**params, "format": "json", "formatversion": 2}
    time.sleep(WIKI_DELAY)
    return json.loads(_get(f"https://{lang}.wikipedia.org/w/api.php?{urllib.parse.urlencode(params)}"))


def wiki_category(lang: str, cat: str) -> list[str]:
    titles, cont = [], {}
    while True:
        d = _wiki(lang, {"action": "query", "list": "categorymembers", "cmtitle": cat,
                         "cmnamespace": 0, "cmlimit": 500, **cont})
        titles += [m["title"] for m in d["query"]["categorymembers"]]
        if "continue" not in d:
            return titles
        cont = d["continue"]


def wiki_pages(lang: str, titles: list[str], want_links: bool) -> list[dict]:
    """문서 1건씩 받는다 — TextExtracts 는 '본문 전체' 추출을 요청당 1문서만 준다(exlimit 이 20 이어도 나머지는 빈 값).
    429 로 오래 걸리므로 문서별로 data/wiki_pages/ 에 캐시하고, 다시 돌리면 받은 문서는 건너뛴다(이어받기)."""
    cache = _common.DATA / "wiki_pages" / lang
    cache.mkdir(parents=True, exist_ok=True)
    out = []
    for k, title in enumerate(titles):
        f = cache / (hashlib.sha1(title.encode("utf-8")).hexdigest() + ".json")
        if f.exists():
            rec = json.loads(f.read_text(encoding="utf-8"))
        else:
            props = "extracts|revisions|info" + ("|langlinks" if want_links else "")
            p = {"action": "query", "prop": props, "titles": title, "explaintext": 1, "rvprop": "ids",
                 "inprop": "url", "redirects": 1}
            if want_links:
                p.update({"lllang": "en", "lllimit": "max"})
            rec = None
            for pg in _wiki(lang, p)["query"]["pages"]:
                if pg.get("missing") or not pg.get("extract"):
                    continue
                ll = [x["title"] for x in pg.get("langlinks", [])]
                rec = {"lang": lang, "title": pg["title"], "revid": pg["revisions"][0]["revid"],
                       "url": pg["fullurl"], "text": pg["extract"], "en_title": ll[0] if ll else None}
            f.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
            if (k + 1) % 10 == 0:
                print(f"  {lang} {k + 1}/{len(titles)}", flush=True)
        if rec:
            out.append(rec)
    return out


FAILED: list[str] = []
KO_CATEGORIES = ["분류:컴퓨터 비전", "분류:영상 처리", "분류:특징 검출"]


def fetch_wiki() -> dict:
    titles = []
    for c in KO_CATEGORIES:
        try:
            got = wiki_category("ko", c)
        except Exception as e:  # noqa: BLE001 — 분류 하나 실패를 전체 실패로 만들지 않되, 기록은 남긴다
            print(f"  {c}: {e}")
            got = []
            FAILED.append(c)
        print(f"  ko {c}: {len(got)}")
        titles += [t for t in got if t not in titles]
    ko = [p for p in wiki_pages("ko", titles, want_links=True) if len(p["text"]) >= 200]
    en_titles = sorted({p["en_title"] for p in ko if p["en_title"]})
    en = [p for p in wiki_pages("en", en_titles, want_links=False) if len(p["text"]) >= 200]
    print(f"  ko 문서 {len(ko)} · 영어판 {len(en)}")
    return {"ko": ko, "en": en, "categories": KO_CATEGORIES, "failed": FAILED}


def _sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["arxiv", "wiki"])
    ap.add_argument("--from-manifest", action="store_true",
                    help="arXiv 를 reports/vision-sources.json 의 ID 목록으로 받는다(같은 표본 재현)")
    a = ap.parse_args()
    _common.DATA.mkdir(exist_ok=True)
    man_path = _common.REP / "vision-sources.json"
    man = json.loads(man_path.read_text(encoding="utf-8")) if man_path.exists() else {}
    stamp = time.strftime("%Y-%m-%d")
    if a.only in (None, "arxiv"):
        print("[arxiv]")
        if a.from_manifest:
            old = man["arxiv"]["문서"]
            d = fetch_arxiv_ids([x["arxiv_id"] for x in old], {x["arxiv_id"]: x.get("수집", "manifest") for x in old})
            d["log"] = man["arxiv"]["질의로그"]          # 원래 수집 질의 기록을 보존한다(캐시 해시 비교가 가능하게)
            print(f"  manifest {len(old)} 중 {len(d['docs'])} 수신")
        else:
            d = fetch_arxiv()
        p = _common.DATA / "vision_arxiv.json"
        p.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        man["arxiv"] = {"출처": "arXiv API (export.arxiv.org)", "라이선스": "메타데이터(제목·초록) CC0 1.0 — arXiv 공개 정책",
                        "감사문": "Thank you to arXiv for use of its open access interoperability.",
                        "수집일": stamp, "캐시": "data/vision_arxiv.json", "캐시_sha256": _sha(p),
                        "문서수": len(d["docs"]), "질의로그": d["log"],
                        "문서": [{"arxiv_id": x["id"], "primary": x["primary"], "published": x["published"],
                                 "수집": x["수집"], "url": f"https://arxiv.org/abs/{x['id']}"} for x in d["docs"]]}
    if a.only in (None, "wiki"):
        print("[wikipedia]")
        d = fetch_wiki()
        p = _common.DATA / "vision_wiki.json"
        p.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        man["wikipedia"] = {"출처": "ko/en Wikipedia MediaWiki API", "라이선스": "CC BY-SA 4.0 — 본문은 재배포하지 않고 캐시만 둔다",
                            "저작자표시": "각 문서의 기여자(Wikipedia contributors) — 문서별 URL·revid 로 출처를 표시한다",
                            "수집일": stamp, "캐시": "data/vision_wiki.json", "캐시_sha256": _sha(p),
                            "분류": d["categories"], "실패한_분류": d["failed"], "문서수": {"ko": len(d["ko"]), "en": len(d["en"])},
                            "문서": [{"lang": x["lang"], "title": x["title"], "revid": x["revid"], "url": x["url"]}
                                     for x in d["ko"] + d["en"]]}
    man_path.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {man_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
