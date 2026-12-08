"""비전 확장 실험(docs/vision-extension.md) 검사 — 커밋된 산출물과 함수 성질만 본다(데이터 없이 돈다, skip 없음)."""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import vision  # noqa: E402
from tfidf import TfidfModel, l2_normalize  # noqa: E402

REP = json.loads((ROOT / "reports" / "vision.json").read_text(encoding="utf-8"))
SRC = json.loads((ROOT / "reports" / "vision-sources.json").read_text(encoding="utf-8"))


def test_출처목록에_본문이_없고_라이선스가_있다():
    """저작권 규칙(기준 문서 §2): 레포에는 식별자·URL·라이선스만. 본문 필드가 하나라도 있으면 실패."""
    raw = json.dumps(SRC, ensure_ascii=False)
    for forbidden in ('"abstract"', '"text"', '"extract"', '"summary"'):
        assert forbidden not in raw, f"출처 목록에 본문 필드 {forbidden} 가 들어갔다"
    for key in ("arxiv", "wikipedia"):
        assert key in SRC and SRC[key]["라이선스"] and SRC[key]["캐시_sha256"]
        assert all(d.get("url", "").startswith("https://") for d in SRC[key]["문서"])
    assert "CC0" in SRC["arxiv"]["라이선스"] and "CC BY-SA" in SRC["wikipedia"]["라이선스"]
    assert SRC["arxiv"]["문서수"] == REP["코퍼스"]["문서수"]


def test_한_단어_동의어는_TFIDF로_만날_수_없다():
    """V1 의 핵심 성질: 질의 단어가 없는 문서의 코사인은 정확히 0 이다(표기 차이 = 도달 불가)."""
    docs = ["canny edge detector on images", "edge detection with gradients", "sobel operator for edges",
            "linux kernel scheduler", "gaussian process regression"]
    m = TfidfModel(min_df=1)
    X = m.fit_transform(docs)
    q = l2_normalize(m.transform(["canny"]))[0]
    s = vision.cosine(q, X)
    assert s[0] > 0 and np.all(s[1:] == 0)
    # PRF 는 1차 결과(0번)의 동반 단어(edge·detector)를 끌어와 1번 문서에 점수를 준다
    s2 = vision.cosine(vision.rocchio(q, X, top=1), X)
    assert s2[1] > 0 and s2[3] == 0


def test_구절판정은_하이픈과_대소문자를_무시한다():
    n = vision.norm_text("Deep Super-Resolution, via SIFT.")
    assert vision.has_phrase(n, "super resolution") and vision.has_phrase(n, "super-resolution")
    assert vision.has_phrase(n, "sift") and not vision.has_phrase(vision.norm_text("shifted"), "sift")


def test_뜻순도():
    from collections import Counter
    p, d = vision.sense_purity(Counter({"cs.CV": 3, "eess.IV": 1, "cs.OS": 4}),
                               {"cs.CV": "conv", "eess.IV": "conv", "cs.OS": "os"})
    assert p == 0.5 and d == {"conv": 4, "os": 4}


def test_리포트_내부_일관성():
    v1 = REP["V1_동의어"]
    for row in v1["질의별"]:
        assert row["정답수"] == v1["개념별"][row["개념"]]["정답수"]
        assert row["질의표현_포함_정답"] + row["교차정답수"] == row["정답수"]
        for m in ("tfidf", "prf", "lsa"):
            assert all(0.0 <= row[m][k] <= 1.0 for k in row[m])
    # 단일 단어 질의(사전 밖 동의어가 공유 단어를 갖지 않는 경우)는 교차 재현율이 0 이어야 한다
    single = [r for r in v1["질의별"] if r["질의"] in ("canny", "sobel", "speckle")]
    assert single and all(r["tfidf"]["교차재현율_at_R"] == 0.0 for r in single)
    v3 = REP["V3_분류"]["unigram_LR"]
    assert sum(map(sum, v3["혼동행렬"])) == v3["n_test"]
    assert REP["V3_분류"]["오분류"]["오분류건수"] >= 5
    for w, r in REP["V2_다의어"].items():
        assert 0 < r["unigram_열"]["뜻순도"] <= 1 and r["bigram_가중평균_뜻순도"] > r["unigram_열"]["뜻순도"]


def test_그림이_있다():
    for f in REP["그림"]:
        assert (ROOT / f).exists(), f


def test_한글_질의는_영어_문서에_닿지_않는다():
    """V4: 표기 체계가 다르면 코사인이 정확히 0 이다(12쌍 모두). 반대 방향은 괄호 병기 원어로 일부 닿는다."""
    t = REP["V4_교차언어"]["토크나이저"]["공백+정규식(Plan B)"]
    ko_en, en_ko = t["교차언어_top5"]["ko→en"], t["교차언어_top5"]["en→ko"]
    assert ko_en["대상"] >= 10 and ko_en["점수0"] == ko_en["대상"] and ko_en["top5"] == 0
    assert en_ko["top5"] > 0 and en_ko["점수0"] < en_ko["대상"]


def test_CLI_분류는_커밋된_리포트를_덮어쓰지_않는다(tmp_path, monkeypatch):
    """main.py --classify 는 출력만 한다. 예전에는 reports/classify.json·figures 를 덮어써서 이후 자가채점이 실패했다."""
    import importlib
    import main as cli
    before = {p: p.read_bytes() for p in [ROOT / "reports" / "classify.json", ROOT / "figures" / "01_confusion_lr.png"]}
    importlib.reload(cli)
    assert cli.main(["--classify", "--corpus", "synthetic"]) == 0
    assert all(p.read_bytes() == b for p, b in before.items())


def test_판정감사는_모델판정임을_밝히고_풀을_빠짐없이_판정했다():
    """V1 정답(개념 사전)의 감사: 풀의 모든 문서에 판정이 있어야 하고, 판정자가 사람이 아님을 리포트가 밝힌다."""
    import json
    a = json.loads((ROOT / "reports" / "vision.json").read_text(encoding="utf-8"))["V1_판정감사"]
    assert a["판정없는_풀문서"] == []
    assert "사람 검수 아님" in a["판정"]["판정자"]
    assert 0 < a["사전정답_정밀도"] <= 1 and a["사전정답_수"] == sum(int(r["사전정답중_판정1"].split("/")[1]) for r in a["질의별"])
