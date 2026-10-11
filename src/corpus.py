"""코퍼스 로더 — 실데이터(20 Newsgroups) 우선, 없으면 결정론적 합성 코퍼스로 대체.

`data/` 는 .gitignore 대상이라 클론에는 없다. 그래서:
  1) `data/*.json` 캐시 → 2) 네트워크 다운로드(sklearn fetcher / NSMC raw) → 3) 합성 생성기
순으로 내려가고, 실제 어느 경로를 탔는지 `meta['source']` 에 남긴다. 리포트의 숫자는 이 출처와 짝으로만 인용된다.
"""
from __future__ import annotations

import json
import pathlib
import re
import urllib.request
from dataclasses import dataclass, field

import numpy as np

from _common import DATA, SEED, sha256

CATS20 = ["comp.graphics", "rec.sport.baseball", "sci.space", "talk.politics.guns"]
NSMC_URL = "https://raw.githubusercontent.com/e9t/nsmc/eafdd77e310f399a4d0083a58ade40b55a5a308d/ratings_train.txt"
NSMC_LICENSE = "CC BY-NC 4.0 (e9t/nsmc)"
NG_LICENSE = "20 Newsgroups (Ken Lang); sklearn fetcher license does not establish corpus license"


@dataclass
class Corpus:
    texts: list[str]
    labels: np.ndarray
    label_names: list[str]
    name: str
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.texts)

    def counts(self) -> dict:
        return {self.label_names[i]: int((self.labels == i).sum()) for i in range(len(self.label_names))}

    def stats(self) -> dict:
        toks = [len(t.split()) for t in self.texts]
        return {"n_docs": len(self), "n_classes": len(self.label_names),
                "클래스별": self.counts(),
                "평균토큰": round(float(np.mean(toks)), 1),
                "최소토큰": int(np.min(toks)), "최대토큰": int(np.max(toks)),
                "토큰수_std": round(float(np.std(toks)), 1)}


def _cache(name: str) -> pathlib.Path:
    return DATA / f"{name}.json"


def _save_cache(name: str, obj: dict) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    _cache(name).write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def _clean(t: str) -> str:
    t = t.replace("\r", " ").replace("\n", " ")
    return re.sub(r"\s+", " ", t).strip()


# ── 1. 실데이터: 20 Newsgroups (요구 1: ≥500문서 · 2개 이상 카테고리) ─────────
def load_20ng(n_docs: int = 4000, min_chars: int = 60) -> Corpus:
    path = _cache("20ng")
    if path.exists():
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["meta"]["출처"] = "캐시(data/20ng.json)"
    else:
        from sklearn.datasets import fetch_20newsgroups
        try:
            d = fetch_20newsgroups(subset="all", categories=CATS20,
                                   remove=("headers", "footers", "quotes"), random_state=SEED,
                                   data_home=str(DATA / "sklearn"))
        except Exception as exc:                      # 오프라인·차단 → 합성 대체
            raise RuntimeError(f"20ng 다운로드 실패({type(exc).__name__}: {exc}) → synthetic 사용") from exc
        rows = []
        for txt, y in zip(d.data, d.target):
            t = _clean(txt)
            if len(t) >= min_chars:
                rows.append((t, int(y)))
        raw = {"texts": [t for t, _ in rows[:n_docs]], "labels": [y for _, y in rows[:n_docs]],
               "label_names": list(d.target_names),
               "meta": {"출처": "sklearn fetch_20newsgroups(subset='all', remove=headers/footers/quotes)",
                        "라이선스": NG_LICENSE, "원시문서수": int(len(d.data)),
                        "정제후_문서수": len(rows), "min_chars": min_chars, "n_docs_cap": n_docs}}
        _save_cache("20ng", raw)
    return Corpus(raw["texts"], np.asarray(raw["labels"]), raw["label_names"], "20ng", raw["meta"])


# ── 2. 한국어(Plan B 검증용): NSMC 영화 리뷰 ─────────────────────────────────
def load_nsmc(n_docs: int = 4000) -> Corpus:
    path = _cache("nsmc")
    if path.exists():
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["meta"]["출처"] = "캐시(data/nsmc.json)"
        return Corpus(raw["texts"], np.asarray(raw["labels"]), raw["label_names"], "nsmc", raw["meta"])
    src = DATA / "ratings_train.txt"
    if not src.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        try:
            urllib.request.urlretrieve(NSMC_URL, src)
        except Exception:
            return _nsmc_fallback()
    texts, labels = [], []
    with src.open(encoding="utf-8") as f:
        next(f, None)
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3 or parts[2] not in ("0", "1"):
                continue
            t = _clean(parts[1].replace("<br />", " "))
            if len(t) >= 6:
                texts.append(t)
                labels.append(int(parts[2]))
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(texts), size=min(n_docs, len(texts)), replace=False)
    idx.sort()
    raw = {"texts": [texts[i] for i in idx], "labels": [labels[i] for i in idx],
           "label_names": ["부정", "긍정"],
           "meta": {"출처": "e9t/nsmc ratings_train.txt", "라이선스": NSMC_LICENSE,
                    "원시행": len(texts), "표본": len(idx), "표본시드": SEED,
                    "캐시sha256": sha256(src)[:16]}}
    _save_cache("nsmc", raw)
    return Corpus(raw["texts"], np.asarray(raw["labels"]), raw["label_names"], "nsmc", raw["meta"])


KO_SAMPLE = [  # NSMC를 받을 수 없는 환경을 위한 최소 대체(생성 규칙이 아니라 손으로 쓴 문장)
    ("이 영화 정말 좋았어요. 배우 연기가 최고였습니다", 1), ("스토리가 탄탄하고 끝까지 집중하게 됩니다", 1),
    ("음악과 촬영이 아름다워 두 번 봤어요", 1), ("가족과 함께 보기 좋은 따뜻한 작품입니다", 1),
    ("감독의 전작보다 성숙하고 감동이 길게 남네요", 1), ("배우들의 케미가 좋아서 지루할 틈이 없다", 1),
    ("예상 밖 반전이 깔끔하게 이어져 만족했습니다", 1), ("아이들과 함께 보기에도 부담 없는 영화", 1),
    ("대사가 자연스럽고 현실감 있어 좋았습니다", 1), ("마지막 장면이 오래 여운으로 남는다", 1),
    ("사운드 디자인이 탁월해 극장에 어울리는 작품", 1), ("재관람할 정도로 디테일이 살아 있어요", 1),
    ("지루한 전개라 중도에 나갔습니다", 0), ("대사가 어색하고 몰입이 전혀 안 됐어요", 0),
    ("캐스팅이 캐릭터와 맞지 않아 어색했다", 0), ("개그가 전부 옛날 유행어라 힘들었습니다", 0),
    ("이해할 수 없는 결말로 시간을 버렸어요", 0), ("음악이 지나치게 커서 대사가 안 들렸다", 0),
    ("예산이 부족해 티가 나는 특수효과", 0), ("중반 이후 완전히 집중이 깨진다", 0),
    ("예고편이 영화의 전부라 실망했어요", 0), ("인물이 왜 저렇게 행동하는지 설명이 없다", 0),
    ("별점 줄 가치가 없는 2시간이었습니다", 0), ("자막 오류가 많아 읽기 어려웠습니다", 0),
]


def _nsmc_fallback() -> Corpus:
    texts = [t for t, _ in KO_SAMPLE]
    labels = [y for _, y in KO_SAMPLE]
    return Corpus(texts, np.asarray(labels), ["부정", "긍정"], "ko-sample",
                  {"출처": "레포 내 손으로 쓴 대체 샘플(NSMC 다운로드 불가)", "성격": "방향성 확인용",
                   "원본": NSMC_URL})


# ── 3. 합성 코퍼스: 오프라인 재현과 '쉬운 데이터면 Ablation 이 무의미하다'는 대조군 ──
SYN_CATS = {
    "science": ["the telescope observed a distant galaxy and measured its redshift",
                "physicists modeled the climate system with differential equations",
                "the experiment confirmed that neurons respond to visual stimuli",
                "astronomers found water vapor in the atmosphere of an exoplanet"],
    "sports": ["the pitcher struck out the batter in the ninth inning",
               "the team won the championship after a dramatic overtime goal",
               "the coach praised the defense for forcing three turnovers",
               "the sprinter broke the national record in the hundred meters"],
    "business": ["the company reported quarterly earnings above analyst expectations",
                 "the central bank raised interest rates to curb inflation",
                 "mergers and acquisitions reshaped the retail industry landscape",
                 "the startup secured venture funding for its supply chain software"],
    "tech": ["a new compiler reduced build time by optimizing the intermediate representation",
             "the database cluster sharded writes across twelve nodes",
             "an outage in the cloud region took down several popular websites",
             "engineers open sourced a library for training transformer models"],
}
FILL = ["yesterday", "reportedly", "in a statement", "on monday", "according to sources", "for the first time",
        "the officials said", "it is not clear yet", "meanwhile", "this week"]


def load_synthetic(n_per_cat: int = 160, mix: float = 0.35, seed: int = SEED) -> Corpus:
    """mix = 두 카테고리 어휘를 섞는 비율. mix=0 이 '쉬운 코퍼스'(Ablation 이 전부 1.0000 이 되는 쪽)."""
    rng = np.random.default_rng(seed)
    texts, labels, names = [], [], list(SYN_CATS)
    for ci, cat in enumerate(names):
        tmpl = SYN_CATS[cat]
        for i in range(n_per_cat):
            body = list(rng.choice(FILL, size=int(rng.integers(0, 4)), replace=False)) + tmpl[i % 4].split()
            body.append(str(rng.choice(FILL)))
            if rng.random() < mix:
                other = names[(ci + int(rng.integers(1, 4))) % len(names)]
                body += SYN_CATS[other][int(rng.integers(0, 4))].split()
            texts.append(" ".join(body))
            labels.append(ci)
    return Corpus(texts, np.asarray(labels), names, f"synthetic(mix={mix})",
                  {"출처": "src/corpus.py:load_synthetic(합성·결정론적)", "mix": mix, "n_per_cat": n_per_cat})


def load(name: str = "auto", **kw) -> Corpus:
    """auto = 실데이터 우선, 실패하면 합성. 런타임이 '무엇을 썼는지'를 meta 에 남긴다."""
    if name in ("20ng", "auto"):
        try:
            return load_20ng(**{k: v for k, v in kw.items() if k in ("n_docs", "min_chars")})
        except Exception as exc:
            if name == "20ng":
                raise
            c = load_synthetic()
            c.meta["auto_대체사유"] = str(exc)[:160]
            return c
    if name == "synthetic":
        return load_synthetic(**kw)
    if name in ("nsmc", "ko"):
        return load_nsmc(**{k: v for k, v in kw.items() if k == "n_docs"})
    raise ValueError(f"알 수 없는 코퍼스: {name}")


def main() -> dict:
    c = load("auto")
    return {"corpus": c.name, **c.stats(), "meta": c.meta}


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False, indent=2))
