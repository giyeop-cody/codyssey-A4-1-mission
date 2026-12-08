"""전처리 — 토큰화·불용어 제거(요구 1).

설계 근거(리포트 §전처리와 같은 문장):
* `lower → 구두점 제거 → 불용어 제거 → (선택) 어미 축약` 순서. 순서가 바뀐면 결과가 바뀐다
  (구두점을 뒤에 제거하면 "don't" 에서 don't/t 로 갈라진 토큰에 불용어가 적용된다).
* 불용어는 sklearn 내장 목록을 쓰지 않고 **이 레포가 정의한 목록**을 쓴다. 요구 1이
  "불용어 목록을 정의하고 제거한다"이므로, 목록 자체가 산출물이다.
* 한국어는 형태소 분석기(konlpy)가 없는 환경이므로 미션이 허용한 **공백+정규식 Plan B** 를 쓰고,
  그 차이를 `src/korean.py` 가 정량으로 재는 것이 이 레포의 답이다(Plan B에는 실험이 붙어 있다).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# ── 불용어 목록(직접 정의) ────────────────────────────────────────────────────
# 선정 규칙(한 줄): **NLTK english 불용어 목록(179어, 대명사·한정사·전치사·접속사·조동사) − 부정 표지 + also**.
#   기준을 남이 검증할 수 있는 공개 목록에 묶으려고 NLTK 목록을 기준으로 삼았고, 목록 자체는 이 파일에 직접 적는다.
#   빼는 것: not·no·nor 와 축약 부정 조각(t, don, isn, wasn, won …) — 부정어는 주제 정보가 아니라 문장의
#   **성분**(부정 범위)을 바꾸는 내용어이기 때문이다(감성·리스크 도메인으로 갈수록 이 선택이 커진다).
#   더하는 것: also(NLTK 목록에 없지만 같은 부류의 부사).  → 131개 단어.
#   알려진 빈칸: NLTK 목록에 없는 조동사(would·could·may·must)와 일부 전치사(without·upon·among)는 남는다.
#   규칙을 임의로 넓히지 않고 빈칸으로 둔다(README 한계 절).
# 이전 판은 손으로 고른 78단어였고 with·what·which·between·through 같은 기능어가 빠져 있었다(정정 기록 16):
# "기능어를 지운다"는 규칙과 목록이 어긋난 상태였으므로, 규칙을 먼저 적고 목록을 규칙에서 만들었다.
# 부정어 예외는 주석으로 멈추지 않고 검사로 고정했다: tests/test_vs_sklearn.py::test_tokenizer_rules 가
# "'not' 은 살아 있다"를 검사한다. 실제로 초기 버전에서 세 단어가 목록에 붙어 있었고, 그 상태로 내린
# bigram 결론이 목록 교정 뒤 부호 그대로 뒤집혔다(README 정정 기록 4) — 그래서 예외가 검사로 바뀌었다.
EN_STOP = tuple("""i me my myself we our ours ourselves you your yours yourself yourselves he him his himself she her
hers herself it its itself they them their theirs themselves what which who whom this that these
those am is are was were be been being have has had having do does did doing a an the and but if or
because as until while of at by for with about against between into through during before after
above below to from up down in out on off over under again further then once here there when where
why how all any both each few more most other some such only own same so than too very s can will
just should now d ll m o re ve y ma also""".split())

KO_STOP = tuple("""그 그리고 그러나 하지만 그리고 또한 매우 정말 너무 이 그 저 것 수 등 을 를 에 의 가 은 는
으로 로 부터 까지 만 도 는""" .split())

PUNCT_EN = re.compile(r"[^0-9a-z가-힣']+")
TOKEN_EN = re.compile(r"[0-9a-z]+|[가-힣]+")            # 구두점을 먼저 지운 뒤의 토큰
TOKEN_EN_KEEP = re.compile(r"[0-9a-z'’.\-]+|[가-힣]+")  # 구두점을 남기면 don't 가 한 토큰으로 산다
TOKEN_KO = re.compile(r"[가-힣]+|[0-9a-z]+")


@dataclass(frozen=True)
class PreprocConfig:
    """전처리 전략을 값으로 인자화한다 — Ablation 표가 이 객체 하나를 바꾼다."""
    lower: bool = True
    strip_punct: bool = True
    drop_stop: bool = True
    trim_ko_tail: int = 0            # >0 이면 한국어 어미를 n글자 잘라낸다(Plan B 대조 실험용)
    ngram: int = 1                   # 2 이상이면 인접 bigram 을 추가한다(Ablation·보너스1)
    stop_source: str = "mine"        # mine = 이 레포 목록 · sklearn = sklearn ENGLISH_STOP_WORDS(대조)
    language: str = "en"
    extra_stop: tuple[str, ...] = field(default_factory=tuple)

    @property
    def stopwords(self) -> frozenset[str]:
        if self.stop_source == "sklearn":
            from sklearn.feature_extraction import text as _sk
            base = tuple(sorted(_sk.ENGLISH_STOP_WORDS))
        else:
            base = EN_STOP if self.language == "en" else KO_STOP
        return frozenset(base) | frozenset(self.extra_stop)

    def label(self) -> str:
        parts = [n for n, on in (("lower", self.lower), ("구두점제거", self.strip_punct),
                                 ("불용어제거", self.drop_stop)) if on]
        if self.drop_stop and self.stop_source != "mine":
            parts.append(f"불용어목록={self.stop_source}")
        if self.trim_ko_tail:
            parts.append(f"어미{self.trim_ko_tail}절단")
        if self.ngram >= 2:
            parts.append("bigram")
        return "+".join(parts) if parts else "그대로"


def tokenize(text: str, cfg: PreprocConfig | None = None) -> list[str]:
    """텍스트 → 토큰 목록. sklearn과는 여기 함수를 **그대로** 넘겨 비교하므로 정의가 곧 실험 설정이다."""
    cfg = cfg or PreprocConfig()
    t = text or ""
    if cfg.lower:
        t = t.lower()
    if cfg.strip_punct:
        t = re.sub(r"\s+", " ", PUNCT_EN.sub(" ", t))
    if cfg.language == "ko":
        toks = TOKEN_KO.findall(t)
    else:
        toks = (TOKEN_EN if cfg.strip_punct else TOKEN_EN_KEEP).findall(t)
    if cfg.trim_ko_tail:
        toks = [w[:-cfg.trim_ko_tail] if re.match(r"[가-힣]{3,}", w) else w for w in toks]
    if cfg.drop_stop:
        stop = cfg.stopwords
        toks = [w for w in toks if w not in stop]
    if cfg.ngram >= 2:               # 불용어 제거 **뒤**에 붙인다 — 제거 전에 붙이면 "of_the" 가 산다
        toks += [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
    return toks


def tokens_to_text(toks: list[str]) -> str:
    return " ".join(toks)


def main() -> dict:
    """요구 1 '토큰 샘플 10개 눈검'을 파일로 남긴다(리포트에 붙이는 근거)."""
    from _common import REP, write_json
    samples = [
        "NASA scientists confirmed the spacecraft will fly by Jupiter next week.",
        "NASA scientists confirmed the spacecraft will fly by Jupiter next week, again!",
        "the pitcher struck out the batter in the ninth inning",
        "The stock market rallied after the central bank's surprise rate cut.",
        "I didn't love it, but the acting was superb.",
        "이 영화 정말 좋았어요. 배우 연기가 최고였습니다",
        "연기는 최고였지만 지루한 전개는 아쉬웠어요",
        "The kernel panicked while the scheduler was migrating tasks.",
        "3-D printing of titanium parts cut build time by 40%.",
        "A GPU cluster sharded the training job across 12 nodes.",
    ]
    rows = []
    for i, s in enumerate(samples):
        en = tokenize(s, PreprocConfig(language="en"))
        ko = tokenize(s, PreprocConfig(language="ko", drop_stop=True))
        rows.append({"idx": i, "원문": s,
                     "en_토큰수": len(en), "en_토큰": en[:12],
                     "ko_토큰수": len(ko), "ko_토큰": ko[:12]})
    out = {"샘플수": len(samples), "규칙": "lower → 구두점제거 → 토큰추출 → 불용어제거",
           "불용어_영어개수": len(EN_STOP), "불용어_한국어개수": len(KO_STOP),
           "샘플": rows,
           "눈검": "1·2번 문장의 차이(쉼표·again)가 토큰 집합에서 어떻게 반영되는지, 5번의 not 유지 여부"}
    write_json("preprocess_samples.json", out)
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(main(), ensure_ascii=False, indent=2))
