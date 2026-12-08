# A4-1 — 뉴스 기사 분류·검색 (TF-IDF) (미션 제출물)


<!-- codyssey-links:start -->
## 🔗 Codyssey 연결

| 항목 | 링크 |
|---|---|
| **과제** | **A4-1** — 원하는 내용이 들어있는 문서를 똑똑하게 찾아주는 검색기 만들기 · 심화(Advanced) 「AI/SW 심화」 · 자연어 처리(NLP) · 70h |
| 미션 원문 (정의서) | [`A4-1/a4-1-description.md`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A4-1/a4-1-description.md) · [`A4-1-mission.jpg`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A4-1/a4-1-mission.jpg) · [`meta.json`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A4-1/meta.json) |
| 이 과제 연결 카드 | [`A4-1/links.md`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A4-1/links.md) |
| 전체 연결 대장 | [`LINKS.md`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/LINKS.md) · 진행 현황 [`PROGRESS.md`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/PROGRESS.md) · [원문 API URL 41개](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/codyssey-all-urls.md) |
| 과정 허브 | [codyssey-A-studylog-hub](https://github.com/giyeop-cody/codyssey-A-studylog-hub) `missions/A4-1/` · `repos/A4-1/` 서브모듈 |
| 통합 레포 | [codyssey](https://github.com/giyeop-cody/codyssey) → `A4-1/`(제출물) · `A4-1-studylog/`(학습기록) 서브모듈 |
| A→M 연결 | [codyssey-AI-Applied](https://github.com/giyeop-cody/codyssey-AI-Applied) '다음 단계 (M 과정 연결)' |
| 같은 과제의 다른 레포 | <sub>학습기록(스터디)</sub> [giyeop-cody/codyssey-A4-1-studylog](https://github.com/giyeop-cody/codyssey-A4-1-studylog) 🔒 |
| 같은 과목 다른 과제 | [A4-2](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A4-2/links.md) |

> 🔒 = 비공개 레포. 상태·pin 커밋은 연결 카드와 `PROGRESS.md` 에 있다. 이 표는 2026-10-10 기준이며 미션 원문 3종은 원본 데이터라 진행 상태를 쓰지 않는다.
<!-- codyssey-links:end -->

- 학습·기록·결정: [codyssey-A4-1-studylog](https://github.com/giyeop-cody/codyssey-A4-1-studylog) 🔒 (probe·계획·결정 로그가 이 레포의 선행 문서다)
- 이 미션의 일정·게이트: [`docs/learning-map.md`](docs/learning-map.md)(허브에서 발췌·자동 생성) · 과정 전체: [codyssey-A-studylog-hub](https://github.com/giyeop-cody/codyssey-A-studylog-hub)
- **이 README 에 적힌 모든 숫자는 `reports/*.json` 에 있고, 그 파일은 `scripts/run_all.py` 가 만든다(손으로 채운 숫자는 없다).**
- 완전한 표는 [`reports/analysis.md`](reports/analysis.md). 이 파일은 그 요약 + 미션이 요구한 3단 구성(§2-3)이다.

## 실행

```bash
pip install -r requirements.txt          # numpy·scikit-learn·matplotlib·pytest
python scripts/fetch_data.py             # (선택) 20ng·NSMC 캐시를 data/ 에 만든다. 없으면 자동 시도 → 합성 대체
python scripts/run_all.py                # reports/*.json 9종 · figures/*.png 8장 · analysis.md (실측 76.5s)
python scripts/record_gates.py           # reports/gates.json — 게이트 판정은 여기서 계산된다(사람이 선언하지 않음)
python scripts/check_requirements.py     # 원문 조항 자가채점 [원문] 47 · [자체] 12 (미달 시 exit 1)
python scripts/cross_check_readme.py     # 리포트 숫자 전수 대조 + 안(A) 예시 출력 대조(지난 런이면 붉다)
python -m pytest -q                      # 기본: 커밋된 산출물을 그대로 검증한다 (32 passed)
MISSION_STRICT=1 python -m pytest -q     # 제출 직전: skip 도 실패로 본다 (동일하게 32 passed · skip 0)
```

`run_all.py` 를 **다시 돌리면** `소요초`·ms·배율이 바뀐다. 그러면 `cross_check_readme.py` 가 붉어지는 것이 정상이다 — 리포트는 '그 런의 스냅샷'이라는 뜻이므로 README 를 새 런에 맞춰 고치면 된다(손으로 숫자를 맞추지 말고, 표를 다시 쓰자).

`scripts/run_all.py` 는 데이터가 없어도 죽지 않는다: 캐시 → 다운로드 → 합성 코퍼스 순으로 내려가고,
**뭘 썼는지 `reports/metrics.json` 의 `코퍼스.출처`**에 남긴다. 지금 커밋된 수치는 `20ng`(실데이터) 기준이다.

### 안(A) CLI — `python main.py --query "..." --topk 5`

예시 출력(2026-10-06, 이 환경의 실제 stdout):

```text
$ python main.py --query "rocket launch to the international space station" --topk 5
[index] 20ng · 3618문서 · 어휘 2000열 (min_df=3, max_df=0.85, max_features=2000)

질의: 'rocket launch to the international space station'
  [1] score=0.3572  doc_id=1137  label=sci.space
      commercial space news/space technology investor number 22 this is number twenty-two in an irregular series on commercial space activities. t
  [2] score=0.3517  doc_id=3523  label=sci.space
      : >the single launch core station concept. a shuttle external tank and solid : >rocket boosters would be used to launch the station into orb
  [3] score=0.3417  doc_id=2503  label=sci.space
      a brief political/cultural item. radio station wgms in washington is a classical music station with a large audience among high officials (e
  [4] score=0.3126  doc_id=2988  label=sci.space
      …ver. many of the topics recently discussed on sci.space are covered in this. gibbons outlines space station redesign guidance dr. john h. g
  [5] score=0.3066  doc_id=893   label=sci.space
      ------- blind-carbon-copy to: spacenews@austen.rand.org, cti@austen.rand.org subject: white house outlines options for station, russian coop
```

`--json`(기계 가독) · `--classify`(LR·LinearSVC 지표와 혼동행렬) · `--verify`(sklearn 동치 3설정) · `--corpus synthetic`(오프라인) · `--min-df/--max-df/--max-features`.

### 안(B) 함수 — `search(query: str) -> [(score, doc_id, text_snippet)]`

```python
import sys; sys.path.insert(0, "src")
from search import Searcher                      # 미션 §2-4 안(B) 의 서명을 그대로 쓴다
import corpus as corpus_mod

c = corpus_mod.load("auto")
s = Searcher(c.texts, labels=c.labels, label_names=c.label_names,
             min_df=3, max_df=0.85, max_features=2000)
s.search("graphics card memory bandwidth for rendering")
# 1번째 = (0.4491, 1524, '…"invalid normal array" error 3ds gives you while rendering? it seems to present itself while re')
# len == topk · 내림차순 · (score, doc_id, text_snippet) — reports/search.json 3번째 질의와 같은 값, 즉 이 예시도 리포트에 있다
```

형식(3-tuple·topk·내림차순)은 `tests/test_vs_sklearn.py::test_search_signature` 가 검사한다.

## 검증 설정 명시 (미션 §4-2 마지막 항목)

> 직접 구현체는 **`sublinear_tf=False`, `smooth_idf=True`, `norm='l2'`** 설정의 `TfidfVectorizer`(scikit-learn 1.6.1)와 비교해 최대절대오차 **5.551e-16** 이었다(어휘 사전순 정렬·`min_df=3, max_df=0.85, max_features=2000` 규칙까지 동일 적용). `sublinear_tf=True` 설정은 **2.220e-16**, `smooth_idf=False + norm=None` 설정은 **0.000e+00**(정규화 없는 경로) 이었다.

전체 설정: `use_idf=True, binary=False, dtype=float64, ngram_range=(1,1), lowercase=True, stop_words=None` — 불용어와 토큰화는 **제 구현을 sklearn 에 `analyzer` 로 직접 주입**해 비교했다(다른 방식이면 토큰 자체가 달라져 비교가 성립하지 않는다).

## 상태 (2026-12-08 재확인)

- 게이트 **3/3 PASS**(`reports/gates.json`: G1 수치동치 · G2 Ablation 의미 · G3 오류 해석) · 자가채점 [원문] 47/47 · [자체] 12/12 · `pytest` 32 passed(skip 0, STRICT 모드 포함 동일)
- `scripts/cross_check_readme.py` 가 README·`reports/analysis.md` 의 숫자를 `reports/*.json` 으로 전수 재구성하고, 코드블록이라 대조 밖인 안(A) '예시 출력'까지 `search.json` 의 질의·상위 목록과 대조한다. 지난 런 숫자가 남아 있으면 붉다
- 학습맵 태스크는 모두 ☑ — 태스크 보드는 허브 `docs/03-task-board.md`, `docs/learning-map.md` 는 그 발췌본(허브에서 프로그램으로 재발췌, 손으로 갱신하지 않는다)
- **원격 동기화까지 끝났다.** 도중에 `.git` 이 통째로 유실되는 사고가 있었지만 내용은 사라지지 않았고, 유실분을 원격의 마지막 커밋 위에 이어 붙여 **역사가 다시 연속**이다(`git log` 로 확인).
  허브 `tools/sync.sh --dry-run`(스터디로그 대상)은 `[A4-1] 변경 없음 · 완전 미러` 로 나온다.
- 구현: `src/` 8모듈(corpus·preprocess·tfidf·search·classify·ablation·index·korean) + `main.py` · 추가 실험 `src/vision.py`·`src/vision_lexicon.py`·`scripts/fetch_vision.py` · 산출물 `reports/` 11종(JSON 10 + `analysis.md` 1) · `figures/` 8장
- **공식 완료는 미확인**: 여기 적힌 '통과'는 이 레포의 코드와 자체 검사 결과이고, Codyssey 공식 평가·외부 동료평가 결과는 이 레포가 접근할 수 없다.

---

# 미션이 요구한 분석 리포트 (§2-3 의 3단 구성)

## ① 구현 요약

**데이터(요구 §4-1a)** 20 Newsgroups 4개 뉴스그룹 카테고리(comp.graphics·rec.sport.baseball·sci.space·talk.politics.guns), `subset='all'`·`remove=('headers','footers','quotes')` → 원시 3,864건, 60자 미만(정제 후 빈 문서·cut 신호만 남은 결측성 레거시) 246건 제거 → **3,618문서**. 요구 최소치 500 ✓, 카테고리 4 ✓, 클래스별 919/903/931/865, 8:2 분리 가능 ✓, 개인정보는 헤더·인용부 제거로 제거 ✓, 라이선스 = sklearn 내장(BSD-like, Ken Lang). 한국어 대조에는 NSMC 영화 리뷰 4,000건(CC BY-NC 4.0)을 seed=42 로 표본추출했다. 평균토큰 186.7, 최소 1 · 최대 9,196(σ 539.7) — **길이 분포가 극단적 긴 꼬리**(§② BM25 결론에 직접 영향).

**전처리 설계 근거(요구 §4-1b·e)** `lower → 구두점 제거 → 토큰화(정규식 추출) → 불용어 제거 →(선택) bigram`.
- 순서가 곧 설계다. 구두점을 **뒤에** 제거하면 `don't` 는 `don`+`t` 로 갈라지고, **남기면** `don't` 로 산다. Ablation 의 '구두점 유지' 열이 정확히 그 차이(+2.9%p)를 센다.
- 불용어는 sklearn 내장 목록을 쓰지 않고 **78단어를 직접 정의**했다(기준: 문서 빈도가 높고 주제 정보를 싣지 않는 기능어). 단 `not·no·nor` 는 **제외**했다 — 부정어는 주제 정보가 아니라 문장의 **성분**을 바꾸는 내용어이기 때문(감성·리스크 도메인으로 갈수록 커진다). 목록에 대한 주장은 주석으로 끝내지 않고 `tests/test_vs_sklearn.py::test_tokenizer_rules` 로 고정했다(초기 버전에서 이 세 단어가 목록에 들어가 있었고, 그 검사가 붉었다).
- **동의어·표제어 정책(요구 §4-1 "불용어/동의어 처리 기준")**: 기준은 **표면형 유지** — 동의어 사전·줄임어 풀기·lemma/integration 을 안 한다. 근거 두 가지: (a) 동의어 사전은 코퍼스·도메인 의존적이라 재현 변수가 되고, (b) 통합을 넣으면 Ablation 표가 기준선과 비교 불가가 되므로 "통합 없음"을 고정한다. 최근접 정량 근거는 §② 한국어 어미 2자 축약(품형 통합) 실험 — accuracy **+4.25%p**, 단 구분력 −0.0023. 그래서 §③ 개선 순서에서 품형·lemma 통합은 토큰화 순서 다음, 도메인 확장 앞에 둔다.
- `max_df=0.85`+`max_features=2000` 캡을 쓰므로 초고빈 기능어는 어차피 잘린다. 그래서 "불용어 제거 = +0.55%p"는 **이 캡 아래에서만** 성립하는 문장이다(§③ 한계).

**TF-IDF 직접 구현(요구 §4-2, `src/tfidf.py`)** 카운트·df·tf 는 dict 로 세고 밀 행렬은 최종 어휘에 대해서만 만든다(무제약 어휘 12,905열이면 3,618×12,905 float64 ≈ 374MB — 개발 샌드박스에서 메모리 초과가 나, 2026-10-10 재검증(2GB)에서는 적합. 규모 문제이며, sparse 확장 계획은 갭 표). 수식: `idf = log((n+smooth)/(df+smooth)) + 1`; `sublinear_tf` 는 0이 아닌 칸에만 `1+log(cnt)`; 그 뒤 idf 곱 → 행 L2 정규화. **어휘 선정 규칙도 sklearn 의 것을 재현**했다(`max_features` 가 있으면 정렬→절단, 없으면 절단→정렬 — `text.py` 를 읽고 옮겼다). 동률 처리는 `np.argsort` 기본값(introsort)이어야 sklearn 과 같은 2000개가 고른다(`kind="stable"` 로 두면 집합이 달라져 오차가 `inf` 가 됐다 — 정정 기록 3).

**검색(요구 §4-3)** 질의는 fit 때 고정한 어휘·idf 로 `transform`(어휘 밖 단어만 남으면 0 벡터 → NaN 이 아니라 0 을 반환한다) → 코사인은 `X @ q_norm` 를 NumPy 로 직접 계산. 상위 5건을 `(score, doc_id, snippet)` 으로 반환하고, 스니펫은 쿼리 단어가 처음 등장하는 지점 중심으로 잘라 '왜 걸렸나'가 보이게 한다.

**분류(요구 §4-4)** 같은 특성 행렬 위에서 LogisticRegression(기본선)·LinearSVC 를 `train_test_split(8:2, stratify, random_state=42)` 로 비교 → accuracy·macro F1·클래스별 P/R/F1·혼동행렬(카운트 + 행정규 그림). 오분류 원인은 감이 아니라 **가중치 분해**다: `score(pred) − score(true)` 를 단어 단위로 쪼개 '어느 단어가 Pred 쪽으로 밀었나'를 뽑고, 그 단어의 pred/true 클래스 문서포함율(df%)과 짝지어 태그한다.

## ② 검증·실험 결과

**G1 — sklearn 동치(요구 §4-2 '1e-6 이내')** · `reports/verify.json`

| sublinear_tf | smooth_idf | norm | 어휘 동일 | 차원 | 최대절대오차 | ≤1e-6 |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| False | True | l2 | ✓ | 3618×2000 | **5.551e-16** | PASS |
| True | True | l2 | ✓ | 3618×2000 | **2.220e-16** | PASS |
| False | False | None | ✓ | 3618×2000 | **0.000e+00** | PASS |

합성 코퍼스(무제약 121열)에서도 1.110e-16 / 1.110e-16 / 0.000e+00 — 두 종류의 데이터에서 같다.
그리고 **검사가 구분력을 갖는 것**까지 확인한다(통과만 보는 테스트는 무의미하므로):

| 일부러 틀리게 만든 대조군 | 실측 오차 | 판정 |
|---|---:|---|
| 어휘를 등장순으로(집합은 동일, 순서만) | 0.982 (설정3 은 2,161) | 검사가 붉어진다 ✓ |
| idf 의 `+1` 을 뺀다 | 2.004e-01 | 붉어진다 ✓ |
| `max_features` 동률을 stable sort 로 처리 | 어휘 집합 불일치 → 비교 성립 안 함 | ✓ (정정 기록 3) |

**G2 — 전처리 Ablation(요구 §4-1 '설계 근거 서술')** · 같은 분할·같은 특성 예산, 전처리만 변경 · `reports/ablation.json` · `figures/03_ablation.png`

![전처리 Ablation](figures/03_ablation.png)

| 변형 | 전처리 | 어휘 수(캡 이전) | accuracy | macro F1 | 오분류 |
|---|---|---:|---:|---:|---:|
| 불용어+구두점 제거(기본) | lower+구두점+불용어 | 12,905 | 0.9088 | 0.9090 | 66 |
| 불용어 유지 | lower+구두점 | 12,982 | 0.9033 | 0.9033 | 70 |
| 구두점 유지 | lower+불용어 | 14,818 | **0.8798** | 0.8803 | 87 |
| 그대로(lower 만) | lower | 14,895 | 0.8826 | 0.8826 | 85 |
| 여기에 bigram | +bigram | 32,981 | **0.9116** | 0.9117 | 64 |
| sklearn 내장 불용어 목록(318단어) | (not·no·nor 제거됨) | 12,686 | 0.9061 | 0.9063 | 68 |

- **구두점 제거(+2.9%p)가 불용어 제거(+0.55%p)보다 이득이 크다.** 20ng 처럼 인용(`>` )·오타·`<SIG>` 이 섞인 텍스트에서는 '어휘를 더 두는 것'보다 '잡음을 덜 두는 것'이 낫다.
- sklearn 목록 대비 +0.27%p: 차이의 내용은 **부정어 보존**이다(내 목록은 not/no/nor 를 남긴다).
- 같은 표를 **쉬운 코퍼스(합성, 클래스 간 어휘 불교차)** 로 돌리면 6개 변형이 전부 **1.0000** 이다(어휘 121 vs 135 vs 505 vs 104). 그래서 저 표는 '무의미함의 증거'로만 쓰고 채점 근거로 쓰지 않는다 — 학습맵 G2 가 '코퍼스가 쉬우면 결과도 무의미'를 게이트로 둔 이유.
- **특성 예산 통제**: bigram 은 2000열에서 +0.28%p, 예산을 4배(8000열)로 늘리면 **−1.25%p**(uni 0.9434 / bi 0.9309). **부호가 바뀐다.** → 'n-gram 이 도움이 되는가'는 예산을 고정하지 않으면 답이 없는 질문이었고, studylog 05 의 남은 질문은 여기서 닫는다(정정 기록 1).

**G3 — 분류와 오류 해석** · `reports/classify.json` · `figures/01_confusion_lr.png`

![혼동행렬 — LogisticRegression (카운트 + 행 정규화)](figures/01_confusion_lr.png)

![클래스별 지표 — LogisticRegression](figures/02_metrics_lr.png)

| 모델 | accuracy | macro F1 | train/test |
|---|---:|---:|---|
| LogisticRegression | **0.9088** | 0.9090 | 2894/724 |
| LinearSVC | 0.9033 | 0.9036 | 2894/724 |

혼동행렬(행=true): `[[165,3,12,4],[2,174,2,3],[10,3,166,7],[3,4,13,153]]` (합 724) → 상위 혼선 **talk.politics.guns→sci.space 13**, **comp.graphics→sci.space 12**, **sci.space→comp.graphics 10**. 클래스별 F1 은 sci.space **0.8760** 이 최저 — sci.space 가 세 클래스 모두로 새고(10+3+7), 세 클래스에서 sci.space 로 흘러 들어온다.

오분류 66건(724건 중 9.1%)의 원인 태그(중복 허용): 유어 공유 38 · 라벨 경계(두 클래스 대표 어휘를 각 2개 이상) 20 · 단일 유어 주도 15 · 드문 어휘 편중(어휘 밖 ≥50%) 14 · 단어 반복(max≥4회) 10 · 긴 문서(상위 10%) 2. 사례를 하나 벌면:

> `doc_id=50` true=sci.space → pred=comp.graphics. 이 문장을 graphics 로 민 단어와 기여도: `line` **0.3068**
(comp.graphics 문서의 9.1% · sci.space 문서의 3.8%), `d` 0.2076(13.2% vs 13.2% — 두 클래스에 똑같이 흔함),
`systems` 0.2026(6.9% vs 7.1%). sci.space 로 붙잡은 단어는 `notice · t · how` 로 더 작다.
어휘 밖 토큰 46.2% · 최대반복 1 · pred 대표어휘 2개 vs true 대표어휘 0개.
>
> 여기서 두 개가 한꺼번에 보인다. ① 모델은 **주제를 본 게 아니라 '어느 클래스가 그 명사를 더 자주 쓰나'를** 봤다 —
`line` 은 이 문장에서 delay line 이지만 학습에서는 graphics 쪽 line 이 2.4배 흔했으니 그쪽이 이긴다.
② 원문은 기타 이펙트 얘기(analog delay line and the Fuzz box)인데 라벨은 sci.space 다 — **20ng 의 라벨 노이즈 자체가
이 표의 일부**이고, acc 0.9088 은 그것을 포함해 재는 값이다.



**오분류 사례 7건 — 원인 분석(요구 §4-4 '5개 이상', BoW 한계와 연결)** · 값은 `reports/classify.json` 의 `오분류.사례` 그대로(기여 = 그 단어가 pred 점수를 true 점수보다 올린 양 · 포함율 = 그 클래스 문서 중 단어가 등장한 비율)

| doc_id · true→pred | pred 로 민 단어(기여 · pred%/true%) | true 로 붙잡은 단어 | 어휘 밖 토큰율 | 원인과 BoW 한계 |
|---|---|---|---:|---|
| 50 · sci.space→comp.graphics | `line`(0.3068·9.1/3.8), `d`(0.2076·13.2/13.2), `systems`(0.2026·6.9/7.1), `wouldn`(0.0981·1.0/2.4), `turn`(0.0609·2.4/1.6) | `notice`, `t`, `how` | 0.462 | `line` 은 원문에서 기타 이펙트의 delay line 인데 graphics 의 선(line)과 같은 열 하나다 — **다의어를 문맥 없이 센다**. 원문 자체도 space 글이 아니어서 라벨 노이즈가 겹친다. |
| 54 · comp.graphics→sci.space | `test`(0.4009·4.7/3.0), `one`(0.163·28.3/20.8), `anyway`(0.0461·2.6/3.4) | `with`, `told`, `check` | 0.375 | "I cannot **test** it" 의 test 가 sci.space(발사·시험) 쪽에서 더 흔해 이겼다. 정작 주제어 ImageMagick·Xserver·24bit 는 어휘 밖이라 0 이다 — **고유명사·숫자 토큰이 2000열 예산 밖**. |
| 137 · comp.graphics→rec.sport.baseball | `list`(0.3028·4.8/4.8), `post`(0.2194·6.5/8.4), `could`(0.1608·16.2/16.3), `someone`(0.1569·5.3/6.9), `three`(0.1284·6.9/5.0) | `please`, `d`, `thanks` | 0.267 | `three-D` 가 구두점 제거로 `three`+`d` 로 쪼개져 '3D 모델러'라는 뜻이 사라지고, `list·post·someone` 같은 **질문 상투어**가 결정을 냈다 — 전처리 규칙이 만든 오류. |
| 146 · comp.graphics→sci.space | `even`(0.4643·14.6/8.3), `built`(0.3939·4.6/3.1), `don`(0.0965·21.3/16.6), `t`(0.0692·39.7/31.4) | `with`, `think` | 0.625 | 68070·68010·MMU 등 핵심 토큰이 어휘 밖이라 남은 `even·built·don·t` 같은 기능성 단어가 결정했다 — **드문 어휘 편중**(OOV 비율이 절반을 넘음). |
| 159 · talk.politics.guns→rec.sport.baseball | `s`(0.1991·52.4/49.4), `anyone`(0.1953·10.5/11.6), `past`(0.168·4.2/2.3), `gets`(0.1422·4.7/2.5), `time`(0.141·19.4/20.1) | `expect`, `right`, `anything` | 0.269 | `past·gets`(baseball 쪽 포함율이 약 2배)가 guns 글을 baseball 로 밀었다. 반면 글의 유일한 고유 단서인 잡지명 *Time magazine* 은 소문자화로 일상어 `time` 열이 되어 두 클래스에 비슷하게 흔한(19.4/20.1) 무의미한 신호가 됐다 — **고유명사가 일상어와 합쳐지고**, 비꼬는 태도 같은 글의 성격은 BoW 에 아예 없다. |
| 222 · comp.graphics→talk.politics.guns | `people`(0.9462·29.9/6.7), `t`(0.2252·54.5/31.4), `would`(0.2128·37.9/28.3), `post`(0.1987·6.2/8.4) | `reading`, `figure`, `wouldn` | 0.273 | 농담 한 줄에서 `people` 하나가 기여 대부분을 차지했다(guns 문서에 훨씬 흔한 단어). **단일 단어가 결정을 뒤집는** BoW 의 전형 — 주제가 없는 글은 '어느 클래스가 그 단어를 자주 쓰나'로만 판정된다. |
| 241 · sci.space→comp.graphics | `images`(0.372·11.0/3.1), `interest`(0.2358·3.8/3.1), `paper`(0.2211·3.4/3.1), `reference`(0.146·2.6/2.1), `imaging`(0.1298·2.6/1.1) | `lunar`, `could`, `weather` | 0.333 | 기상위성이 월식을 **촬영(imaging)** 한 얘기라 `images·imaging` 이 graphics 쪽으로 밀었다. `lunar·weather` 가 sci.space 쪽으로 붙잡았지만 졌다 — **두 주제의 경계에 놓인 글**은 단어 합산만으로 가를 수 없다. |

공통 패턴: 7건 중 어느 것도 '모델이 주제를 오해'한 것이 아니다. **문맥(다의어)·고유명사·어휘 밖 토큰·단일 단어 지배** 네 가지가 반복되고, 넷 다 단어를 순서 없는 개수로만 보는 BoW 의 구조에서 나온다(§③ 개선 순서의 근거).

**보너스 1·2·3** · `reports/bonus.json` · `figures/04_bonus_index_bm25.png`

| TF 변형 | accuracy | macro F1 | top5 중복도(vs raw) |
|---|---:|---:|---:|
| raw | 0.9088 | 0.9090 | — |
| log(1+cnt) | **0.9102** | 0.9103 | 0.72 |
| double(0.5+0.5·cnt/max) | **0.5566** | 0.5016 | 0.36 |

- log 는 순위를 28% 바꾸고 분류는 +0.14%p 올린다(고빈어 과대평가를 눌러서). **double 은 붕괴**한다 — 문서 내 최대값으로 나눠버리면 '몇 번 했나'와 함께 '얼마나 드문 문서인가'의 정보가 사라진다(L2 정규화 후 신호가 얕아짐). 보너스를 얕본 실험이 아니라, TF 정규화가 순위를 **만드는** 인자라는 증거다.
- **BM25(k1=1.5, b=0.75) vs TF-IDF**: top5 교집합 **2/5**, 평균 순위이동 58.6. 문서 길이 CV = **3.363**(p10·p50·p90 = 16·52·215, 평균 127.3 · 최대 9,196)이라 길이 정규화 `b` 가 순위를 실제로 흔든다. studylog probe 의 '길이가 비슷해 b 영향이 작다(5/5 교집합)'는 **합성 코퍼스의 성질**이었다(정정 기록 2).
- **역색인 vs 전체 스캔**(min-of-5×200 반복): 512건 0.152ms→3,618건 1.862ms(전체 스캔) vs 0.035ms→0.076ms(역색인) — 문서수 7.07× 에 **12.24× / 2.15×**, 질의 1회 배율 4.31×→**24.49×** (배율은 런마다 ±10% 튄다. 그래서 증가배율 3개를 함께 적고 측정 규칙은 `bonus.json` 의 `반복` 열에 남긴다). 대신 AND 는 후보를 0~9건으로 줄여 TF-IDF top50 중 **43~50건을 통째로 놓친다**(OR 로 바꾸면 유실 0건, 후보 491건). "속도 27배 = 재현율 0.04배"의 교환이고, 실제 검색엔진이 OR + 점수화로 되돌리는 것이 이 표의 의미다.

**한국어 Plan B(요구 §4-1 부속)** · `reports/korean.json` · `figures/05_korean_planb.png`

형태소 분석기를 **실제로 시도해 확인했다**: JDK 11 은 있으나 `konlpy`·`kkma`·`soynlp`·`eunjeon` 모두 ImportError, `mecab` 바이너리 없음 → 미션이 허용한 공백+정규식(Plan B). 차이는 이렇다(NSMC 4,000건, 같은 caps·분할):

| 토크나이저 | 총토큰 | 어휘 수(min_df 적용 후) | 동일라벨 코사인 | 이기간 | 구분력 | accuracy | macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 공백+정규식(Plan B) | 31,851 | 1,747 | 0.0081 | 0.0037 | 0.0044 | 0.6937 | 0.6931 |
| + 어미 2글자 축약 | 30,968 | 1,633 | 0.0070 | 0.0049 | 0.0021 | **0.7362** | 0.7358 |
| 불용어 유지(대조) | 32,944 | 1,772 | 0.0092 | 0.0032 | 0.0060 | 0.7037 | 0.7032 |

**왜 달라지나(미션이 요구한 문장의 답)**: Plan B 는 `영화같다/영화같아요/영화네요/영화관객에게…` 처럼 어미만 다른 표면형을 서로 다른 열로 만든다. 앞 2글자로 묶어 세면 `영화*` 36종, `재미*` 34종, `감동*` 26종, `생각*` 20종 — 같은 의미가 30개 넘는 열에 쪼개지니 ① 어휘 수가 늘고 ② 각 열의 df 가 작아져 idf 가 커지고(희소 어휘 취급) ③ 같은 뜻의 문서가 다른 열을 봐서 코사인이 낮아진다. 어미 2글자를 잘라 쪼개기를 되돌리니 accuracy **+4.25%p**(0.6937→0.7362). 단 '구분력'(동일라벨−이기간) 은 0.0044→0.0021 로 **떨어졌다**: 축약은 같은 편 문서를 가까이 만들지만 반대편 문서도 같이 끌어온다. **정리하면 형태소 분석기의 이득은 '어휘 통합에 의한 신호 밀도'이고, 대가는 '미세한 대립의 손실'이다.**

## ③ 한계와 개선 방향

**BoW 의 한계(목표 §3-4)** — 이 실험에서 한계는 세 얼굴로 나타났다. ① **어순·역할**: `doc_id=50` 의 `line` 은 'delay line'(음향 배선)이었지만, 모델에게 graphics 의 렌더링 line 과 같은 열 하나다. BoW 는 "개가 사람을 물었다"와 "사람이 개를 물었다"를 **같은 벡터**로 본다(집합이 같으니 TF 도 같다). ② **반복·길이**: double-norm 붕괴(0.5566) 와 BM25 순위이동(top5 교집합 2/5) 은 '횟수와 길이를 어떻게 세는가'가 순위 그 자체라는 뜻이다. ③ **부정 범위**: `not` 을 살려도 BoW 는 "not good"과 "not bad" 를 같은 열들의 합으로 본다 — 그래서 이 레포는 `not` 을 불용어에서 뺐고, 그것만으로도 +0.27%p 가 생겼다. 개선 순서는 (a) 어휘 통합(형태소·표제어) → (b) 예산을 준 뒤 n-gram → (c) 문맥 임베딩(A6 의 영역. 이 오분류 목록이 그 도입 논거다).

**측정 자체의 한계** — (1) `max_df`+`max_features` 캡이 전처리보다 큰 변수여서, Ablation 의 수치는 '캡 아래에서의 상대 비교'다. 무제약 12,905열 비교는 밀 행렬 기준 374MB — 개발 샌드박스 메모리 초과(10-10 2GB 재검증에서는 적합)라 이번에는 안 돌렸고, 코퍼스 규모가 크면 scipy.sparse 로 다시 써야 한다(스캐폴드 관례상 미구현 확장으로 유지). (2) 역색인·전체스캔 ms 는 이 샌드박스 CPU 의 Python 루프 비용이 섞인 **상대값**이다. 평균 대신 min-of-5×200 반복으로 줄였지만 런간 ±10% 는 남는다 — 그래서 '몇 배 빠르다' 대신 **증가배율 3개**(문서수·전체스캔·역색인)를 함께 보고, 값은 `bonus.json` 에서만 가져온다. (3) BM25 는 후보 축소 없는 밀 구현(`O(쿼리어휘 × 전문서)`)이라 속도 비교의 상대가 되지 않는다. (4) 오분류 태그는 '어느 항이 결정적이었나'의 분류이지 **원인 그 자체의 증명**이 아니다. (5) NSMC 표본 4,000건은 감성 2클래스라 토크나이저 비교의 절대 수치는 이 도메인 한정이다.

**남은 절차** — ① 실데이터 'AI Hub 한국어 뉴스'(회원가입 필요) 로 §② 표 재현, ② 형태소 트랙이 있는 환경에서 `src/korean.py` 재실행(자동 활성화), ③ 외부 동료평가·Codyssey 공식 평가 확인 → `PROGRESS.md` 갱신.

## 추가 실험 — 비전 문헌 코퍼스에서 BoW 의 한계 다시 재기

> 본 결과(§①~③, 20 Newsgroups)는 바꾸지 않았다. 같은 구현을 비전·영상처리 문헌에 다시 써서, 20 Newsgroups 에서는 잘 드러나지 않던
> **동의어(같은 뜻, 다른 단어)**와 **다의어(같은 단어, 다른 뜻)**를 정량으로 쟀다.
> 가정·반증 조건·자료 출처·라이선스·측정 규칙은 기준 문서 [`docs/vision-extension.md`](docs/vision-extension.md)에 있다. 숫자는 `reports/vision.json`(`python src/vision.py`)에서 나온다.

**자료와 저작권.** arXiv 초록 3,097건(메타데이터 CC0 1.0 · *Thank you to arXiv for use of its open access interoperability.*)과
위키백과 ko 102건 · en 96건(CC BY-SA 4.0)을 썼다. **본문은 레포에 넣지 않았다**(`data/` 캐시만). 레포에는 ID·URL·revid·라이선스 목록(`reports/vision-sources.json`)만 있다.
교재·서적·논문 PDF 는 저작권 때문에 수집하지 않았고, 개념 용어를 확인하는 데만 참고했다(서지 정보는 기준 문서 §2).

**V1 동의어** — 같은 개념(edge·denoise·segmentation·matching·superres·calibration)을 다른 표현으로 물었을 때:

| 방법 | R-precision | 교차 재현율@R (질의 표현이 없는 같은 개념 논문) | P@10 |
|---|---:|---:|---:|
| TF-IDF | 0.483 | 0.3042 | 0.9731 |
| TF-IDF + PRF (Rocchio) | 0.6183 | **0.4835** | 0.9731 |
| LSA k=200 | 0.5175 | 0.3555 | 0.9538 |

- `canny`·`sobel`·`speckle` 처럼 한 단어로 된 표현은 TF-IDF 의 교차 재현율이 **0.0** 이다. 질의 단어가 없는 문서의 코사인은 수학적으로 0 이다.
- 같은 개념의 다른 표현끼리 상위 20건이 거의 겹치지 않는다(Jaccard 0.0365).
- 사전 없이 1차 결과의 동반 단어를 질의에 더하는 PRF 가 가장 많이 되돌렸다. `canny` 0.0 → 0.6235, `speckle` 0.0 → 0.6897. 상위 10건 정밀도는 그대로다.

![V1 동의어](figures/07_vision_synonym.png)

**V2 다의어** — `kernel` 한 열에 OS 커널 162 · 합성곱 필터 136 · 커널 방법 103 문서가 섞여 뜻 순도가 **0.3857** 이다. idf 도 하나다.
bigram 열은 뜻을 갈라낸다(`blur_kernel`·`os_kernel` 1.0, `reproducing_kernel` 0.96, 가중 평균 0.7538). 맨 단어 질의 `kernel` 은 top-20 중 stat.ML 이 14건이다.
다만 `linux kernel scheduler` 처럼 **질의에 문맥 단어가 있으면 bigram 의 이득이 거의 없었다**(뜻 정밀도 0.8 = 0.8). `convolution kernel size` 가 0.55 에 그친 원인은 오히려 `size`(stat.ML 의 sample size)였다.
분류에서는 다의어가 손해가 아니었다. `kernel` 포함 문서의 정확도 0.9186 > 미포함 0.867. **다의어는 짧은 질의의 문제다.**

![V2 다의어](figures/08_vision_polysemy.png)

**V3 분류**(5개 arXiv 분류, LR 8:2 · random_state 고정) — accuracy 0.8742 · macro F1 0.8855.
혼선은 eess.IV → cs.CV 34, cs.CV → eess.IV 23 으로 영상 두 분류 사이에 몰렸다. 교차 등재가 흔한 **라벨 경계**다.
다른 원인도 있다. MRI 복원 논문이 `agent`·`repair` 때문에 cs.SE 로 갔다(doc 638, 유행 어휘가 분야를 건넘). 주식 논문이 cs.OS 라벨을 달고 있었다(doc 1012, 라벨 오류).

**V4 한국어·교차언어**(위키백과) — 한국어 질의는 영어 문서에 **0/12**(전부 점수 0) 닿았다. 영어 질의는 한국어 문서에 **5/12** top-5 로 닿았다.
한국어 문서의 98.04% 가 "윤곽선 검출(edge detection)"처럼 원어를 병기하기 때문이다. 다리는 한 방향뿐이다.
`경계 검출` 은 '윤곽선 검출' 문서를 1위로 찾았지만, 동의어 처리 덕이 아니다. 공통 낱말 `검출` 덕이다(부분 공유).

**가정별 판정**: H1 동의어 실패 채택 · H2 PRF 채택 / LSA 부분 채택 · H3 열 단위 채택 / 검색 단위 보류 · H4 라벨 경계 채택 · H5 교차언어 단절 채택(비대칭).
반증된 것은 두 가지다. 한국어 동의 표기는 공유 낱말로 넘어갔고, 어미 1글자 축약은 전문 용어를 과잉 통합했다(`수학적 형태학` 1위 → 12위). 상세는 기준 문서 §5~6.

## 갭 표 (명세 요구 vs 현재)

| 요구 | 현재 | 부족분 | 계획 |
|---|---|---|---|
| §4-1 "한국어: 형태소 분석기 권장" | konlpy·kkma·soynlp·eunjeon 전부 ImportError, `mecab` 없음 → 허용된 Plan B + 차이 실측(+4.25%p / 구분력 −0.0023) | 형태소 3자 비교는 못 돌렸다 | 형태소 환경에서 재실행(자동 활성화) |
| §4-2 "NumPy 로 TF-IDF 행렬" | 밀 행렬(2000열까지). 무제약 12,905열 = 374MB — 불가능한 게 아니라 규모 문제(개발 환경 메모리 초과, 10-10 2GB 재검증에서 적합) | sparse 로 '내 구현'을 확장하지 않음 | A6·A5 의 행렬 연산과 합쳐 재작성 |
| §5 보너스 3 "역색인+복잡도" | 4개 규모·배율 4.31×→24.49×(증가 12.24× vs 2.15×)·AND 유실 43~50건까지 실측 | OR+점수화 하이브리드는 없음 | 실데이터 검색기에서 재사용 |
| 데이터셋 종류 | 20ng(4클래스) + NSMC | 원문이 예시로 든 AI Hub 한국어 뉴스는 회원가입 필요 | M 과정에서 재현 |
| 외부 동료평가·공식 평가 | 미확인 | 이 레포에서 알 수 없음 | 플랫폼 확인 후 `PROGRESS.md` |

## 정정 기록 (2026-10-06 · probe → 구현 · 2026-10-10 재검증)

`studylog/experiments/RESULTS.md` 의 기대값이 구현에서 뒤집힌 것들이다. 조용히 고치지 않고 남긴다. (8~14번은 2026-10-10 독립 재검증 — 산출물을 믿지 않고 원문·코드·reports 를 다시 대조한 결과 — 에서 발견한 것들이다.)

1. **"bigram 은 도움이 될 것(예상)" → 예산을 고정하면 −0.6%p, 예산을 늘리면 −1.25%p, 기본 설정에선 +0.28%p.** 세 값이 전부 나왔고, 부호는 설정에 종속된다. 즉 이 질문은 '특성 유형'이 아니라 '특성 예산'과 섞여 있었다. 04-plan 의 남은 질문을 이렇게 닫는다.
2. **"BM25 의 `b`(길이 정규화)는 효과가 작다(합성 5/5)" → 실데이터는 top5 교집합 2/5, 길이 CV 3.363.** 짧고 긴 게 섞인 코퍼스에서는 b 가 순위를 크게 흔든다. probe 의 결론은 코퍼스 성질이었다.
3. `max_features` 동률 처리를 `np.argsort(..., kind="stable")` 로 뒀더니 sklearn 과 **다른 2000개**가 골라져 오차가 `inf` 가 됐다. sklearn 은 기본 `argsort`(introsort)를 쓴다 → 되돌렸다. *검증 실패의 원인은 수식이 아니라 관례였다*(studylog Day 1 의 교훈이 여기서 재발).
4. **`not·no·nor` 가 불용어 목록에 **들어 있는 채로** 1번 결론을 냈었다** (의도와 반대로 목록 맨 끝에 붙여넣은 채로). 세 단어를 빼고 재실행하니 bigram 의 부호가 2000열에서 −0.6%p → **+0.28%p 로 뒤집혔고**, 1번·정정 1의 서술이 전부 바뀌었다. **문서 결론 하나가 리스트 오타에 걸려 있었다**는 게 이 미션에서 얻은 가장 비싼 교훈이고, 그래서 목록의 예외는 주석이 아니라 검사(`test_tokenizer_rules`)로 고정했다.
5. `the` 가 목록에서 빠져 있었다(추가 후 최고 acc 는 0.9088 로 사실상 그대로 — `max_df=0.85` 가 이미 잘라낸 단어라 '결과 없는 수정'이었다. 이유가 표에 없으면 수정도 증거도 없다).
6. **README 의 보너스·사례 숫자 6개가 지난 런의 파일에서 복사된 채 남아 있었다** — 0.170ms/2.245ms(→ 0.152/1.862), p50·p90 51·209(→ 52·215), log·double 의 macro F1 0.9101/0.5019(→ 0.9103/0.5016), 합성 오차 1.665e-16(→ 1.110e-16), 그리고 `doc_id=50` 의 pred 와 단어 목록(→ `comp.graphics` 의 `line/d/systems`). 사람이 재실행 뒤에 리포트를 고칠 때 **새 숫자만 보이고 바뀐 숫자는 안 보인다**. 그래서 `scripts/cross_check_readme.py` 를 만들어 [자체] 12로 박았다(전수 대조 + 핵심 26개는 키 경로로 대조 + 지어낸 숫자를 심어 self-test) · 안(A) '예시 출력' 은 코드블록이라 전수 대조가 스캔하지 못하므로 `search.json` 의 질의·상위 목록과 별도로 대조한다 — 터미널 출력이 사람이 손으로 옮겨 붙이는 마지막 영역이다. `검수:예외`(지난 런의 값이라 이 레포의 reports 에는 없다 — 그래서 오히려 검사가 잡아야 하는 것들이다).
7. 스캐폴드의 `tests/conftest.py` 는 `src/data_gen.py` 를 보면 자동으로 돌린다(A5 계열 관례). A4-1 의 생성기는 `src/corpus.py` 이고, bootstrap 은 `scripts/run_all.py` 가 담당한다(conftest 가 그 파일을 우선 실행한다).
8. **불용어 목록에 중복어가 하나 있었다** — `other` 가 2회 등재되어 "79단어"(토큰 개수)는 실제 셋 기준 **78단어**였다. 중복 제거 후 재검증(2026-10-10)에서 frozenset 이 불변임을 확인해 **모든 실험 수치는 그대로**다(바뀐 것 = `preprocess_samples.json` 의 `불용어_영어개수` 79→78). 문서의 "79단어" 표기(README·studylog 03·05·learning-map)를 78으로 교정.
9. **산출물 수 표기 교정** — `run_all` 이 실제로 만드는 JSON 은 **9종**(완료 메시지는 8개만 나열해 `preprocess_samples` 가 빠졌다 → 메시지도 고침)이고, `reports/` 전체는 **11개(10 JSON + `analysis.md` 1)**다. README "reports/*.json 8종" → "9종"·"reports/ 9종" → "11종", 추적표 §4-1 판정 "[원문] 8건" → "7건"(4-1 런타임 검사 실제 개수: 4-1a×2·4-1b·4-1c·4-1d·4-1e·참고3)으로 교정. 같은 오류가 taskmap PROGRESS 의 "reports 9종" 셀에도 있어 11종으로 교정.
10. **§4-1 "불용어/동의어 처리 기준" 중 동의어 기준이 한 줄도 없었다** — 원문이 요구한 '근거 서술' 의 절반에 대응 문장이 없던 것이다. §전처리 설계 근거에 "표면형 유지(사전·줄임·lemma 통합 없음)" 기준 + 근거 2가지 + 한국어 어미 축약(+4.25%p/구분력 −0.0023) 정량 근거를 추가.
11. **"무제약 12,905열 OOM" 은 환경 의존적 사실이었다** — 2026-10-10 재검증(2GB)에서 dense 3,618×12,905(≈374MB) 는 정상 생성됨. "OOM·불가능" 절대표기 3곳(`tfidf.py` docstring·갭 표·§③ 한계 (1))을 "개발 샌드박스 메모리 초과, 2GB 재검증 머신에서는 적합 — 규모 문제" 로 교정.
12. **안(B) 예시 주석의 스니펫이 커밋된 리포트와 달랐다** — README 주석은 앞 `…` 이 빠진 절단본(`…present itself wh`)이었고, `search.json` 3번째 질의의 실제 값은 `…present itself while re` 다. `search.json` 의 값과 바이트 단위로 동일하게 교정.
13. **정정 기록 4 의 첫 문장이 사실과 반대로 적혀 있었다** — "제거한 채로 결론"이 아니라 1차 결론 시 세 단어는 **목록 안에 있었다**(RESULTS·studylog 03/05 기록과 대조해 교정). 정정 항목도 사람 글이라 같은 오류가 생긴다는 증거다.
14. **`preprocess.py` 의 목록 주석이 자기모순이었다** — "넣되 … / 제외했다" 가 4행에 걸쳐 뒤섞여 실제 상태를 읽을 수 없었다. "의도적 미등재 + 검사로 고정" 으로 한 서술로 재작성.

## 요구 ↔ 산출물 ↔ 게이트

| 원문 조항 | 구현·증거 | 판정 |
|---|---|---|
| §4-1 데이터 ≥500·정제·토큰화·불용어 정의·**근거 서술** | `src/corpus.py`·`src/preprocess.py`(78단어)·`reports/preprocess_samples.json`·README §전처리 설계 근거 | [원문] 7건 · **G2** 6변형 |
| §4-2 NumPy TF-IDF + **1e-6 검증** + 설정 명시 | `src/tfidf.py`(`idf_vector` 분리)·`reports/verify.json`·README §검증 설정 | **G1** 5.551e-16 · 대조군 3종 |
| §4-3 쿼리 벡터·코사인 직접·상위5(점수/ID/스니펫) | `src/search.py`(`X @ q`)·`reports/search.json`·`figures/06_query_scores.png` | 코사인 2.220e-16 ≤1e-10 |
| §4-4 LR/SVC·8:2·rs 고정·acc/F1·**혼동행렬 시각화**·오분류 ≥5·BoW 연결 | `src/classify.py`·`reports/classify.json`·`figures/01_confusion_*.png` | **G3** 66건·6유형 |
| §3 목표 5문장 설명 | README ①·③ · `reports/analysis.md` §0 대응표 | [원문] 목표1~5 |
| §5 보너스 1·2·3 | `src/index.py`·`reports/bonus.json`·`figures/04_bonus_index_bm25.png` | TF 3종·BM25·역색인 |
| §2 결과물 1~4(안A·안B 포함) | `main.py` CLI·`Searcher.search`·README 3단 구성 | [원문] 2-1~2-4 |


## 평가 항목 대조 후 개선 (2026-10-11)

구현 보완과 재실행 결과는 [개선 기록](docs/evaluation-improvements.md)에 정리한다. 과제 문항별 답변과 검증 범위를 함께 표시하며, 관측 한계를 성공 수치로 바꾸지 않는다.

## 2026-10-11 원문 재검증

[독립 재검증 기록](docs/independent-reverification.md). 그 시점에 남아 있던 차이는 이후 재검증([15-current-platform-verification](docs/15-current-platform-verification.md))에서 차단 오류 없음으로 정리했고, 2026-12-08 제출 전 점검에서 `pytest` 32 passed · 자가채점 [원문] 47/47 · `cross_check_readme` PASS 를 다시 확인했다.
