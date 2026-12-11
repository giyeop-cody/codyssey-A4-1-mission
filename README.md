# 원하는 내용이 들어있는 문서를 똑똑하게 찾아주는 검색기 만들기 (TF-IDF 직접 구현)

AI/SW 심화 · 자연어 처리(NLP) 미션 A4-1 제출물. 토큰화, TF-IDF, 코사인 유사도를 NumPy 로 직접 구현하고, scikit-learn `TfidfVectorizer` 와 1e-6 이내로 같은지 검증했다. 그 위에 문서 검색(상위 5건)과 분류(LogisticRegression · LinearSVC)를 만들었다. 데이터는 20 Newsgroups 4개 카테고리 3,618문서다. 미션의 질문은 "단어의 출현 빈도만으로 문서의 의미를 파악할 수 있는가?"이고, 그 답을 숫자로 냈다.

**한 줄 결론.** 주제마다 쓰는 단어가 다르면 빈도만으로 충분하다. 직접 구현한 TF-IDF 는 sklearn 과 최대 4.441e-16 차이로 같고, 분류 accuracy 는 0.9088 이다(어휘·idf 는 학습 분할로만 맞췄다). 하지만 **같은 뜻을 다른 단어로 쓰면 만나지 못한다.** 비전 논문 코퍼스에서 `canny` 로 검색하면, 그 단어를 쓰지 않은 같은 개념(edge detection) 논문의 교차 재현율이 0.0 이었다. 이것이 BoW 의 한계다.

- **검증.** 내 토크나이저를 sklearn 에 그대로 넣고 3가지 설정을 비교했다. 최대절대오차는 4.441e-16 / 1.665e-16 / 0.000e+00 이다. 검사가 진짜로 틀린 것을 잡는지도 확인했다. 일부러 어휘 순서를 바꾸거나 idf 의 `+1` 을 빼면 검사가 실패한다.
- **분류와 오분류.** LR accuracy 0.9088 · macro F1 0.9091. 테스트 문서는 TF-IDF 의 어휘·idf 를 정하는 데도 쓰지 않았다(정정 기록 17). 오분류 66건의 원인을 가중치 분해로 단어 단위까지 쪼갰다. 7건은 사례별로 BoW 한계와 연결했다(5.2절).
- **전처리 근거.** 전처리 규칙 6가지를 바꿔 가며 같은 조건에서 비교했다(Ablation). 기본 전처리가 가장 높았고(0.9088), 아무것도 지우지 않으면(lower 만) 0.8826 으로 가장 낮았다. 불용어는 공개 목록(NLTK)에 묶은 규칙으로 정했다.
- **추가 실험 (6절).** 같은 구현을 비전 논문 초록 3,097건과 위키백과 ko/en 문서에 다시 썼다. 동의어·다의어·교차언어 한계를 쟀고, 의사 연관 피드백(PRF)이 교차 재현율을 0.3053 → 0.4829 로 되돌렸다. 정답을 정한 개념 사전도 따로 판정해 감사했다(사전 정답 정밀도 0.82).
- **이 README 의 숫자는 모두 `reports/*.json` 에서 나온다.** 그 파일은 `scripts/run_all.py`(본 실험)와 `src/vision.py`(추가 실험)가 만든다. `scripts/cross_check_readme.py` 가 숫자를 전수 대조한다. 손으로 채운 숫자는 없다.

![혼동행렬 — LogisticRegression (카운트 + 행 정규화)](figures/01_confusion_lr.png)

---

## 목차
0. [미션과 제출물 한눈에](#미션과-제출물-한눈에)
1. [실행 방법](#1-실행-방법) — [빠른 실행 (복붙)](#빠른-실행-복붙) · [처음부터 전체 재현 (복붙)](#처음부터-전체-재현-복붙)
2. [레포 구조](#2-레포-구조)
3. [파이프라인](#3-파이프라인)
4. [가정 → 검증 → 기법 → 구현 위치](#4-가정--검증--기법--구현-위치)
5. [분석 리포트 (미션 3단 구성)](#5-분석-리포트-미션-3단-구성)
   - 5.1 ① 구현 요약 · 5.2 ② 검증·실험 결과 · 5.3 ③ 한계와 개선 방향
6. [추가 실험: 비전 문헌 코퍼스](#6-추가-실험-비전-문헌-코퍼스)
7. [요구사항 대조표](#7-요구사항-대조표)
8. [한계와 정직한 메모](#8-한계와-정직한-메모)
9. [가설 검증과 수정 (정정 기록)](#9-가설-검증과-수정-정정-기록)

---

## 미션과 제출물 한눈에

**발표용 HTML:** [프레젠테이션 HTML 소스](presentation/index.html) — 미션 설명, TF-IDF 변환·분류 학습·검색 결과의 단계별 시각화, 파이프라인과 레포 구조 블록도를 담았다. 인터랙션은 현재 Arena 미리보기에서 확인할 수 있다.

**미션 내용.** 단어의 출현 빈도만으로 문서의 의미를 찾을 수 있는지 확인한다. 텍스트를 정제·토큰화하고, NumPy로 TF-IDF와 코사인 유사도를 직접 구현한 뒤, scikit-learn과 수치로 대조한다. 검색과 분류를 만들고 오분류 사례를 분석해 Bag of Words가 놓치는 어순·문맥·동의어·다의어의 한계를 설명한다.

**제출물 내용.** `main.py`는 검색·분류·검증을 실행하는 CLI이고, `src/`는 전처리·TF-IDF·검색·분류 구현이다. `reports/analysis.md`와 `reports/*.json`은 결과와 숫자의 출처, `figures/`는 실험 시각화, `tests/`는 구현 동치성과 게이트·회귀 검증을 제공한다. 즉, 제출물은 **실행 코드 + 재현 가능한 증거 + 결과 해석**으로 구성된다.

---

## 1. 실행 방법

Python 3.13 에서 확인했다. 의존성은 numpy · scikit-learn · matplotlib · pytest 뿐이다. TF-IDF 와 코사인은 NumPy 로 직접 계산하고, scikit-learn 은 비교 기준(oracle)과 분류 모델에만 쓴다.

**모든 실행은 레포 안의 가상환경 `.venv` 에서 한다.** 아래 명령은 `./.venv/bin/pip`·`./.venv/bin/python` 처럼 **경로로 직접** 부른다(활성화하지 않아도 되고, 시스템 Python 과 섞이지 않는다). `.venv/` 와 `data/` 는 `.gitignore` 에 있어 커밋되지 않는다.

### 빠른 실행 (복붙)

레포 루트에서 블록째 붙여 넣는다. 가상환경 생성 → 설치 → 데이터 받기(처음 한 번, 네트워크 필요) → 검색 1회 → 커밋된 산출물 검증 순서다.

```bash
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt
./.venv/bin/python scripts/fetch_data.py
./.venv/bin/python main.py --query "rocket launch to the international space station" --topk 5
MISSION_STRICT=1 ./.venv/bin/python -m pytest -q
```

정상이면 검색 1위가 `doc_id=1137 label=sci.space`(아래 예시 출력과 같다)이고, 마지막 줄이 `36 passed` 다. `fetch_data.py` 는 `reports/fetch_data.json` 의 캐시 경로를 내 컴퓨터 경로로 바꿔 쓰므로 `git status` 에 그 파일이 보이는 것은 정상이다.

### 처음부터 전체 재현 (복붙)

본 실험의 모든 숫자를 내 컴퓨터에서 다시 만든다(약 1분). 추가 실험(6절)은 수집에 10분쯤 걸려 아래 '실험 재현'에 따로 둔다. 결과 파일을 덮어쓰므로 **마지막에 차이를 보고 커밋된 스냅샷으로 되돌린다.**

```bash
./.venv/bin/python scripts/run_all.py                 # reports/*.json · figures/*.png · analysis.md 다시 생성 (게이트 계산 포함)
git --no-pager diff --stat -- reports figures         # 무엇이 바뀌었나
git --no-pager diff -- reports/classify.json reports/search.json  # 분류·검색 결과 차이(같은 버전이면 비어 있다)
git checkout -- reports figures                       # 커밋된 스냅샷으로 되돌리기
./.venv/bin/python scripts/check_requirements.py      # [원문] 47/47 · [자체] 12/12
./.venv/bin/python scripts/cross_check_readme.py      # README 숫자 ↔ reports 전수 대조 → PASS
```

같은 환경에서 재실행하면 `metrics.json`·`bonus.json`·`analysis.md`·`fetch_data.json` 과 보너스 시간 그림(`04_bonus_index_bm25.png`)만 바뀐다(소요초·ms·배율·캐시 경로). 분류·검색·동치·Ablation 결과는 그대로다. 라이브러리 버전이 다르면 `verify.json` 의 1e-16 수준 오차와 버전 표기도 달라질 수 있다. 되돌리기 **전에** `check_requirements.py` 나 `pytest` 를 돌리면 README 숫자 대조 1건이 실패하는데, 시간 숫자가 바뀌었다는 뜻이라 정상이다(아래 '실험 재현' 참고).

Windows 는 `python -m venv .venv` 로 만들고, 이 문서의 `./.venv/bin/python`·`./.venv/bin/pip` 을 `.venv\Scripts\python`·`.venv\Scripts\pip` 으로 바꿔 쓴다. 활성화(`source .venv/bin/activate`)한 뒤 `python ...` 으로 실행해도 같다.

데이터(20 Newsgroups · NSMC)는 레포에 넣지 않았다. 처음 한 번 받아 `data/` 에 캐시한다. 없으면 `run_all.py` 가 자동으로 받고, 네트워크가 없으면 합성 코퍼스로 대체한 뒤 그 사실을 `reports/metrics.json` 에 남긴다.

```bash
./.venv/bin/python scripts/fetch_data.py
```

### 안(A) CLI — `python main.py --query "..." --topk 5`

```bash
./.venv/bin/python main.py --query "rocket launch to the international space station" --topk 5
```

예시 출력(2026-12-08, 이 환경의 실제 stdout):

```text
$ python main.py --query "rocket launch to the international space station" --topk 5
[index] 20ng · 3618문서 · 어휘 2000열 (min_df=3, max_df=0.85, max_features=2000)

질의: 'rocket launch to the international space station'
  [1] score=0.3651  doc_id=1137  label=sci.space
      commercial space news/space technology investor number 22 this is number twenty-two in an irregular series on commercial space activities. t
  [2] score=0.3621  doc_id=3523  label=sci.space
      : >the single launch core station concept. a shuttle external tank and solid : >rocket boosters would be used to launch the station into orb
  [3] score=0.3388  doc_id=2503  label=sci.space
      a brief political/cultural item. radio station wgms in washington is a classical music station with a large audience among high officials (e
  [4] score=0.3135  doc_id=2988  label=sci.space
      …ver. many of the topics recently discussed on sci.space are covered in this. gibbons outlines space station redesign guidance dr. john h. g
  [5] score=0.3078  doc_id=893   label=sci.space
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
# 1번째 = (0.4833, 3527, "yes. there are many methods of rendering, raytracing is one of them. you didn't say what you mean by …")
# len == topk · 내림차순 · (score, doc_id, text_snippet) — 점수·doc_id 는 reports/search.json 3번째 질의와 같다(리포트의 스니펫은 96자로 잘라 저장)
```

형식(3-tuple·topk·내림차순)은 `tests/test_vs_sklearn.py::test_search_signature` 가 검사한다.

### 실험 재현

```bash
./.venv/bin/python scripts/run_all.py              # 본 실험 전체: reports/*.json 9종 · figures 8장 · analysis.md (실측 64.1s)
```

```bash
./.venv/bin/python scripts/record_gates.py         # reports/gates.json — 게이트 G1·G2·G3 판정을 계산한다(사람이 선언하지 않음)
```

```bash
./.venv/bin/python scripts/check_requirements.py   # 원문 조항 자가채점 [원문] 47 · [자체] 12 (미달 시 exit 1)
```

```bash
./.venv/bin/python scripts/cross_check_readme.py   # README 숫자 전수 대조 + 안(A) 예시 출력 대조
```

```bash
./.venv/bin/python -m pytest -q                    # 커밋된 산출물 검증 (36 passed)
```

```bash
MISSION_STRICT=1 ./.venv/bin/python -m pytest -q   # 제출 직전: skip 도 실패로 본다 (36 passed · skip 0)
```

추가 실험(6절)은 네트워크로 arXiv·위키백과를 받는다(약 10분, 위키백과가 요청 속도를 제한한다).

```bash
./.venv/bin/python scripts/fetch_vision.py
```

```bash
./.venv/bin/python src/vision.py                   # reports/vision.json · figures 07·08·vision_lr (약 30초)
```

`run_all.py` 를 **다시 돌리면** 소요초·ms·배율이 바뀐다. 그러면 `cross_check_readme.py` 가 실패하는 것이 정상이다. 리포트는 '그 런의 스냅샷'이므로 README 를 새 런에 맞춰 다시 쓴다(숫자만 손으로 맞추지 않는다).

---

## 2. 레포 구조

```
main.py                       안(A) CLI: --query/--topk · --json · --classify · --verify · --corpus synthetic
src/
  _common.py                  경로, SEED(유일한 시드 리터럴), 미션 최소치 상수(500문서·1e-6·top5·오분류 5건)
  corpus.py                   20 Newsgroups / NSMC / 합성 코퍼스 로드, 정제(헤더·인용 제거, 60자 미만 제거), 캐시
  preprocess.py               전처리 파이프라인 tokenize() · PreprocConfig(전략을 값으로) · 불용어 131개(NLTK 목록 − 부정어)
  tfidf.py                    TF-IDF 직접 구현(어휘 선정 · count · idf · tf 변형 · L2) + sklearn 대조 parity()
  search.py                   코사인 검색 Searcher.search() → (score, doc_id, snippet) · 스니펫
  classify.py                 LR/LinearSVC 8:2 · 지표 · 혼동행렬 그림 · 오분류 가중치 분해 analyze_errors()
  ablation.py                 전처리 6변형 비교(같은 분할·같은 특성 예산)
  index.py                    보너스: TF 변형 3종 · BM25 · 역색인(AND/OR) 시간 비교
  korean.py                   한국어: 형태소 분석기 실제 시도 + 공백 토큰화(Plan B) 대조
  vision.py                   (추가 실험) 비전 코퍼스 V1 동의어 · V2 다의어 · V3 분류 · V4 교차언어
  vision_lexicon.py           (추가 실험) 개념 사전 6개 · 다의어 정의
  vision_judgments.py         (추가 실험) 개념 사전 감사용 관련성 판정(Claude 1차 판정 · 작성자 검수)
scripts/
  run_all.py                  본 실험 전체 재현 → reports/ · figures/ · analysis.md
  record_gates.py             게이트 G1~G3 판정 계산
  check_requirements.py       미션 원문 조항 자가채점 [원문] 47 · [자체] 12
  cross_check_readme.py       README 숫자 ↔ reports/*.json 전수 대조
  fetch_data.py               20ng · NSMC 캐시
  fetch_vision.py             (추가 실험) arXiv · 위키백과 수집, 출처 목록(ID·URL·라이선스)만 레포에 남김
tests/                        sklearn 동치 · 게이트 · 레포 형태 · 자가채점 · 추가 실험 (36개)
reports/                      모든 숫자의 출처(JSON) + analysis.md(전체 표)
figures/                      혼동행렬 · 지표 · Ablation · 보너스 · 한국어 · 검색 점수 · 추가 실험 그림
docs/
  vision-extension.md         (추가 실험) 기준 문서: 가정 · 자료와 저작권 · 측정 규칙 · 결과 · 판정
```

---

## 3. 파이프라인

검색과 분류는 **같은 `TfidfModel` 구현**(같은 전처리·같은 어휘 규칙)을 쓴다. 질의는 문서를 학습할 때 고정한 어휘와 idf 로 변환한다. 검색 색인은 컬렉션 전체로 맞추고, 분류는 **학습 분할로만** 어휘·idf 를 맞춘 뒤 테스트 문서를 `transform` 한다(테스트 문서의 단어 분포가 특성에 새지 않게). 단계마다 "통과했다고 말할 수 있는 조건"을 검사로 고정했다.

| 단계 | 기법 | 구현 위치 | 통과 조건 (검사) |
|---|---|---|---|
| 데이터 | 20 Newsgroups 4카테고리 `subset='all'`, 헤더·꼬리말·인용 제거, 60자 미만(결측성) 제거 | `corpus.load_20ng` | 문서 ≥ 500, 카테고리 ≥ 2 (`check_requirements.py`) |
| 전처리 | 소문자 → 구두점 제거 → 정규식 토큰화 → 불용어 131개 제거 → (선택) bigram | `preprocess.tokenize`, `PreprocConfig` | `not·no·nor` 가 살아 있다 (`test_tokenizer_rules`) |
| TF-IDF | 어휘 선정(sklearn 규칙 재현) → 카운트 → idf → tf(raw/log/double) → 행 L2 정규화 | `tfidf.vocab_terms` · `count_matrix` · `idf_vector` · `TfidfModel` | **G1**: sklearn 대비 ≤ 1e-6, 3설정, 대조군은 실패해야 함 (`tfidf.parity`) |
| 검색 | 질의 `transform` → 코사인 = 내적 / (노름 × 노름) → 상위 5건 + 질의어 중심 스니펫 | `search.cosine` · `Searcher.search` · `make_snippet` | 코사인 오차 ≤ 1e-10, 반환 형식 3-tuple·topk·내림차순 (`test_search_signature`) |
| 분류 | 학습 분할로만 TF-IDF fit → LogisticRegression(기본선) · LinearSVC, 8:2 stratify, `random_state=SEED` | `classify.fit_on_train` · `train_eval` | 혼동행렬 합 = 테스트 수 · 어휘가 학습 분할만으로 정해짐 (`test_tfidf_fit_on_train_only`) |
| 오분류 분석 | 결정함수 가중치 분해 `(W[pred] − W[true]) × x` → 단어 기여도 + 클래스별 문서 포함율 → 원인 태그 | `classify.analyze_errors` | **G3**: 오분류 ≥ 5건, 원인 태그 |
| 전처리 근거 | 같은 분할·같은 특성 예산에서 전처리만 바꾼 6변형 | `ablation.table` | **G2**: 변형 간 차이가 있어야 함(쉬운 코퍼스면 실패로 판정) |
| 보너스 | TF 변형 3종 · BM25(k1=1.5, b=0.75) · 역색인 AND/OR | `index.tf_variant_table` · `BM25` · `InvertedIndex` | 원문 §5 항목 존재 (`check_requirements.py`) |
| 리포트 | 숫자는 JSON 에서만 · README 전수 대조 | `cross_check_readme.py` · `record_gates.py` | 출처 없는 숫자 0건 |

---

## 4. 가정 → 검증 → 기법 → 구현 위치

이 과제를 풀며 세운 **가정**, 그 가정을 **검증한 방법**, 그래서 고른 **기법**, 그 기법을 **구현한 코드 위치**를 요구사항별로 정리한다.
원칙은 하나였다. **"통과만 하는 검사는 증명이 아니다."** 그래서 검증마다 일부러 틀린 버전(대조군)을 함께 돌리고, 그때 검사가 실패하는 것까지 확인했다.

| # | 요구 | 가정 | 검증 방법 | 판정 | 기법 | 구현 위치 |
|---|---|---|---|---|---|---|
| A1 | §4-1 전처리 | 전처리는 '어떤 정보를 버릴지'의 결정이다. 순서와 규칙마다 효과가 숫자로 드러난다 | 같은 분할·같은 특성 예산에서 전처리만 바꾼 6변형 비교(**G2**) | 채택. 구두점 제거(+2.07%p)가 불용어 제거(+0.55%p)보다 크다 | 정규식 토큰화 · 공개 목록(NLTK)에 묶은 불용어 131개 · 전략을 값으로 묶은 설정 객체 | `src/preprocess.py` `tokenize`, `PreprocConfig`, `EN_STOP` · `src/ablation.py` `table` |
| A2 | §4-1 불용어 기준 | 불용어는 손으로 고르면 빈칸이 생긴다. 검증 가능한 공개 목록에 규칙을 묶고, `not·no·nor` 같은 부정 표지만 뺀다 | 손 목록(78어)과 규칙 목록(131어)으로 전부 재실행 + 규칙을 테스트로 고정 | 채택. 손 목록에는 `with·between` 이 빠져 있었고, 바꾸자 bigram 결론의 부호가 다시 바뀌었다(9절 16) | NLTK 목록 − 부정 표지 + also | `preprocess.EN_STOP` · `tests/test_vs_sklearn.py::test_tokenizer_rules` |
| A3 | §4-1 동의어 기준 | 동의어 사전은 코퍼스 의존적이라 재현 변수가 된다. 표면형을 그대로 둔다 | 한국어 어미 축약(가장 가까운 통합 실험)으로 통합의 득실을 잰다 | 채택(득실 양면). 6절 추가 실험에서 표면형 유지의 대가를 쟀다 | 표면형 유지(사전·lemma 없음) | `src/korean.py` `metrics_for` · `src/vision.py` |
| A4 | §4-2 TF-IDF | 오차는 수식보다 **관례**(어휘 정렬·idf 의 `+1`·빈도 동률 처리)에서 생긴다. 토크나이저가 다르면 비교가 성립하지 않는다 | 내 `tokenize` 를 sklearn 에 `analyzer` 로 주입, 3설정 비교 + 대조군 3종(**G1**) | 채택. 동률을 stable sort 로 고르면 실제로 어휘가 달라졌다 | sklearn `text.py` 의 어휘 선정 규칙 재현 · NumPy 행렬 연산 | `src/tfidf.py` `vocab_terms`, `count_matrix`, `idf_vector`, `TfidfModel._tf`·`_tfidf`, `parity` · `tests/test_vs_sklearn.py` |
| A5 | §4-3 검색 | 질의는 학습 때 고정한 어휘·idf 로 변환해야 하고, 어휘 밖 질의는 NaN 이 아니라 0 이어야 한다 | sklearn 코사인과 대조 · 0 벡터·`norm=None` 경계 테스트 · 반환 형식 테스트 | 채택. 코사인 오차 1.110e-16 | 코사인 = 내적 / 노름 곱(0 노름 보호) · 질의어 중심 스니펫 | `src/search.py` `cosine`, `Searcher.hits`·`search`, `make_snippet` · `main.py` |
| A6 | §4-4 분류·오분류 | 오분류 원인은 감이 아니라 모델 가중치에서 증명할 수 있다 | 단어별 기여도 `(W[pred] − W[true]) × x` + 그 단어의 클래스별 문서 포함율(**G3**). TF-IDF 는 학습 분할로만 fit | 채택. 66건 중 '두 클래스에 흔한 단어'가 30건 | LR/LinearSVC · 가중치 분해 · 원인 태그 6종 | `src/classify.py` `fit_on_train`, `train_eval`, `analyze_errors`, `plot` |
| A7 | §4-1 한국어 | 형태소 분석기 없이 공백으로 자르면 같은 뜻이 여러 열로 쪼개져 성능이 떨어진다 | 형태소 분석기를 실제로 설치·실행해 보고, 안 되면 공백 / 어미 축약 / 불용어 유지 3종 비교 | 채택. 어미 2글자 축약으로 accuracy +4.25%p | 공백+정규식(Plan B) · 어미 축약 | `src/korean.py` `morph_probe`, `metrics_for` |
| A8 | §5 보너스 | (probe 단계) BM25 의 길이 정규화 `b` 는 효과가 작다 | 실데이터 문서 길이 분포(CV)와 top5 교집합 측정 | **반증**. 실데이터는 CV 3.441, top5 교집합 질의 평균 1.4/5 | BM25 · TF 변형 3종 · 역색인 | `src/index.py` `BM25`, `b_effect`, `tf_variant_table`, `InvertedIndex` |
| A9 | 리포트 | 사람이 옮겨 적은 숫자는 재실행 뒤 낡는다 | README 숫자를 리포트 JSON 으로 전수 재구성 + 일부러 숫자를 바꾼 README 가 실패하는지 확인 | 채택. 실제로 지난 런 숫자 6개를 잡았다(9절) | 숫자 출처 대조 · 게이트 계산 | `scripts/cross_check_readme.py` · `scripts/record_gates.py` · `scripts/check_requirements.py` |

### 4.1 A1·A2 전처리 — 순서가 곧 설계다

- **가정.** 구두점을 언제 지우느냐에 따라 토큰이 달라진다. 구두점을 남기면 `don't` 가 한 토큰으로 살고, 지우면 `don` + `t` 로 갈라진다. 이 차이는 성능 차이로 드러날 것이다.
- **검증.** `ablation.table` 이 같은 8:2 분할, 같은 특성 예산(2000열)에서 `PreprocConfig` 하나만 바꿔 6변형을 돌린다. 쉬운 합성 코퍼스에서는 전 칸이 1.0000 이 되므로, 그런 표는 '무의미'로 판정한다(G2).
- **기법.** `tokenize(text, cfg)` 는 `lower → PUNCT_EN 치환 → TOKEN_EN 정규식 추출 → 불용어 제거 → (ngram≥2) 인접 bigram` 순서다. bigram 은 불용어 제거 **뒤에** 붙인다. 앞에 붙이면 `of_the` 같은 쌍이 살아남는다.
- **코드.** `src/preprocess.py` 의 `PreprocConfig` 는 frozen dataclass 다. 전처리 전략이 하나의 값이라 Ablation 이 이 객체만 바꾼다. `EN_STOP` 은 NLTK english 목록에서 부정 표지(`not·no·nor`·`t`·`don` …)를 빼고 `also` 를 더한 131단어다. 규칙이 주석 첫 줄에 있고, `test_tokenizer_rules` 가 `not` 은 살고 `with` 는 지워지는지 검사한다.
- **결과.** 기본 **0.9088**(최고) · 불용어 유지 0.9033 · 구두점 유지 0.8881 · lower 만 **0.8826**(최저) · bigram 0.9061. 상세는 5.2절 G2.

### 4.2 A4 TF-IDF — 오차는 관례에서 생긴다

- **가정.** 수식 자체는 교과서대로 쓰면 맞는다. 틀어지는 곳은 sklearn 의 관례다. 어휘를 사전순으로 정렬하는지, `smooth_idf=False` 여도 idf 끝에 `+1` 을 더하는지, `max_features` 에서 빈도가 같은 단어를 어떻게 고르는지가 그렇다.
- **검증.** `tfidf.parity` 가 내 토크나이저를 sklearn 에 `analyzer` 로 넘긴다. 토큰을 똑같이 맞춘 뒤 행렬 전체의 최대절대오차를 잰다. 같은 데이터로 대조군도 돌린다. 어휘를 등장순으로 두거나 idf 의 `+1` 을 빼면 오차가 커져야 한다.
- **기법(수식).**
  - `idf = log((n + 1) / (df + 1)) + 1` (smooth_idf=True). smooth 를 끄면 `log(n / df) + 1` 이다.
  - `tf` 는 raw count 다. `sublinear_tf` 면 0 이 아닌 칸만 `1 + log(cnt)` 로 바꾼다.
  - `x = tf × idf` 를 계산한 뒤 행마다 L2 정규화(`x / ‖x‖`)한다.
- **코드.** `src/tfidf.py`
  - `vocab_terms` 가 df·tf 를 dict 로 세고 sklearn 의 선정 규칙을 재현한다. `max_features` 가 있으면 정렬한 뒤 자른다. 동률은 `np.argsort` 기본값으로 처리한다.
  - `count_matrix` 는 최종 어휘에 대해서만 밀집 행렬을 만든다.
  - `idf_vector`, `TfidfModel._tf`, `_tfidf` 가 수식을 그대로 옮긴다.
  - `transform` 은 학습 때 고정한 어휘와 idf 를 재사용한다. 그래서 질의 벡터의 열이 문서 행렬의 열과 맞는다.
- **결과.** 4.441e-16 / 1.665e-16 / 0.000e+00 (3설정). 대조군은 0.982, 1.485e-01 로 실패한다.

### 4.3 A5 검색 — 코사인은 내적과 정규화다

- **가정.** 문서와 질의를 같은 공간(같은 어휘·idf)에 두면 코사인 = `q·d / (‖q‖‖d‖)` 로 관련 문서가 위로 온다. 공유 단어가 없으면 점수는 정확히 0 이다.
- **검증.** `test_cosine_direct_matches_sklearn_pairwise` 가 sklearn `cosine_similarity` 와 대조한다. `test_query_parity_with_sklearn_transform` 은 질의 벡터를, `test_search_signature` 는 반환 형식(3-tuple, topk, 내림차순)을 검사한다.
- **기법.** `X @ q` 를 행 노름과 질의 노름으로 나눈다. 노름이 0 이면 0 을 돌려준다. 스니펫은 질의어가 처음 나오는 위치를 중심으로 잘라 '왜 걸렸나'를 보이게 한다.
- **코드.** `src/search.py` 의 `cosine`, `Searcher.hits`(점수 → `np.argsort` → 상위 k), `Searcher.search`(안(B) 서명), `make_snippet`. `main.py` 는 안(A) CLI 다.
- **결과.** 코사인 오차 1.110e-16. 질의 "rocket launch …" 의 상위 5건이 모두 sci.space 였다(1절 예시 출력).

### 4.4 A6 분류와 오분류 — 원인을 가중치로 증명한다

- **가정.** 선형 모델의 점수는 단어별 기여의 합이다. 그래서 '왜 틀렸나'를 단어 단위로 분해할 수 있다.
- **검증.** 틀린 문서마다 `(W[pred] − W[true]) × x` 를 계산해, 예측 클래스 쪽으로 민 단어를 뽑는다. 그 단어가 두 클래스 문서에 얼마나 흔한지(학습셋 문서 포함율)와 짝지어 원인을 태그한다.
- **기법.** `train_test_split(test_size=0.2, stratify, random_state=SEED)` 로 먼저 나누고, TF-IDF 의 어휘·idf 는 학습 분할 2,894건으로만 맞춘다(`fit_on_train`). 그 위에 LogisticRegression(기본선)과 LinearSVC. 원인 태그는 6종이다(유어 공유 · 라벨 경계 · 단일 유어 주도 · 드문 어휘 편중 · 단어 반복 · 긴 문서).
- **코드.** `src/classify.py`
  - `split_indices`, `fit_on_train`, `make_model`, `train_eval` 이 분할, 특성, 지표, 혼동행렬, 상위 혼선을 만든다.
  - `analyze_errors` 가 가중치 분해와 태그를 맡는다.
  - `plot` 이 혼동행렬(카운트 + 행 정규화)과 클래스별 P/R/F1 그림을 그린다.
- **결과.** LR 0.9088 / LinearSVC 0.8992. 오분류 66건. 사례 7건은 5.2절 표에 있다.

### 4.5 A7 한국어 — 대안을 쓰되 '왜 달라지나'를 잰다

- **가정.** 공백 토큰화는 `영화같다/영화같아요/영화네요` 를 서로 다른 열로 만든다. 그래서 같은 뜻이 여러 열에 쪼개지고 신호가 약해진다.
- **검증.** `morph_probe` 가 JDK·konlpy·mecab 을 실제로 시도한다. 모두 안 됐으므로 `metrics_for` 가 공백+정규식 / 어미 2글자 축약 / 불용어 유지 3종을 같은 분할에서 비교한다.
- **결과.** 어미 축약 accuracy 0.6937 → 0.7362(+4.25%p). 구분력은 0.0044 → 0.0021 로 떨어졌다. 통합은 신호를 모으지만 미세한 대립을 잃는다.

### 4.6 A9 리포트 숫자 — 사람이 옮긴 숫자는 낡는다

- **가정.** 재실행 뒤 README 를 고칠 때 사람 눈에는 새 숫자만 보이고 바뀐 숫자는 안 보인다.
- **검증·기법.** `scripts/cross_check_readme.py` 가 README·`analysis.md` 의 모든 숫자를 `reports/*.json` 의 값(반올림·%p 환산 포함)으로 재구성한다. 핵심 26개는 JSON 키 경로로 대조하고, 안(A) 예시 출력은 `search.json` 과 따로 대조한다. 자기 검사(self-test)로 숫자 하나를 바꾼 README 가 실패하는지도 확인한다.
- **결과.** 실제로 지난 런의 숫자 6개를 잡았다(9절 정정 6). 불용어를 바꾼 이번 재실행에서도 README 를 표부터 다시 썼고, 지금은 출처 없는 숫자 0건이다.

---

## 5. 분석 리포트 (미션 3단 구성)

미션 §2-3 이 요구한 3단 구성(구현 요약 → 검증·실험 결과 → 한계와 개선 방향)이다. 완전한 표는 [`reports/analysis.md`](reports/analysis.md) 에 있다.

### 5.1 ① 구현 요약

**데이터(요구 §4-1a)** 20 Newsgroups 4개 뉴스그룹 카테고리(comp.graphics·rec.sport.baseball·sci.space·talk.politics.guns), `subset='all'`·`remove=('headers','footers','quotes')` → 원시 3,864건, 60자 미만(정제 후 빈 문서·cut 신호만 남은 결측성 레거시) 246건 제거 → **3,618문서**. 요구 최소치 500 ✓, 카테고리 4 ✓, 클래스별 919/903/931/865, 8:2 분리 가능 ✓, 개인정보는 헤더·인용부 제거로 제거 ✓. 라이선스: 20 Newsgroups 는 Ken Lang 이 모은 공개 연구용 데이터셋이다. sklearn fetcher 의 BSD 라이선스는 내려받는 코드의 라이선스이지 코퍼스의 라이선스가 아니므로, 코퍼스는 레포에 넣지 않고 교육·연구 목적으로만 쓴다. 한국어 대조에는 NSMC 영화 리뷰 4,000건(CC BY-NC 4.0)을 seed=42 로 표본추출했다. 평균토큰 186.7, 최소 1 · 최대 9,196(σ 539.7) — **길이 분포가 극단적 긴 꼬리**(§② BM25 결론에 직접 영향).

**전처리 설계 근거(요구 §4-1b·e)** `lower → 구두점 제거 → 토큰화(정규식 추출) → 불용어 제거 →(선택) bigram`.
- 순서가 곧 설계다. 구두점을 **뒤에** 제거하면 `don't` 는 `don`+`t` 로 갈라지고, **남기면** `don't` 로 산다. Ablation 의 '구두점 유지' 열이 정확히 그 차이(+2.07%p)를 센다.
- 불용어는 sklearn 내장 목록을 쓰지 않고 **직접 정의**했다. 규칙은 한 줄이다: **NLTK english 불용어 목록(대명사·한정사·전치사·접속사·조동사) − 부정 표지 + `also` = 131단어**. 공개 목록에 묶은 이유는 '기능어'의 범위를 남이 검증할 수 있게 하려는 것이다. 처음에는 손으로 고른 78단어였는데 `with`·`between`·`which` 같은 기능어가 빠져 있었다(정정 기록 16). `not·no·nor` 와 축약 부정 조각(`t`, `don`, `isn` …)은 **제외**했다 — 부정어는 주제 정보가 아니라 문장의 **성분**을 바꾸는 내용어이기 때문(감성·리스크 도메인으로 갈수록 커진다). 이 예외는 주석으로 끝내지 않고 `tests/test_vs_sklearn.py::test_tokenizer_rules` 로 고정했다. 알려진 빈칸: NLTK 목록에 없는 조동사(`would·could·may`)와 일부 전치사(`without·upon`)는 남는다. 규칙을 임의로 넓히지 않고 빈칸으로 둔다.
- **동의어·표제어 정책(요구 §4-1 "불용어/동의어 처리 기준")**: 기준은 **표면형 유지** — 동의어 사전·줄임어 풀기·lemma 통합을 안 한다. 근거 두 가지: (a) 동의어 사전은 코퍼스·도메인 의존적이라 재현 변수가 되고, (b) 통합을 넣으면 Ablation 표가 기준선과 비교 불가가 되므로 "통합 없음"을 고정한다. 최근접 정량 근거는 §② 한국어 어미 2자 축약(표면형 통합) 실험 — accuracy **+4.25%p**, 단 구분력 −0.0023. 표면형 유지의 대가는 6절 추가 실험에서 따로 쟀다.
- `max_df=0.85`+`max_features=2000` 캡을 쓰므로 초고빈 기능어는 어차피 잘린다. 그래서 "불용어 제거 = +0.55%p"는 **이 캡 아래에서만** 성립하는 문장이다(§③ 한계).

**TF-IDF 직접 구현(요구 §4-2, `src/tfidf.py`)** 카운트·df·tf 는 dict 로 세고 밀집 행렬은 최종 어휘에 대해서만 만든다(학습 분할의 무제약 어휘 11,246열을 전체 3,618건에 만들면 float64 ≈ 325MB — 규모 문제이며, sparse 확장 계획은 갭 표). 수식: `idf = log((n+smooth)/(df+smooth)) + 1`; `sublinear_tf` 는 0이 아닌 칸에만 `1+log(cnt)`; 그 뒤 idf 곱 → 행 L2 정규화. **어휘 선정 규칙도 sklearn 의 것을 재현**했다(`max_features` 가 있으면 정렬→절단, 없으면 절단→정렬 — `text.py` 를 읽고 옮겼다). 동률 처리는 `np.argsort` 기본값(introsort)이어야 sklearn 과 같은 2000개를 고른다(`kind="stable"` 로 두면 집합이 달라져 오차가 `inf` 가 됐다 — 정정 기록 3).

**검색(요구 §4-3)** 질의는 fit 때 고정한 어휘·idf 로 `transform`(어휘 밖 단어만 남으면 0 벡터 → NaN 이 아니라 0 을 반환한다) → 코사인은 `X @ q_norm` 를 NumPy 로 직접 계산. 상위 5건을 `(score, doc_id, snippet)` 으로 반환하고, 스니펫은 쿼리 단어가 처음 등장하는 지점 중심으로 잘라 '왜 걸렸나'가 보이게 한다.

**분류(요구 §4-4)** `train_test_split(8:2, stratify, random_state=42)` 로 먼저 나누고, TF-IDF 의 어휘·idf 는 **학습 분할로만** 맞춘다(테스트 문서는 `transform` 만 — 라벨은 안 쓰더라도 테스트 문서의 단어 분포가 어휘 선택과 idf 에 들어가지 않게). 같은 특성 행렬 위에서 LogisticRegression(기본선)·LinearSVC 를 비교 → accuracy·macro F1·클래스별 P/R/F1·혼동행렬(카운트 + 행 정규화 그림). 오분류 원인은 감이 아니라 **가중치 분해**다: `score(pred) − score(true)` 를 단어 단위로 쪼개 '어느 단어가 pred 쪽으로 밀었나'를 뽑고, 그 단어의 pred/true 클래스 문서 포함율(df%)과 짝지어 태그한다.

### 5.2 ② 검증·실험 결과

**검증 설정 명시 (미션 §4-2 마지막 항목)**

> 직접 구현체는 **`sublinear_tf=False`, `smooth_idf=True`, `norm='l2'`** 설정의 `TfidfVectorizer`(scikit-learn 1.9.1)와 비교해 최대절대오차 **4.441e-16** 이었다(어휘 사전순 정렬·`min_df=3, max_df=0.85, max_features=2000` 규칙까지 동일 적용). `sublinear_tf=True` 설정은 **1.665e-16**, `smooth_idf=False + norm=None` 설정은 **0.000e+00**(정규화 없는 경로) 이었다.

전체 설정: `use_idf=True, binary=False, dtype=float64, ngram_range=(1,1), lowercase=True, stop_words=None` — 불용어와 토큰화는 **제 구현을 sklearn 에 `analyzer` 로 직접 주입**해 비교했다(다른 방식이면 토큰 자체가 달라져 비교가 성립하지 않는다).

**G1 — sklearn 동치(요구 §4-2 '1e-6 이내')** · `reports/verify.json`

| sublinear_tf | smooth_idf | norm | 어휘 동일 | 차원 | 최대절대오차 | ≤1e-6 |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| False | True | l2 | ✓ | 3618×2000 | **4.441e-16** | PASS |
| True | True | l2 | ✓ | 3618×2000 | **1.665e-16** | PASS |
| False | False | None | ✓ | 3618×2000 | **0.000e+00** | PASS |

합성 코퍼스(무제약 116열)에서도 1.110e-16 / 1.110e-16 / 0.000e+00 — 두 종류의 데이터에서 같다.
그리고 **검사가 구분력을 갖는 것**까지 확인한다(통과만 보는 테스트는 무의미하므로):

| 일부러 틀리게 만든 대조군 | 실측 오차 | 판정 |
|---|---:|---|
| 어휘를 등장순으로(집합은 동일, 순서만) | 0.982 (설정3 은 2,161) | 검사가 붉어진다 ✓ |
| idf 의 `+1` 을 뺀다 | 1.485e-01 | 붉어진다 ✓ |
| `max_features` 동률을 stable sort 로 처리 | 어휘 집합 불일치 → 비교 성립 안 함 | ✓ (정정 기록 3) |

**G2 — 전처리 Ablation(요구 §4-1 '설계 근거 서술')** · 같은 분할·같은 특성 예산, 전처리만 변경 · 어휘·idf 는 학습 분할로만 fit · `reports/ablation.json` · `figures/03_ablation.png`

![전처리 Ablation](figures/03_ablation.png)

| 변형 | 전처리 | 어휘 수(캡 이전, 학습 분할) | accuracy | macro F1 | 오분류 |
|---|---|---:|---:|---:|---:|
| 불용어+구두점 제거(기본) | lower+구두점+불용어 | 11,246 | **0.9088** | 0.9091 | 66 |
| 불용어 유지 | lower+구두점 | 11,373 | 0.9033 | 0.9032 | 70 |
| 구두점 유지 | lower+불용어 | 12,802 | 0.8881 | 0.8885 | 81 |
| 그대로(lower 만) | lower | 12,928 | **0.8826** | 0.8826 | 85 |
| 여기에 bigram | +bigram | 25,137 | 0.9061 | 0.9064 | 68 |
| sklearn 내장 불용어 목록(318단어) | (not·no·nor 제거됨) | 11,078 | 0.9047 | 0.9049 | 69 |

- **구두점 제거(+2.07%p)가 불용어 제거(+0.55%p)보다 이득이 크다.** 20ng 처럼 인용(`>` )·오타·서명이 섞인 텍스트에서는 '어휘를 더 두는 것'보다 '잡음을 덜 두는 것'이 낫다.
- sklearn 목록 대비 +0.41%p. 다만 두 목록은 부정어만 다른 게 아니다. sklearn 목록은 `computer·system·fire·find` 같은 내용어성 단어도 지운다. 그래서 이 차이를 부정어 보존 하나의 효과로 읽지 않는다.
- 같은 표를 **쉬운 코퍼스(합성, 클래스 간 어휘 불교차)** 로 돌리면 6개 변형이 전부 **1.0000** 이다(어휘 116 vs 135 vs 439 vs 104). 그래서 저 표는 '무의미함의 증거'로만 쓰고 채점 근거로 쓰지 않는다 — 게이트 G2 가 '코퍼스가 쉬우면 결과도 무의미'를 조건으로 둔 이유.
- **특성 예산 통제**: bigram 은 2000열에서 −0.27%p, 예산을 4배(8000열)로 늘리면 **±0**(uni 0.9337 / bi 0.9337 — 오분류도 48건으로 같다). 이 데이터에서 bigram 의 이득은 입증되지 않았다. 그리고 이 차이는 불용어 목록과 fit 범위에 따라 부호가 바뀌어 왔다(정정 기록 4·16·17) — 작은 차이를 결론으로 쓰지 않는 이유다.

**G3 — 분류와 오류 해석** · `reports/classify.json` · `figures/01_confusion_lr.png`

![클래스별 지표 — LogisticRegression](figures/02_metrics_lr.png)

| 모델 | accuracy | macro F1 | train/test |
|---|---:|---:|---|
| LogisticRegression | **0.9088** | 0.9091 | 2894/724 |
| LinearSVC | 0.8992 | 0.8992 | 2894/724 |

혼동행렬(행=true): `[[168,2,10,4],[2,169,4,6],[10,4,164,8],[3,3,10,157]]` (합 724) → 상위 혼선 **talk.politics.guns→sci.space 10**, **sci.space→comp.graphics 10**, **comp.graphics→sci.space 10**. 클래스별 F1 은 sci.space **0.8770** 이 최저 — sci.space 가 세 클래스 모두로 새고(10+4+8), 세 클래스에서 sci.space 로 흘러 들어온다(10+4+10).

오분류 66건(724건 중 9.1%)의 원인 태그(중복 허용): 유어 공유 30 · 라벨 경계(두 클래스 대표 어휘를 각 2개 이상) 19 · 드문 어휘 편중(어휘 밖 ≥50%) 18 · 단일 유어 주도 18 · 단어 반복(max≥4회) 10 · 긴 문서(상위 10%) 2. 사례를 하나 벌리면:

> `doc_id=50` true=sci.space → pred=comp.graphics. 이 문장을 graphics 로 민 단어와 기여도: `line` **0.2938**
(comp.graphics 문서의 9.1% · sci.space 문서의 3.8%), `systems` 0.1695(6.9% vs 7.1% — 두 클래스에 비슷하게 흔함),
`wouldn` 0.0975(1.0% vs 2.4%). sci.space 로 붙잡은 단어는 `phase · oh · t` 로 더 작다.
어휘 밖 토큰 43.5% · 최대반복 1 · pred 대표어휘 2개 vs true 대표어휘 0개.
>
> 여기서 두 개가 한꺼번에 보인다. ① 모델은 **주제를 본 게 아니라 '어느 클래스가 그 명사를 더 자주 쓰나'를** 봤다 —
`line` 은 이 문장에서 delay line 이지만 학습에서는 graphics 쪽 line 이 2.4배 흔했으니 그쪽이 이긴다.
② 원문은 기타 이펙트 얘기(analog delay line and the Fuzz box)인데 라벨은 sci.space 다 — **20ng 의 라벨 노이즈 자체가
이 표의 일부**이고, acc 0.9088 은 그것을 포함해 재는 값이다.

**오분류 사례 7건 — 원인 분석(요구 §4-4 '5개 이상', BoW 한계와 연결)** · 값은 `reports/classify.json` 의 `오분류.사례` 그대로(기여 = 그 단어가 pred 점수를 true 점수보다 올린 양 · 포함율 = 그 클래스 학습 문서 중 단어가 등장한 비율). 원문은 사례마다 다시 읽고 썼다.

| doc_id · true→pred | pred 로 민 단어(기여 · pred%/true%) | true 로 붙잡은 단어 | 어휘 밖 토큰율 | 원인과 BoW 한계 |
|---|---|---|---:|---|
| 50 · sci.space→comp.graphics | `line`(0.2938·9.1/3.8), `systems`(0.1695·6.9/7.1), `wouldn`(0.0975·1.0/2.4), `turn`(0.0634·2.4/1.6), `course`(0.0447·4.5/7.5) | `phase`, `oh`, `t` | 0.435 | `line` 은 원문에서 기타 이펙트의 delay line 인데 graphics 의 선(line)과 같은 열 하나다 — **다의어를 문맥 없이 센다**. 원문 자체도 space 글이 아니어서 라벨 노이즈가 겹친다. |
| 54 · comp.graphics→sci.space | `test`(0.3067·4.7/3.0), `one`(0.1373·28.3/20.8), `anyway`(0.0375·2.6/3.4) | `24bit`, `told`, `check` | 0.333 | "I cannot **test** it" 의 test 가 sci.space(발사·시험) 쪽에서 더 흔해 이겼다. 어휘에 든 `24bit` 이 graphics 쪽으로 붙잡았지만, 정작 주제어 ImageMagick·Xserver 는 어휘 밖이라 0 이다 — **고유명사 토큰이 2000열 예산 밖**. |
| 137 · comp.graphics→rec.sport.baseball | `list`(0.3443·4.8/4.8), `post`(0.1965·6.5/8.4), `someone`(0.1626·5.3/6.9), `could`(0.1563·16.2/16.3), `three`(0.1297·6.9/5.0) | `please`, `thanks`, `cheap` | 0.286 | `three-D` 가 구두점 제거로 `three`+`d` 로 쪼개지고 `d` 는 축약 조각이라 불용어로 지워져, '3D 모델러'라는 뜻이 사라졌다. 남은 `list·post·someone` 같은 **질문 상투어**가 결정을 냈다 — 전처리 규칙이 만든 오류. |
| 146 · comp.graphics→sci.space | `even`(0.4822·14.6/8.3), `built`(0.3792·4.6/3.1), `don`(0.1163·21.3/16.6), `t`(0.0765·39.7/31.4) | `think` | 0.667 | 68070·68010·MMU 등 핵심 토큰이 어휘 밖이라 남은 `even·built·don·t` 같은 기능성 단어가 결정했다 — **드문 어휘 편중**(어휘 밖 비율이 절반을 넘음). |
| 159 · talk.politics.guns→sci.space | `gets`(0.1303·3.9/2.5), `mark`(0.1205·1.9/1.4), `fair`(0.1086·1.5/1.7), `parts`(0.0716·2.7/2.0), `imagine`(0.0603·2.3/1.6) | `expect`, `written`, `magazine` | 0.292 | 잡지 신뢰도를 비꼬는 글이다. 서명 `=Mark` 가 `mark`(점·표시) 열이 되고, `fair stretch`·`body parts` 의 `fair·parts` 처럼 관용구의 낱말이 따로 세어져 sci.space 쪽으로 밀었다. 기여가 모두 0.14 미만인 작은 값들의 합이다 — **관용구와 서명이 낱말로 흩어지고**, 비꼬는 태도는 BoW 에 아예 없다. |
| 222 · comp.graphics→talk.politics.guns | `people`(1.0017·29.9/6.7), `t`(0.2254·54.5/31.4), `would`(0.2176·37.9/28.3), `post`(0.1841·6.2/8.4) | `reading`, `figure`, `wouldn` | 0.273 | 농담 한 줄에서 `people` 하나가 기여 대부분을 차지했다(guns 문서에 훨씬 흔한 단어). **단일 단어가 결정을 뒤집는** BoW 의 전형 — 주제가 없는 글은 '어느 클래스가 그 단어를 자주 쓰나'로만 판정된다. `would` 는 NLTK 목록에 없는 조동사라 남았다(불용어 규칙의 알려진 빈칸). |
| 439 · talk.politics.guns→sci.space | `pressure`(0.2237·2.7/0.7), `long`(0.2172·14.5/7.9), `small`(0.1315·7.1/3.5), `though`(0.1269·5.6/5.5), `volume`(0.1214·2.6/0.4) | `cops`, `country`, `not` | 0.439 | 금주법·마약 밀수의 경제학을 말하는 글인데 "less **pressure** on the producer", "a small **volume** goes a long way" 의 비유가 물리 단어로 세어져 sci.space 쪽으로 갔다 — **비유적 용법(다의어)을 문자 그대로 센다**. 두 클래스 대표 어휘가 다 있는 **라벨 경계** 글이기도 하다. |

공통 패턴: 7건 중 어느 것도 '모델이 주제를 오해'한 것이 아니다. **문맥(다의어·비유)·고유명사와 서명·어휘 밖 토큰·단일 단어 지배** 네 가지가 반복되고, 넷 다 단어를 순서 없는 개수로만 보는 BoW 의 구조에서 나온다(§③ 개선 순서의 근거).

**보너스 1·2·3** · `reports/bonus.json` · `figures/04_bonus_index_bm25.png`

| TF 변형 | accuracy | macro F1 | top5 중복도(vs raw) |
|---|---:|---:|---:|
| raw | 0.9088 | 0.9091 | — |
| log(1+cnt) | 0.9102 | 0.9103 | 0.72 |
| double(0.5+0.5·cnt/max) | **0.5580** | 0.5016 | 0.44 |

- log 는 검색 순위를 28% 바꾸지만 분류 accuracy 는 거의 그대로다(+0.14%p). **double 은 붕괴**한다 — 문서 내 최대값으로 나눠버리면 '몇 번 했나'와 함께 '얼마나 드문 문서인가'의 정보가 사라진다(L2 정규화 후 신호가 얕아짐). TF 정규화가 순위를 **만드는** 인자라는 증거다.
- **BM25(k1=1.5, b=0.75) vs TF-IDF**: top5 교집합 질의 평균 **1.4/5**(비율 0.28), 평균 순위이동 70.12. 문서 길이 CV = **3.441**(p10·p50·p90 = 15·47·196, 평균 118.1)이라 길이 정규화 `b` 가 순위를 실제로 흔든다. 처음 세운 '길이가 비슷해 b 영향이 작다(5/5 교집합)'는 **합성 코퍼스의 성질**이었다(정정 기록 2).
- **역색인 vs 전체 스캔**(min-of-5×200 반복): 512건 0.0675ms→3,618건 0.6407ms(전체 스캔) vs 0.02104ms→0.06678ms(역색인). 문서수 7.07× 에 **9.49× / 3.17×**, 질의 1회 배율 3.21×→**9.59×**. 이 규모(1ms 안팎)에서는 측정값이 런마다 크게 흔들린다 — 같은 코드의 앞선 세 런에서 전체 스캔 증가배율은 4.78×·7.78×·20.48× 였다. 그래서 '몇 배 빠르다'는 결론으로 쓰지 않고, 런마다 바뀌지 않는 부분만 결론으로 쓴다: AND 는 후보를 0~9건으로 줄여 TF-IDF top50 중 **44~50건을 통째로 놓친다**(OR 로 바꾸면 유실 0건, 후보 491건). 속도와 재현율의 교환이고, 실제 검색엔진이 OR + 점수화로 되돌리는 것이 이 표의 의미다.

**한국어 Plan B(요구 §4-1 부속)** · `reports/korean.json` · `figures/05_korean_planb.png`

형태소 분석기를 **실제로 시도해 확인했다**: JDK 는 있으나 `konlpy`·`kkma`·`soynlp`·`eunjeon` 모두 ImportError, `mecab` 바이너리 없음 → 미션이 허용한 공백+정규식(Plan B). 차이는 이렇다(NSMC 4,000건, 같은 caps·분할):

| 토크나이저 | 총토큰 | 어휘 수(min_df 적용 후) | 동일라벨 코사인 | 이기간 | 구분력 | accuracy | macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 공백+정규식(Plan B) | 31,851 | 1,747 | 0.0081 | 0.0037 | 0.0044 | 0.6937 | 0.6931 |
| + 어미 2글자 축약 | 30,968 | 1,633 | 0.0070 | 0.0049 | 0.0021 | **0.7362** | 0.7358 |
| 불용어 유지(대조) | 32,944 | 1,772 | 0.0092 | 0.0032 | 0.0060 | 0.7037 | 0.7032 |

**왜 달라지나(미션이 요구한 문장의 답)**: Plan B 는 `영화같다/영화같아요/영화네요/영화관객에게…` 처럼 어미만 다른 표면형을 서로 다른 열로 만든다. 앞 2글자로 묶어 세면 `영화*` 36종, `재미*` 34종, `감동*` 26종, `생각*` 20종 — 같은 의미가 30개 넘는 열에 쪼개지니 ① 어휘 수가 늘고 ② 각 열의 df 가 작아져 idf 가 커지고(희소 어휘 취급) ③ 같은 뜻의 문서가 다른 열을 봐서 코사인이 낮아진다. 어미 2글자를 잘라 쪼개기를 되돌리니 accuracy **+4.25%p**(0.6937→0.7362). 단 '구분력'(동일라벨−이기간) 은 0.0044→0.0021 로 **떨어졌다**: 축약은 같은 편 문서를 가까이 만들지만 반대편 문서도 같이 끌어온다. **정리하면 형태소 분석기의 이득은 '어휘 통합에 의한 신호 밀도'이고, 대가는 '미세한 대립의 손실'이다.**

### 5.3 ③ 한계와 개선 방향

**BoW 의 한계(목표 §3-4)** — 이 실험에서 한계는 세 얼굴로 나타났다. ① **어순·역할·문맥**: `doc_id=50` 의 `line` 은 'delay line'(음향 배선)이었지만, 모델에게 graphics 의 렌더링 line 과 같은 열 하나다. `doc_id=439` 의 `pressure·volume` 은 경제 비유였지만 물리 단어로 세어졌다. BoW 는 "개가 사람을 물었다"와 "사람이 개를 물었다"를 **같은 벡터**로 본다(집합이 같으니 TF 도 같다). ② **반복·길이**: double-norm 붕괴(0.5580) 와 BM25 순위이동(top5 교집합 질의 평균 1.4/5) 은 '횟수와 길이를 어떻게 세는가'가 순위 그 자체라는 뜻이다. ③ **부정 범위**: `not` 을 살려도 BoW 는 "not good"과 "not bad" 를 같은 열들의 합으로 본다. 그래서 이 레포는 `not` 을 불용어에서 뺐지만, 그것이 성능을 얼마나 바꾸는지는 이 주제 분류 데이터로는 가를 수 없었다(sklearn 목록과의 차이에 다른 단어들이 섞여 있다). 개선 순서는 (a) 어휘 통합(형태소·표제어) → (b) 예산을 준 뒤 n-gram → (c) 문맥 임베딩(A6 의 영역. 이 오분류 목록이 그 도입 논거다).

**측정 자체의 한계** — (1) `max_df`+`max_features` 캡이 전처리보다 큰 변수여서, Ablation 의 수치는 '캡 아래에서의 상대 비교'다. 무제약 어휘(학습 분할 11,246열) 비교는 밀집 행렬로 325MB 라 이번에는 돌리지 않았고, 코퍼스 규모가 크면 scipy.sparse 로 다시 써야 한다(미구현 확장으로 유지). (2) 역색인·전체스캔 ms 는 1ms 안팎이라 런마다 크게 흔들린다(전체 스캔 증가배율이 런마다 4.78×·7.78×·20.48×·9.49×). 그래서 속도 배율은 결론으로 쓰지 않고, 값은 `bonus.json` 에서만 가져온다. (3) BM25 는 후보 축소 없는 밀집 구현(`O(쿼리어휘 × 전문서)`)이라 속도 비교의 상대가 되지 않는다. (4) 오분류 태그는 '어느 항이 결정적이었나'의 분류이지 **원인 그 자체의 증명**이 아니다. (5) NSMC 표본 4,000건은 감성 2클래스라 토크나이저 비교의 절대 수치는 이 도메인 한정이다. (6) 불용어 규칙은 NLTK 목록에 묶었으므로 그 목록의 빈칸(`would·could·without` 등)을 그대로 물려받는다. `doc_id=222` 의 `would` 가 그 예다.

**남은 절차** — ① 실데이터 'AI Hub 한국어 뉴스'(회원가입 필요) 로 §② 표 재현, ② 형태소 분석기가 있는 환경에서 `src/korean.py` 재실행(자동 활성화).

---

## 6. 추가 실험: 비전 문헌 코퍼스

20 Newsgroups 는 주제끼리 쓰는 단어가 거의 겹치지 않아서 BoW 의 한계가 잘 드러나지 않는다. 같은 구현을 **같은 분야 안에서 단어가 엇갈리는** 비전·영상처리 문헌에 다시 썼다.

| # | 가정 | 검증 방법 | 판정 | 기법 | 구현 위치 |
|---|---|---|---|---|---|
| H1 | 같은 개념을 다른 표현(`canny` vs `edge detection`)으로 물으면, TF-IDF 는 질의 표현이 없는 같은 개념 논문을 거의 찾지 못한다 | 개념 사전 6개로 정답 집합을 정하고, 표현마다 교차 재현율@R(질의 표현을 안 쓴 정답을 상위 R 건에서 찾은 비율)을 잰다 | **채택**. 단어 하나짜리 표현은 0.0. 정답 사전을 따로 판정해 감사했다(정밀도 0.82) | TF-IDF 코사인 · 판정 감사 | `src/vision.py` `synonym_experiment`, `judged_audit` · `src/vision_lexicon.py` `CONCEPTS` · `src/vision_judgments.py` |
| H2 | 사전 없이 데이터만 쓰는 방법이 그 손실을 되돌린다 | 같은 질의로 PRF(Rocchio)·LSA 와 비교, P@10 도 함께 | **PRF 채택 · LSA 부분 채택** | Rocchio(1차 상위 10건 평균을 질의에 더함) · TruncatedSVD | `vision.rocchio` · `synonym_experiment` |
| H3 | `kernel`·`feature` 한 열이 여러 뜻을 섞고, bigram 이 뜻을 갈라낸다 | 열마다 문서의 분류를 뜻으로 묶어 '뜻 순도'를 재고, 질의별 뜻 정밀도(top-20)를 비교 | **열 단위 채택 · 검색 단위 보류** | unigram vs bigram TF-IDF | `vision.polysemy_experiment` · `sense_purity` |
| H4 | 5분류 혼선은 영상 두 분류(cs.CV · eess.IV) 사이에 몰린다 | 본 실험과 같은 LR 8:2 + 가중치 분해 | **채택** | LR · `classify.analyze_errors` 재사용 | `vision.classify_experiment` |
| H5 | 한국어 질의는 영어 문서와 공유 단어가 없어 만나지 못한다. 다만 괄호에 병기한 원어가 다리가 된다 | 위키백과 ko/en 12쌍 질의, 같은 언어·다른 언어 정답의 순위 | **채택(한 방향만)** | 한국어 Plan B 토크나이저 | `vision.crosslingual_experiment` |

> 본 결과(5절, 20 Newsgroups)는 바꾸지 않았다. 같은 구현을 비전·영상처리 문헌에 다시 써서, 20 Newsgroups 에서는 잘 드러나지 않던
> **동의어(같은 뜻, 다른 단어)**와 **다의어(같은 단어, 다른 뜻)**를 정량으로 쟀다.
> 가정·반증 조건·자료 출처·라이선스·측정 규칙은 기준 문서 [`docs/vision-extension.md`](docs/vision-extension.md)에 있다. 숫자는 `reports/vision.json`(`python src/vision.py`)에서 나온다.

**자료와 저작권.** arXiv 초록 3,097건(메타데이터 CC0 1.0 · *Thank you to arXiv for use of its open access interoperability.*)과
위키백과 ko 102건 · en 96건(CC BY-SA 4.0)을 썼다. **본문은 레포에 넣지 않았다**(`data/` 캐시만). 레포에는 ID·URL·revid·라이선스 목록(`reports/vision-sources.json`)만 있다.
교재·서적·논문 PDF 는 저작권 때문에 수집하지 않았고, 개념 용어를 확인하는 데만 참고했다(서지 정보는 기준 문서 §2).

**V1 동의어** — 같은 개념(edge·denoise·segmentation·matching·superres·calibration)을 다른 표현으로 물었을 때:

| 방법 | R-precision | 교차 재현율@R (질의 표현이 없는 같은 개념 논문) | P@10 |
|---|---:|---:|---:|
| TF-IDF | 0.4838 | 0.3053 | 0.9692 |
| TF-IDF + PRF (Rocchio) | 0.6181 | **0.4829** | 0.9731 |
| LSA k=200 | 0.5179 | 0.3562 | 0.9538 |

- `canny`·`sobel`·`speckle` 처럼 한 단어로 된 표현은 TF-IDF 의 교차 재현율이 **0.0** 이다. 질의 단어가 없는 문서의 코사인은 수학적으로 0 이다.
- 같은 개념의 다른 표현끼리 상위 20건이 거의 겹치지 않는다(Jaccard 0.0373).
- 사전 없이 1차 결과의 동반 단어를 질의에 더하는 PRF 가 가장 많이 되돌렸다. `canny` 0.0 → 0.6235, `speckle` 0.0 → 0.6897. 상위 10건 정밀도는 줄지 않았다.

![V1 동의어](figures/07_vision_synonym.png)

**V1 감사 — 정답(개념 사전)은 맞았나** · `src/vision_judgments.py` · `reports/vision.json` 의 `V1_판정감사`

V1 의 정답은 '개념 사전 표현을 하나라도 포함한 비전 논문'이다. 사전이 틀리면 위 표도 틀린다. 그래서 사전이 가장 흔들릴 만한 한 단어 질의 5개(`canny·sobel·speckle·sift·keypoint`)에서 문서 풀을 만들고, 문서마다 '그 개념에 관한 논문인가'를 제목+초록으로 따로 판정했다. **판정은 Claude(AI 모델)가 1차로 하고 작성자가 검수했다.** 기준: 개념이 논문의 주제이거나 방법의 이름 붙은 핵심 단계이면 1.

| 질의 | 사전 정답 중 판정 1 (상위 10) | PRF 상위 R 에서 사전이 오답이라 한 문서 중 판정 1 | 어긋난 이유 |
|---|---:|---:|---|
| canny | 10/10 | 1/6 | 'edge-aware' 처럼 사전에 없는 표현 |
| sobel | 10/10 | 0/6 | — |
| speckle | 8/10 | 1/6 | speckle 을 **신호·조명 패턴**으로 쓰는 논문 2건이 정답에 들어감 / 'video denoising' 은 사전에 없음 |
| sift | 10/10 | 4/6 | 'local descriptor**s**'(복수형)가 사전 구절과 문자열이 달라 정답에서 빠짐 |
| keypoint | **3/10** | 0/6 | 사람·동물 **자세의 관절 keypoint** 논문 7건이 정답에 들어감 |

- 감사한 상위 문서 50건에서 사전 정답의 정밀도는 **0.82** 이다. 사전 자체가 다의어(`keypoint`·`speckle`)와 표기 차이(복수형)에 걸렸다 — V1 이 재려던 바로 그 한계가 정답을 만드는 단계에도 있었다.
- 사전이 '오답'이라 한 상위 후보 30건 중 6건은 실제로 관련 논문이었다. 그러니 교차 재현율의 분모(정답 수)는 실제보다 작고, 절대값은 사전에 묶인 근사치다.
- 결론은 그래도 선다. 한 단어 질의의 TF-IDF 교차 재현율 0.0 은 정답 정의와 무관한 수학적 사실이고(공유 단어가 없으면 코사인 0), 판정 기준으로 본 상위 10건 정밀도는 PRF 와 TF-IDF 가 같았다(`keypoint` 만 둘 다 0.3). PRF 의 이득을 몇 %p 로 말하는 것은 사전의 한계 안에서만 유효하다.

**V2 다의어** — `kernel` 한 열에 OS 커널 162 · 합성곱 필터 136 · 커널 방법 103 문서가 섞여 뜻 순도가 **0.3857** 이다. idf 도 하나다.
bigram 열은 뜻을 갈라낸다(`blur_kernel`·`os_kernel` 1.0, `reproducing_kernel` 0.96, 가중 평균 0.788). 맨 단어 질의 `kernel` 은 top-20 중 stat.ML 이 14건이다.
다만 `linux kernel scheduler` 처럼 **질의에 문맥 단어가 있으면 bigram 의 이득이 거의 없었다**(뜻 정밀도 0.8 = 0.8). `convolution kernel size` 가 0.55 에 그친 원인은 오히려 `size`(stat.ML 의 sample size)였다.
분류에서는 다의어가 손해가 아니었다. `kernel` 포함 문서의 정확도 0.8953 > 미포함 0.8633. **다의어는 짧은 질의의 문제다.**

![V2 다의어](figures/08_vision_polysemy.png)

**V3 분류**(5개 arXiv 분류, LR 8:2 · random_state 고정 · TF-IDF 는 학습 분할로만 fit) — accuracy 0.8677 · macro F1 0.8787.
혼선은 eess.IV → cs.CV 36, cs.CV → eess.IV 23 으로 영상 두 분류 사이에 몰렸다. 교차 등재가 흔한 **라벨 경계**다.
다른 원인도 있다. 영상 복원 논문이 `agent`·`repair` 때문에 cs.SE 로 갔다(doc 638, 유행 어휘가 분야를 건넘). 주식 논문이 cs.OS 라벨을 달고 있었다(doc 1012, 라벨 오류).

**V4 한국어·교차언어**(위키백과) — 한국어 질의는 영어 문서에 **0/12**(전부 점수 0) 닿았다. 영어 질의는 한국어 문서에 **5/12** top-5 로 닿았다.
한국어 문서의 98.04% 가 "윤곽선 검출(edge detection)"처럼 원어를 병기하기 때문이다. 다리는 한 방향뿐이다.
`경계 검출` 은 '윤곽선 검출' 문서를 1위로 찾았지만, 동의어 처리 덕이 아니다. 공통 낱말 `검출` 덕이다(부분 공유).

**가정별 판정**: H1 동의어 실패 채택 · H2 PRF 채택 / LSA 부분 채택 · H3 열 단위 채택 / 검색 단위 보류 · H4 라벨 경계 채택 · H5 교차언어 단절 채택(비대칭).
반증된 것은 두 가지다. 한국어 동의 표기는 공유 낱말로 넘어갔고, 어미 1글자 축약은 전문 용어를 과잉 통합했다(`수학적 형태학` 1위 → 12위). 그리고 감사에서 **정답 사전 자체가 다의어·복수형에 걸린다**는 것이 드러났다(정밀도 0.82). 상세는 기준 문서 §5~6.

---

## 7. 요구사항 대조표

| 원문 조항 | 구현·증거 | 판정 |
|---|---|---|
| §4-1 데이터 ≥500·정제·토큰화·불용어 정의·**근거 서술** | `src/corpus.py`·`src/preprocess.py`(131단어 · NLTK 목록 − 부정어)·`reports/preprocess_samples.json`·README §전처리 설계 근거 | [원문] 7건 · **G2** 6변형 |
| §4-2 NumPy TF-IDF + **1e-6 검증** + 설정 명시 | `src/tfidf.py`(`idf_vector` 분리)·`reports/verify.json`·README §검증 설정 | **G1** 4.441e-16 · 대조군 3종 |
| §4-3 쿼리 벡터·코사인 직접·상위5(점수/ID/스니펫) | `src/search.py`(`X @ q`)·`reports/search.json`·`figures/06_query_scores.png` | 코사인 1.110e-16 ≤1e-10 |
| §4-4 LR/SVC·8:2·rs 고정·acc/F1·**혼동행렬 시각화**·오분류 ≥5·BoW 연결 | `src/classify.py`·`reports/classify.json`·`figures/01_confusion_*.png` | **G3** 66건·6유형 |
| §3 목표 5문장 설명 | README ①·③ · `reports/analysis.md` §0 대응표 | [원문] 목표1~5 |
| §5 보너스 1·2·3 | `src/index.py`·`reports/bonus.json`·`figures/04_bonus_index_bm25.png` | TF 3종·BM25·역색인 |
| §2 결과물 1~4(안A·안B 포함) | `main.py` CLI·`Searcher.search`·README 3단 구성 | [원문] 2-1~2-4 |

---

## 8. 한계와 정직한 메모

- **공식 평가는 미확인이다.** 이 레포의 '통과'는 코드와 자체 검사 결과이고, 공식 평가 결과는 이 레포에서 알 수 없다.
- **현재 상태(2026-12-10).** 게이트 3/3 PASS(`reports/gates.json`) · 자가채점 [원문] 47/47 · [자체] 12/12 · `pytest` 36 passed(skip 0, STRICT 모드 포함). 데이터 없이 새로 clone 한 상태에서도 같은 결과다.
- **숫자는 그 런의 스냅샷이다.** 다시 돌리면 소요초·ms·배율이 바뀌고 `cross_check_readme.py` 가 실패한다. 그때는 README 를 새 런에 맞춰 다시 쓴다.
- **추가 실험의 정답은 사전이 정했다.** 사전은 한 단어 질의 5개의 상위 문서에서만 따로 판정해 감사했다(6절 V1 감사, Claude 1차 판정·작성자 검수). arXiv '최신 논문' 표본은 수집 시점에 따라 달라지므로, 같은 표본은 `fetch_vision.py --from-manifest` 로 ID 목록에서 다시 받는다(6절, 기준 문서 §4).
- **실데이터 처음부터 재현 확인(2026-12-10, 학습 분할 fit 수정 후).** 새 clone + `fetch_data.py` 로 20 Newsgroups 를 원본에서 다시 받아 `run_all.py` 를 돌렸다. 문서 3,618건·검색 상위 5건·분류 지표·오분류가 커밋된 리포트와 같았고, 달라진 것은 소요 시간·라이브러리 버전·1e-16 수준의 부동소수 차이뿐이었다.

### 갭 표 (명세 요구 vs 현재)

| 요구 | 현재 | 부족분 | 계획 |
|---|---|---|---|
| §4-1 "한국어: 형태소 분석기 권장" | konlpy·kkma·soynlp·eunjeon 전부 ImportError, `mecab` 없음 → 허용된 Plan B + 차이 실측(+4.25%p / 구분력 −0.0023) | 형태소 3자 비교는 못 돌렸다 | 형태소 환경에서 재실행(자동 활성화) |
| §4-2 "NumPy 로 TF-IDF 행렬" | 밀집 행렬(2000열까지). 무제약 어휘(학습 분할 11,246열)를 전체 문서에 만들면 325MB — 불가능한 게 아니라 규모 문제 | sparse 로 '내 구현'을 확장하지 않음 | 다음 과제의 행렬 연산과 합쳐 재작성 |
| §5 보너스 3 "역색인+복잡도" | 4개 규모·질의 1회 배율 3.21×→9.59×(증가 9.49× vs 3.17×, 런마다 크게 흔들림)·AND 유실 44~50건까지 실측 | OR+점수화 하이브리드는 없음 · 속도 배율은 1ms 안팎이라 결론으로 쓰지 않음 | 실데이터 검색기에서 재사용 |
| 데이터셋 종류 | 20ng(4클래스) + NSMC | 원문이 예시로 든 AI Hub 한국어 뉴스는 회원가입 필요 | 접근 가능할 때 재현 |
| 추가 실험의 정답 | 개념 사전 + 판정 감사(50+30건, Claude 1차 판정·작성자 검수) | 감사 범위가 한 단어 질의 5개뿐 | 사전 구절 매칭에 복수형·하이픈 변형 추가 후 감사 범위 확대 |

---

## 9. 가설 검증과 수정 (정정 기록)

구현하며 뒤집힌 기대값을 조용히 고치지 않고 남긴다. 먼저 판정 요약이다.

| 기대(가설) | 판정 | 근거 | 수정 |
|---|---|---|---|
| bigram 은 도움이 될 것이다 | **입증 안 됨** | 지금: 2000열 −0.27%p, 8000열 ±0. 앞선 설정에서는 +0.28%p 도 나왔다 | 불용어 목록·fit 범위에 따라 부호가 바뀌는 작은 차이는 결론으로 쓰지 않는다 |
| BM25 의 길이 정규화 `b` 는 효과가 작다(합성 5/5) | **반증** | 실데이터 top5 교집합 질의 평균 1.4/5, 문서 길이 CV 3.441 | 처음 결론은 합성 코퍼스의 성질이었다고 기록 |
| 동률은 stable sort 로 처리해도 같다 | **반증** | sklearn 과 다른 2000개가 골라져 오차가 `inf` | `np.argsort` 기본값(introsort)으로 되돌림 |
| 불용어 목록은 의도대로 되어 있다 | **반증(두 번)** | ① `not·no·nor` 가 목록에 들어 있었다 ② 손 목록에 `with·between` 같은 기능어가 빠져 있었다. 두 번 다 bigram 결론의 부호가 바뀜 | 목록을 공개 목록에 묶은 규칙으로 재정의 + `test_tokenizer_rules` 로 고정 |
| README 숫자는 최신이다 | **반증** | 지난 런 숫자 6개가 남아 있었다 | `cross_check_readme.py` 추가 |
| TF-IDF 는 라벨을 안 쓰니 전체 문서로 fit 해도 된다 | **반증(가벼운 누수)** | 테스트 문서가 어휘 선택·idf 에 들어갔다. 학습 분할로만 맞추자 LR 0.9116 → 0.9088 | `classify.fit_on_train` 으로 분류·Ablation·보너스 분류·V3 를 고치고 테스트로 고정 |

전체 기록:

처음 세운 기대값이 구현에서 뒤집힌 것들이다. 조용히 고치지 않고 남긴다. (8~14번은 2026-10-10 독립 재검증 — 산출물을 믿지 않고 원문·코드·reports 를 다시 대조한 결과 — 에서, 15~16번은 2026-12-08, 17번은 2026-12-10 제출 전 점검에서 발견한 것들이다. 1~16번의 숫자는 그 당시 설정 기준이다.)

1. **"bigram 은 도움이 될 것(예상)" → 예산을 고정하면 −0.6%p, 예산을 늘리면 −1.25%p, 기본 설정에선 +0.28%p.** 세 값이 전부 나왔고, 부호는 설정에 종속된다. 즉 이 질문은 '특성 유형'이 아니라 '특성 예산'과 섞여 있었다. (16번 목록에서는 두 예산 모두 음수였고, 17번 수정 뒤에는 2000열 음수·8000열 동률이다.)
2. **"BM25 의 `b`(길이 정규화)는 효과가 작다(합성 5/5)" → 실데이터는 top5 교집합 2/5, 길이 CV 3.363.** 짧고 긴 게 섞인 코퍼스에서는 b 가 순위를 크게 흔든다. probe 의 결론은 코퍼스 성질이었다.
3. `max_features` 동률 처리를 `np.argsort(..., kind="stable")` 로 뒀더니 sklearn 과 **다른 2000개**가 골라져 오차가 `inf` 가 됐다. sklearn 은 기본 `argsort`(introsort)를 쓴다 → 되돌렸다. *검증 실패의 원인은 수식이 아니라 관례였다.*
4. **`not·no·nor` 가 불용어 목록에 **들어 있는 채로** 1번 결론을 냈었다** (의도와 반대로 목록 맨 끝에 붙여넣은 채로). 세 단어를 빼고 재실행하니 bigram 의 부호가 2000열에서 −0.6%p → **+0.28%p 로 뒤집혔고**, 1번·정정 1의 서술이 전부 바뀌었다. **문서 결론 하나가 리스트 오타에 걸려 있었다**는 게 이 미션에서 얻은 가장 비싼 교훈이고, 그래서 목록의 예외는 주석이 아니라 검사(`test_tokenizer_rules`)로 고정했다.
5. `the` 가 목록에서 빠져 있었다(추가 후 최고 acc 는 0.9088 로 사실상 그대로 — `max_df=0.85` 가 이미 잘라낸 단어라 '결과 없는 수정'이었다. 이유가 표에 없으면 수정도 증거도 없다).
6. **README 의 보너스·사례 숫자 6개가 지난 런의 파일에서 복사된 채 남아 있었다** — 0.170ms/2.245ms(→ 0.152/1.862), p50·p90 51·209(→ 52·215), log·double 의 macro F1 0.9101/0.5019(→ 0.9103/0.5016), 합성 오차 1.665e-16(→ 1.110e-16), 그리고 `doc_id=50` 의 pred 와 단어 목록(→ `comp.graphics` 의 `line/d/systems`). 사람이 재실행 뒤에 리포트를 고칠 때 **새 숫자만 보이고 바뀐 숫자는 안 보인다**. 그래서 `scripts/cross_check_readme.py` 를 만들어 [자체] 12로 박았다(전수 대조 + 핵심 26개는 키 경로로 대조 + 지어낸 숫자를 심어 self-test) · 안(A) '예시 출력' 은 코드블록이라 전수 대조가 스캔하지 못하므로 `search.json` 의 질의·상위 목록과 별도로 대조한다 — 터미널 출력이 사람이 손으로 옮겨 붙이는 마지막 영역이다. `검수:예외`(지난 런의 값이라 이 레포의 reports 에는 없다 — 그래서 오히려 검사가 잡아야 하는 것들이다).
7. 스캐폴드의 `tests/conftest.py` 는 `src/data_gen.py` 를 보면 자동으로 돌린다(A5 계열 관례). A4-1 의 생성기는 `src/corpus.py` 이고, bootstrap 은 `scripts/run_all.py` 가 담당한다(conftest 가 그 파일을 우선 실행한다).
8. **불용어 목록에 중복어가 하나 있었다** — `other` 가 2회 등재되어 "79단어"(토큰 개수)는 실제 셋 기준 **78단어**였다. 중복 제거 후 재검증(2026-10-10)에서 frozenset 이 불변임을 확인해 **모든 실험 수치는 그대로**다(바뀐 것 = `preprocess_samples.json` 의 `불용어_영어개수` 79→78). 문서의 "79단어" 표기를 78으로 교정.
9. **산출물 수 표기 교정** — `run_all` 이 실제로 만드는 JSON 은 **9종**(완료 메시지는 8개만 나열해 `preprocess_samples` 가 빠졌다 → 메시지도 고침)이고, `reports/` 전체는 **11개(10 JSON + `analysis.md` 1)**다. README "reports/*.json 8종" → "9종"·"reports/ 9종" → "11종", 추적표 §4-1 판정 "[원문] 8건" → "7건"(4-1 런타임 검사 실제 개수: 4-1a×2·4-1b·4-1c·4-1d·4-1e·참고3)으로 교정.
10. **§4-1 "불용어/동의어 처리 기준" 중 동의어 기준이 한 줄도 없었다** — 원문이 요구한 '근거 서술' 의 절반에 대응 문장이 없던 것이다. §전처리 설계 근거에 "표면형 유지(사전·줄임·lemma 통합 없음)" 기준 + 근거 2가지 + 한국어 어미 축약(+4.25%p/구분력 −0.0023) 정량 근거를 추가.
11. **"무제약 12,905열 OOM" 은 환경 의존적 사실이었다** — 2026-10-10 재검증(2GB)에서 dense 3,618×12,905(≈374MB) 는 정상 생성됨. "OOM·불가능" 절대표기 3곳(`tfidf.py` docstring·갭 표·§③ 한계 (1))을 "개발 샌드박스 메모리 초과, 2GB 재검증 머신에서는 적합 — 규모 문제" 로 교정.
12. **안(B) 예시 주석의 스니펫이 커밋된 리포트와 달랐다** — README 주석은 앞 `…` 이 빠진 절단본(`…present itself wh`)이었고, `search.json` 3번째 질의의 실제 값은 `…present itself while re` 다. `search.json` 의 값과 같게 교정.
13. **정정 기록 4 의 첫 문장이 사실과 반대로 적혀 있었다** — "제거한 채로 결론"이 아니라 1차 결론 시 세 단어는 **목록 안에 있었다**(당시 실험 기록과 대조해 교정). 정정 항목도 사람 글이라 같은 오류가 생긴다는 증거다.
14. **`preprocess.py` 의 목록 주석이 자기모순이었다** — "넣되 … / 제외했다" 가 4행에 걸쳐 뒤섞여 실제 상태를 읽을 수 없었다. "의도적 미등재 + 검사로 고정" 으로 한 서술로 재작성.
15. **README 가 안내한 `main.py --classify` 가 커밋된 리포트를 덮어썼다** (2026-12-08 제출 전 점검). 새 가상환경에서 이 명령을 합성 코퍼스로 돌리자 `reports/classify.json`·혼동행렬 그림이 합성 데이터 결과로 바뀌었다. 그 뒤 자가채점의 README 숫자 대조가 실패했다. CLI 는 이제 출력만 하고(`classify.main(save=False)`), 리포트는 `run_all.py` 만 쓴다. `tests/test_vision.py` 의 회귀 테스트로 고정했다.
16. **손으로 고른 불용어 78단어에 기능어 빈칸이 있었다** (2026-12-08 제출 전 점검). `with`·`between`·`which`·`through` 같은 전치사·관계사가 빠져 있어, "기능어를 지운다"는 규칙과 목록이 어긋나 있었다. 그래서 규칙부터 공개 목록에 묶었다: **NLTK english 목록 − 부정 표지 + also = 131단어**. 전부 다시 돌리자 기본 accuracy 0.9088 → 0.9116, 오분류 66 → 64건, Ablation 최저가 '구두점 유지'에서 'lower 만'으로 바뀌었다. 특히 **bigram 의 부호가 다시 바뀌었다**(2000열 +0.28%p → −0.14%p). 정정 4 에 이어 두 번째다. 그래서 bigram 의 작은 차이는 결론에서 뺐다. 오분류 사례 표도 새 리포트에서 다시 골라, 원문을 읽고 해설을 새로 썼다(`doc_id=241` 은 이제 맞게 분류되어 `doc_id=439` 로 바꿨다). 남은 빈칸(`would·could` 등 NLTK 목록에 없는 조동사)은 한계로 적었다.
17. **TF-IDF 를 전체 문서로 fit 한 뒤 8:2 로 나누고 있었다** (2026-12-10 제출 전 점검). `classify.main()` 은 어휘와 idf 를 3,618건 전체로 만든 다음 나눴다. 라벨은 쓰지 않지만, 테스트 문서의 단어 분포가 어휘 선택(`min_df`·`max_df`·`max_features`)과 idf 에 들어간 가벼운 데이터 누수다. Ablation·보너스 TF 변형 분류·추가 실험 V3 도 같은 구조였다. 분할을 먼저 하고 학습 분할로만 맞추는 `classify.fit_on_train` 으로 바꿨다(검색 색인은 컬렉션 전체가 맞으므로 그대로 둔다). 다시 돌리자 LR 0.9116 → **0.9088**(macro F1 0.9118 → 0.9091), LinearSVC 0.9006 → **0.8992**, 오분류 64 → 66건, V3 0.8742 → 0.8677 이었다. 차이는 0.1~0.7%p 이고 결론(기본 전처리가 최고 · sci.space 가 최저 · bigram 이득 미입증)은 그대로다. 사례 7건은 모두 여전히 오분류였고, 기여 값을 새 리포트로 바꿨다(`doc_id=54` 는 학습 분할 어휘에 `24bit` 이 들어와 설명을 고쳤다). `tests/test_vs_sklearn.py::test_tfidf_fit_on_train_only` 가 테스트 문서에만 있는 단어가 어휘에 들어가지 않는지 검사한다. `src/tfidf.py` 주석의 무제약 어휘 크기도 새 기준(학습 분할 11,246열 · 325MB)으로 고쳤다.
