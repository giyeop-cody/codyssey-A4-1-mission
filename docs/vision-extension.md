# 기준 문서 — A4-1 추가 실험: 비전 문헌 코퍼스로 BoW 의 한계 재기

> 이 문서는 실험을 **하기 전에** 정한 질문·가정·자료·측정 규칙과, 실행 **뒤에** 나온 결과를 한곳에 둔다.
> 본 제출물(20 Newsgroups 기준 §①~③)의 수치는 바꾸지 않는다. 이 실험은 같은 구현(`src/tfidf.py`·`src/search.py`·`src/classify.py`)을
> 다른 코퍼스에 다시 쓰는 **추가 실험**이다. 숫자는 모두 `reports/vision.json`에서 나온다. 이 파일은 `python src/vision.py`가 만든다.

## 1. 왜 비전 문헌인가 — 질문과 가정

20 Newsgroups 는 주제끼리 단어가 크게 다르다(우주 vs 야구). 그래서 BoW 가 잘 맞고, 미션 목표 §3-4 의 한계가 잘 드러나지 않는다.
비전·영상처리 문헌은 그 반대다. 같은 분야 안에서 **같은 뜻을 다른 단어로**, **다른 뜻을 같은 단어로** 쓰는 일이 흔하다.

| # | 가정 (실험 전에 정함) | 반증 조건 (이렇게 나오면 가정이 틀렸다) |
|---|---|---|
| H1 동의어 | "edge detection / canny / sobel" 처럼 같은 개념을 다른 표현으로 물으면 TF-IDF 는 **질의 표현이 없는** 같은 개념 논문을 거의 찾지 못한다. 단어 하나짜리 표현은 아예 0 이다 | 질의 표현이 없는 같은 개념 논문의 교차 재현율이 단일 단어 질의에서도 0 보다 크다 |
| H2 동의어 해법 | 사전 없이 데이터만 쓰는 두 방법, 의사 연관 피드백(PRF)과 LSA 가 교차 재현율을 올린다. 상위 10건 정밀도는 크게 잃지 않는다 | 교차 재현율이 오르지 않거나, P@10 이 크게 떨어진다 |
| H3 다의어 | `kernel`(합성곱 필터 / OS 커널 / 커널 방법)·`feature`(영상 특징 / 소프트웨어 기능) 은 **한 열·한 idf** 에 뜻을 섞는다. bigram 열은 뜻을 갈라낸다 | unigram 열의 뜻 순도가 이미 높거나, bigram 열의 순도가 더 높지 않다 |
| H4 분류 경계 | 5분류 중 혼선은 대부분 cs.CV ↔ eess.IV(둘 다 영상) 사이에서 난다. 단어 분포가 거의 같기 때문이다 | 혼선이 다의어 분류(cs.OS·stat.ML) 쪽에 몰린다 |
| H5 언어 | 한국어 질의 '경계 검출'과 영어 문서 'Edge detection' 은 공유 단어가 없어 만나지 못한다. 다만 한국어 문서에 괄호로 병기한 원어가 있으면 다리가 생긴다 | 교차언어 질의가 병기 없이도 정답을 찾는다 |

## 2. 자료와 저작권 (표기 규칙)

**원칙: 레포에는 본문을 넣지 않는다.** 본문은 `data/`(gitignore) 캐시에만 있다. 레포에는 식별자·URL·라이선스·해시만 둔다
(`reports/vision-sources.json`). `tests/test_vision.py::test_출처목록에_본문이_없고_라이선스가_있다`가 이 규칙을 검사한다.

| 자료 | 쓰는 방법 | 라이선스·조건 | 레포에 남는 것 |
|---|---|---|---|
| arXiv 초록(제목+초록) 3,097건 | 실험 코퍼스(V1~V3) | 메타데이터(제목·초록)는 arXiv 가 **CC0 1.0** 으로 공개한다. API 이용 규칙대로 요청 간격을 3초 이상 두었다. *Thank you to arXiv for use of its open access interoperability.* | arXiv ID·주분류·게재일·URL |
| 위키백과 ko/en 문서 | V4 교차언어 | **CC BY-SA 4.0**. 재배포하지 않고 캐시만 둔다. 저작자는 각 문서의 기여자(Wikipedia contributors)이며, 문서별 URL·revid 로 출처를 표시한다 | 문서명·revid·URL |
| 교재·서적 | **수집하지 않음**. 개념 사전(§3)을 만들 때 용어를 확인하는 배경 자료로만 썼다 | 저작권 보호 대상. 본문·도판·연습문제는 인용하지 않는다 | 서지 정보(아래)만 |
| 논문 본문(PDF) | **수집하지 않음** | 논문마다 라이선스가 다르다(arXiv 기본 라이선스는 재배포를 허락하지 않는다) | — |

배경 자료(서지 정보만 적는다. 본문은 쓰지 않았다):
- R. C. Gonzalez, R. E. Woods, *Digital Image Processing*, 4th ed., Pearson, 2018.
- R. Szeliski, *Computer Vision: Algorithms and Applications*, 2nd ed., Springer, 2022.
- OpenCV 공식 문서 <https://docs.opencv.org> (Apache 2.0). 용어 확인용이며 본문은 수집하지 않았다.
- J. Canny, "A Computational Approach to Edge Detection", *IEEE TPAMI* 8(6), 1986. D. G. Lowe, "Distinctive Image Features from Scale-Invariant Keypoints", *IJCV* 60, 2004. 개념 사전의 표현(canny·sift)을 확인하는 데 썼다.
- 검색 방법: J. J. Rocchio, "Relevance Feedback in Information Retrieval", 1971 (PRF). S. Deerwester et al., "Indexing by Latent Semantic Analysis", *JASIS* 41(6), 1990 (LSA).

## 3. 코퍼스 구성 (`scripts/fetch_vision.py`)

| 표본 | 질의 | 의도 |
|---|---|---|
| 배경 | 5개 분류의 최신 논문(주분류 = 라벨): cs.CV·eess.IV·cs.OS·cs.SE·stat.ML | 분류 실험(V3)과 일반 어휘 |
| 주제 | `(cat:cs.CV OR cat:eess.IV) AND abs:"표현"`. 개념 6개 × 표현 3~6개, 표현당 40건 | V1 의 정답 집합이 비지 않게 |
| 다의어 | `kernel`(cs.OS·stat.ML·cs.CV), `feature`(cs.SE) | V2 에서 뜻이 실제로 섞이게 |

결과는 3,097문서다(cs.CV 1,202 · eess.IV 602 · cs.SE 502 · cs.OS 417 · stat.ML 374). 주분류가 5개에 들지 않거나 초록이 200자 미만인 문서는 버렸다.

**개념 사전**(`src/vision_lexicon.py`): edge · denoise · segmentation · matching · superres · calibration. 개념마다 같은 뜻의 표현을 3~6개 둔다.
**정답 집합** = 비전 분류(cs.CV·eess.IV) 논문 중 그 개념의 표현을 하나라도 포함하는 것. 하이픈과 대소문자는 무시하고 단어 경계로 판정한다.

## 4. 측정 규칙

- TF-IDF 는 본 제출물과 같은 구현이고 설정은 `min_df=2, max_df=0.85, max_features=5000, sublinear_tf=False, smooth_idf=True, norm='l2'` 다. 전처리도 본 제출물 기본값(소문자·구두점 제거·불용어 78개)이다.
- **V1**: 표현 하나를 질의로 넣고 전체 코퍼스를 검색한다. 정답 수를 R 이라 할 때 세 지표를 잰다.
  - **R-precision**: 상위 R 건 중 정답 비율.
  - **교차 재현율@R**: *질의 표현을 포함하지 않는* 정답이 상위 R 건에 들어온 비율. 표기 차이를 넘었는지를 직접 잰다.
  - **P@10**: 상위 10건 정밀도.
  - 같은 개념의 표현끼리 상위 20건이 얼마나 겹치는지도 Jaccard 로 잰다.
  - 방법은 세 가지다: TF-IDF / TF-IDF + PRF(Rocchio α=1, β=0.75, 상위 10건 평균을 질의에 더함) / LSA(TruncatedSVD k=200).
- **V2**: 단어 w 를 포함한 문서의 분류를 뜻으로 묶는다(cs.CV·eess.IV = 합성곱 필터, cs.OS = OS 커널, stat.ML = 커널 방법 …). **뜻 순도** = 가장 큰 뜻의 비율이다. unigram 열 1개와, w 를 포함하고 5문서 이상에 나온 bigram 열 15개(문서 수 가중 평균)를 비교한다.
- **V3**: LogisticRegression, 8:2 stratify, `random_state=SEED`. 오분류 원인은 본 제출물과 같은 가중치 분해(`classify.analyze_errors`)로 태깅한다.
- **V4**: 위키백과 ko+en 을 한 코퍼스로 묶고 한국어 질의와 영어 질의로 각각 검색한다. 같은 언어 정답과 다른 언어 정답의 순위를 본다. 점수가 0 이면 공유 단어가 없어 '만날 수 없음'이다.

**한계**: 정답 집합이 사전 표현으로 정해진다. 주제 표본도 같은 표현으로 수집했다. 그래서 정답이 '사람이 판정한 관련성'은 아니고,
사전에 없는 표현(예: "gradient-based boundary")으로만 쓴 논문은 정답에서 빠진다. 이 실험이 재는 것은 **표기가 다른 같은 개념 논문에 닿는가**이다.
'관련 있는 모든 논문을 찾는가'는 재지 않는다. V2 의 뜻 라벨은 분류에서 나온 대리값이다. cs.CV 논문이 SVM 커널을 말해도 '합성곱 필터'로 센다.

## 5. 결과

### V1 동의어 — H1·H2 채택

| 방법 | R-precision | 교차 재현율@R | P@10 | 표현 간 top-20 Jaccard |
|---|---:|---:|---:|---:|
| TF-IDF | 0.483 | **0.3042** | 0.9731 | 0.0365 |
| TF-IDF + PRF | 0.6183 | **0.4835** | 0.9731 | 0.0632 |
| LSA k=200 | 0.5175 | 0.3555 | 0.9538 | 0.0329 |

- **단어 하나짜리 표현은 TF-IDF 로 정확히 0 이다**: `canny`·`sobel`·`speckle` 의 교차 재현율 0.0. `keypoint` 0.0168, `sift` 0.0227 도 거의 0 이다. 질의 단어가 없는 문서의 코사인은 수학적으로 0 이기 때문이다(테스트로 고정).
- **여러 단어 표현은 일부를 공유해서 넘어간다**: `edge detection` 0.4959. 다만 이 다리는 `edge`·`detection` 이라는 낱말 덕분이고, 같은 다리가 object detection 논문도 끌어온다.
- **같은 개념, 다른 표현 → 결과 목록이 거의 겹치지 않는다**: top-20 Jaccard 0.0365. 사용자가 어떤 단어를 고르느냐에 따라 사실상 다른 검색 엔진을 쓰는 셈이다.
- **PRF 가 가장 크게 되돌린다**: 교차 재현율 0.3042 → 0.4835(+0.18), P@10 은 그대로다. `speckle` 0.0 → 0.6897, `canny` 0.0 → 0.6235, `sift` 0.0227 → 0.5303.
  1차 결과에서 함께 나온 단어(edge·detector·image …)를 질의에 더하기 때문이다. 사전 없이 데이터에서 동의어를 배운다.
- **LSA 는 덜 되돌린다**(0.3555). P@10 은 0.9538 로 조금 떨어진다. 분야 전체의 잠재 축 200개에 질의를 투영하면 개념의 경계가 흐려진다.
- 전체 정밀도는 높고 재현율이 낮다: **BoW 는 정확하지만 좁다.**

### V2 다의어 — H3 는 열 단위로 채택, 검색 단위로는 보류

| 단어 | unigram 열 뜻 순도 | 뜻 분포 | bigram 열 가중 평균 순도 |
|---|---:|---|---:|
| kernel | **0.3857** | OS kernel 162 · conv filter 136 · kernel method 103 · other 19 | **0.7538** |
| feature | 0.7055 | image feature 357 · software feature 115 · input variable 24 · other 10 | 0.8617 |

- `kernel` 한 열에 세 뜻이 거의 같은 비율로 섞이고, idf 도 하나(2.9959)다. LR 가중치도 한 열이 세 분류에 동시에 투표한다(stat.ML +1.8709 · cs.OS +0.8966 · cs.CV +0.4248).
- bigram 은 뜻을 갈라낸다: `blur_kernel`·`os_kernel`·`kernel_estimation` 1.0, `reproducing_kernel`·`kernel_hilbert` 0.96, `feature_matching`·`local_feature` 1.0.
  **반례도 있다**: `kernel_with` 0.4286, `with_kernel` 0.4706. 불용어 목록에 `with` 가 없어서 기능어 bigram 이 생겼다. bigram 의 품질은 불용어 목록에 달려 있다.
- **맨 단어 질의는 한 뜻으로 쏠린다**: 질의 `kernel` 의 top-20 은 stat.ML 14건이다. 영상처리를 찾던 사용자도 SVM 논문을 받는다.
- **하지만 문맥 단어가 있는 질의에서는 bigram 이 거의 이득이 없었다**. 뜻 정밀도는 unigram = bigram 이었다(`convolution kernel size` 0.55, `linux kernel scheduler` 0.8, `kernel methods gaussian process` 0.75). `feature requests from users` 만 0.65 → 0.7 로 올랐다.
  이유는 질의 안의 `convolution`·`linux` 가 이미 뜻을 가르기 때문이다. `convolution kernel size` 가 0.55 에 그친 원인은 오히려 `size` 다. stat.ML 의 sample size 와 같은 열이라 **두 번째 다의어**가 생겼다.
- 분류에서는 다의어가 손해가 아니었다: `kernel` 포함 문서의 정확도 0.9186, 미포함 문서 0.867. 문서 안의 다른 단어들이 뜻을 정해 주기 때문이다.
  **다의어는 짧은 질의(검색)의 문제이고, 긴 문서(분류)의 문제는 작다.**

### V3 분류 — H4 채택

LR accuracy **0.8742**, macro F1 0.8855. bigram LR 은 0.8629 였다. 같은 5000열 예산에서는 오히려 낮다. 본 제출물의 '예산을 고정하면 bigram 이득이 사라진다'와 같은 결과다.

| 상위 혼선 | 건수 |
|---|---:|
| eess.IV → cs.CV | 34 |
| cs.CV → eess.IV | 23 |
| stat.ML → cs.CV | 5 |

오분류 78건 중 57건이 영상 두 분류 사이에서 났다. eess.IV 의 F1 은 0.7313 으로 가장 낮다. arXiv 에서 두 분류는 교차 등재가 흔해서, 단어로 가를 수 없는 **라벨 경계**다.
나머지 사례는 다른 종류의 BoW 한계를 보여 준다.
- doc 638(eess.IV → cs.SE): MRI 복원 논문인데 `agent`·`repair`·`tools` 가 소프트웨어 공학 쪽으로 밀었다. **유행 어휘가 분야를 건넌다.**
- doc 64(cs.CV → stat.ML): 최근접 이웃 분류기의 feature selection 논문이다. `error`·`covariance`·`bound` 가 통계 쪽으로 밀었다.
- doc 1012(cs.OS → stat.ML): 주식 포트폴리오 논문이 cs.OS 로 분류돼 있었다. 모델이 아니라 **라벨이 틀린** 경우다.

**태그 규칙의 이식성 문제**: 본 제출물의 '단어 반복(max ≥4회)' 태그가 78건 모두에 붙었다. 초록은 핵심어를 반복하는 글이라 20 Newsgroups 에서 정한 임계값이 여기서는 구분력이 없다.
'긴 문서'도 같은 이유로 해석하지 않는다. 오분류 태그의 임계값은 코퍼스마다 다시 정해야 한다.

### V4 한국어·교차언어 — H5 채택(비대칭), 한국어 동의어 부분은 반증

코퍼스는 위키백과 '컴퓨터 비전'·'영상 처리' 분류의 한국어 문서 102건과 그 영어판 96건이다. 질의는 한국어·영어 짝 12개다(윤곽선 검출 / edge detection 등).
토크나이저는 본 제출물의 한국어 Plan B(공백+정규식, 한글과 영문 토큰을 모두 뽑음)를 썼다.

| 방향 | 정답이 top-5 | 점수 0(공유 단어 없음) |
|---|---:|---:|
| 한국어 질의 → 한국어 정답 | 12/12 | 0 |
| 영어 질의 → 영어 정답 | 12/12 | 0 |
| **한국어 질의 → 영어 정답** | **0/12** | **12** |
| **영어 질의 → 한국어 정답** | **5/12** | 1 |

- **한국어 → 영어는 구조적으로 불가능하다**. 영어 문서에는 한글 토큰이 하나도 없어 코사인이 정확히 0 이다. 동의어 문제의 극단, 즉 '표기 체계가 다른 동의어'다.
- **영어 → 한국어는 절반 가까이 된다**. 한국어 문서의 98.04% 가 라틴 문자 단어를 포함한다. "윤곽선 검출(**edge detection**)"처럼 **괄호 안에 병기한 원어**가 다리가 된다.
  `mathematical morphology` 는 한국어 문서를 1위로, `optical flow` 는 2위로 찾았다. 다리는 한 방향뿐이다. 한국어 문서는 영어를 품지만 영어 문서는 한국어를 품지 않는다.
- **반증: 한국어 동의어는 생각보다 잘 찾았다**. `경계 검출`·`에지 검출`·`엣지 검출` 이 모두 '윤곽선 검출' 문서를 1위로 찾았다. 하지만 원인은 동의어 처리가 아니다.
  문서에 '경계'라는 토큰은 없고('경계선을' 한 덩어리로만 있음), 공통 낱말 `검출` 하나와 짧은 문서 길이(342자) 덕분이다. 점수도 0.163 으로 낮다.
  V1 의 `edge detection` 이 `detection` 으로 넘어간 것과 같은 **부분 공유**다. 한국어 문서끼리도 표기가 갈린다. 같은 개념을 '윤곽선 검출' 10건 · '에지 검출' 2건 · '경계 검출'·'엣지 검출' 0건으로 쓰고,
  그 12건 모두가 표현을 하나만 쓴다(한 표현만 쓴 문서 비율 1.0).
- **어미 1글자 축약은 이 코퍼스에서 오히려 나빴다**: 한국어 → 한국어 top-5 가 12 → 10 으로 줄었다. `수학적 형태학` 은 1위 → 12위로 밀렸다.
  `형태학`이 `형태`가 되어 '모양'이라는 일반어와 합쳐졌기 때문이다(과잉 통합). 본 제출물 NSMC 에서는 같은 계열의 축약(어미 2글자)이 accuracy 를 +4.25%p 올렸다.
  **구어체 리뷰에서는 어미를 묶어서 이득이고, 전문 용어(한자어 복합명사)에서는 손해다.** 형태소 분석이 필요한 이유가 둘 다에서 나온다.

## 6. 종합 — 가정별 판정

| 가정 | 판정 | 핵심 근거 |
|---|---|---|
| H1 동의어 → TF-IDF 실패 | **채택** | 단일 단어 질의의 교차 재현율 0.0 · 같은 개념 다른 표현의 top-20 Jaccard 0.0365 |
| H2 PRF·LSA 가 되돌림 | **채택(PRF), 부분 채택(LSA)** | 교차 재현율 0.3042 → PRF 0.4835 / LSA 0.3555, P@10 은 PRF 유지 · LSA 소폭 하락 |
| H3 다의어 → 열이 뜻을 섞음, bigram 이 가름 | **열 단위 채택, 검색 단위 보류** | kernel 순도 0.3857 → bigram 0.7538. 다만 문맥 단어가 있는 질의의 뜻 정밀도는 거의 같다 |
| H4 혼선은 영상 두 분류 사이 | **채택** | 오분류 78건 중 57건이 eess.IV ↔ cs.CV |
| H5 교차언어 단절 + 병기 다리 | **채택(비대칭)** | 한→영 0/12(점수 0) · 영→한 5/12 top-5 |
| (부수) 한국어 동의 표기 | **반증** | 공유 낱말 '검출'로 1위. 동의어 처리 덕이 아니라 부분 공유 덕이다 |

## 7. 재현

```bash
python scripts/fetch_vision.py        # data/vision_arxiv.json · data/vision_wiki.json + reports/vision-sources.json (약 10분, 네트워크 필요)
python src/vision.py                  # reports/vision.json · figures/07·08·01_confusion_vision_lr·02_metrics_vision_lr (약 30초)
python -m pytest -q tests/test_vision.py
```

수집 시점에 따라 arXiv '최신 논문' 표본이 달라진다. 숫자를 똑같이 재현하려면 `reports/vision-sources.json` 의 ID 목록과 캐시 해시를 쓴다.
