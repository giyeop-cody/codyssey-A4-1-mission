# A4-1 리포트 — TF-IDF 문서 검색·분류 (실행으로 만든 숫자만)

> `scripts/run_all.py` 가 생성했다. 코퍼스: **20ng** (3618문서 · 4클래스 · 캐시(data/20ng.json)) · 환경: python 3.13.18 / numpy 2.5.3 / scikit-learn 1.9.1

## 0. 미션 §3 목표 5문장 ↔ 이 리포트의 답

| 목표 | 답의 위치 | 한 줄 답 |
|---|---|---|
| 토큰화(Tokenization)의 목적·언어별 차이 | §1·§6 | 토큰화는 '비교 가능한 단위를 정하는' 일이다. 한국어는 어미 변화로 같은 의미가 수십 개의 열로 쪼개진다(§6 실측) |
| TF·IDF·TF-IDF 수식 | §1 설정·§2 | tf=문서 내 빈도(선택 1+log), idf=log((1+N)/(1+df))+1, 곱한 뒤 행 정규화 |
| 코사인 유사도의 내적·정규화 원리 | §3 | 정규화된 행렬에서 내적이 곧 코사인이다. 정규화를 빼면 1을 넘는 점수가 나온다 |
| BoW 가 어순·문맥을 못 보는 한계 | §4 오분류·§7 | 같은 단어 집합 = 같은 벡터. '개가 사람을 물었다'와 '사람이 개를 물었다'의 TF 벡터는 완전히 같다 |
| 전처리 기준 설계 근거 | §2 Ablation | 구두점 제거(+2.21%p) · 불용어 제거(+0.83%p) — 기본 대비 그 단계를 뺀 변형의 차이. 이건 max_df=0.85·max_features=2000 캡 아래에서만 성립한다 |

## 1. 요구 2 — sklearn 과 동치인가 (3설정, 어휘 선정 규칙 포함)

| sublinear_tf | smooth_idf | norm | 어휘동일 | 차원 | 최대절대오차 | 요구 ≤1e-6 | 대조군(등장순 어휘) |
|---|---|---|---|---|---|---|---|
| False | True | l2 | True | 3618×2000 | 4.441e-16 | True | 9.821e-01 |
| True | True | l2 | True | 3618×2000 | 1.665e-16 | True | 6.392e-01 |
| False | False | None | True | 3618×2000 | 0.000e+00 | True | 2.161e+03 |

- idf 의 `+1` 을 빼면 오차가 **1.485e-01** 로 커진다 → 이 검사가 수식을 실제로 본다는 증거.
- min_df/max_df/max_features 를 거친 **어휘 집합**도 sklearn 과 동일(True).
- 합성 코퍼스(무제약 어휘 116열)에서도 0.000e+00 — 실데이터·합성 모두 통과.

## 2. 요구 1 — 전처리 설계 근거(Ablation, 8:2 · random_state=42 · lr)

### 20ng(실데이터)  ← 채점 대상

| 변형 | 전처리 | 어휘 수(캡 이전) | 사용 열 | accuracy | macro F1 | 오분류 | 근거 |
|---|---|---:|---:|---:|---:|---:|---|
| 불용어+구두점 제거(기본) | lower+구두점제거+불용어제거 | 12855 | 2000 | 0.9116 | 0.9118 | 64 | 선정 기준: 기능어는 df 가 높아 차원만 늘리고 주제 정보를 안 싣는다 |
| 불용어 유지 | lower+구두점제거 | 12982 | 2000 | 0.9033 | 0.9033 | 70 | 차원 증가·idf 하위 어휘 오염을 본다 |
| 구두점 유지 | lower+불용어제거 | 14768 | 2000 | 0.8895 | 0.8900 | 80 | don't·pp.·3-d 가 토큰으로 남는다 — 제거 범위 설계의 대조군 |
| 그대로(lower 만) | lower | 14895 | 2000 | 0.8826 | 0.8826 | 85 | 하한선 대조군 |
| 여기에 bigram | lower+구두점제거+불용어제거+bigram | 29899 | 2000 | 0.9102 | 0.9105 | 65 | 어순 정보를 인접 2그람으로 부분 회복 — BoW 한계에 대한 실험적 답 |
| sklearn 내장 불용어 목록 | lower+구두점제거+불용어제거+불용어목록=sklearn | 12686 | 2000 | 0.9061 | 0.9063 | 68 | 내 목록 주장의 대조군 — 목록 자체를 바꾸면 성능이 얼마나 움직이나 |

### synthetic mix=0(쉬운 코퍼스)  ← 무의미함의 증거(왜 저쪽 표를 믿는가)

| 변형 | 어휘 수(캡 이전) | accuracy |
|---|---:|---:|
| 불용어+구두점 제거(기본) | 116 | 1.0000 |
| 불용어 유지 | 135 | 1.0000 |
| 구두점 유지 | 116 | 1.0000 |
| 그대로(lower 만) | 135 | 1.0000 |
| 여기에 bigram | 495 | 1.0000 |
| sklearn 내장 불용어 목록 | 104 | 1.0000 |

→ 쉬운 코퍼스는 전 셀 1.0000 이다(True). 그래서 실데이터 표만 성능 근거로 쓴다.

### 특성 예산 통제(bigram 은 도움이 되는가 — 예산을 바꿔 다시 잰다)

| max_features | 특성 | 차원 | accuracy | macro F1 | 오분류 |
|---:|---|---:|---:|---:|---:|
| 2000 | unigram | 2000 | 0.9116 | 0.9118 | 64 |
| 2000 | bigram | 2000 | 0.9102 | 0.9105 | 65 |
| 8000 | unigram | 8000 | 0.9351 | 0.9354 | 47 |
| 8000 | bigram | 8000 | 0.9309 | 0.9311 | 50 |

- 부호 전환: False — 비교는 '같은 예산' 에서만 의미가 있다. 예산을 고정하면 새 특성 유형은 기존 특성을 밀어낸다.

## 3. 요구 3 — 검색 (코사인 직접 계산)

- 차원 3618×2000 · sklearn `cosine_similarity` 대비 최대오차 **1.110e-16** (요구 1e-10: True)

| 쿼리 | top5 (score · 라벨 · 스니펫 앞 60자) |
|---|---|
| the team won the championship in overtime | 0.5516 · rec.sport.baseball · …roger, but we can make a pretty good estimate. i won't clai<br>0.5309 · rec.sport.baseball · …e that alfredo griffin could bring something to a team that<br>0.5227 · rec.sport.baseball · …turns last year. how could you possibly know what team he w<br>0.4017 · rec.sport.baseball · …flat, you have to consider what is happening on a team-by-t<br>0.3825 · comp.graphics · …the stealth from what i've heard is that diamond won't tell |
| rocket launch to the international space station | 0.3651 · sci.space · commercial space news/space technology investor number 22 th<br>0.3621 · sci.space · : >the single launch core station concept. a shuttle externa<br>0.3388 · sci.space · a brief political/cultural item. radio station wgms in washi<br>0.3135 · sci.space · …ver. many of the topics recently discussed on sci.space are<br>0.3078 · sci.space · ------- blind-carbon-copy to: spacenews@austen.rand.org, cti |
| graphics card memory bandwidth for rendering | 0.4833 · comp.graphics · yes. there are many methods of rendering, raytracing is one <br>0.4724 · comp.graphics · …"invalid normal array" error 3ds gives you while rendering?<br>0.3218 · comp.graphics · this happens when your x server has run out of memory. you n<br>0.2975 · comp.graphics · …r information on how to directly manipulate video memory. i<br>0.2857 · comp.graphics · …hich is under warranty and my trident 8900c video card is s |
| company reported quarterly earnings above expectations | 0.2934 · talk.politics.guns · …argument until i read the following. the facts as reported <br>0.2730 · comp.graphics · i worked in support for a while at a company and we had prob<br>0.2588 · sci.space · …f regarding regular operation that belongs to the company a<br>0.2373 · sci.space · …i believe that my former employer hughes aircraft company h<br>0.2365 · sci.space · this activity is regularly reported in ron's interesting pos |
| gun control legislation debate in congress | 0.5286 · talk.politics.guns · …eastwood line in "pink cadillac" - "i believe in gun contro<br>0.4518 · talk.politics.guns · …subdirectory bills are stored in was moved from "congress" <br>0.3818 · talk.politics.guns · …roughout 1992 but what actually happened to it in congress?<br>0.3698 · talk.politics.guns · …. note that texas isn't unique in this "more with-gun death<br>0.3491 · talk.politics.guns · …just miss the point. by your methods, i can prove gun contr |

## 4. 요구 4 — 분류와 오분류 원인

| 모델 | accuracy | macro F1 | train/test |
|---|---:|---:|---|
| lr | 0.9116 | 0.9118 | 2894/724 |
| linearsvc | 0.9006 | 0.9007 | 2894/724 |

혼동행렬(LR · 행=true · 열=predicted):

| true\pred | comp.graphics | rec.sport.baseball | sci.space | talk.politics.guns | 행합 |
|---|---:|---:|---:|---:|---:|
| comp.graphics | 168 | 2 | 10 | 4 | 184 |
| rec.sport.baseball | 2 | 170 | 3 | 6 | 181 |
| sci.space | 8 | 4 | 166 | 8 | 186 |
| talk.politics.guns | 3 | 3 | 11 | 156 | 173 |
- 상위 혼선: talk.politics.guns→sci.space 11, comp.graphics→sci.space 10, sci.space→talk.politics.guns 8
- 오분류 64/724건 (요구 ≥5건: True)

| 유형 | 건수 |
|---|---:|
| 유어 공유(주제 어휘가 두 클래스에 동시에 흔함) | 29 |
| 드문 어휘 편중(어휘 밖 토큰 ≥50%) | 18 |
| 라벨 경계(두 클래스 대표 어휘를 각 2개 이상 포함) | 18 |
| 단일 유어 주도(몇 개 단어가 결정을 뒤집음) | 17 |
| 단어 반복(max ≥4회 · BoW 는 어순·역할을 모름) | 10 |
| 긴 문서(길이 상위 10% · BoW 는 길이를 모른다) | 2 |

**사례 3건(가중치 분해)**

| true→pred | pred 로 민 단어(기여 · 그 클래스 포함율) | 태그 |
|---|---|---|
| doc_id=39 · rec.sport.baseball→sci.space | et(0.171·1.9%), class(0.144·2.1%), done(0.144·7.5%) | 유어 공유(주제 어휘가 두 클래스에 동시에 흔함) |
| doc_id=50 · sci.space→comp.graphics | line(0.287·9.1%), systems(0.178·6.9%), wouldn(0.101·1.0%) | 유어 공유(주제 어휘가 두 클래스에 동시에 흔함) |
| doc_id=54 · comp.graphics→sci.space | test(0.396·4.7%), one(0.181·28.3%), anyway(0.046·2.6%) | 유어 공유(주제 어휘가 두 클래스에 동시에 흔함) |

## 5. 보너스 1·2·3

| TF 변형 | accuracy | macro F1 | top5 중복도(vs raw) |
|---|---:|---:|---:|
| raw | 0.9116 | 0.9118 | — |
| log | 0.9116 | 0.9117 | 0.72 |
| double | 0.5552 | 0.5007 | 0.44 |

- BM25(k1=1.5, b=0.75): top5 교집합 질의 평균 1.4/5(비율 0.28), 평균 순위이동 70.12 · 문서길이 CV=3.441 (p10·p50·p90 = 15·47·196)
  - b 규칙에 **대입해서** 내린 판정: CV ≤ threshold 이면 b 효과 무시(꺼도 순위가 거의 안 바뀐다) / 실측 CV 3.441 vs 임계 0.3 → CV 가 임계보다 크므로 b 는 순위를 흔든다 — 반드시 병기해야 한다(실측 순위이동을 보라) (probe 단계에서는 이 규칙의 조건을 확인하지 않고 '5/5 교집합'을 b 무의미로 옮겨 적었다 — §정정)

| n_docs | 전체스캔 ms | 역색인AND ms | 배율 | AND후보 | top50 중 놓친건 |
|---:|---:|---:|---:|---:|---:|
| 512 | 0.0542 | 0.02472 | 2.19× | 0 | 50 |
| 1024 | 0.1942 | 0.03322 | 5.84× | 0 | 50 |
| 2048 | 0.6134 | 0.05236 | 11.72× | 8 | 44 |
| 3618 | 1.1101 | 0.07737 | 14.35× | 9 | 44 |
  - 질의 단어 중 일부만 가진 관련 문서를 통째로 버린다(재현율 손실) · 문서수 7.07× 늘 때 전체스캔 20.48× vs 역색인 3.13×(완만) · 전체 스캔은 문서 수에 비례하는 일(행마다 내적)을 하고, 역색인은 질의어의 포스팅만 본다. 다만 이 규모(수천 건·NumPy 행렬곱)에서는 고정 비용이 섞여 측정 배율이 문서 증가배율보다 작게 나올 수 있다. '몇 배 빠르다'는 이 3개를 함께 봐야 하며, 런마다 요동한다(이 파일의 값만 인용한다).

## 6. 한국어 Plan B — '왜 달라지는가'의 답

- 환경 확인: Plan B(공백+정규식) 사용 — 미션이 명시적으로 허용, 단 차이를 측정해야 한다 (java: openjdk version "21.0.13.1" 2026-11-17 · mecab: 없음)

| 토크나이저 | 총토큰 | 어휘 수 | 동일라벨 코사인 | 이기간 코사인 | 구분력 | accuracy | macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 공백+정규식(Plan B) | 31851 | 1747 | 0.0081 | 0.0037 | 0.0044 | 0.6937 | 0.6931 |
| Plan B + 어미2글자축약 | 30968 | 1633 | 0.0070 | 0.0049 | 0.0021 | 0.7362 | 0.7358 |
| 불용어 유지(대조) | 32944 | 1772 | 0.0092 | 0.0032 | 0.0060 | 0.7037 | 0.7032 |

- 어휘 쪼개짐 증거(앞 2글자 기준 표면형 수): 영화* 36종, 재미* 34종, 감동* 26종, 생각* 20종, 너무* 20종, 재밌* 17종

## 7. BoW 한계(목표 4번) — 이 리포트의 결론 문장

모델은 '주제'를 본 게 아니라 **그 주제가 자주 빌려 쓰는 어휘의 집합**을 봤다. 어순·부정 범위·단어 역할을 모르기 때문에, 위 표의 첫 사례가 그 증거다 — 공유 어휘 몇 개가 결정을 뒤집는다. §4 의 기여도 분해가 그 문장 하나의 계산이고, 그래서 이 레포는 BoW 한계를 '느낌'이 아니라 (단어, 기여도, 두 클래스의 문서포함율) triples 로 보고한다.
