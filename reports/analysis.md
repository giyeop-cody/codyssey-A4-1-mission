# A4-1 리포트 — TF-IDF 문서 검색·분류 (실행으로 만든 숫자만)

> `scripts/run_all.py` 가 생성했다. 코퍼스: **20ng** (3618문서 · 4클래스 · 캐시(data/20ng.json)) · 환경: python 3.13.14 / numpy 2.3.5 / scikit-learn 1.6.1

## 0. 미션 §3 목표 5문장 ↔ 이 리포트의 답

| 목표 | 답의 위치 | 한 줄 답 |
|---|---|---|
| 토큰화(Tokenization)의 목적·언어별 차이 | §1·§6 | 토큰화는 '비교 가능한 단위를 정하는' 일이다. 한국어는 어미 변화로 같은 의미가 수십 개의 열로 쪼개진다(§6 실측) |
| TF·IDF·TF-IDF 수식 | §1 설정·§2 | tf=문서 내 빈도(선택 1+log), idf=log((1+N)/(1+df))+1, 곱한 뒤 행 정규화 |
| 코사인 유사도의 내적·정규화 원리 | §3 | 정규화된 행렬에서 내적이 곧 코사인이다. 정규화를 빼면 1을 넘는 점수가 나온다 |
| BoW 가 어순·문맥을 못 보는 한계 | §4 오분류·§7 | 같은 단어 집합 = 같은 벡터. '개가 사람을 물었다'와 '사람이 개를 물었다'의 TF 벡터는 완전히 같다 |
| 전처리 기준 설계 근거 | §2 Ablation | 구두점 제거(+2.8%p) > 불용어 제거(+0.4%p), 그리고 이건 max_df=0.85 캡 아래에서만 성립한다 |

## 1. 요구 2 — sklearn 과 동치인가 (3설정, 어휘 선정 규칙 포함)

| sublinear_tf | smooth_idf | norm | 어휘동일 | 차원 | 최대절대오차 | 요구 ≤1e-6 | 대조군(등장순 어휘) |
|---|---|---|---|---|---|---|---|
| False | True | l2 | True | 3618×2000 | 5.551e-16 | True | 9.821e-01 |
| True | True | l2 | True | 3618×2000 | 2.220e-16 | True | 6.392e-01 |
| False | False | None | True | 3618×2000 | 0.000e+00 | True | 2.161e+03 |

- idf 의 `+1` 을 빼면 오차가 **2.004e-01** 로 커진다 → 이 검사가 수식을 실제로 본다는 증거.
- min_df/max_df/max_features 를 거친 **어휘 집합**도 sklearn 과 동일(True).
- 합성 코퍼스(무제약 어휘 121열)에서도 0.000e+00 — 실데이터·합성 모두 통과.

## 2. 요구 1 — 전처리 설계 근거(Ablation, 8:2 · random_state=42 · lr)

### 20ng(실데이터)  ← 채점 대상

| 변형 | 전처리 | 어휘 수(캡 이전) | 사용 열 | accuracy | macro F1 | 오분류 | 근거 |
|---|---|---:|---:|---:|---:|---:|---|
| 불용어+구두점 제거(기본) | lower+구두점제거+불용어제거 | 12905 | 2000 | 0.9088 | 0.9090 | 66 | 선정 기준: 기능어는 df 가 높아 차원만 늘리고 주제 정보를 안 싣는다 |
| 불용어 유지 | lower+구두점제거 | 12982 | 2000 | 0.9033 | 0.9033 | 70 | 차원 증가·idf 하위 어휘 오염을 본다 |
| 구두점 유지 | lower+불용어제거 | 14818 | 2000 | 0.8798 | 0.8803 | 87 | don't·pp.·3-d 가 토큰으로 남는다 — 제거 범위 설계의 대조군 |
| 그대로(lower 만) | lower | 14895 | 2000 | 0.8826 | 0.8826 | 85 | 하한선 대조군 |
| 여기에 bigram | lower+구두점제거+불용어제거+bigram | 32981 | 2000 | 0.9116 | 0.9117 | 64 | 어순 정보를 인접 2그람으로 부분 회복 — BoW 한계에 대한 실험적 답 |
| sklearn 내장 불용어 목록 | lower+구두점제거+불용어제거+불용어목록=sklearn | 12686 | 2000 | 0.9061 | 0.9063 | 68 | 내 목록 주장의 대조군 — 목록 자체를 바꾸면 성능이 얼마나 움직이나 |

### synthetic mix=0(쉬운 코퍼스)  ← 무의미함의 증거(왜 저쪽 표를 믿는가)

| 변형 | 어휘 수(캡 이전) | accuracy |
|---|---:|---:|
| 불용어+구두점 제거(기본) | 121 | 1.0000 |
| 불용어 유지 | 135 | 1.0000 |
| 구두점 유지 | 121 | 1.0000 |
| 그대로(lower 만) | 135 | 1.0000 |
| 여기에 bigram | 505 | 1.0000 |
| sklearn 내장 불용어 목록 | 104 | 1.0000 |

→ 쉬운 코퍼스는 전 셀 1.0000 이다(True). 그래서 실데이터 표만 성능 근거로 쓴다.

### 특성 예산 통제(studylog 05 의 남은 질문: bigram 은 도움이 되는가)

| max_features | 특성 | 차원 | accuracy | macro F1 | 오분류 |
|---:|---|---:|---:|---:|---:|
| 2000 | unigram | 2000 | 0.9088 | 0.9090 | 66 |
| 2000 | bigram | 2000 | 0.9116 | 0.9117 | 64 |
| 8000 | unigram | 8000 | 0.9434 | 0.9436 | 41 |
| 8000 | bigram | 8000 | 0.9309 | 0.9311 | 50 |

- 부호 전환: True — 비교는 '같은 예산' 에서만 의미가 있다. 예산을 고정하면 새 특성 유형은 기존 특성을 밀어낸다.

## 3. 요구 3 — 검색 (코사인 직접 계산)

- 차원 3618×2000 · sklearn `cosine_similarity` 대비 최대오차 **2.220e-16** (요구 1e-10: True)

| 쿼리 | top5 (score · 라벨 · 스니펫 앞 60자) |
|---|---|
| the team won the championship in overtime | 0.5434 · rec.sport.baseball · …roger, but we can make a pretty good estimate. i won't clai<br>0.5170 · rec.sport.baseball · …e that alfredo griffin could bring something to a team that<br>0.5131 · rec.sport.baseball · …turns last year. how could you possibly know what team he w<br>0.3969 · rec.sport.baseball · …flat, you have to consider what is happening on a team-by-t<br>0.3765 · rec.sport.baseball · er..yes. if manny lee was on your team last year, your team  |
| rocket launch to the international space station | 0.3572 · sci.space · commercial space news/space technology investor number 22 th<br>0.3517 · sci.space · : >the single launch core station concept. a shuttle externa<br>0.3417 · sci.space · a brief political/cultural item. radio station wgms in washi<br>0.3126 · sci.space · …ver. many of the topics recently discussed on sci.space are<br>0.3066 · sci.space · ------- blind-carbon-copy to: spacenews@austen.rand.org, cti |
| graphics card memory bandwidth for rendering | 0.4491 · comp.graphics · …"invalid normal array" error 3ds gives you while rendering?<br>0.3645 · comp.graphics · yes. there are many methods of rendering, raytracing is one <br>0.3135 · comp.graphics · this happens when your x server has run out of memory. you n<br>0.2817 · comp.graphics · …n get a vga passthrough? i want to hook up my vga card to m<br>0.2781 · comp.graphics · …so far i looked at the ati gup vlb as my favorite graphics- |
| company reported quarterly earnings above expectations | 0.3030 · comp.graphics · i worked in support for a while at a company and we had prob<br>0.2752 · sci.space · …roven you saw the right stuff. however, as i said above, it<br>0.2700 · sci.space · …e any or all of the following as an answer to the above:<br>0.2454 · talk.politics.guns · …argument until i read the following. the facts as reported <br>0.2059 · sci.space · …i believe that my former employer hughes aircraft company h |
| gun control legislation debate in congress | 0.5066 · talk.politics.guns · …eastwood line in "pink cadillac" - "i believe in gun contro<br>0.4594 · talk.politics.guns · …subdirectory bills are stored in was moved from "congress" <br>0.3705 · talk.politics.guns · …roughout 1992 but what actually happened to it in congress?<br>0.3626 · talk.politics.guns · …. note that texas isn't unique in this "more with-gun death<br>0.3314 · talk.politics.guns · …just miss the point. by your methods, i can prove gun contr |

## 4. 요구 4 — 분류와 오분류 원인

| 모델 | accuracy | macro F1 | train/test |
|---|---:|---:|---|
| lr | 0.9088 | 0.9090 | 2894/724 |
| linearsvc | 0.9033 | 0.9036 | 2894/724 |

혼동행렬(LR · 행=true · 열=predicted):

| true\pred | comp.graphics | rec.sport.baseball | sci.space | talk.politics.guns | 행합 |
|---|---:|---:|---:|---:|---:|
| comp.graphics | 165 | 3 | 12 | 4 | 184 |
| rec.sport.baseball | 2 | 174 | 2 | 3 | 181 |
| sci.space | 10 | 3 | 166 | 7 | 186 |
| talk.politics.guns | 3 | 4 | 13 | 153 | 173 |
- 상위 혼선: talk.politics.guns→sci.space 13, comp.graphics→sci.space 12, sci.space→comp.graphics 10
- 오분류 66/724건 (요구 ≥5건: True)

| 유형 | 건수 |
|---|---:|
| 유어 공유(주제 어휘가 두 클래스에 동시에 흔함) | 38 |
| 라벨 경계(두 클래스 대표 어휘를 각 2개 이상 포함) | 20 |
| 단일 유어 주도(몇 개 단어가 결정을 뒤집음) | 15 |
| 드문 어휘 편중(어휘 밖 토큰 ≥50%) | 14 |
| 단어 반복(max ≥4회 · BoW 는 어순·역할을 모름) | 10 |
| 긴 문서(길이 상위 10% · BoW 는 길이를 모른다) | 2 |

**사례 3건(가중치 분해)**

| true→pred | pred 로 민 단어(기여 · 그 클래스 포함율) | 태그 |
|---|---|---|
| doc_id=50 · sci.space→comp.graphics | line(0.307·9.1%), d(0.208·13.2%), systems(0.203·6.9%) | 유어 공유(주제 어휘가 두 클래스에 동시에 흔함) |
| doc_id=54 · comp.graphics→sci.space | test(0.401·4.7%), one(0.163·28.3%), anyway(0.046·2.6%) | 유어 공유(주제 어휘가 두 클래스에 동시에 흔함) |
| doc_id=137 · comp.graphics→rec.sport.baseball | list(0.303·4.8%), post(0.219·6.5%), could(0.161·16.2%) | 유어 공유(주제 어휘가 두 클래스에 동시에 흔함)/라벨 경계(두 클래스 대표 어휘를 각 2개 이상 포함) |

## 5. 보너스 1·2·3

| TF 변형 | accuracy | macro F1 | top5 중복도(vs raw) |
|---|---:|---:|---:|
| raw | 0.9088 | 0.9090 | — |
| log | 0.9102 | 0.9103 | 0.72 |
| double | 0.5566 | 0.5016 | 0.36 |

- BM25(k1=1.5, b=0.75): top5 교집합 2/5(비율 0.4), 평균 순위이동 58.56 · 문서길이 CV=3.363 (p10·p50·p90 = 16·52·215)
  - b 규칙에 **대입해서** 내린 판정: CV ≤ threshold 이면 b 효과 무시(꺼도 순위가 거의 안 바뀐다) / 실측 CV 3.363 vs 임계 0.3 → CV 가 임계보다 크므로 b 는 순위를 흔든다 — 반드시 병기해야 한다(실측 순위이동을 보라) (probe 단계에서는 이 규칙의 조건을 확인하지 않고 '5/5 교집합'을 b 무의미로 옮겨 적었다 — §정정)

| n_docs | 전체스캔 ms | 역색인AND ms | 배율 | AND후보 | top50 중 놓친건 |
|---:|---:|---:|---:|---:|---:|
| 512 | 0.1522 | 0.03533 | 4.31× | 0 | 50 |
| 1024 | 0.2954 | 0.04247 | 6.96× | 0 | 50 |
| 2048 | 0.6745 | 0.05574 | 12.1× | 8 | 44 |
| 3618 | 1.8622 | 0.07604 | 24.49× | 9 | 43 |
  - 질의 단어 중 일부만 가진 관련 문서를 통째로 버린다(재현율 손실) · 문서수 7.07× 늘 때 전체스캔 12.24×(≈선형) vs 역색인 2.15×(완만) · 문서가 n배 늘 때 전체 스캔은 대략 n배(선형)로 늘고 역색인은 그보다 완만하게 늘어난다. '몇 배 빠르다'는 이 3개를 함께 봐야 하며, 런마다 요동한다(이 파일의 값만 인용한다).

## 6. 한국어 Plan B — '왜 달라지는가'의 답

- 환경 확인: Plan B(공백+정규식) 사용 — 미션이 명시적으로 허용, 단 차이를 측정해야 한다 (java: openjdk version "11" 2018-09-25 · mecab: 없음)

| 토크나이저 | 총토큰 | 어휘 수 | 동일라벨 코사인 | 이기간 코사인 | 구분력 | accuracy | macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 공백+정규식(Plan B) | 31851 | 1747 | 0.0081 | 0.0037 | 0.0044 | 0.6937 | 0.6931 |
| Plan B + 어미2글자축약 | 30968 | 1633 | 0.0070 | 0.0049 | 0.0021 | 0.7362 | 0.7358 |
| 불용어 유지(대조) | 32944 | 1772 | 0.0092 | 0.0032 | 0.0060 | 0.7037 | 0.7032 |

- 어휘 쪼개짐 증거(앞 2글자 기준 표면형 수): 영화* 36종, 재미* 34종, 감동* 26종, 생각* 20종, 너무* 20종, 재밌* 17종

## 7. BoW 한계(목표 4번) — 이 리포트의 결론 문장

모델은 '주제'를 본 게 아니라 **그 주제가 자주 빌려 쓰는 어휘의 집합**을 봤다. 어순·부정 범위·단어 역할을 모르기 때문에, 위 표의 첫 사례가 그 증거다 — 공유 어휘 몇 개가 결정을 뒤집는다. §4 의 기여도 분해가 그 문장 하나의 계산이고, 그래서 이 레포는 BoW 한계를 '느낌'이 아니라 (단어, 기여도, 두 클래스의 문서포함율) triples 로 보고한다.
