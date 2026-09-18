# A4-1 미션 학습 맵 — 뉴스 기사 분류·검색 (TF-IDF)

> 자동 생성(`hub/tools/gen_mission_repos.py`) · 원본: [studylog `docs/04-plan.md`](https://github.com/giyeop-cody/codyssey-A4-1-studylog/blob/main/docs/04-plan.md) ·
> 과정 전체 맵·태스크 보드는 [hub](https://github.com/giyeop-cody/codyssey-A-studylog-hub) `docs/02·03`. **이 파일은 발췌본이며 손으로 갱신하지 않는다.**

## 1. 단계 (시간·산출물·Done)

| 단계 | 시간 | 산출물 | Done |
|---|---|---|---|
| P0 데이터·토큰화 | 8h | `corpus/`, `tokenize.py` | 500문서+라벨, 토큰 샘플 10개 눈검 |
| P1 **검증 스크립트** | 4h | `verify_tfidf.py` (3설정) | 실패 출력 자체가 todo 리스트가 됨 |
| P2 TF-IDF 구현 | 10h | `tfidf.py` | 1e-6 통과(E1 재현) |
| P3 전처리 Ablation | 8h | 표 4변동 × acc/F1/차원 | 전부 1.0이면 **코퍼스를 어렵게**(실제로 함) |
| P4 검색 | 8h | `search.py` + 상위5 출력 | sklearn 대비 1e-10, 스니펫 포맷 |
| P5 분류 | 10h | `classify.py` LR/LinearSVC, 8:2, rs=42 | acc/F1/혼동행렬 |
| P6 오분류 분석 | 8h | 사례 5~10건 + 유형 | '어휘만 같고 의미 다른' 케이스 확보 |
| P7 리포트 | 8h | 전처리 근거·BoW 한계·검증 설정 명시 | 목표 5개 문장 대응 확인 |
| P8 제출 준비 | 4h | README, 재현 커맨드, 체크 ALL PASS | 클린 venv 실행 |
| 보너스(역색인/BM25/n-gram) | 2h | 표 | 미수행 명시 가능 |

## 2. 통과 게이트 — 이 숫자가 나오면 끝

| 미션 | 게이트 | 통과 조건(측정) | 근거 실측값 |
|---|---|---|---|
| A4-1 | G1 수치 동치 | vs sklearn 최대절대오차 ≤1e-6 (3설정 명시) | 실측 **1.11e-16** PASS |
| | G2 Ablation 의미 | 코퍼스가 쉬우면 결과도 무의미 → 난이도 조정 후 표 | acc **0.8125 / 0.8047**, 차원 120/136, 오분류 24/128 |
| | G3 오류 해석 | 혼동행렬 + 상위 혼선 3개 | sports→tech 6, science→tech 4, tech→business 3 |

## 3. 태스크 보드 (이 미션분)

| ID | 태스크 | 산출물 | 완료 기준 | h | 선행 | 상태 |
|---|---|---|---|---|---|---|
| A4-1-T1 | 코퍼스 구축 | `corpus/` 500문서+라벨 | 주제 혼합(쉬운 코퍼스는 Ablation을 1.0000으로 만든다 — 실제로 겪음) | 6 | G1 | ☐ |
| A4-1-T2 | 토크나이저 | `tokenize.py` | 토큰 샘플 10개 눈검 + 규칙 문서화 | 3 | T1 | ☐ |
| A4-1-T3 | **검증 스크립트 먼저** | `verify_tfidf.py` | 실패 출력이 todo 리스트가 됨. 설정 3종(sublinear/smooth/norm) 명시 | 3 | T2 | ☐ |
| A4-1-T4 | TF-IDF 직접 구현 | `tfidf.py` | vs sklearn ≤1e-6(기대 **1.11e-16**). 함정 2개: **어휘 사전순 정렬**, idf 분자 `+1` | 8 | T3 | ☐ |
| A4-1-T5 | 전처리 Ablation | 표 4변동 × acc/F1/차원 | 기대 0.8125/0.8047, 차원 120/136. 전 셀 1.0000이면 코퍼스 난이도 실패로 간주 | 6 | T4 | ☐ |
| A4-1-T6 | 코사인 검색 | `search.py` + 스니펫 | 상위 5 출력, sklearn 대비 1e-10 | 5 | T4 | ☐ |
| A4-1-T7 | inverted index / BM25(선택) | 비교 메모 | 실측 5.6배/4.8배 + AND 후보 축소로 인한 리콜 손실을 함께 | 4 | T6 | ☐ |
| A4-1-T8 | 분류 LR·LinearSVC | `classify.py` | 8:2, random_state=42, acc/F1/혼동행렬 | 8 | T4 | ☐ |
| A4-1-T9 | 오분류 사례 분석 | 사례 5~10건 | 상위 혼선 3(sports→tech 6 / science→tech 4 / tech→business 3) 수준으로 유형화 | 6 | T8 | ☐ |
| A4-1-T10 | BoW 한계·리포트 | `report.md` | 전처리 근거 + 검증 설정 명시, 목표 5문장 대응 | 6 | T9 | ☐ |
| A4-1-T11 | 제출 준비 | README | 클린 venv, 체크 ALL PASS | 3 | T10 | ☐ |

## 4. 위험 · Plan B (studylog 04-plan 의 원본 표를 그대로 옮긴 것)

| 위험 | 대응 |
|---|---|
| 시간 초과 | 보너스 삭제, P2·P5·P7은 절대 축소 금지(핵심 채점) |

## 5. 진행 규칙 (세 개만)

1. 검증 파일(테스트·표)을 **먼저** 만든다. `tests/` 가 이 레포의 1번 산출물이다.
2. 리포트에 적는 모든 숫자는 이 레포가 실행해서 만든 파일(`reports/*`)에서 복사한다. 예상치는 '예상'으로 적는다.
3. 명세 최소치에 못 미치면 숨기지 않고 갭 표를 README에 둔다.

