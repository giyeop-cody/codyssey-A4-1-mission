# A4-1 미션 학습 맵 — 뉴스 기사 분류·검색 (TF-IDF)

> 자동 생성(`hub/tools/gen_mission_repos.py`) · 원본: [studylog `docs/04-plan.md`](https://github.com/giyeop-cody/codyssey-A4-1-studylog/blob/main/docs/04-plan.md) ·
> 과정 전체 맵·태스크 보드는 [hub](https://github.com/giyeop-cody/codyssey-A-studylog-hub) `docs/02·03`. **이 파일은 발췌본이며 손으로 갱신하지 않는다.**
> 마지막 발췌: 2026-10-06, 허브 `docs/03-task-board.md` 의 A4-1 11개 행(기대값 → 실측 병기 · T11 ☑ = push 완료) — 위 줄의 규칙대로 보드를 다시 긁어 맞췄다(발췌 시점은 커밋 sha 가 아니라 파일로 적는다: sha 를 적으면 그 sha 를 고치려고 또 커밋을 해야 해서, 적는 순간 낡는다).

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
| A4-1-T1 | 코퍼스 구축 | `src/corpus.py` + `reports/metrics.json` | **20ng 4클래스 3,618건**(≥500 ✓·평균토큰 186.7) + 3단 폴백(캐시→다운로드→합성, 출처를 JSON에 남김) | 6 | G1 | ☑ |
| A4-1-T2 | 토크나이저 | `src/preprocess.py` + `reports/preprocess_samples.json` | 샘플 10개 눈검 ✓ · 규칙 문서화 ✓ · 자체 불용어 78단어(**not/no/nor 는 제외** — 그 결정이 뒤집은 결론이 정정 기록 4) | 3 | T1 | ☑ |
| A4-1-T3 | **검증 스크립트 먼저** | `src/tfidf.py::parity` + `scripts/check_requirements.py` | 설정 3종 명시 ✓ · **[원문] 47/47 [자체] 12/12**(+README 숫자 전수 대조), 미달 exit 1 · 동치 실패 시 어휘 집합까지 printed | 3 | T2 | ☑ |
| A4-1-T4 | TF-IDF 직접 구현 | `src/tfidf.py` (NumPy) | vs sklearn **5.551e-16 ≤ 1e-6**(기대 1.11e-16) · 어휘 사전순+동률 정렬·idf `+1` 두 함정 실측으로 확인 · 대조군 3종은 의도적으로 붉힘 | 8 | T3 | ☑ |
| A4-1-T5 | 전처리 Ablation | `reports/ablation.json` + `figures/03_ablation.png` | 6변형 0.8798~0.9116(기대 0.8125/0.8047) · 전 셀 1.0000인 쉬운 코퍼스를 **대조로 병기** · 특성예산(2000/8000열) 통제 추가 | 6 | T4 | ☑ |
| A4-1-T6 | 코사인 검색 | `src/search.py` + `reports/search.json` + `figures/06_query_scores.png` | 상위 5 `(score, doc_id, snippet)` ✓ · vs `cosine_similarity` **2.220e-16 ≤1e-10** | 5 | T4 | ☑ |
| A4-1-T7 | inverted index / BM25(선택) | `src/index.py` + `reports/bonus.json` | 문서수 7.07× 에 전체스캔 12.24× vs 역색인 2.15×(질의 1회 배율 4.31×→24.49×, min-of-5×200) + AND 후보 0~9건(top50 중 43~50 유실) · BM25 vs TF-IDF top5 교집합 **2/5**(기대 5/5 → 반증) | 4 | T6 | ☑ |
| A4-1-T8 | 분류 LR·LinearSVC | `src/classify.py` + `reports/classify.json` + `figures/01_confusion_lr.png` | 8:2 stratified·rs=42 ✓ · LR **0.9088/0.9090** · LinearSVC **0.9033** · 혼동행렬 4x4 그림 | 8 | T4 | ☑ |
| A4-1-T9 | 오분류 사례 분석 | `reports/classify.json` 의 `오분류` + `reports/analysis.md` §5 | **66건** 중 6유형 태그(유어공유 38 외) + 사례 `doc_id=50`(가중치 분해로 단어 단위) — 기대 sports->tech 6 → 실측 guns->space 13 | 6 | T8 | ☑ |
| A4-1-T10 | BoW 한계·리포트 | `README.md` 3단 구성 + `reports/analysis.md` | 전처리 근거·검증 설정 명시 ✓ · 목표 5문장 대응표 §0 ✓ · 한계 §③(어순·반복·부정범위 → A6 연결) | 6 | T9 | ☑ |
| A4-1-T11 | 제출 준비 | README + `main.py`(안A CLI) + `Searcher.search`(안B) | `pytest` **21 passed**(STRICT 포함, skip 0) · 자가채점 [원문] 47/47 → **단 push 는 미완**: `origin` url 이 사라져 있었다(스냅샷이 `.git/config` 를 보존하지 않는다) → `tools/restore-remotes.sh` 로 4레포 복원, **원격 동기화 완료(10-06)**: 스냅 커밋을 원격 `b1dab5e` 위에 이어 붙여 push → `main@28cff4a`(내용 커밋), 로컬=원격 0 0 · 클론 재현 검증(`git archive HEAD` → `data/` 없이 `pytest` 21 passed) | 3 | T10 | ☑ |

## 4. 위험 · Plan B (studylog 04-plan 의 원본 표를 그대로 옮긴 것)

| 위험 | 대응 |
|---|---|
| 시간 초과 | 보너스 삭제, P2·P5·P7은 절대 축소 금지(핵심 채점) |

## 5. 진행 규칙 (세 개만)

1. 검증 파일(테스트·표)을 **먼저** 만든다. `tests/` 가 이 레포의 1번 산출물이다.
2. 리포트에 적는 모든 숫자는 이 레포가 실행해서 만든 파일(`reports/*`)에서 복사한다. 예상치는 '예상'으로 적는다.
3. 명세 최소치에 못 미치면 숨기지 않고 갭 표를 README에 둔다.
