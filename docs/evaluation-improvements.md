# A4-1 평가 항목에 맞춘 산출물 개선

작성일: 2026-10-11

기존 제출물과 evalmap을 대조한 차이를 코드·산출물·재실행 근거로 보완했다. 성능이 낮은 대조군도 보고하고, 과제 조건의 수학적 충돌이나 실기기 미검증을 성공으로 바꾸지 않는다.

## 검증

`python -m pytest -q` — 22 passed in 6.22s

실행 수치는 아래 재현 명령과 리포트에서 확인한다.

## Q1-02, Q4-04 — 검색 품질 측정 보강

**문항 Q1-02**: 코사인 유사도가 NumPy로 구현되어 있고, 검색 쿼리 입력 시 관련 문서가 상위에 반환되는가?

**문항 Q4-04**: 이 시스템을 다시 구현한다면 어떤 점을 개선하겠는가? 검색 품질을 정량적으로 측정하는 방법과 함께 설명할 수 있는가?

**수정 후 답변**: 질의와 관련성 gold를 명시한 8문서·4질의의 독립 작은 검색 벤치마크를 추가했다. Recall@5/MRR/nDCG@5와 지연을 norm=l2/None에서 측정한다. 모두 1.0인 이 제한된 fixture 결과를 실 코퍼스 전체 품질로 일반화하지 않는다.

**근거**: [scripts/evaluate_retrieval.py](../scripts/evaluate_retrieval.py) · [reports/retrieval-quality.json](../reports/retrieval-quality.json)

## Q2-03, Q3-02 — 보완 완료

**문항 Q2-03**: 다른 데이터셋에도 쉽게 적용할 수 있도록 어떤 점을 고려해서 설계했는지 설명할 수 있는가?

**문항 Q3-02**: 코사인 유사도 계산에서 벡터 정규화가 왜 필요한지, 유클리드 거리 대신 사용하는 이유를 설명할 수 있는가?

**수정 후 답변**: Searcher.hits와 sklearn 대조가 안전한 cosine 함수로 문서·질의 양쪽 norm을 계산하도록 수정했다. norm=None, 반복 토큰 문서, 어휘 밖 질의에서도 l2 설정과 순위·점수가 같고 sklearn 오차≤1e-10임을 테스트했다.

**근거**: [src/search.py](../src/search.py) · [tests/test_evaluation_improvements.py](../tests/test_evaluation_improvements.py)
