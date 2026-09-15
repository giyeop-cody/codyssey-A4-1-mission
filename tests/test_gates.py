"""A4-1 통과 게이트 테스트 — 자동 생성(hub/tools/gen_mission_repos.py).

각 함수의 docstring 이 곧 검수표다. 조건에 적힌 숫자는 학습기록 레포의 실측값이며,
판정은 **이 레포의 산출물**(reports/*.json, figures/*, *.md)에 대해 내린다.
"""
import json
import pathlib
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
import sys; sys.path.insert(0, str(pathlib.Path(__file__).parent))
from conftest import needs  # noqa: E402

def metric(name):
    f = ROOT / 'reports' / name
    return json.loads(f.read_text(encoding='utf-8')) if f.exists() else None

@needs()
def test_01_G1_vs_sklearn_최대절대오차_1e_6_3():
    """[G1] vs sklearn 최대절대오차 ≤1e-6 (3설정 명시) | 근거(학습기록 실측): """
    from conftest import gate_record
    gate_record("G1")

@needs()
def test_02_G2_코퍼스가_쉬우면_결과도_무의미_난이도_조정():
    """[G2] 코퍼스가 쉬우면 결과도 무의미 → 난이도 조정 후 표 | 근거(학습기록 실측): """
    from conftest import gate_record
    gate_record("G2")

@needs()
def test_03_G3_혼동행렬_상위_혼선_3개():
    """[G3] 혼동행렬 + 상위 혼선 3개 | 근거(학습기록 실측): """
    from conftest import gate_record
    gate_record("G3")

