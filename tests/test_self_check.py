"""자가채점(scripts/check_requirements.py)을 테스트로 실행한다.

동일 로직을 두 번 만들지 않는다 — 통과 조건은 이 스크립트의 exit code 로만 판정한다.
`run_all` 이 산출물을 regenerated 뒤에도 검사기가 조용히 통과하면 그건 검사가 죽은 것이다(요약 줄을 확인한다).
"""
from __future__ import annotations

import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from conftest import ensure_inputs as _ensure_inputs  # noqa: E402


def test_check_requirements_ALL_PASS():
    _ensure_inputs()
    r = subprocess.run([sys.executable, "scripts/check_requirements.py"], cwd=ROOT, capture_output=True, text=True)
    lines = r.stdout.splitlines()
    assert r.returncode == 0, "자가채점 실패:\n" + "\n".join(lines[-14:])
    assert any(ln.startswith("---- ") and "PASS" in ln for ln in lines), "채점 요약이 없다 = 검사가 죽은 것"


def test_gates_file_has_three_gates():
    import json
    f = ROOT / "reports" / "gates.json"
    assert f.exists(), "reports/gates.json 은 run_all+record_gates 의 산출물이다(직접 쓰지 않는다)"
    d = json.loads(f.read_text(encoding="utf-8"))
    assert set(d) == {"G1", "G2", "G3"}, f"게이트 집합이 README 게이트 표(G1~G3)와 달라졌다: {sorted(d)}"
