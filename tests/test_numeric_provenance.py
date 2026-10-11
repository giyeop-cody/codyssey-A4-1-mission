"""Source hashes and overflowed derived values must not become numeric evidence."""
import importlib.util
from pathlib import Path
import pytest
spec = importlib.util.spec_from_file_location('cross_check', Path(__file__).resolve().parents[1]/'scripts/cross_check_readme.py')
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

def test_source_hash_is_not_numeric_evidence():
    values=[]
    mod.numbers_in('a'*20+'1e9999'+'b'*38, values)
    assert values == []

def test_overflow_formatting_is_not_numeric_evidence():
    assert mod.fmts(float('inf')) == set()

def test_corrupt_numeric_measurement_fails_explicitly():
    with pytest.raises(ValueError, match='non-finite'):
        mod.numbers_in(float('nan'), [])
