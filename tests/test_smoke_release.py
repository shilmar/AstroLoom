import os
import sys
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
_smoke_mod = pytest.importorskip("scripts.smoke_test")
run_smoke_test = _smoke_mod.run_smoke_test


def test_smoke_pipeline_release():
    """Ejecuta el smoke test integral pre-lanzamiento como test de integración pytest."""
    success = run_smoke_test()
    assert success is True
