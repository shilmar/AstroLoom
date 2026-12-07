import os
import sys
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from scripts.smoke_test import run_smoke_test


def test_smoke_pipeline_release():
    """Ejecuta el smoke test integral pre-lanzamiento como test de integración pytest."""
    success = run_smoke_test()
    assert success is True
