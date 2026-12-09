"""Tests para scripts/bump_version.py sobre un árbol temporal."""

import pytest

_bump_mod = pytest.importorskip("scripts.bump_version")
bump_version = _bump_mod.bump_version
normalize_version = _bump_mod.normalize_version


def _seed_repo(root):
    files = {
        "core/__init__.py": 'APP_VERSION = "0.21.1"\n',
        "astroloom_rs/Cargo.toml": (
            '[package]\nname = "astroloom_rs"\nversion = "0.21.1"\nedition = "2021"\n\n'
            '[dependencies]\npyo3 = { version = "0.23", features = ["extension-module"] }\n'
        ),
        "astroloom_rs/Cargo.lock": (
            '[[package]]\nname = "ash"\nversion = "0.38.0"\n\n'
            '[[package]]\nname = "astroloom_rs"\nversion = "0.21.1"\ndependencies = [\n "pyo3",\n]\n'
        ),
        "astroloom_rs/pyproject.toml": (
            '[build-system]\nrequires = ["maturin>=1.5"]\n\n'
            '[project]\nname = "astroloom_rs"\nversion = "0.21.1"\n'
        ),
        "packaging/AstroLoom.iss": (
            ';   iscc /DMyAppVersion=0.21.1 packaging\\AstroLoom.iss\n'
            '#ifndef MyAppVersion\n  #define MyAppVersion "0.21.1"\n#endif\n'
        ),
        "README.md": (
            '[![Version](https://img.shields.io/badge/version-v0.21.1-blue.svg)](url)\n'
            '## Novedades de la versión v0.21.1\n'
        ),
    }
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


def test_normalize_version():
    assert normalize_version("v0.22.0") == "0.22.0"
    assert normalize_version(" 1.2.3-rc.1 ") == "1.2.3-rc.1"
    with pytest.raises(ValueError):
        normalize_version("0.22")


def test_bump_version_updates_only_project_versions(tmp_path):
    _seed_repo(tmp_path)
    changed = bump_version("v0.22.0", root=tmp_path)
    assert len(changed) == 6

    assert (tmp_path / "core/__init__.py").read_text(encoding="utf-8") == 'APP_VERSION = "0.22.0"\n'

    cargo_toml = (tmp_path / "astroloom_rs/Cargo.toml").read_text(encoding="utf-8")
    assert 'version = "0.22.0"' in cargo_toml
    assert 'pyo3 = { version = "0.23"' in cargo_toml

    cargo_lock = (tmp_path / "astroloom_rs/Cargo.lock").read_text(encoding="utf-8")
    assert 'name = "ash"\nversion = "0.38.0"' in cargo_lock
    assert 'name = "astroloom_rs"\nversion = "0.22.0"' in cargo_lock

    pyproject = (tmp_path / "astroloom_rs/pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "0.22.0"' in pyproject

    iss = (tmp_path / "packaging/AstroLoom.iss").read_text(encoding="utf-8")
    assert "/DMyAppVersion=0.22.0" in iss
    assert '#define MyAppVersion "0.22.0"' in iss

    readme = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert "badge/version-v0.22.0-blue.svg" in readme
    assert "## Novedades de la versión v0.21.1" in readme

    # Re-ejecutar con la misma versión no reescribe archivos
    assert bump_version("0.22.0", root=tmp_path) == []
