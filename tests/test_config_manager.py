import json
import logging
import os

import core.config_manager as cm
import core.log_hub as log_hub_mod  # asegura que _QtLogHandler esté conectado


def test_save_config_persists_json_and_logs_changes(tmp_path, monkeypatch, caplog):
    cfg_file = tmp_path / "config.json"
    monkeypatch.setattr(cm, "CONFIG_FILE", str(cfg_file))
    monkeypatch.setattr(cm, "_CACHED_CONFIG", None)
    monkeypatch.setattr(cm, "ensure_workspace_directories", lambda cfg: False)

    caplog.set_level(logging.INFO, logger="AstroLoom.ConfigManager")

    cfg = {"language": "es", "cpu_workers": 4}
    cm.save_config(cfg)
    assert cfg_file.exists()
    assert json.loads(cfg_file.read_text(encoding="utf-8")) == cfg
    assert any(
        rec.levelno == logging.INFO and str(cfg_file) in rec.message
        for rec in caplog.records
    )

    caplog.clear()
    cfg2 = {"language": "en", "cpu_workers": 4}
    cm.save_config(cfg2)
    assert json.loads(cfg_file.read_text(encoding="utf-8"))["language"] == "en"
    assert any(
        rec.levelno == logging.INFO and "language='en'" in rec.message
        for rec in caplog.records
    )

    history = log_hub_mod.log_hub.get_history()
    assert any(mod == "ConfigManager" and "language='en'" in msg for _, mod, msg in history)


def test_load_config_migration_and_dir_fallback(tmp_path, monkeypatch):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(json.dumps({"default_kappa": 2.75, "language": "en"}), encoding="utf-8")

    monkeypatch.setattr(cm, "CONFIG_FILE", str(cfg_file))
    monkeypatch.setattr(cm, "_CACHED_CONFIG", None)
    monkeypatch.setattr(cm, "APP_ROOT", str(tmp_path))
    monkeypatch.setattr(cm, "ensure_workspace_directories", lambda cfg: False)

    loaded = cm.load_config(force_reload=True)
    assert loaded["kappa"] == 2.75
    assert loaded["language"] == "en"

    # Ruta en unidad inexistente debe hacer fallback automático a APP_ROOT/<subdir>
    resolved_bad = cm._validate_and_resolve_dir("Z:\\inexistente\\carpeta", "last_stack_dir")
    assert os.path.isdir(resolved_bad)
    assert resolved_bad.startswith(str(tmp_path))

    # Ruta relativa se resuelve contra APP_ROOT y se crea en disco
    resolved_rel = cm._validate_and_resolve_dir("custom_ses", "last_dev_dir")
    assert resolved_rel == os.path.abspath(os.path.join(str(tmp_path), "custom_ses"))
    assert os.path.isdir(resolved_rel)


def test_save_config_logs_error_on_failure(tmp_path, monkeypatch, caplog):
    bad_path = tmp_path / "no_existe_dir" / "config.json"
    monkeypatch.setattr(cm, "CONFIG_FILE", str(bad_path))
    monkeypatch.setattr(cm, "_CACHED_CONFIG", None)
    monkeypatch.setattr(cm, "ensure_workspace_directories", lambda cfg: False)

    caplog.set_level(logging.ERROR, logger="AstroLoom.ConfigManager")
    cm.save_config({"language": "es"})

    assert any(
        rec.levelno == logging.ERROR and str(bad_path) in rec.message
        for rec in caplog.records
    )


def test_save_config_cleans_up_tmp_on_replace_failure(tmp_path, monkeypatch):
    cfg_file = tmp_path / "config.json"
    monkeypatch.setattr(cm, "CONFIG_FILE", str(cfg_file))
    monkeypatch.setattr(cm, "_CACHED_CONFIG", None)
    monkeypatch.setattr(cm, "ensure_workspace_directories", lambda cfg: False)

    def _boom(src, dst):
        raise OSError("locked")

    monkeypatch.setattr(os, "replace", _boom)
    cm.save_config({"language": "es"})

    assert not list(tmp_path.glob(".config.*.tmp"))
