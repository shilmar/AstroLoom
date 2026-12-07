import logging
import pytest

import core.config_manager as cm
import core.log_hub as log_hub_mod  # asegura que _QtLogHandler esté conectado


def test_save_config_logs_trace_and_changes(tmp_path, monkeypatch, caplog):
    cfg_file = tmp_path / "config.json"
    monkeypatch.setattr(cm, "CONFIG_FILE", str(cfg_file))
    monkeypatch.setattr(cm, "_CACHED_CONFIG", None)
    monkeypatch.setattr(cm, "ensure_workspace_directories", lambda cfg: False)

    caplog.set_level(logging.INFO, logger="AstroLoom.ConfigManager")

    cfg = {"language": "es", "cpu_workers": 4}
    cm.save_config(cfg)
    assert any(
        rec.levelno == logging.INFO and str(cfg_file) in rec.message
        for rec in caplog.records
    )

    caplog.clear()
    cfg2 = {"language": "en", "cpu_workers": 4}
    cm.save_config(cfg2)
    assert any(
        rec.levelno == logging.INFO and "language='en'" in rec.message
        for rec in caplog.records
    )

    # Verifica también que el mensaje llega a log_hub
    history = log_hub_mod.log_hub.get_history()
    assert any(mod == "ConfigManager" and "language='en'" in msg for _, mod, msg in history)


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
