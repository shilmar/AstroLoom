"""Tests de portabilidad autocontenida, apertura CLI y traducción integral (ES <-> EN)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from PySide6.QtWidgets import QApplication, QMessageBox


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_portable_config_serializes_relative_paths_and_relocates(tmp_path, monkeypatch):
    import core.config_manager as cm

    root_a = tmp_path / "AstroLoom_v1"
    root_a.mkdir()
    monkeypatch.setattr(cm, "APP_ROOT", str(root_a))
    monkeypatch.setattr(cm, "CONFIG_FILE", str(root_a / "config.json"))
    monkeypatch.setattr(cm, "DEFAULT_TEMPLATE_FILE", str(root_a / "config.default.json"))
    monkeypatch.setattr(cm, "_CACHED_CONFIG", None)

    cfg = {
        "sessions_dir": str(root_a / "sesiones"),
        "masks_dir": str(root_a / "sesiones" / "mascaras"),
        "stacked_dir": str(root_a / "imagenes"),
        "export_dir": str(root_a / "exportaciones"),
        "presets_dir": str(root_a / "presets"),
        "language": "es",
    }
    cm.save_config(cfg)

    on_disk = json.loads((root_a / "config.json").read_text(encoding="utf-8"))
    assert on_disk["sessions_dir"] == "sesiones"
    assert on_disk["masks_dir"] == "sesiones/mascaras"
    assert on_disk["presets_dir"] == "presets"
    assert os.path.isabs(cm.load_config()["sessions_dir"])

    # Simular que el usuario copia la carpeta portable a otra unidad/ruta
    root_b = tmp_path / "USB_Drive" / "AstroLoom_Moved"
    root_b.mkdir(parents=True)
    (root_b / "config.json").write_text(json.dumps(on_disk), encoding="utf-8")
    monkeypatch.setattr(cm, "APP_ROOT", str(root_b))
    monkeypatch.setattr(cm, "CONFIG_FILE", str(root_b / "config.json"))
    monkeypatch.setattr(cm, "_CACHED_CONFIG", None)

    relocated = cm.load_config(force_reload=True)
    assert relocated["sessions_dir"] == os.path.abspath(str(root_b / "sesiones"))
    assert relocated["presets_dir"] == os.path.abspath(str(root_b / "presets"))


def test_portable_flag_routes_logs_and_lens_profiles(tmp_path, monkeypatch):
    import core.config_manager as cm
    import core.lens_profiles as lp
    import core.log_hub as lh

    portable_root = tmp_path / "PortableApp"
    portable_root.mkdir()
    (portable_root / "portable.flag").write_text("", encoding="utf-8")

    monkeypatch.delenv("ASTROLOOM_LOGS_DIR", raising=False)
    monkeypatch.delenv("ASTROLOOM_PORTABLE", raising=False)
    monkeypatch.setattr(cm, "APP_ROOT", str(portable_root))
    monkeypatch.setattr(lh, "_get_app_root", lambda: str(portable_root))

    assert cm.is_portable_mode() is True
    assert lh.get_logs_dir() == os.path.join(str(portable_root), "logs")
    assert lp.default_workspace_profiles_dir() == portable_root / "lens_profiles"
    assert lp.default_local_profiles_dir() == portable_root / "lens_profiles" / "local"


def test_import_portable_data_copies_and_remaps_paths(tmp_path, monkeypatch):
    import core.config_manager as cm

    old_root = tmp_path / "OldAstroLoom"
    new_root = tmp_path / "NewAstroLoom"
    (old_root / "models" / "catalogs").mkdir(parents=True)
    (old_root / "lens_profiles" / "local").mkdir(parents=True)
    (old_root / "presets" / "developer").mkdir(parents=True)
    new_root.mkdir()

    (old_root / "models" / "skyseg.onnx").write_bytes(b"fake-onnx")
    (old_root / "lens_profiles" / "local" / "custom.lcp").write_text("<xml/>", encoding="utf-8")
    (old_root / "presets" / "developer" / "night.json").write_text('{"name":"Night"}', encoding="utf-8")
    (old_root / "config.json").write_text(
        json.dumps(
            {
                "sessions_dir": str(old_root / "sesiones"),
                "presets_dir": str(old_root / "presets"),
                "language": "en",
                "cpu_workers": 6,
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(cm, "APP_ROOT", str(new_root))
    monkeypatch.setattr(cm, "CONFIG_FILE", str(new_root / "config.json"))
    monkeypatch.setattr(cm, "DEFAULT_TEMPLATE_FILE", str(new_root / "config.default.json"))
    monkeypatch.setattr(cm, "_CACHED_CONFIG", None)

    summary = cm.import_portable_data(str(old_root))
    assert summary["config_imported"] is True
    assert summary["models_copied"] == 1
    assert summary["lens_profiles_copied"] == 1
    assert summary["presets_copied"] == 1
    assert (new_root / "models" / "skyseg.onnx").is_file()
    assert (new_root / "lens_profiles" / "local" / "custom.lcp").is_file()
    assert (new_root / "presets" / "developer" / "night.json").is_file()

    loaded = cm.load_config(force_reload=True)
    assert loaded["language"] == "en"
    assert loaded["cpu_workers"] == 6
    assert loaded["sessions_dir"] == os.path.abspath(str(new_root / "sesiones"))


def test_i18n_translate_text_and_dynamic_patterns():
    from core.i18n import get_i18n, translate_text

    mgr = get_i18n()
    orig_lang = mgr.get_current_language()
    try:
        assert mgr.load_language("en") is True
        mgr._current_lang = "en"
        assert translate_text("1. Apilador") == "1. Stacker"
        assert translate_text("Preparar modo offline (Descargar pendientes)") == "Prepare Offline Mode (Download Missing)"
        assert translate_text("● StarNet v2 ONNX: Listo (131.4 MB, GPU DirectML)") == "● StarNet v2 ONNX: Ready (131.4 MB, GPU DirectML)"
        assert translate_text("Cargando 12 ficheros...") == "Loading 12 files..."
        assert translate_text("Analizando: 3/10 (30%)") == "Analyzing: 3/10 (30%)"

        assert mgr.load_language("es") is True
        assert translate_text("1. Apilador") == "1. Apilador"
    finally:
        mgr.load_language(orig_lang)


def test_mainwindow_live_language_switch_and_startup_paths(qapp, tmp_path):
    from core.i18n import get_i18n
    from gui.main_window import MainWindow
    from gui.ui_translator import retranslate_widget_tree

    mgr = get_i18n()
    orig_lang = mgr.get_current_language()
    win = MainWindow()
    try:
        # Cargar también pestañas perezosas para comprobar retraducción en vivo de combos y secciones
        eclipse_tab = win.tab_eclipse
        collage_tab = win.tab_eclipse_collage
        settings_tab = win.tab_settings
        viewer_tab = win.tab_viewer

        mgr.set_language("en", save_to_config=False)
        qapp.processEvents()

        assert win.tab_widget.tabText(0) == "1. Stacker"
        assert win.tab_widget.tabText(7) == "8. Viewer"
        assert win.tab_widget.tabText(8) == "9. Settings"
        assert settings_tab.btn_prepare_offline.text() == "Prepare Offline Mode (Download Missing)"
        assert settings_tab.btn_import_portable.text() == "Import settings & models from previous version..."
        assert settings_tab.btn_export_presets_portable.text() == "Send presets to portable..."
        assert settings_tab.btn_download_starnet.text() == "Download StarNet v2"
        assert settings_tab.txt_download_proxy.placeholderText() == "http://user:pass@host:port  or  http://127.0.0.1:8080"
        assert viewer_tab.btn_open_a.text() == "Open image..."
        assert win.tab_stacker.btn_run.text() == "START STACKING"

        # Combos reportados en revisión manual
        assert win.tab_stacker.combo_ground.itemText(0) == "Stack Full Ground (Dual)"
        assert win.tab_stacker.combo_ground.itemText(1) == "Reference Frame Ground (Unstacked)"
        assert win.tab_developer.panel_color_wb.combo_dualband.itemText(0) == "Disabled (RGB)"
        assert win.tab_developer.panel_dust.combo_mode.itemText(0) == "Heal (Tonal Seamless)"
        assert win.tab_developer.panel_lp.combo_poly_degree.itemText(0) == "RBF Sampling (2D Points)"
        assert eclipse_tab.combo_filter_algo.itemText(0) == "Steerable G2 (Freeman & Adelson) — Recommended 2026"
        assert collage_tab.combo_target_count.itemText(0) == "5 phases"
        assert collage_tab.combo_target_count.itemText(6) == "All"
        assert collage_tab.combo_layout_mode.itemText(0) == "Horizontal Strip (Timeline)"

        # Botón de máscara en columna izquierda y títulos dinámicos de capas
        assert win.tab_developer.panel_ground_sky.btn_edit_ground_mask.text() == "Create Ground Mask..."
        win.tab_developer.mask_layers_widget.grp_local_adj.apply_theme("#333", "#fff", "#222", "Ajustes de Capa de Estrellas")
        win.tab_developer.mask_layers_widget.grp_mask_def.apply_theme("#333", "#fff", "#222", "Máscara Espacial de Estrellas (Pincel)")
        assert win.tab_developer.mask_layers_widget.grp_local_adj.title() == "Stars Layer Adjustments"
        assert win.tab_developer.mask_layers_widget.grp_mask_def.title() == "Spatial Star Mask (Brush)"

        # BlinkDialog checkbox
        from gui.dialog_blink import BlinkDialog
        blink = BlinkDialog([], mode="stacker")
        blink.show()
        qapp.processEvents()
        assert blink.chk_play_filtered.text() == "Blink active only"
        blink.close()

        # Verificar traducción automática de QMessageBox
        mb = QMessageBox(QMessageBox.Information, "Ajustes", "Configuración guardada correctamente en config.json.")
        retranslate_widget_tree(mb)
        assert mb.windowTitle() == "Settings"
        assert mb.text() == "Settings saved successfully to config.json."

        # Verificar retorno limpio a Español sin pérdida de textos originales
        mgr.set_language("es", save_to_config=False)
        qapp.processEvents()
        assert win.tab_widget.tabText(0) == "1. Apilador"
        assert settings_tab.btn_prepare_offline.text() == "Preparar modo offline (Descargar pendientes)"
        assert win.tab_stacker.btn_run.text() == "INICIAR APILADO"
        assert win.tab_stacker.combo_ground.itemText(0) == "Apilar Suelo Completo (Dual)"
        assert win.tab_developer.panel_ground_sky.btn_edit_ground_mask.text() == "Crear Máscara Suelo..."

        # Verificar enrutamiento CLI de múltiples imágenes al Apilador
        p1 = tmp_path / "img1.png"
        p2 = tmp_path / "img2.png"
        Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(p1)
        Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(p2)
        win.open_startup_paths([str(p1), str(p2)])
        qapp.processEvents()
        assert win.tab_widget.currentIndex() == 0
    finally:
        mgr.load_language(orig_lang)
        win.close()


def test_download_proxy_and_starnet_auto_download(tmp_path, monkeypatch):
    import io
    import zipfile
    import urllib.request
    import core.config_manager as cm
    import core.starnet_onnx as sn

    cfg_dir = tmp_path / "app"
    cfg_dir.mkdir()
    monkeypatch.setattr(cm, "APP_ROOT", str(cfg_dir))
    monkeypatch.setattr(cm, "CONFIG_FILE", str(cfg_dir / "config.json"))
    monkeypatch.setattr(cm, "_CACHED_CONFIG", None)
    cm.save_config({"download_proxy": "127.0.0.1:8888", "language": "es"})

    # Crear ZIP sintético de StarNet en memoria
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("starnet2_win/StarNet2_weights.onnx", b"ONNX_WEIGHTS_BYTES")
    zip_bytes = zbuf.getvalue()

    captured = {}

    class _FakeResp:
        headers = {"Content-Length": str(len(zip_bytes))}
        def __init__(self, data: bytes):
            self._bio = io.BytesIO(data)
        def read(self, n=-1):
            return self._bio.read(n)
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False

    class _FakeOpener:
        def open(self, req, timeout=30):
            captured["url"] = req.full_url
            captured["timeout"] = timeout
            return _FakeResp(zip_bytes)

    def _fake_build_opener(handler):
        captured["proxies"] = dict(handler.proxies)
        return _FakeOpener()

    monkeypatch.setattr(urllib.request, "build_opener", _fake_build_opener)
    monkeypatch.setattr(sn.os.path, "isfile", lambda p: False if "Program Files" in str(p) else os.path.exists(p))

    out_path = str(cfg_dir / "models" / "starnet2.onnx")
    res = sn.download_starnet_model(target_path=out_path)
    assert res == out_path
    assert Path(out_path).read_bytes() == b"ONNX_WEIGHTS_BYTES"
    assert captured["proxies"] == {"http": "http://127.0.0.1:8888", "https": "http://127.0.0.1:8888"}
    assert captured["url"] == sn.DEFAULT_STARNET_URL


def test_export_presets_to_portable(tmp_path, monkeypatch):
    import core.config_manager as cm

    src_app = tmp_path / "source_app"
    dst_portable = tmp_path / "portable_usb"
    (src_app / "presets" / "developer").mkdir(parents=True)
    dst_portable.mkdir()

    (src_app / "presets" / "developer" / "milkyway.json").write_text('{"name": "MW"}', encoding="utf-8")
    monkeypatch.setattr(cm, "APP_ROOT", str(src_app))
    monkeypatch.setattr(cm, "CONFIG_FILE", str(src_app / "config.json"))
    monkeypatch.setattr(cm, "_CACHED_CONFIG", None)
    cm.save_config({"presets_dir": str(src_app / "presets")})

    summary = cm.export_presets_to_portable(str(dst_portable))
    assert summary["presets_copied"] == 1
    assert (dst_portable / "presets" / "developer" / "milkyway.json").is_file()


def test_discrete_update_checker_and_pill(qapp, tmp_path, monkeypatch):
    import io
    import json
    import core.config_manager as cm
    import core.update_checker as uc
    from core.i18n import get_i18n
    from gui.main_window import MainWindow
    from PySide6.QtGui import QDesktopServices

    cfg_dir = tmp_path / "app_upd"
    cfg_dir.mkdir()
    monkeypatch.setattr(cm, "APP_ROOT", str(cfg_dir))
    monkeypatch.setattr(cm, "CONFIG_FILE", str(cfg_dir / "config.json"))
    monkeypatch.setattr(cm, "_CACHED_CONFIG", None)
    cm.save_config({"language": "es", "check_updates_on_startup": True, "last_update_check_ts": 0})

    assert uc.parse_version_tuple("v0.22.1") == (0, 22, 1)
    assert uc.is_newer_version("v0.23.0", "0.22.1") is True
    assert uc.is_newer_version("v0.22.1", "0.22.1") is False
    assert uc.is_newer_version("v0.21.9", "0.22.1") is False
    assert uc.is_newer_version("invalid", "0.22.1") is False
    assert uc.should_check_for_updates(now_ts=100000.0) is True

    class _JsonResp:
        def __init__(self, obj):
            self._bio = io.BytesIO(json.dumps(obj).encode("utf-8"))
        def read(self):
            return self._bio.read()
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False

    # 1. Release más nueva válida
    monkeypatch.setattr(
        uc,
        "open_url",
        lambda req, timeout=6: _JsonResp({
            "tag_name": "v0.99.0",
            "html_url": "https://github.com/shilmar/AstroLoom/releases/tag/v0.99.0",
            "draft": False,
            "prerelease": False,
        }),
    )
    res = uc.check_latest_release(current_version="0.22.1")
    assert res == ("0.99.0", "https://github.com/shilmar/AstroLoom/releases/tag/v0.99.0")
    assert uc.should_check_for_updates() is False

    # 2. Prerelease o error de red -> None silencioso
    monkeypatch.setattr(
        uc,
        "open_url",
        lambda req, timeout=6: _JsonResp({"tag_name": "v1.0.0", "prerelease": True}),
    )
    assert uc.check_latest_release(current_version="0.22.1") is None
    monkeypatch.setattr(uc, "open_url", lambda req, timeout=6: (_ for _ in ()).throw(OSError("offline")))
    assert uc.check_latest_release(current_version="0.22.1") is None

    # 3. Píldora discreta en MainWindow junto a lbl_engine_badge
    mgr = get_i18n()
    orig_lang = mgr.get_current_language()
    opened_urls = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened_urls.append(url.toString()) or True)

    win = MainWindow()
    try:
        mgr.set_language("es", save_to_config=False)
        assert win.btn_update_pill.isHidden() is True

        win._on_update_available("0.99.0", "https://github.com/shilmar/AstroLoom/releases/tag/v0.99.0")
        qapp.processEvents()
        assert win.btn_update_pill.isHidden() is False
        assert "0.99.0" in win.btn_update_pill.text()
        assert "Nueva versión" in win.btn_update_pill.toolTip()

        mgr.set_language("en", save_to_config=False)
        qapp.processEvents()
        assert "New v0.99.0" in win.btn_update_pill.text()
        assert "New version available" in win.btn_update_pill.toolTip()

        mgr.set_language("es", save_to_config=False)
        qapp.processEvents()
        assert "Nuevo v0.99.0" in win.btn_update_pill.text()
        assert "Nueva versión" in win.btn_update_pill.toolTip()

        win.btn_update_pill.click()
        assert opened_urls == ["https://github.com/shilmar/AstroLoom/releases/tag/v0.99.0"]
    finally:
        mgr.set_language(orig_lang, save_to_config=False)
        win.close()
