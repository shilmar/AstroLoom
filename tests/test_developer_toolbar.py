import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from tests.conftest import close_widget, wait_until

def test_toolbar_translations():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    with open(os.path.join(root, "locales", "es.json"), "r", encoding="utf-8") as f:
        es = json.load(f)
    tb_es = es["developer"]["toolbar"]
    assert tb_es["undo"] == ""
    assert tb_es["redo"] == ""
    assert tb_es["before_after"] == "Comparar"
    assert tb_es["set_as_before"] == "Fijar ref."
    assert tb_es["clipping"] == "Aviso recorte"
    assert tb_es["zoom_100"] == "1:1"
    assert tb_es["loupe"] == ""
    assert tb_es["crop"] == ""
    assert tb_es["ground_mask"] == "Máscara"

    with open(os.path.join(root, "locales", "en.json"), "r", encoding="utf-8") as f:
        en = json.load(f)
    tb_en = en["developer"]["toolbar"]
    assert tb_en["undo"] == ""
    assert tb_en["redo"] == ""
    assert tb_en["before_after"] == "Compare"
    assert tb_en["set_as_before"] == "Set Ref."
    assert tb_en["clipping"] == "Clipping Alert"
    assert tb_en["zoom_100"] == "1:1"
    assert tb_en["loupe"] == ""
    assert tb_en["crop"] == ""
    assert tb_en["ground_mask"] == "Mask"

def test_developer_tab_toolbar_buttons(qapp):
    from gui.tab_developer import DeveloperTab
    from core.i18n import get_i18n

    i18n = get_i18n()
    orig_lang = i18n._current_lang
    tab = DeveloperTab()
    try:
        assert tab.btn_split_view.text() == "Comparar"
        assert tab.btn_set_before.text() == "Fijar ref."
        assert tab.btn_toggle_clipping.text() == "Aviso recorte"
        assert tab.btn_toggle_zoom.text() == "1:1"
        assert tab.btn_mask_tool.text() == "Máscara"

        for btn in (
            tab.btn_undo, tab.btn_redo, tab.btn_split_view, tab.btn_set_before,
            tab.btn_toggle_clipping, tab.btn_toggle_zoom, tab.btn_magnifier,
            tab.btn_crop, tab.btn_mask_tool,
        ):
            assert not btn.icon().isNull()

        # Switch language to English and verify dynamic retranslation
        i18n.set_language("en", save_to_config=False)
        tab.retranslate_ui()
        assert tab.btn_split_view.text() == "Compare"
        assert tab.btn_set_before.text() == "Set Ref."
        assert tab.btn_toggle_clipping.text() == "Clipping Alert"
        assert tab.btn_mask_tool.text() == "Mask"

        # Restore original language
        i18n.set_language(orig_lang, save_to_config=False)
        tab.retranslate_ui()
        assert tab.lbl_mask_tb_title.text() == "Máscara:"
        assert tab.btn_brush_sky.text() == "● Cielo"
        assert tab.btn_brush_gnd.text() == "● Suelo"
    finally:
        i18n.set_language(orig_lang, save_to_config=False)
        close_widget(tab, qapp)


def test_developer_zoom_100_toggle_with_uint8_mask(qapp):
    """Verifica que alternar zoom 1:1 funciona con cualquier tipo de máscara (uint8/float32) sin excepciones de Rust."""
    import numpy as np
    from gui.tab_developer import DeveloperTab

    tab = DeveloperTab()
    try:
        tab.resize(1024, 638)
        img = np.zeros((1000, 1500, 3), dtype=np.float32)
        tab.image_32bit = img
        mask_u8 = np.zeros((1000, 1500), dtype=np.uint8)
        mask_u8[400:600, 500:800] = 255

        tab.current_mask = mask_u8
        tab._generate_preview_proxy()
        tab._update_canvas_info_label()

        assert not tab.is_zoomed_100
        assert not tab.btn_toggle_zoom.isChecked()
        assert "Ajustar" in tab.lbl_canvas_zoom.text()

        tab.btn_toggle_zoom.click()
        wait_until(lambda: not getattr(tab.tile_manager, "_pending_visible", set()), timeout_s=3.0, app=qapp)
        assert tab.is_zoomed_100
        assert tab.btn_toggle_zoom.isChecked()
        assert "100%" in tab.lbl_canvas_zoom.text()
        assert tab.canvas.is_zoomed

        tab.btn_toggle_zoom.click()
        assert not tab.is_zoomed_100
        assert not tab.btn_toggle_zoom.isChecked()
        assert "Ajustar" in tab.lbl_canvas_zoom.text()
        assert not tab.canvas.is_zoomed

        assert tab.btn_generate_mask.text() == "Generar"
        assert tab.btn_mask_done.text() == "Listo"
    finally:
        close_widget(tab, qapp)


def test_canvas_footer_bar_progress(qapp):
    from gui.widgets.viewer_toolbar import CanvasFooterBar
    footer = CanvasFooterBar()
    try:
        footer.show()
        assert not footer.progress_bar.isVisible()

        footer.set_progress(45, "Guardando capas")
        assert footer.progress_bar.isVisible()
        assert footer.progress_bar.value() == 45
        assert "Guardando capas" in footer.progress_bar.format()

        footer.hide_progress()
        assert not footer.progress_bar.isVisible()
        assert footer.progress_bar.value() == 0
    finally:
        close_widget(footer, qapp)


def test_stacker_canvas_footer_progress(qapp):
    from gui.tab_stacker import StackerTab
    tab = StackerTab()
    try:
        tab.show()
        assert tab.progress_bar is tab.canvas_footer.progress_bar
        assert not tab.canvas_footer.progress_bar.isVisible()

        tab.on_progress_changed(50)
        assert tab.canvas_footer.progress_bar.isVisible()
        assert tab.canvas_footer.progress_bar.value() == 50
        assert "Apilando" in tab.canvas_footer.progress_bar.format()

        tab.canvas_footer.hide_progress()
        assert not tab.canvas_footer.progress_bar.isVisible()
    finally:
        close_widget(tab, qapp)


def test_load_project_resets_split_view_and_before_reference(qapp):
    """Al abrir otro proyecto del mismo tamaño, se limpia la referencia 'Antes' y se desactiva Comparar."""
    import tempfile
    import numpy as np
    from core.project_io import save_devloom_project
    from gui.tab_developer import DeveloperTab

    tab = DeveloperTab()
    try:
        h, w = 64, 96
        img_a = np.full((h, w, 3), 0.20, dtype=np.float32)
        img_a[:, :, 0] = 0.85  # rojo
        img_b = np.full((h, w, 3), 0.10, dtype=np.float32)
        img_b[:, :, 2] = 0.80  # azul (mismas dimensiones)

        with tempfile.TemporaryDirectory() as tmpdir:
            proj_a = os.path.join(tmpdir, "a.devloom")
            proj_b = os.path.join(tmpdir, "b.devloom")
            save_devloom_project(proj_a, {"stretch_mode": "mtf", "bp_val": 0.0, "mtf_val": 0.5}, [], cropped_base_image=img_a)
            save_devloom_project(proj_b, {"stretch_mode": "mtf", "bp_val": 0.0, "mtf_val": 0.5}, [], cropped_base_image=img_b)

            assert tab.load_project(proj_a) is True
            tab.on_set_before_clicked()
            assert tab.has_custom_snapshot is True
            assert tab.canvas.split_view_enabled is True
            assert tab.btn_split_view.isChecked() is True

            assert tab.load_project(proj_b) is True
            assert tab.has_custom_snapshot is False
            assert tab.snapshot_before_pixmap is None
            assert tab.canvas.split_view_enabled is False
            assert tab.btn_split_view.isChecked() is False

            tab.btn_split_view.setChecked(True)
            qapp.processEvents()
            c = tab.canvas.before_pixmap.toImage().pixelColor(w // 2, h // 2)
            assert c.blue() > c.red() + 80
    finally:
        close_widget(tab, qapp)


