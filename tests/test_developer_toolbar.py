import json
import os
import sys
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from PySide6.QtWidgets import QApplication

@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app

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
    tab = DeveloperTab()
    
    assert tab.btn_undo.text() == ""
    assert tab.btn_redo.text() == ""
    assert tab.btn_split_view.text() == "Comparar"
    assert tab.btn_set_before.text() == "Fijar ref."
    assert tab.btn_toggle_clipping.text() == "Aviso recorte"
    assert tab.btn_toggle_zoom.text() == "1:1"
    assert tab.btn_magnifier.text() == ""
    assert tab.btn_crop.text() == ""
    assert tab.btn_mask_tool.text() == "Máscara"

    # Verify icons are present
    assert not tab.btn_undo.icon().isNull()
    assert not tab.btn_redo.icon().isNull()
    assert not tab.btn_split_view.icon().isNull()
    assert not tab.btn_set_before.icon().isNull()
    assert not tab.btn_toggle_clipping.icon().isNull()
    assert not tab.btn_toggle_zoom.icon().isNull()
    assert not tab.btn_magnifier.icon().isNull()
    assert not tab.btn_crop.icon().isNull()
    assert not tab.btn_mask_tool.icon().isNull()

    # Re-translate and verify texts persist cleanly
    tab.retranslate_ui()
    assert tab.btn_undo.text() == ""
    assert tab.btn_redo.text() == ""
    assert tab.btn_split_view.text() == "Comparar"
    assert tab.btn_set_before.text() == "Fijar ref."
    assert tab.btn_toggle_clipping.text() == "Aviso recorte"
    assert tab.btn_toggle_zoom.text() == "1:1"
    assert tab.btn_magnifier.text() == ""
    assert tab.btn_crop.text() == ""
    assert tab.btn_mask_tool.text() == "Máscara"

    # Mask sub-toolbar checks
    assert tab.lbl_mask_tb_title.text() == "Máscara:"
    assert tab.btn_brush_sky.text() == "● Cielo"
    assert tab.btn_brush_gnd.text() == "● Suelo"


def test_developer_zoom_100_toggle_with_uint8_mask(qapp):
    """Verifica que alternar zoom 1:1 funciona con cualquier tipo de máscara (uint8/float32) sin excepciones de Rust."""
    import numpy as np
    from gui.tab_developer import DeveloperTab

    tab = DeveloperTab()
    tab.resize(1024, 638)
    img = np.zeros((1000, 1500, 3), dtype=np.float32)
    tab.image_32bit = img
    # Máscara uint8 (formato típico al cargar de disco o transferir)
    mask_u8 = np.zeros((1000, 1500), dtype=np.uint8)
    mask_u8[400:600, 500:800] = 255

    tab.current_mask = mask_u8
    tab._generate_preview_proxy()
    tab._update_canvas_info_label()

    assert not tab.is_zoomed_100
    assert not tab.btn_toggle_zoom.isChecked()
    assert "Ajustar" in tab.lbl_canvas_zoom.text()

    # Conmutar a Zoom 1:1
    tab.btn_toggle_zoom.click()
    assert tab.is_zoomed_100
    assert tab.btn_toggle_zoom.isChecked()
    assert "100%" in tab.lbl_canvas_zoom.text()
    assert tab.canvas.is_zoomed

    # Conmutar de vuelta a Ajustar
    tab.btn_toggle_zoom.click()
    assert not tab.is_zoomed_100
    assert not tab.btn_toggle_zoom.isChecked()
    assert "Ajustar" in tab.lbl_canvas_zoom.text()
    assert not tab.canvas.is_zoomed

    assert tab.btn_generate_mask.text() == "Generar"
    assert tab.btn_mask_done.text() == "Listo"


def test_canvas_footer_bar_progress(qapp):
    from gui.widgets.viewer_toolbar import CanvasFooterBar
    footer = CanvasFooterBar()
    footer.show()
    assert not footer.progress_bar.isVisible()

    footer.set_progress(45, "Guardando capas")
    assert footer.progress_bar.isVisible()
    assert footer.progress_bar.value() == 45
    assert "Guardando capas" in footer.progress_bar.format()

    footer.hide_progress()
    assert not footer.progress_bar.isVisible()
    assert footer.progress_bar.value() == 0


def test_stacker_canvas_footer_progress(qapp):
    from gui.tab_stacker import StackerTab
    tab = StackerTab()
    tab.show()

    # Verificar que el progreso del apilador está integrado en CanvasFooterBar
    assert hasattr(tab, 'canvas_footer')
    assert tab.progress_bar is tab.canvas_footer.progress_bar
    assert not tab.canvas_footer.progress_bar.isVisible()

    # Simular cambio de progreso
    tab.on_progress_changed(50)
    assert tab.canvas_footer.progress_bar.isVisible()
    assert tab.canvas_footer.progress_bar.value() == 50
    assert "Apilando" in tab.canvas_footer.progress_bar.format()

    # Ocultar progreso al terminar/cancelar
    tab.canvas_footer.hide_progress()
    assert not tab.canvas_footer.progress_bar.isVisible()


def test_all_modules_canvas_footer_progress(qapp):
    from gui.tab_startrails import StartrailsTab
    from gui.tab_meteors import MeteorTab
    from gui.tab_panorama import PanoramaTab
    from gui.tab_eclipse import EclipseTab
    from gui.tab_eclipse_collage import EclipseCollageTab

    tabs = [
        StartrailsTab(),
        MeteorTab(),
        PanoramaTab(),
        EclipseTab(),
        EclipseCollageTab(),
    ]

    for tab in tabs:
        tab.show()
        assert hasattr(tab, 'canvas_footer'), f"{tab.__class__.__name__} missing canvas_footer"
        assert tab.progress_bar is tab.canvas_footer.progress_bar, f"{tab.__class__.__name__} progress_bar not aliased"
        assert not tab.canvas_footer.progress_bar.isVisible()


