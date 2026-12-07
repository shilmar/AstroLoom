# tests/test_developer_ui_refinement.py
"""
Pruebas unitarias para validar las mejoras de interfaz oscura neutra, relieve y micro-acentos semánticos.
"""
import pytest
from PySide6.QtWidgets import QApplication

from gui.theme import STYLE_RUN_IDLE, BG_CARD, BG_CARD_HEADER
from gui.widgets.collapsible_section import (
    CollapsibleSection, COLOR_DOMAIN_SKY, COLOR_DOMAIN_GROUND, COLOR_DOMAIN_AI
)
from gui.widgets.precision_slider import PrecisionSliderRow


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_theme_constants_and_primary_button_gradient():
    """Valida los fondos de relieve y el degradado táctil del botón principal."""
    assert BG_CARD == "#222226"
    assert BG_CARD_HEADER == "#18181b"
    assert "qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #3B82F6, stop:1 #2563EB)" in STYLE_RUN_IDLE
    assert "border-top: 1px solid #60A5FA" in STYLE_RUN_IDLE


def test_collapsible_section_depth_and_domain_colors(qapp):
    """Valida relieve vertical y detección de micro-acentos semánticos."""
    sec_sky = CollapsibleSection("2. Estirado Lineal y Cielo", is_expanded=True)
    assert sec_sky._domain_color == COLOR_DOMAIN_SKY
    assert "#18181b" in sec_sky.header.styleSheet()
    assert "#222226" in sec_sky.content_area.styleSheet()
    assert "#2e2e35" in sec_sky.header.styleSheet()

    sec_gnd = CollapsibleSection("1. Paisaje y Máscara de Suelo", is_expanded=True, domain="ground")
    assert sec_gnd._domain_color == COLOR_DOMAIN_GROUND

    sec_ai = CollapsibleSection("5. Desacoplo Estelar y Fondo", is_expanded=True, domain="ai")
    assert sec_ai._domain_color == COLOR_DOMAIN_AI

    # Badge hereda color semántico por defecto
    sec_ai.set_status_badge("● Separadas")
    assert COLOR_DOMAIN_AI in sec_ai.lbl_badge.styleSheet()


def test_precision_slider_track_gradient(qapp):
    """Valida que los controles deslizantes soporten pistas con degradado y tirador estilizado."""
    from gui.theme import TEXT_PRIMARY, BG_CARD_HEADER
    row = PrecisionSliderRow("Temperatura:", -1000, 1000, 0)
    gradient = "qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #4B739B, stop:0.5 #2C2C32, stop:1 #9B794B)"
    row.set_track_gradient(gradient)

    ss = row.slider.styleSheet()
    assert gradient in ss
    assert "background: transparent" in ss  # sub-page transparente para no tapar la pista
    assert TEXT_PRIMARY in ss    # tirador píldora en tono claro del tema
    assert BG_CARD_HEADER in ss  # borde oscuro del tirador


def test_saturation_slider_style(qapp):
    """Valida el estilo degradado de doble capa en deslizadores de saturación."""
    from gui.theme import STATUS_INFO, DOMAIN_AI, OVERLAY_MAGENTA, STATUS_WARNING
    row = PrecisionSliderRow("Saturación:", 0, 250, 100)
    row.set_saturation_style()

    ss = row.slider.styleSheet()
    # Verifica espectro arcoíris fotográfico en groove
    assert STATUS_INFO in ss
    assert DOMAIN_AI in ss
    assert OVERLAY_MAGENTA in ss
    assert STATUS_WARNING in ss
    # Verifica velo en add-page para sensación táctil de dos capas
    assert "add-page:horizontal" in ss
    assert "rgba(18, 18, 20, 0.45)" in ss


def test_chroma_and_halo_gradients_towards_black(qapp):
    """Valida que los deslizadores de corrección cromática y halos vayan del color característico hacia negro."""
    from gui.developer.panels.panel_color_wb import ColorWbPanel
    from gui.theme import BG_CARD_HEADER
    panel = ColorWbPanel()

    # Reducción Verde SCNR: de verde #4B9B65 hacia negro BG_CARD_HEADER
    ss_scnr = panel.row_scnr_green.slider.styleSheet()
    assert "#4B9B65" in ss_scnr
    assert BG_CARD_HEADER in ss_scnr

    # Halos Magenta: de magenta #9B4B8E hacia negro BG_CARD_HEADER
    ss_unpurple = panel.row_unpurple.slider.styleSheet()
    assert "#9B4B8E" in ss_unpurple
    assert BG_CARD_HEADER in ss_unpurple


def test_mask_layers_domain_accent_and_highlight(qapp):
    """Valida los colores característicos de capas (estrellas, suelo, starless, base, ráster) y resaltado táctil."""
    from gui.widgets.mask_layers_widget import (
        MaskLayersWidget, MaskLayer,
        MASK_TYPE_IMAGE_BASE, MASK_TYPE_IMAGE_STARS, MASK_TYPE_IMAGE_STARLESS,
        MASK_TYPE_IMAGE_GROUND, MASK_TYPE_IMAGE_RASTER
    )
    from gui.theme import (
        STATUS_INFO, DOMAIN_AI, DOMAIN_GROUND, ACCENT_COBALT, STATUS_WARNING, BG_CARD_ALT
    )
    from PySide6.QtWidgets import QWidget

    widget = MaskLayersWidget()
    layer_base = MaskLayer(id="b1", name="Base", mask_type=MASK_TYPE_IMAGE_BASE)
    layer_stars = MaskLayer(id="s1", name="Estrellas", mask_type=MASK_TYPE_IMAGE_STARS)
    layer_starless = MaskLayer(id="sl1", name="Starless", mask_type=MASK_TYPE_IMAGE_STARLESS)
    layer_gnd = MaskLayer(id="g1", name="Suelo", mask_type=MASK_TYPE_IMAGE_GROUND)
    layer_raster = MaskLayer(id="r1", name="Ráster", mask_type=MASK_TYPE_IMAGE_RASTER)

    # Verificación de colores de dominio
    assert widget._get_layer_domain_colors(layer_stars)[0] == STATUS_INFO       # Celeste/Info
    assert widget._get_layer_domain_colors(layer_starless)[0] == DOMAIN_AI      # Violeta
    assert widget._get_layer_domain_colors(layer_gnd)[0] == DOMAIN_GROUND       # Ámbar
    assert widget._get_layer_domain_colors(layer_base)[0] == ACCENT_COBALT      # Azul cobalto
    assert widget._get_layer_domain_colors(layer_raster)[0] == STATUS_WARNING   # Ámbar solar

    row_w = QWidget()
    row_w.setObjectName("LayerRowWidget")

    # Suelo seleccionado: borde ámbar y fondo BG_CARD_ALT
    widget._style_layer_row(row_w, layer_gnd, is_selected=True)
    ss_gnd = row_w.styleSheet()
    assert BG_CARD_ALT in ss_gnd
    assert f"border-left: 3px solid {DOMAIN_GROUND}" in ss_gnd

    # Estrellas seleccionado: borde STATUS_INFO
    widget._style_layer_row(row_w, layer_stars, is_selected=True)
    ss_stars = row_w.styleSheet()
    assert BG_CARD_ALT in ss_stars
    assert f"border-left: 3px solid {STATUS_INFO}" in ss_stars

    # Starless seleccionado: borde violeta DOMAIN_AI
    widget._style_layer_row(row_w, layer_starless, is_selected=True)
    ss_starless = row_w.styleSheet()
    assert BG_CARD_ALT in ss_starless
    assert f"border-left: 3px solid {DOMAIN_AI}" in ss_starless

    # Deseleccionado: borde tenue según dominio
    widget._style_layer_row(row_w, layer_stars, is_selected=False)
    ss_unsel = row_w.styleSheet()
    assert "rgba(56, 189, 248, 0.40)" in ss_unsel
