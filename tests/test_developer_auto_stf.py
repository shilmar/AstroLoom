"""Tests focalizados para Auto-STF 1 clic no destructivo en el Revelador."""
from types import SimpleNamespace
import numpy as np

from gui.developer.canvas_tools.toolbar import CanvasToolbarController
from gui.developer.render_engine import RenderController


class _FakeSignal:
    def __init__(self, checked: bool = False):
        self._checked = checked
        self._blocked = False
        self.calls = []

    def blockSignals(self, block: bool):
        self._blocked = block

    def setChecked(self, val: bool):
        self._checked = bool(val)

    def isChecked(self) -> bool:
        return self._checked

    def setText(self, txt: str):
        self.text = txt

    def setStyleSheet(self, qss: str):
        self.qss = qss


class _FakeCanvas:
    def __init__(self, w: int = 40, h: int = 30):
        self._w = w
        self._h = h
        self.split_view_enabled = False
        self.split_orientation = "vertical"
        self.external_crop = None
        self.last_lut_call = None

    def width(self) -> int:
        return self._w

    def height(self) -> int:
        return self._h

    def set_external_crop(self, rect, full_shape, sensor_center=None):
        self.external_crop = (rect, full_shape, sensor_center)

    def update_display_u16_lut(self, img_u16, lut_after, before_u16=None, lut_before=None):
        self.last_lut_call = (img_u16, lut_after, before_u16, lut_before)


class _DummyDev:
    def __init__(self, image=None):
        self.image_32bit = image
        self.image_starless = None
        self.image_stars = None
        self.current_mask = None
        self.proxy_mask = None
        self.view_layer_mode = 0
        self.preview_proxy = None
        self.is_zoomed_100 = False
        self.zoom_rel_coords = (0.5, 0.5)
        self._zoom_crop_rect = None
        self.canvas = _FakeCanvas()
        self.btn_auto_stf = _FakeSignal(False)
        self.lbl_tool_badge = _FakeSignal()
        self.spin_bp = SimpleNamespace(value=lambda: 0.0)
        self.spin_mtf = SimpleNamespace(value=lambda: 0.5)
        self.async_pipeline = None
        self.notices = []
        self.logs = []
        self.preview_calls = 0
        self.before_refresh_calls = 0
        self.toolbar = CanvasToolbarController(self)
        self.toolbar.show_canvas_notice = self.show_canvas_notice
        self.toolbar._generate_before_reference = self._generate_before_reference
        self.render_ctrl = RenderController(self)

    def show_canvas_notice(self, text: str) -> None:
        self.notices.append(text)

    def log_message(self, text: str) -> None:
        self.logs.append(text)

    def update_stretch_preview(self, immediate: bool = False, synchronous=None):
        self.preview_calls += 1

    def _generate_before_reference(self) -> None:
        self.before_refresh_calls += 1

    def on_auto_stf_toggled(self, checked: bool) -> None:
        return self.toolbar.on_auto_stf_toggled(checked)

    def _apply_auto_stf_display(self) -> bool:
        return self.toolbar._apply_auto_stf_display()

    def _reset_auto_stf_ui(self) -> None:
        return self.toolbar._reset_auto_stf_ui()

    def _do_update_stretch_preview(self, synchronous=None):
        return self.render_ctrl._do_update_stretch_preview(synchronous=synchronous)


def _make_linear_img() -> np.ndarray:
    rng = np.random.default_rng(42)
    img = np.clip(rng.normal(0.01, 0.002, size=(64, 80, 3)), 0.0, 1.0).astype(np.float32)
    img[20:24, 30:34, :] = 0.9
    return img


def test_auto_stf_without_image_unchecks_and_notifies():
    dev = _DummyDev(image=None)
    dev.btn_auto_stf.setChecked(True)
    dev.on_auto_stf_toggled(True)
    assert dev.btn_auto_stf.isChecked() is False
    assert getattr(dev, "_auto_stf_enabled", False) is False
    assert dev.notices


def test_auto_stf_toggle_is_non_destructive_and_supports_split_and_zoom():
    img = _make_linear_img()
    img_orig = img.copy()
    dev = _DummyDev(image=img)

    dev.btn_auto_stf.setChecked(True)
    dev.on_auto_stf_toggled(True)

    assert dev._auto_stf_enabled is True
    assert dev.preview_calls == 0
    assert np.array_equal(dev.image_32bit, img_orig)
    assert dev.spin_bp.value() == 0.0 and dev.spin_mtf.value() == 0.5
    assert "Auto-STF" in dev.lbl_tool_badge.text

    src_u16, lut, before_u16, lut_before = dev.canvas.last_lut_call
    assert src_u16.shape == img.shape
    assert lut.shape == (65536,)
    assert before_u16 is None and lut_before is None
    # El fondo lineal ~0.01 (índice ~655) debe levantarse claramente en pantalla
    assert int(lut[655]) > 35

    global_params = dev._auto_stf_params

    # Split View compara lineal (identidad) vs Auto-STF
    dev.canvas.split_view_enabled = True
    assert dev._apply_auto_stf_display() is True
    _, _, before_u16_s, lut_before_s = dev.canvas.last_lut_call
    assert before_u16_s is not None and lut_before_s is not None
    assert int(lut_before_s[655]) < 5
    assert "Split" in dev.lbl_tool_badge.text

    # Zoom 1:1 recorta image_32bit manteniendo los mismos parámetros globales (bp, mtf)
    dev.is_zoomed_100 = True
    assert dev._apply_auto_stf_display() is True
    zoom_u16, _, _, _ = dev.canvas.last_lut_call
    assert dev._auto_stf_params == global_params
    assert dev._zoom_crop_rect is not None
    x1, y1, x2, y2 = dev._zoom_crop_rect
    assert zoom_u16.shape[:2] == (y2 - y1, x2 - x1)

    # Apagar restaura la vista de revelado y regenera la referencia 'Antes'
    dev.on_auto_stf_toggled(False)
    assert dev._auto_stf_enabled is False
    assert dev.preview_calls == 1
    assert dev.before_refresh_calls == 1
    assert dev._auto_stf_u16_cache is None


def test_real_edit_exits_auto_stf_mode():
    dev = _DummyDev(image=_make_linear_img())
    dev.btn_auto_stf.setChecked(True)
    dev.on_auto_stf_toggled(True)
    dev.canvas.split_view_enabled = True
    dev.image_32bit = None  # Corta _do_update_stretch_preview sin requerir Qt completo
    dev._do_update_stretch_preview(synchronous=True)
    assert dev._auto_stf_enabled is False
    assert dev.btn_auto_stf.isChecked() is False
    assert dev.before_refresh_calls == 1
