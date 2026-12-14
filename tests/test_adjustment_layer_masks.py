"""Tests para máscaras de capa opcionales (recorte por pincel) en capas radial, lineal, luminancia y color."""
import numpy as np
import pytest

from core.mask_layers import (
    MaskLayer,
    MASK_TYPE_BRUSH,
    MASK_TYPE_COLOR,
    MASK_TYPE_GRADIENT_LINEAR,
    MASK_TYPE_GRADIENT_RADIAL,
    MASK_TYPE_LUMA,
    MASK_TYPE_SKY,
    apply_all_mask_layers,
    compute_effective_layer_mask,
    compute_layer_mask,
)
from core.tiled_mask import TiledMask256
from tests.conftest import close_widget


@pytest.mark.parametrize(
    "mtype",
    [MASK_TYPE_GRADIENT_RADIAL, MASK_TYPE_GRADIENT_LINEAR, MASK_TYPE_LUMA, MASK_TYPE_COLOR],
)
def test_adjustment_types_support_layer_mask(mtype):
    layer = MaskLayer(mask_type=mtype)
    assert layer.supports_layer_mask is True
    assert layer.supports_brush is True
    assert layer.has_brush_mask is False


def test_radial_layer_cutout_mask_and_inversion():
    h, w = 80, 100
    base_rgb = np.full((h, w, 3), 0.3, dtype=np.float32)

    layer = MaskLayer(
        mask_type=MASK_TYPE_GRADIENT_RADIAL,
        radial_center=(0.5, 0.5),
        radial_radius_x=0.4,
        radial_radius_y=0.4,
        radial_feather=0.5,
        exposure=1.5,
    )
    m_base = compute_layer_mask(layer, base_rgb)
    assert m_base[40, 50] > 0.9

    # Cortar la mitad izquierda con máscara de capa (0.0 izquierda, 1.0 derecha)
    cutout = np.zeros((h, w), dtype=np.float32)
    cutout[:, 50:] = 1.0
    layer.brush_mask = cutout

    m_cut = compute_layer_mask(layer, base_rgb)
    assert np.all(m_cut[:, :50] == 0.0)
    assert m_cut[40, 60] > 0.5

    # Invertir capa debe invertir solo el radial, manteniendo bloqueada la mitad izquierda
    layer.inverted = True
    m_inv_base = compute_layer_mask(layer, base_rgb)
    assert np.all(m_inv_base[:, :50] == 0.0)
    assert m_inv_base[0, 99] > 0.9

    # Invertir máscara de recorte invierte qué mitad está permitida
    layer.inverted = False
    layer.invert_brush_mask()
    m_inv_cut = compute_layer_mask(layer, base_rgb)
    assert np.all(m_inv_cut[:, 50:] == 0.0)
    assert m_inv_cut[40, 40] > 0.5


def test_luma_color_linear_cutout_mask_and_crop_parity():
    fh, fw = 120, 160
    base_rgb = np.zeros((fh, fw, 3), dtype=np.float32)
    # Mitad superior brillante (luma alta) y roja; mitad inferior oscura
    base_rgb[:60, :, :] = np.array([0.85, 0.10, 0.10], dtype=np.float32)
    base_rgb[60:, :, :] = np.array([0.05, 0.05, 0.05], dtype=np.float32)

    cutout = np.zeros((fh, fw), dtype=np.float32)
    cutout[:, 80:] = 1.0  # Solo mitad derecha permitida

    for layer in (
        MaskLayer(mask_type=MASK_TYPE_LUMA, luma_min=0.2, luma_max=1.0, feather=0.05),
        MaskLayer(mask_type=MASK_TYPE_COLOR, color_hue=0.0, color_tolerance=25.0, color_min_sat=0.2, feather=0.05),
        MaskLayer(mask_type=MASK_TYPE_GRADIENT_LINEAR, linear_p0=(0.5, 0.0), linear_p1=(0.5, 1.0)),
    ):
        layer.brush_mask = cutout
        m_full = compute_effective_layer_mask(layer, base_rgb)
        assert np.all(m_full[:, :80] == 0.0)
        assert m_full[20, 120] > 0.5

        crop = (60, 10, 140, 70)
        sub_rgb = base_rgb[crop[1]:crop[3], crop[0]:crop[2]]
        m_crop = compute_effective_layer_mask(
            layer, sub_rgb, crop_rect=crop, full_image_shape=(fh, fw)
        )
        np.testing.assert_allclose(
            m_crop, m_full[crop[1]:crop[3], crop[0]:crop[2]], atol=1e-4
        )


def test_apply_all_mask_layers_respects_cutout_mask():
    h, w = 64, 64
    base_rgb = np.full((h, w, 3), 0.25, dtype=np.float32)
    cutout = np.zeros((h, w), dtype=np.float32)
    cutout[:, 32:] = 1.0

    layer = MaskLayer(
        mask_type=MASK_TYPE_GRADIENT_RADIAL,
        radial_center=(0.5, 0.5),
        radial_radius_x=0.45,
        radial_radius_y=0.45,
        exposure=1.5,
    )
    layer.brush_mask = cutout

    out = apply_all_mask_layers(base_rgb, [layer], use_cache=False)
    assert out is not None
    # Lado izquierdo sin máscara permanece intacto; lado derecho dentro del radial se ilumina
    np.testing.assert_allclose(out[:, :32], base_rgb[:, :32], atol=1e-5)
    assert out[32, 40, 0] > base_rgb[32, 40, 0] + 0.1


def test_mask_layers_widget_dual_target_and_tool_toggles(qapp):
    from gui.widgets.mask_layers_widget import MaskLayersWidget
    from gui.widgets.mask_layers.layer_thumbnails import get_raster_mask_thumbnail_pixmap

    widget = MaskLayersWidget()
    try:
        widget.set_getters(img_getter=lambda: np.full((60, 80, 3), 0.4, dtype=np.float32))
        brush_events = []
        grad_events = []
        widget.brush_tool_toggled.connect(lambda active, l: brush_events.append((active, l)))
        widget.gradient_tool_toggled.connect(lambda active, l: grad_events.append((active, l)))

        rad = widget.add_new_layer(MASK_TYPE_GRADIENT_RADIAL)
        assert rad.active_target == "image"
        assert grad_events[-1] == (True, rad)
        assert brush_events[-1][0] is False
        assert not widget.grp_mask_def.container_raster_mask_actions.isHidden()
        assert widget.grp_mask_def.container_brush_controls.isHidden()

        # Añadir máscara de recorte blanca
        widget._add_raster_layer_mask_white()
        assert rad.has_brush_mask is True
        assert rad.active_target == "mask"
        assert rad.brush_mode == "erase"
        assert grad_events[-1] == (False, None)
        assert brush_events[-1] == (True, rad)
        assert not widget.grp_mask_def.container_brush_controls.isHidden()

        # Invertir máscara base (layer.inverted) no debe invertir la miniatura de la máscara de recorte
        rad.set_brush_mask(TiledMask256(60, 80, 1.0))
        rad.inverted = True
        pix_cutout = get_raster_mask_thumbnail_pixmap(rad, "M", 40, 30)
        qimg = pix_cutout.toImage()
        assert qimg.pixelColor(20, 15).red() > 240

        # Quitar máscara restaura gizmo radial
        widget._remove_raster_layer_mask()
        assert rad.has_brush_mask is False
        assert rad.active_target == "image"
        assert brush_events[-1][0] is False
        assert grad_events[-1] == (True, rad)

        # Capa de luminancia también admite máscara y Ctrl+I sin máscara no crea máscara negra accidental
        luma = widget.add_new_layer(MASK_TYPE_LUMA)
        widget.invert_selected_brush_mask()
        assert luma.has_brush_mask is False

        widget._add_raster_layer_mask_black()
        assert luma.has_brush_mask is True
        assert luma.active_target == "mask"
        assert brush_events[-1] == (True, luma)
    finally:
        close_widget(widget, qapp)


def test_psd_export_uses_combined_mask_for_adjustment_with_cutout(tmp_path):
    from core.psd_export import export_developer_psd

    h, w = 32, 48
    img = np.full((h, w, 3), 0.3, dtype=np.float32)
    layer = MaskLayer(
        name="Radial Cut",
        mask_type=MASK_TYPE_GRADIENT_RADIAL,
        radial_center=(0.5, 0.5),
        radial_radius_x=0.45,
        radial_radius_y=0.45,
        exposure=1.0,
    )
    cutout = np.zeros((h, w), dtype=np.float32)
    cutout[:, 24:] = 1.0
    layer.brush_mask = cutout

    captured = {}

    def _fake_write_psd(filepath, w_in, h_in, depth_in, comp, layer_records, icc):
        captured["records"] = layer_records
        with open(filepath, "wb") as f:
            f.write(b"8BPS")
        return True

    import astroloom_rs
    orig_fn = astroloom_rs.write_psd_file
    astroloom_rs.write_psd_file = _fake_write_psd
    try:
        out_path = str(tmp_path / "test_cutout.psd")
        ok, _, _ = export_developer_psd(
            out_path,
            img,
            base_image=img,
            adjustment_layers=[layer],
            depth=8,
        )
        assert ok is True
        adj_rec = next(r for r in captured["records"] if r["name"] == "Ajuste - Radial Cut")
        m_f32 = adj_rec["mask"]
        assert m_f32 is not None
        # Mitad izquierda recortada a 0, esquina lejana derecha del radial también 0, centro derecho > 0.7
        assert np.all(m_f32[:, :24] == 0.0)
        assert m_f32[0, 47] == 0.0
        assert m_f32[16, 28] > 0.7
    finally:
        astroloom_rs.write_psd_file = orig_fn
