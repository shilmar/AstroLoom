# tests/test_sharpening.py
"""
Pruebas unitarias para la Máscara de Enfoque con Detección de Bordes ,
integración en DeveloperState, pipeline no destructivo y verificación de caché de grafos ONNX.
"""
import os
import numpy as np
import pytest

from core.sharpening import compute_edge_mask, apply_unsharp_mask
from gui.developer.developer_state import DeveloperState
from gui.developer.pipeline import apply_developer_pipeline
from core.developer_presets import interpolate_preset_params, PARAM_BOUNDS, PARAM_KEYS_DETAILS
from core.onnx_runtime import (
    _get_cached_graph_path,
    _is_cache_valid,
)


def test_edge_mask_neutral_and_properties():
    """Verifica que con masking=0 la máscara sea 1.0, y con masking>0 aísle bordes sin NaNs."""
    # Imagen sintética 100x100 con un cuadrado brillante en el centro sobre fondo oscuro
    img = np.zeros((100, 100, 3), dtype=np.float32)
    img[30:70, 30:70, :] = 0.8  # Borde nítido en el perímetro del cuadrado

    # masking = 0 -> Máscara blanca total
    mask_0 = compute_edge_mask(img, masking=0.0, scope="global")
    assert mask_0.shape == (100, 100)
    assert mask_0.dtype == np.float32
    assert np.allclose(mask_0, 1.0)

    # masking = 50 -> Los bordes del cuadrado deben tener valores altos y el fondo plano debe ser 0.0
    mask_50 = compute_edge_mask(img, masking=50.0, scope="global")
    assert not np.isnan(mask_50).any()
    assert np.all(mask_50 >= 0.0) and np.all(mask_50 <= 1.0)
    
    # El centro uniforme del cuadrado y el fondo lejano deben estar cercanos a 0
    assert mask_50[10, 10] < 0.05
    assert mask_50[50, 50] < 0.05
    # El borde (ej. x=30, y=50) debe tener valor alto
    assert mask_50[50, 30] > 0.5


def test_edge_mask_scopes():
    """Verifica el confinamiento por ámbitos: Solo Suelo, Cielo sin estrellas y Global."""
    img = np.zeros((100, 100, 3), dtype=np.float32)
    img[20:80, 20:80] = 0.9

    # sky_mask: mitad superior (y < 50) es cielo (1.0), mitad inferior es suelo (0.0)
    sky_mask = np.zeros((100, 100), dtype=np.float32)
    sky_mask[:50, :] = 1.0

    # 1. Ámbito 'ground': el cielo debe forzarse a 0.0
    mask_gnd = compute_edge_mask(img, masking=20.0, sky_mask=sky_mask, scope="ground")
    assert np.all(mask_gnd[:45, :] == 0.0)  # Cielo completamente protegido
    assert np.any(mask_gnd[55:, :] > 0.3)  # Suelo enfocado en los bordes

    # 2. Ámbito 'sky_starless': el suelo debe forzarse a 0.0
    stars_mask = np.zeros((100, 100), dtype=np.float32)
    stars_mask[25, 25] = 1.0  # Estrella en el cielo

    mask_sky = compute_edge_mask(img, masking=20.0, sky_mask=sky_mask, stars_mask=stars_mask, scope="sky_starless")
    assert np.all(mask_sky[55:, :] == 0.0)  # Suelo protegido
    assert mask_sky[25, 25] == 0.0          # Estrella excluida


def test_apply_unsharp_mask_math():
    """Comprueba el cálculo matemático de altas frecuencias USM y la preservación de color."""
    np.random.seed(42)
    img = np.random.uniform(0.2, 0.8, (64, 64, 3)).astype(np.float32)
    
    # Con amount=0, debe devolver la imagen intacta
    res_0 = apply_unsharp_mask(img, amount=0.0)
    assert np.array_equal(res_0, img)

    # Con amount=60, debe realzar gradientes locales respetando [0.0, 1.0]
    res_sharp = apply_unsharp_mask(img, amount=60.0, radius=1.0, detail=25.0)
    assert res_sharp.shape == img.shape
    assert not np.isnan(res_sharp).any()
    assert np.all(res_sharp >= 0.0) and np.all(res_sharp <= 1.0)
    # Debe haber diferencias en zonas de alta frecuencia
    assert not np.allclose(res_sharp, img)


def test_sharpening_pipeline_integration():
    """Comprueba que el pipeline headless ejecute la etapa 14b con normalidad y en modo previsualización."""
    img = np.ones((80, 80, 3), dtype=np.float32) * 0.3
    # Crear un escalón de contraste
    img[20:60, 20:60] = 0.7

    # 1. Pipeline normal con enfoque activo
    state_sharp = DeveloperState(
        sharp_amount=80,
        sharp_radius=12,
        sharp_detail=30,
        sharp_masking=20,
        sharp_scope_idx=2  # Global
    )
    state_zero = DeveloperState(sharp_amount=0, sharp_scope_idx=2)
    res_zero = apply_developer_pipeline(img, state_zero, is_preview=True)
    res_sharp = apply_developer_pipeline(img, state_sharp, is_preview=True)
    assert res_sharp is not None
    assert res_sharp.shape == (80, 80, 3)
    assert not np.isnan(res_sharp).any()
    assert float(np.max(np.abs(res_sharp - res_zero))) > 0.05, "sharp_amount=80 no produjo efecto real en los bordes"

    # 2. Pipeline con previsualización de máscara de bordes (Alt-drag / Botón Ojo)
    state_preview = DeveloperState(
        sharp_amount=80,
        sharp_radius=12,
        sharp_masking=20,
        sharp_mask_preview=True
    )
    res_preview = apply_developer_pipeline(img, state_preview, is_preview=True)
    assert res_preview is not None
    # La salida debe ser monocroma en los 3 canales (R == G == B)
    assert np.allclose(res_preview[..., 0], res_preview[..., 1])
    assert np.allclose(res_preview[..., 1], res_preview[..., 2])


def test_developer_state_and_presets_parity():
    """Valida la serialización de DeveloperState y la interpolación en presets."""
    state = DeveloperState(
        sharp_amount=65,
        sharp_radius=15,
        sharp_detail=40,
        sharp_masking=35,
        sharp_scope_idx=1
    )
    d = state.to_dict()
    assert d["sharp_amount"] == 65
    assert d["sharp_radius"] == 15
    assert d["sharp_detail"] == 40
    assert d["sharp_masking"] == 35
    assert d["sharp_scope_idx"] == 1

    restored = DeveloperState.from_dict(d)
    assert restored.sharp_amount == 65
    assert restored.sharp_radius == 15
    assert restored.sharp_detail == 40
    assert restored.sharp_masking == 35
    assert restored.sharp_scope_idx == 1

    # Verificación en catálogo de presets
    assert "sharp_amount" in PARAM_KEYS_DETAILS
    assert "sharp_amount" in PARAM_BOUNDS

    base = {"sharp_amount": 0, "sharp_radius": 10}
    preset = {"sharp_amount": 100, "sharp_radius": 20}
    
    interp_100 = interpolate_preset_params(base, preset, intensity_pct=100.0)
    assert interp_100["sharp_amount"] == 100
    
    interp_50 = interpolate_preset_params(base, preset, intensity_pct=50.0)
    assert interp_50["sharp_amount"] == 50

    interp_0 = interpolate_preset_params(base, preset, intensity_pct=0.0)
    assert interp_0["sharp_amount"] == 0


def test_onnx_graph_cache_verification(tmp_path):
    """Verifica que las funciones de caché de grafos ONNX en disco (core.onnx_runtime) operen correctamente."""
    dummy_model = tmp_path / "model.onnx"
    dummy_model.write_bytes(b"dummy onnx weights")

    opt_path = _get_cached_graph_path(str(dummy_model), "gpu")
    cache_dir = os.path.dirname(opt_path)
    assert os.path.isdir(cache_dir)
    assert cache_dir.endswith(".cache")
    assert opt_path.endswith("model_gpu_opt.onnx")
    assert not _is_cache_valid(opt_path, str(dummy_model))

    # Crear archivo de caché simulado
    with open(opt_path, "wb") as f:
        f.write(b"optimized graph bytes")
    assert _is_cache_valid(opt_path, str(dummy_model))


def test_mask_layer_sharpening_and_raster():
    """Verifica que el enfoque se aplique en capas de ajuste, Capa Suelo y Capas Ráster."""
    from core.mask_layers import (
        MaskLayer,
        MASK_TYPE_IMAGE_BASE,
        MASK_TYPE_IMAGE_GROUND,
        MASK_TYPE_IMAGE_RASTER,
        apply_all_mask_layers,
        apply_local_adjustments_to_image,
    )

    # 1. Serialización y deserialización de parámetros en MaskLayer
    layer = MaskLayer(
        name="Capa Terreno",
        mask_type=MASK_TYPE_IMAGE_GROUND,
        sharp_amount=75.0,
        sharp_radius=1.5,
        sharp_detail=45.0,
        sharp_masking=30.0,
    )
    d = layer.to_dict()
    assert d["sharp_amount"] == 75.0
    assert d["sharp_radius"] == 1.5
    assert d["sharp_detail"] == 45.0
    assert d["sharp_masking"] == 30.0

    restored = MaskLayer.from_dict(d)
    assert restored.sharp_amount == 75.0
    assert restored.sharp_radius == 1.5
    assert restored.sharp_detail == 45.0
    assert restored.sharp_masking == 30.0

    # 2. Comprobar apply_local_adjustments_to_image con enfoque activo
    np.random.seed(123)
    img = np.random.uniform(0.2, 0.8, (50, 50, 3)).astype(np.float32)
    mask = np.ones((50, 50), dtype=np.float32)

    res_neutro = apply_local_adjustments_to_image(img, mask, MaskLayer(sharp_amount=0.0))
    assert np.allclose(res_neutro, img)

    res_sharp = apply_local_adjustments_to_image(img, mask, layer)
    assert res_sharp.shape == img.shape
    assert not np.isnan(res_sharp).any()
    assert not np.allclose(res_sharp, img)

    # 3. Comprobar Capa Ráster con enfoque en apply_all_mask_layers
    raster_layer = MaskLayer(
        name="Exposición Primer Plano",
        mask_type=MASK_TYPE_IMAGE_RASTER,
        sharp_amount=90.0,
        sharp_radius=1.2,
        sharp_detail=50.0,
        sharp_masking=10.0,
        opacity=1.0,
    )
    raster_layer.set_image_data(img.copy())

    base_layer = MaskLayer(
        name="Fondo Base",
        mask_type=MASK_TYPE_IMAGE_BASE,
        opacity=1.0,
    )

    layers_stack = [raster_layer, base_layer]
    comp = apply_all_mask_layers(img, layers_stack)
    assert comp is not None
    assert comp.shape == img.shape
    assert not np.isnan(comp).any()
    # Debe ser distinto del lienzo original por el enfoque aplicado a la capa ráster
    assert not np.allclose(comp, img)


def test_edge_mask_bw_preview_mode():
    """Verifica que el modo B&W genere un overlay monocromo opaco y que el botón de capa lo controle."""
    try:
        from PySide6.QtWidgets import QApplication
        from gui.canvas import MaskCanvas
        from gui.widgets.mask_layers_widget import MaskLayersWidget
        from core.mask_layers import MaskLayer, MASK_TYPE_IMAGE_GROUND
    except ImportError:
        pytest.skip("PySide6 o Canvas no disponible en este entorno.")

    app = QApplication.instance() or QApplication([])

    # 1. MaskCanvas en modo "bw"
    canvas = MaskCanvas()
    dummy_img = np.full((60, 60, 3), 0.5, dtype=np.float32)
    canvas.load_image(dummy_img)

    mask = np.zeros((60, 60), dtype=np.float32)
    mask[20:40, 20:40] = 1.0  # Región cuadrada blanca central

    canvas.set_refined_mask(mask, mode="bw")
    canvas.set_mask_visible(True)

    assert canvas._mask_overlay_buf is not None
    assert canvas._mask_overlay_buf.shape == (60, 60, 4)
    # Debe ser completamente opaco (alpha = 255)
    assert np.all(canvas._mask_overlay_buf[..., 3] == 255)
    # Monocromo exacto R == G == B
    assert np.array_equal(canvas._mask_overlay_buf[..., 0], canvas._mask_overlay_buf[..., 1])
    assert np.array_equal(canvas._mask_overlay_buf[..., 1], canvas._mask_overlay_buf[..., 2])
    # La zona blanca debe tener valor 255 y la negra 0
    assert canvas._mask_overlay_buf[30, 30, 0] == 255
    assert canvas._mask_overlay_buf[5, 5, 0] == 0

    # 2. MaskLayersWidget: verificar existencia de botón y emisión de señal
    w = MaskLayersWidget()
    w.set_getters(
        img_getter=lambda: dummy_img,
        mask_getter=lambda: None
    )
    gnd_layer = MaskLayer(name="Suelo", mask_type=MASK_TYPE_IMAGE_GROUND, sharp_masking=30.0)
    w.layers = [gnd_layer]
    w._rebuild_list_items(select_layer_id=gnd_layer.id)

    assert hasattr(w, "btn_sharp_mask_preview")
    assert w.btn_sharp_mask_preview.isCheckable()

    received_signals = []
    w.preview_mask_requested.connect(lambda data: received_signals.append(data))

    # Activar botón ojo
    w.btn_sharp_mask_preview.setChecked(True)
    assert len(received_signals) >= 1
    last_data = received_signals[-1]
    assert isinstance(last_data, tuple)
    edge_m, mode = last_data
    assert mode == "bw"
    assert edge_m.shape == (60, 60)

    # Desactivar botón ojo
    w.btn_sharp_mask_preview.setChecked(False)
    assert received_signals[-1] is None


def test_sharpening_panel_wavelets_controls():
    """Verifica que SharpeningPanel encapsula los controles de Ondículas Multiescala y su sincronización de estado."""
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])

    from gui.developer.panels.panel_sharpening import SharpeningPanel
    panel = SharpeningPanel()

    assert hasattr(panel, "row_ond_est")
    assert hasattr(panel, "row_ond_bg")
    assert panel.row_ond_est.slider.minimum() == -100
    assert panel.row_ond_est.slider.maximum() == 100
    assert panel.row_ond_est.slider.value() == 0
    assert panel.row_ond_bg.slider.minimum() == 0
    assert panel.row_ond_bg.slider.maximum() == 100
    assert panel.row_ond_bg.slider.value() == 0

    # Test get_state / set_state
    panel.set_state({"ond_est_val": 45, "ond_bg_val": 30, "sharp_amount": 50})
    state = panel.get_state()
    assert state["ond_est_val"] == 45
    assert state["ond_bg_val"] == 30
    assert state["sharp_amount"] == 50

    # Test reset_sharpening
    panel.reset_sharpening()
    st_reset = panel.get_state()
    assert st_reset["ond_est_val"] == 0
    assert st_reset["ond_bg_val"] == 0
    assert st_reset["sharp_amount"] == 0


def test_pipeline_wavelet_multiscale_enhancement():
    """Verifica que apply_developer_pipeline ejecuta la etapa 14c de ondículas multiescala."""
    img = np.full((80, 80, 3), 0.35, dtype=np.float32)
    # Agregar una perturbación sinusoidal simulando filamentos
    y, x = np.ogrid[:80, :80]
    img += 0.05 * np.sin(x * 0.25)[..., np.newaxis]
    img = np.clip(img, 0.0, 1.0).astype(np.float32)

    # 1. Pipeline con estirado neutro y ondículas activas
    st_wavelets = DeveloperState(
        stretch_mode="mtf",
        bp_val=0.0,
        mtf_val=0.5,  # Línea recta f(x)=x
        ond_est_val=60,
        ond_bg_val=20,
        sharp_scope_idx=2  # Global
    )
    res_ond = apply_developer_pipeline(img, st_wavelets, is_preview=True)
    assert res_ond is not None
    assert res_ond.shape == img.shape
    assert not np.isnan(res_ond).any()
    assert np.all(res_ond >= 0.0) and np.all(res_ond <= 1.0)
    # Debe diferir de la imagen original por la modulación de escala
    assert not np.allclose(res_ond, img)



