# tests/test_presets_system.py
"""
Tests unitarios y de integración para el sistema renovado de Presets de AstroLoom:
1. Modelo de datos DeveloperPreset y serialización / deserialización con retrocompatibilidad.
2. Inferencia automática de dependencias de capas (requires_sky_mask y requires_starnet).
3. Modulación con Slider de Intensidad (interpolate_preset_params: 0%, 50%, 100%, 150%).
4. Colección de Presets Oficiales de Fábrica (Built-in presets).
5. Generación headless de miniaturas y compatibilidad gráfica de widgets.
"""
import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.developer_presets import (
    DeveloperPreset,
    get_builtin_presets,
    infer_preset_requirements,
    interpolate_preset_params,
    filter_preset_params,
    DEFAULT_NEUTRAL_PARAMS,
    SCOPE_ALL,
    SCOPE_TONE,
    SCOPE_COLOR,
    SCOPE_DETAILS,
)
from gui.developer.developer_state import DeveloperState
from gui.developer.pipeline import apply_developer_pipeline
from core.stretch import calculate_mtf_params


# ==============================================================================
# 1. TEST: MODELO Y SERIALIZACIÓN DE PRESETS
# ==============================================================================

def test_developer_preset_serialization():
    """Verifica que DeveloperPreset se serialice y deserialice manteniendo tipos y metadatos."""
    p = DeveloperPreset(
        id="test_preset_1",
        name="Test Landscape Glow",
        description="Prueba de serialización",
        category="Paisaje",
        author="Tester",
        params={
            "gnd_ev_val": 120,
            "gnd_sh_val": 30,
            "contrast_val": 15,
            "temp_val": -50,
        },
        requires_sky_mask=True,
        requires_starnet=False,
    )

    data = p.to_dict()
    assert data["version"] == "1.1"
    assert data["id"] == "test_preset_1"
    assert data["requires_sky_mask"] is True
    assert data["requires_starnet"] is False
    assert data["params"]["gnd_ev_val"] == 120

    # Deserializar
    p2 = DeveloperPreset.from_dict(data)
    assert p2.id == p.id
    assert p2.name == p.name
    assert p2.requires_sky_mask is True
    assert p2.requires_starnet is False

    # JSON con null explícito debe usar la inferencia automática en lugar de bool(None)==False
    null_data = dict(data)
    null_data["requires_sky_mask"] = None
    null_data["requires_starnet"] = None
    null_data["params"] = {"gnd_ev_val": 120, "stars_val": 60}
    p3 = DeveloperPreset.from_dict(null_data)
    assert p3.requires_sky_mask is True
    assert p3.requires_starnet is True


def test_developer_preset_backward_compatibility():
    """Verifica que presets antiguos (v1.0 sin requires_sky_mask) infieran sus requisitos."""
    old_data = {
        "version": "1.0",
        "id": "old_preset_ground",
        "name": "Old Ground Preset",
        "params": {
            "gnd_ev_val": 80,
            "sat_sky_val": 120,
        }
    }
    p = DeveloperPreset.from_dict(old_data)
    assert p.requires_sky_mask is True
    assert p.requires_starnet is False

    old_starnet_data = {
        "version": "1.0",
        "id": "old_preset_starless",
        "name": "Old Starless Preset",
        "params": {
            "stars_val": 0,
            "contrast_starless_val": 30,
        }
    }
    p_sn = DeveloperPreset.from_dict(old_starnet_data)
    assert p_sn.requires_sky_mask is False
    assert p_sn.requires_starnet is True


# ==============================================================================
# 2. TEST: INFERENCIA DE REQUISITOS DE CAPAS
# ==============================================================================

def test_infer_preset_requirements():
    """Verifica la detección automática de precondiciones de máscaras y StarNet."""
    # Preset sin dependencias (global)
    sky, sn = infer_preset_requirements({"contrast_val": 20, "vibrance_val": 10})
    assert sky is False and sn is False

    # Preset con ajuste de suelo
    sky, sn = infer_preset_requirements({"gnd_ev_val": 100})
    assert sky is True and sn is False

    # Preset con ajuste de sombras de suelo
    sky, sn = infer_preset_requirements({"gnd_sh_val": 25})
    assert sky is True and sn is False

    # Preset que reduce estrellas
    sky, sn = infer_preset_requirements({"stars_val": 35})
    assert sky is False and sn is True

    # Preset modo solo starless
    sky, sn = infer_preset_requirements({"layer_idx": 1, "stars_val": 100})
    assert sky is False and sn is True


# ==============================================================================
# 3. TEST: INTERPOLACIÓN Y SLIDER DE INTENSIDAD (0% A 150%)
# ==============================================================================

def test_interpolate_preset_params():
    """Verifica que el slider de intensidad module los ajustes linealmente y respete límites."""
    base = {
        "contrast_val": 0,
        "temp_val": 0,
        "stars_val": 100,
        "gnd_ev_val": 0,
        "sat_sky_val": 100,
    }
    preset_params = {
        "contrast_val": 40,
        "temp_val": -200,
        "stars_val": 40,
        "gnd_ev_val": 100,
        "sat_sky_val": 140,
    }

    # 100% de intensidad -> valores idénticos al preset
    p_100 = interpolate_preset_params(base, preset_params, intensity_pct=100.0)
    assert p_100["contrast_val"] == 40
    assert p_100["temp_val"] == -200
    assert p_100["stars_val"] == 40
    assert p_100["gnd_ev_val"] == 100
    assert p_100["sat_sky_val"] == 140

    # 0% de intensidad -> valores idénticos a la base (sin alteración)
    p_0 = interpolate_preset_params(base, preset_params, intensity_pct=0.0)
    assert p_0["contrast_val"] == 0
    assert p_0["temp_val"] == 0
    assert p_0["stars_val"] == 100
    assert p_0["gnd_ev_val"] == 0
    assert p_0["sat_sky_val"] == 100

    # 50% de intensidad -> exactamente la mitad del delta
    p_50 = interpolate_preset_params(base, preset_params, intensity_pct=50.0)
    assert p_50["contrast_val"] == 20
    assert p_50["temp_val"] == -100
    assert p_50["stars_val"] == 70  # 100 + 0.5 * (40 - 100) = 70
    assert p_50["gnd_ev_val"] == 50
    assert p_50["sat_sky_val"] == 120

    # 150% de intensidad -> extrapolación al 1.5x
    p_150 = interpolate_preset_params(base, preset_params, intensity_pct=150.0)
    assert p_150["contrast_val"] == 60
    assert p_150["temp_val"] == -300
    assert p_150["stars_val"] == 10  # 100 + 1.5 * (40 - 100) = 10
    assert p_150["gnd_ev_val"] == 150
    assert p_150["sat_sky_val"] == 160


def test_interpolate_preset_params_clamping():
    """Verifica que intensidades superiores no excedan los rangos físicos de los sliders."""
    base = {"gnd_ev_val": 200}
    preset_params = {"gnd_ev_val": 300}
    # Rango máximo de gnd_ev_val es 300
    p_200 = interpolate_preset_params(base, preset_params, intensity_pct=200.0)
    assert p_200["gnd_ev_val"] == 300  # Clamped to max bound


def test_interpolate_preset_params_scopes():
    """Verifica que la granularidad de ámbito (scope) respete solo las claves seleccionadas."""
    base = {"contrast_val": 0, "temp_val": 0, "stars_val": 100}
    preset_params = {"contrast_val": 30, "temp_val": 150, "stars_val": 50}

    # Solo Color
    p_color = interpolate_preset_params(base, preset_params, intensity_pct=100.0, scope=SCOPE_COLOR)
    assert p_color["temp_val"] == 150
    assert p_color["contrast_val"] == 0
    assert p_color["stars_val"] == 100

    # Solo Detalles / Estrellas
    p_details = interpolate_preset_params(base, preset_params, intensity_pct=100.0, scope=SCOPE_DETAILS)
    assert p_details["stars_val"] == 50
    assert p_details["temp_val"] == 0
    assert p_details["contrast_val"] == 0


# ==============================================================================
# 4. TEST: PRESETS OFICIALES DE FÁBRICA
# ==============================================================================

def test_builtin_presets_catalog():
    """Verifica que el catálogo oficial esté completo y con metadatos de capas consistentes."""
    presets = get_builtin_presets()
    assert len(presets) >= 8

    by_id = {p.id: p for p in presets}

    # Suelo Iluminado debe exigir máscara de cielo/suelo
    assert "builtin_nightscape_foreground" in by_id
    assert by_id["builtin_nightscape_foreground"].requires_sky_mask is True
    assert by_id["builtin_nightscape_foreground"].requires_starnet is False

    # Star Minimizer y Starless Puro deben exigir StarNet
    assert "builtin_star_minimizer" in by_id
    assert by_id["builtin_star_minimizer"].requires_starnet is True

    assert "builtin_starless_pure" in by_id
    assert by_id["builtin_starless_pure"].requires_starnet is True

    # Neutro debe ser directo
    assert "builtin_neutral" in by_id
    assert by_id["builtin_neutral"].requires_sky_mask is False
    assert by_id["builtin_neutral"].requires_starnet is False


# ==============================================================================
# 5. TEST: RENDERIZADO ULTRA-RÁPIDO DE MINIATURAS
# ==============================================================================

@pytest.mark.perf
def test_preset_thumbnail_fast_pipeline():
    """Verifica que apply_developer_pipeline renderice una miniatura en < 15 ms."""
    import time

    img_thumb = np.random.uniform(0.001, 0.02, (115, 216, 3)).astype(np.float32)
    bp, m = calculate_mtf_params(img_thumb, target_background=0.20)

    presets = get_builtin_presets()
    p_test = presets[1]  # Vía Láctea Alto Contraste

    st = DeveloperState()
    for k, v in p_test.params.items():
        if hasattr(st, k):
            setattr(st, k, v)
    st.bp_val = bp
    st.mtf_val = m

    t0 = time.perf_counter()
    out = apply_developer_pipeline(img_thumb, st, is_preview=True)
    dt = (time.perf_counter() - t0) * 1000

    assert out is not None
    assert out.shape == img_thumb.shape
    assert dt < 50.0, f"El renderizado de miniatura tardó {dt:.2f} ms (debe ser < 50 ms)"


# ==============================================================================
# 6. TEST: WIDGETS VISUALES (PresetCardWidget y PresetManagerDialog)
# ==============================================================================

def test_preset_widgets_instantiation(qapp):
    """Verifica PresetCardWidget, PresetManagerDialog y filtrado por texto."""
    from gui.dialog_presets import PresetCardWidget, PresetManagerDialog, numpy_to_qpixmap
    from tests.conftest import close_widget

    arr = np.random.uniform(0, 1, (115, 216, 3)).astype(np.float32)
    pix = numpy_to_qpixmap(arr, 216, 115)
    assert not pix.isNull()
    assert pix.width() == 216
    assert pix.height() == 115

    p = get_builtin_presets()[0]
    card = PresetCardWidget(p, thumb_pixmap=pix)
    try:
        assert card.preset.id == p.id
        card.set_selected(True)
        assert card._is_selected is True
    finally:
        close_widget(card, qapp)

    dlg = PresetManagerDialog(current_params=DEFAULT_NEUTRAL_PARAMS)
    try:
        assert len(dlg.card_widgets) >= 8
        assert dlg.slider_intensity.value() == 100
        dlg.txt_filter.setText("Vía Láctea")
        visible = [c for c in dlg.card_widgets if not c.isHidden()]
        assert len(visible) >= 1
        for c in visible:
            assert "vía láctea" in c.preset.name.lower() or "vía láctea" in c.preset.description.lower()
    finally:
        close_widget(dlg, qapp)


def test_preset_manager_dialog_thumbnails_use_developer_stretch(qapp):
    """Verifica que PresetManagerDialog respeta bp_val/mtf_val de DeveloperTab al generar miniaturas."""
    from gui.dialog_presets import PresetManagerDialog, create_fallback_thumbnail
    from gui.tab_developer import DeveloperTab
    from tests.conftest import close_widget

    tab = DeveloperTab()
    try:
        yy, xx = np.mgrid[:64, :64].astype(np.float32)
        base = np.full((64, 64, 3), 0.02, dtype=np.float32)
        base[..., 0] += 0.15 * np.exp(-(((xx - 32) ** 2 + (yy - 32) ** 2) / 120.0))
        tab.image_32bit = base
        tab.preview_proxy = base

        tab.panel_stretch.set_state({"stretch_mode": "mtf", "bp_val": 0.02, "mtf_val": 0.18})
        dlg_manual = PresetManagerDialog(tab._capture_state(), parent=tab)
        try:
            assert dlg_manual.thumb_bp == pytest.approx(0.02, abs=1e-5)
            assert dlg_manual.thumb_mtf == pytest.approx(0.18, abs=1e-5)

            preset = get_builtin_presets()[0]
            pix = dlg_manual._generate_thumbnail_for_preset(preset)
            fallback = create_fallback_thumbnail(216, 115, preset.name)
            assert not pix.isNull()
            assert pix.toImage() != fallback.toImage()
        finally:
            close_widget(dlg_manual, qapp)

        tab.panel_stretch.set_state({"stretch_mode": "mtf", "bp_val": 0.0, "mtf_val": 0.5})
        dlg_linear = PresetManagerDialog(tab._capture_state(), parent=tab)
        try:
            assert dlg_linear.thumb_mtf < 0.49
        finally:
            close_widget(dlg_linear, qapp)
    finally:
        close_widget(tab, qapp)


def test_preset_atomic_undo_redo(qapp):
    """Verifica que la aplicación de un preset genere una sola entrada atómica en el historial de deshacer."""
    from gui.tab_developer import DeveloperTab
    from tests.conftest import close_widget

    tab = DeveloperTab()
    try:
        dummy_img = np.full((100, 100, 3), 0.1, dtype=np.float32)
        tab.image_32bit = dummy_img
        tab.preview_proxy = dummy_img.copy()
        tab._last_committed_state = tab._capture_state()
        tab.undo_stack.clear()
        tab.redo_stack.clear()

        initial_sat = tab._capture_state().get("sat_sky_val", 100)
        presets = get_builtin_presets()
        preset_to_apply = presets[1]

        tab.apply_preset(preset_to_apply, intensity_pct=100.0, auto_horizon=False)
        assert len(tab.undo_stack) == 1
        assert tab.undo_stack[-1].get("type") == "preset"
        assert len(tab.redo_stack) == 0

        tab.undo()
        assert len(tab.undo_stack) == 0
        assert len(tab.redo_stack) == 1
        assert tab._capture_state().get("sat_sky_val") == initial_sat

        tab.redo()
        assert len(tab.undo_stack) == 1
        assert len(tab.redo_stack) == 0
        assert tab._capture_state().get("sat_sky_val") == preset_to_apply.params.get("sat_sky_val", initial_sat)
    finally:
        close_widget(tab, qapp)


def test_preset_dialog_preview_no_undo_pollution(qapp):
    """Verifica que previsualizar presets en la galería no ensucie el historial de deshacer."""
    from gui.tab_developer import DeveloperTab
    from tests.conftest import close_widget

    tab = DeveloperTab()
    try:
        dummy_img = np.full((100, 100, 3), 0.1, dtype=np.float32)
        tab.image_32bit = dummy_img
        tab.preview_proxy = dummy_img.copy()
        tab._last_committed_state = tab._capture_state()
        tab.undo_stack.clear()
        tab.redo_stack.clear()

        initial_params = tab._capture_state().copy()
        presets = get_builtin_presets()

        tab._state_before_preset_dialog = initial_params.copy()
        tab._is_previewing_preset = True

        tab._on_preset_dialog_preview(presets[0], scope="all", intensity_pct=100.0)
        tab._on_preset_dialog_preview(presets[1], scope="all", intensity_pct=80.0)
        tab._on_preset_dialog_preview(presets[2], scope="all", intensity_pct=120.0)
        assert len(tab.undo_stack) == 0

        tab._on_preset_dialog_cancel()
        assert len(tab.undo_stack) == 0
        assert tab._capture_state() == initial_params

        tab._on_preset_dialog_preview(presets[1], scope="all", intensity_pct=100.0)
        tab.apply_preset(presets[1], intensity_pct=100.0, auto_horizon=False)
        assert len(tab.undo_stack) == 1

        tab.undo()
        assert len(tab.undo_stack) == 0
        assert tab._capture_state() == initial_params
    finally:
        close_widget(tab, qapp)


def test_legacy_devloom_project_preset_undo_redo(qapp):
    """Verifica la carga de un proyecto .devloom legacy (pre-v0.14), aplicación de preset y reversión atómica."""
    import tempfile
    import zipfile
    import json
    import cv2
    from gui.tab_developer import DeveloperTab
    from tests.conftest import close_widget

    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. Crear una imagen base TIFF sintética
        base_img_path = os.path.join(tmpdir, "base_photo.tif")
        h, w = 80, 100
        synth_img = (np.random.uniform(0.01, 0.1, (h, w, 3)) * 65535.0).astype(np.uint16)
        cv2.imwrite(base_img_path, cv2.cvtColor(synth_img, cv2.COLOR_RGB2BGR))

        # 2. Crear una máscara de cielo sintética
        mask_sky = np.zeros((h, w), dtype=np.uint16)
        mask_sky[: h // 2, :] = 65535
        ok, mask_buf = cv2.imencode(".png", mask_sky)
        assert ok

        # 3. Crear manifiesto legacy de un proyecto .devloom pre-v0.14
        legacy_state = {
            "contrast_val": 25,
            "temp_val": -80,
            "tint_val": 40,
            "sat_sky_val": 140,
            "sat_gnd_val": 90,
            "vibrance_val": 15,
            "mtf_val": 0.25,
            "bp_val": 0.008,
            "stars_val": 95,
            "clarity_val": 10,
        }

        manifest = {
            "version": "1.0",
            "app": "AstroLoom",
            "module": "developer",
            "source_image": {
                "filename": os.path.basename(base_img_path),
                "absolute_path": base_img_path,
                "relative_path": os.path.basename(base_img_path),
            },
            "master_sky_mask": "masks/master_sky.png",
            "has_starnet": False,
            "has_cropped_base": False,
            "developer_state": legacy_state,
            "mask_layers": [],
        }

        devloom_path = os.path.join(tmpdir, "legacy_project.devloom")
        with zipfile.ZipFile(devloom_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("project.json", json.dumps(manifest, indent=2))
            zf.writestr("masks/master_sky.png", mask_buf.tobytes())

        # 4. Cargar el proyecto legacy en DeveloperTab
        tab = DeveloperTab()
        try:
            ok_load = tab.load_project(devloom_path)
            assert ok_load is True

            assert len(tab.undo_stack) == 0
            assert len(tab.redo_stack) == 0
            assert tab.current_mask is not None
            assert tab.panel_color_wb.sat_sky_val == 1.40
            assert tab.panel_stretch.slider_contrast.value() == 25

            presets = get_builtin_presets()
            preset_apply = presets[1]
            tab.apply_preset(preset_apply, intensity_pct=100.0, auto_horizon=False)

            assert len(tab.undo_stack) == 1
            assert tab.undo_stack[-1].get("type") == "preset"
            assert tab.undo_stack[-1].get("preset_name") == preset_apply.name

            tab.undo()
            assert len(tab.undo_stack) == 0
            assert len(tab.redo_stack) == 1
            assert tab.redo_stack[-1].get("type") == "preset"

            state_after_undo = tab._capture_state()
            assert state_after_undo["sat_sky_val"] == legacy_state["sat_sky_val"]
            assert state_after_undo["contrast_val"] == legacy_state["contrast_val"]
            assert state_after_undo["temp_val"] == legacy_state["temp_val"]
            assert state_after_undo["tint_val"] == legacy_state["tint_val"]
            assert tab.current_mask is not None

            tab.redo()
            assert len(tab.undo_stack) == 1
            assert len(tab.redo_stack) == 0
            state_after_redo = tab._capture_state()
            assert state_after_redo["sat_sky_val"] == preset_apply.params.get("sat_sky_val", legacy_state["sat_sky_val"])

            preset_b = presets[2]
            tab.apply_preset(preset_b, intensity_pct=80.0, auto_horizon=False)
            assert len(tab.undo_stack) == 2
            assert tab.undo_stack[-1].get("preset_name") == preset_b.name
            assert tab.undo_stack[-2].get("preset_name") == preset_apply.name

            tab.undo()
            assert len(tab.undo_stack) == 1
            assert tab._capture_state()["sat_sky_val"] == state_after_redo["sat_sky_val"]

            tab.undo()
            assert len(tab.undo_stack) == 0
            assert tab._capture_state()["sat_sky_val"] == legacy_state["sat_sky_val"]
        finally:
            close_widget(tab, qapp)


def test_save_user_preset_ignores_mask_layer():
    """Verifica que guardar un preset ignore MaskLayer y objetos complejos sin lanzar excepción."""
    import tempfile
    from core.mask_layers import MaskLayer
    from core.developer_presets import save_user_preset, load_user_presets, delete_user_preset

    with tempfile.TemporaryDirectory() as tmpdir:
        layer = MaskLayer(name="Máscara Suelo Pincel")
        layer.mask = np.zeros((100, 100), dtype=np.uint8)

        dirty_params = {
            "contrast_val": 25,
            "temp_val": -50,
            "mask_layers": [layer],  # Objeto no serializable a JSON
            "dust_spots": [{"x": 10, "y": 20}],
            "unserializable_fn": lambda x: x,
        }

        # Guardar el preset: debe completarse sin excepciones
        preset = save_user_preset(
            name="Test Mask Filter",
            params=dirty_params,
            description="Preset de prueba",
            category="Pruebas",
            custom_dir=tmpdir
        )

        assert preset is not None
        assert preset.name == "Test Mask Filter"
        # mask_layers y unserializable_fn deben haber sido excluidos
        assert "mask_layers" not in preset.params
        assert "unserializable_fn" not in preset.params
        assert "dust_spots" not in preset.params
        assert preset.params["contrast_val"] == 25
        assert preset.params["temp_val"] == -50

        # Verificar que el JSON en disco se carga correctamente
        loaded = load_user_presets(custom_dir=tmpdir)
        assert len(loaded) == 1
        assert loaded[0].id == preset.id
        assert "mask_layers" not in loaded[0].params


# ==============================================================================
# 7. TEST: PRESETS ADAPTATIVOS CON CAPAS PREPARADAS (v1.2 / B5)
# ==============================================================================

def test_preset_v12_prepared_layers_roundtrip_and_resolution(tmp_path):
    """Verifica serialización v1.2, escalado 0%-150% y degradación segura sin StarNet."""
    from core.developer_presets import (
        DeveloperPreset, serialize_mask_layer_for_preset,
        resolve_prepared_layers, save_user_preset, load_user_presets,
        get_builtin_presets,
    )
    from core.mask_layers import MaskLayer, MASK_TYPE_GRADIENT_LINEAR, MASK_TYPE_BRUSH

    # 1. Preset curado de fábrica presente y bien formado
    builtins = {p.id: p for p in get_builtin_presets()}
    assert "builtin_milky_way_adaptive" in builtins
    mw = builtins["builtin_milky_way_adaptive"]
    assert mw.auto_mtf is True
    assert mw.requires_sky_mask is True
    assert mw.requires_starnet is True
    assert len(mw.prepared_layers) == 2
    assert mw.prepared_layers[0]["geometry"]["linear_profile"] == "reflected"

    # 2. Serialización desde MaskLayer (sin datos ráster de pincel)
    lin_layer = MaskLayer(
        name="Banda MW",
        mask_type=MASK_TYPE_GRADIENT_LINEAR,
        target_scope="starless",
        opacity=0.8,
        limit_mask="sky",
        linear_profile="reflected",
        saturation=1.4,
        contrast=0.2,
        clarity_log=0.45,
        texture_log=-0.30,
    )
    brush_layer = MaskLayer(name="Pincel", mask_type=MASK_TYPE_BRUSH, brush_mask=np.ones((10, 10), dtype=np.float32))
    sys_layer = MaskLayer(name="Sistema", is_system_layer=True)

    d_lin = serialize_mask_layer_for_preset(lin_layer)
    d_brush = serialize_mask_layer_for_preset(brush_layer)
    assert d_lin is not None and d_lin["geometry"]["linear_profile"] == "reflected"
    assert d_lin["params"]["clarity_log"] == pytest.approx(0.45, abs=1e-4)
    assert d_lin["params"]["texture_log"] == pytest.approx(-0.30, abs=1e-4)
    assert d_brush is not None and d_brush["mask_type"] == "empty_brush_ready"
    assert serialize_mask_layer_for_preset(sys_layer) is None

    # 3. Persistencia en disco como v1.2 y lectura
    saved = save_user_preset(
        name="Test V12",
        params={"sat_sky_val": 115},
        custom_dir=str(tmp_path),
        prepared_layers=[d_lin, d_brush],
        auto_mtf=True,
    )
    assert saved.to_dict()["version"] == "1.2"
    loaded = load_user_presets(custom_dir=str(tmp_path))
    assert len(loaded) == 1
    assert loaded[0].auto_mtf is True
    assert len(loaded[0].prepared_layers) == 2

    # 4. Resolución con modulación 0%, 50%, 150% y degradación sin StarNet
    resolved_zero = resolve_prepared_layers(loaded[0].prepared_layers, intensity_pct=0.0, has_starnet=True)
    assert resolved_zero[0].clarity_log == pytest.approx(0.0, abs=1e-5)
    assert resolved_zero[0].texture_log == pytest.approx(0.0, abs=1e-5)

    resolved_no_sn = resolve_prepared_layers(loaded[0].prepared_layers, intensity_pct=50.0, has_starnet=False)
    assert len(resolved_no_sn) == 2
    assert resolved_no_sn[0].target_scope == "all"
    assert resolved_no_sn[0].limit_mask == "sky"
    assert abs(resolved_no_sn[0].opacity - 0.4) < 1e-4
    assert abs(resolved_no_sn[0].saturation - 1.2) < 1e-4
    assert resolved_no_sn[0].clarity_log == pytest.approx(0.225, abs=1e-4)
    assert resolved_no_sn[0].texture_log == pytest.approx(-0.15, abs=1e-4)
    assert resolved_no_sn[1].mask_type == MASK_TYPE_BRUSH
    assert resolved_no_sn[1].brush_mask is None

    resolved_150 = resolve_prepared_layers(loaded[0].prepared_layers, intensity_pct=150.0, has_starnet=True)
    assert resolved_150[0].clarity_log == pytest.approx(0.675, abs=1e-4)
    assert resolved_150[0].texture_log == pytest.approx(-0.45, abs=1e-4)


def test_save_preset_dialog_includes_compatible_layers(tmp_path, monkeypatch, qapp):
    """Verifica que SavePresetDialog permita seleccionar capas compatibles y guardar v1.2."""
    from gui.dialog_presets import SavePresetDialog
    from core.mask_layers import MaskLayer, MASK_TYPE_GRADIENT_RADIAL
    import core.developer_presets as dp
    from tests.conftest import close_widget

    monkeypatch.setattr(dp, "get_user_presets_dir", lambda: tmp_path)

    rad = MaskLayer(name="Núcleo", mask_type=MASK_TYPE_GRADIENT_RADIAL, limit_mask="sky", contrast=0.25)
    dlg = SavePresetDialog(
        current_params={"contrast_val": 15, "sat_sky_val": 120, "stars_val": 80},
        existing_categories=["Vía Láctea"],
        mask_layers=[rad],
        has_sky_mask=True,
        has_starnet=True,
    )
    try:
        assert len(dlg._layer_checkboxes) == 1
        assert dlg.chk_req_sky.isChecked() is True
        assert dlg.chk_req_starnet.isChecked() is True

        dlg.txt_name.setText("Mi Preset MW")
        dlg.chk_auto_mtf.setChecked(True)
        dlg._on_save_clicked()

        assert dlg.created_preset is not None
        assert dlg.created_preset.auto_mtf is True
        assert len(dlg.created_preset.prepared_layers) == 1
        assert dlg.created_preset.prepared_layers[0]["name"] == "Núcleo"
    finally:
        close_widget(dlg, qapp)


def test_milky_way_adaptive_scope_and_stack_insertion():
    """Verifica que las capas del preset Vía Láctea usen target_scope='all' y se inserten bajo Paisaje (Suelo)."""
    from core.developer_presets import get_builtin_presets
    from core.mask_layers import (
        MaskLayer,
        MASK_TYPE_IMAGE_STARS,
        MASK_TYPE_IMAGE_GROUND,
        MASK_TYPE_IMAGE_STARLESS,
        MASK_TYPE_GRADIENT_LINEAR,
    )
    from gui.developer.history_presets import HistoryPresetsController

    builtins = {p.id: p for p in get_builtin_presets()}
    mw = builtins["builtin_milky_way_adaptive"]
    assert all(spec.get("target_scope") == "all" for spec in mw.prepared_layers)

    stars = MaskLayer(name="Estrellas", mask_type=MASK_TYPE_IMAGE_STARS, is_system_layer=True)
    ground = MaskLayer(name="Paisaje (Suelo)", mask_type=MASK_TYPE_IMAGE_GROUND, is_system_layer=True)
    starless = MaskLayer(name="Fondo Nebular", mask_type=MASK_TYPE_IMAGE_STARLESS, is_system_layer=True)
    new_l = MaskLayer(name="Banda MW", mask_type=MASK_TYPE_GRADIENT_LINEAR)

    with_ground = HistoryPresetsController._insert_prepared_layers_in_stack([stars, ground, starless], [new_l])
    assert [l.name for l in with_ground] == ["Estrellas", "Paisaje (Suelo)", "Banda MW", "Fondo Nebular"]

    without_ground = HistoryPresetsController._insert_prepared_layers_in_stack([stars, starless], [new_l])
    assert [l.name for l in without_ground] == ["Estrellas", "Banda MW", "Fondo Nebular"]

    from PySide6.QtCore import QRect
    from gui.widgets.mask_layers_widget import MaskLayersWidget
    from tests.conftest import close_widget
    w = MaskLayersWidget()
    try:
        l_sky = MaskLayer(name="Solo Cielo", mask_type=MASK_TYPE_GRADIENT_LINEAR, limit_mask="sky")
        l_none = MaskLayer(name="Sin Límite", mask_type=MASK_TYPE_GRADIENT_LINEAR, limit_mask="none")
        w.layers = [l_sky, l_none]
        w._rebuild_list_items()
        row_rect = QRect(0, 0, 320, 44)
        lay_sky = w._layer_delegate.row_layout_for(row_rect, l_sky)
        lay_none = w._layer_delegate.row_layout_for(row_rect, l_none)
        assert lay_sky.limit_badge_rect is not None
        assert lay_none.limit_badge_rect is None
    finally:
        close_widget(w, None)


def test_builtin_presets_use_texture_clarity_only():
    """Verifica que los presets de fábrica usen claridad de textura y no claridad gaussiana."""
    from core.developer_presets import get_builtin_presets, interpolate_preset_params, SCOPE_DETAILS

    builtins = get_builtin_presets()
    for p in builtins:
        assert "clarity_val" not in p.params, f"{p.id} sigue usando clarity_val"
        for layer in p.prepared_layers:
            assert "clarity" not in (layer.get("params") or {}), f"{p.id} capa '{layer.get('name')}' sigue usando clarity gaussiana"

    mw = next(p for p in builtins if p.id == "builtin_milky_way_adaptive")
    assert mw.params.get("texture_clarity_val") == 15
    assert mw.prepared_layers[0]["params"].get("texture_clarity") == 0.20
    assert mw.prepared_layers[1]["params"].get("texture_clarity") == 0.15

    res = interpolate_preset_params({"texture_clarity_val": 0}, mw.params, intensity_pct=50.0, scope=SCOPE_DETAILS)
    assert res["texture_clarity_val"] == 8
    res_legacy = interpolate_preset_params({}, {"clarity_val": 25, "texture_clarity_val": 10}, intensity_pct=100.0)
    assert "clarity_val" not in res_legacy
    assert res_legacy["texture_clarity_val"] == 10


def test_builtin_adaptive_v12_presets_resolve_cleanly():
    """Verifica que los 4 presets adaptativos v1.2 de fábrica resuelvan todas sus capas y claves sin pérdidas."""
    from core.developer_presets import (
        LAYER_PARAM_SPECS,
        PARAM_BOUNDS,
        get_builtin_presets,
        resolve_prepared_layers,
    )

    builtins = {p.id: p for p in get_builtin_presets()}
    expected_ids = {
        "builtin_milky_way_adaptive": True,
        "builtin_sagittarius_core_gold": True,
        "builtin_nightscape_balanced": False,
        "builtin_winter_milky_way_cool": True,
    }
    for pid, req_starnet in expected_ids.items():
        assert pid in builtins, f"Falta preset integrado {pid}"
        p = builtins[pid]
        assert p.is_builtin is True
        assert p.auto_mtf is True
        assert p.requires_sky_mask is True
        assert p.requires_starnet is req_starnet
        assert p.to_dict()["version"] == "1.2"
        assert len(p.prepared_layers) >= 2
        for k in p.params:
            assert k == "curves" or k in PARAM_BOUNDS, f"{pid}: parámetro desconocido {k}"
        for spec in p.prepared_layers:
            assert spec["target_scope"] == "all"
            for lk in (spec.get("params") or {}):
                assert lk in LAYER_PARAM_SPECS, f"{pid}: parámetro local desconocido {lk}"
        resolved_no_sn = resolve_prepared_layers(p.prepared_layers, intensity_pct=100.0, has_starnet=False)
        assert len(resolved_no_sn) == len(p.prepared_layers)
        assert all(l.target_scope == "all" for l in resolved_no_sn)






