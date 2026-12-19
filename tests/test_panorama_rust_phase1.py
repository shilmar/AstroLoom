# tests/test_panorama_rust_phase1.py
"""
Test unitario de paridad matemática y rendimiento para la Fase 1 de Aceleración en Rust
del Módulo de Panorámicas (astroloom_rs.panorama):
1. apply_vignette_and_gain_rs (compensación in-place de viñeteo radial y ganancia fotométrica)
2. apply_arch_curvature_rgb_rs (deformación de arco / horizonte para imágenes RGB float32 sin mallas 2D)
3. apply_arch_curvature_mask_rs (deformación de arco para máscaras uint8 sin mallas 2D)
4. Integración transparente y fallback en core/panorama.py
"""

import pytest
import numpy as np
import cv2

import astroloom_rs
import core.panorama as pano


def py_vignette_and_gain(img: np.ndarray, v_amt: float, gain: float) -> np.ndarray:
    """Implementación de referencia en NumPy de viñeteo + ganancia combinados."""
    out = img.copy()
    ih, iw = out.shape[:2]
    if v_amt > 0.01:
        vig_factor = float(v_amt) * 1.0
        Y_g, X_g = np.ogrid[:ih, :iw]
        cx_img, cy_img = iw / 2.0, ih / 2.0
        r_sq = ((X_g - cx_img) ** 2 + (Y_g - cy_img) ** 2) / float(cx_img ** 2 + cy_img ** 2)
        vignette_corr = (1.0 + vig_factor * r_sq + 0.05 * (r_sq ** 2)).astype(np.float32)
    else:
        vignette_corr = 1.0
    total_factor = (float(gain) * vignette_corr)
    if isinstance(total_factor, np.ndarray):
        total_factor = total_factor[..., np.newaxis]
    return np.clip(out * total_factor, 0.0, 1.0)


def test_vignette_and_gain_parity():
    """Verifica paridad matemática estricta entre el kernel Rust y la fórmula de referencia."""
    h, w = 120, 160
    rng = np.random.RandomState(42)
    img_base = rng.uniform(0.1, 0.9, (h, w, 3)).astype(np.float32)

    test_cases = [
        (0.5, 1.0),     # Viñeteo estándar, ganancia neutra
        (0.8, 1.2),     # Viñeteo fuerte, ganancia positiva
        (0.0, 0.85),    # Sin viñeteo, atenuación
        (0.3, 0.95),    # Viñeteo leve
        (0.0, 1.0),     # No-op absoluto
    ]

    for v_amt, gain in test_cases:
        expected = py_vignette_and_gain(img_base, v_amt, gain)

        actual = img_base.copy()
        astroloom_rs.apply_vignette_and_gain_rs(actual, float(v_amt), float(gain))

        max_diff = np.max(np.abs(actual - expected))
        assert max_diff < 1e-5, f"Discrepancia en viñeteo ({v_amt}, {gain}): max_diff = {max_diff}"


def test_vignette_and_gain_inplace():
    """Verifica que el array mutable se modifica in-place sin crear nuevos buffers."""
    img = np.ones((50, 50, 3), dtype=np.float32) * 0.5
    ptr_before = img.__array_interface__['data'][0]

    astroloom_rs.apply_vignette_and_gain_rs(img, 0.5, 1.1)

    ptr_after = img.__array_interface__['data'][0]
    assert ptr_before == ptr_after, "El array no fue modificado in-place"
    assert np.any(img > 0.5), "La corrección no alteró los valores"


def test_arch_curvature_rgb_zero():
    """Verifica que curvatura 0.0 devuelva una copia idéntica."""
    img = np.random.uniform(0, 1, (64, 64, 3)).astype(np.float32)
    res = astroloom_rs.apply_arch_curvature_rgb_rs(img, 0.0)
    np.testing.assert_allclose(res, img, atol=1e-6)


def test_arch_curvature_rgb_deformation():
    """Verifica deformación parabólica en RGB con interpolación cúbica Keys."""
    h, w = 100, 200
    # Crear un patrón con gradiente vertical para medir el desplazamiento en Y
    y_coords, _ = np.indices((h, w), dtype=np.float32)
    img = (y_coords / h)[..., np.newaxis].repeat(3, axis=-1)

    # Curvatura negativa (eleva el centro)
    curv = -0.05
    res = astroloom_rs.apply_arch_curvature_rgb_rs(img, curv)

    assert res.shape == (h, w, 3)
    assert res.dtype == np.float32

    # El centro (x = w/2) debe haber sido muestreado de una posición más baja en Y (y_src = y - dy)
    # y los bordes (x = 0, x = w-1) no deben tener desplazamiento (dy ~ 0)
    center_col = w // 2
    edge_col = 0

    # En el borde x=0, el valor debe ser prácticamente idéntico al original
    np.testing.assert_allclose(res[20:80, edge_col], img[20:80, edge_col], atol=0.02)

    # En el centro, el valor debe diferir debido al desplazamiento dy
    diff_center = np.abs(res[50, center_col, 0] - img[50, center_col, 0])
    assert diff_center > 0.02, f"El centro no se desplazó adecuadamente: {diff_center}"


def test_arch_curvature_mask():
    """Verifica deformación sobre máscaras binarias uint8."""
    h, w = 80, 120
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[30:60, :] = 255

    res = astroloom_rs.apply_arch_curvature_mask_rs(mask, -0.08)

    assert res.shape == (h, w)
    assert res.dtype == np.uint8
    assert np.any(res > 0)
    assert np.any(res == 0)


def test_core_panorama_arch_curvature_dispatch():
    """Verifica que core.panorama.apply_arch_curvature_deformation despache a Rust con paridad numérica."""
    img_rgb = np.random.uniform(0, 1, (50, 80, 3)).astype(np.float32)
    res_rgb = pano.apply_arch_curvature_deformation(img_rgb, -0.03)
    ref_rgb = astroloom_rs.apply_arch_curvature_rgb_rs(img_rgb, -0.03)
    assert res_rgb.shape == img_rgb.shape and res_rgb.dtype == np.float32
    assert np.allclose(res_rgb, ref_rgb, atol=1e-6)

    mask = np.ones((50, 80), dtype=np.uint8) * 255
    res_mask = pano.apply_arch_curvature_deformation(mask, -0.03)
    ref_mask = astroloom_rs.apply_arch_curvature_mask_rs(mask, -0.03)
    assert res_mask.shape == mask.shape and res_mask.dtype == np.uint8
    assert np.array_equal(res_mask, ref_mask)


def test_panorama_tab_signals_and_loading(qapp, monkeypatch):
    """Verifica que PanoramaTab tenga las señales conectadas antes del __init__ y cargue archivos."""
    import tempfile, os
    from gui.tab_panorama import PanoramaTab
    from tests.conftest import close_widget

    called = []
    monkeypatch.setattr(PanoramaTab, "_on_add_files", lambda self: called.append("add_files"))
    monkeypatch.setattr(PanoramaTab, "_on_add_dir", lambda self: called.append("add_dir"))

    tab = PanoramaTab()
    try:
        assert tab.acceptDrops(), "acceptDrops debe estar activo en PanoramaTab"

        tab.btn_add_files.click()
        tab.btn_add_dir.click()
        assert called == ["add_files", "add_dir"]

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f1, \
             tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f2:
            p1, p2 = f1.name, f2.name
        try:
            tab.load_filepaths([p1, p2])
            assert len(tab.panels_metadata) == 2
            assert tab.table_panels.rowCount() == 2
        finally:
            os.remove(p1)
            os.remove(p2)
    finally:
        close_widget(tab, qapp)


def test_panorama_activity_logging(qapp):
    """Verifica la integración del módulo de Panorámicas con el Registro de Actividad (log_hub)."""
    import tempfile, os
    from core.log_hub import log_hub
    from gui.tab_panorama import PanoramaTab
    from core.panorama import PanoramaResult, logger as pano_logger
    from tests.conftest import close_widget

    log_hub.clear()
    tab = PanoramaTab()
    try:
        tab.log("Mensaje de prueba en Panorámicas")
        history = log_hub.get_history()
        assert any(h[1] == "Panorámicas" and "Mensaje de prueba en Panorámicas" in h[2] for h in history)

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f1:
            p1 = f1.name
        try:
            tab.load_filepaths([p1])
            history = log_hub.get_history()
            assert any(h[1] == "Panorámicas" and "Añadidos 1 paneles a la lista" in h[2] for h in history)
        finally:
            os.remove(p1)

        tab._on_stitch_progress(25, "Identificando estrellas brillantes...")
        tab._on_stitch_progress(25, "Identificando estrellas brillantes...")
        tab._on_stitch_progress(50, "Calculando dimensiones del lienzo...")
        history = [h for h in log_hub.get_history() if h[1] == "Panorámicas"]
        star_msgs = [h for h in history if "Identificando estrellas brillantes..." in h[2]]
        assert len(star_msgs) == 1
        assert any("[50%] Calculando dimensiones del lienzo..." in h[2] for h in history)

        mock_res = PanoramaResult(
            image=np.zeros((100, 200, 3), dtype=np.float32),
            cropped_image=np.zeros((80, 160, 3), dtype=np.float32),
            crop_rect=(10, 10, 160, 80),
            mask=np.ones((100, 200), dtype=np.uint8) * 255,
            panels_stitched=4,
            total_panels=4,
            resolution=(200, 100),
            projection="spherical",
            processing_time_s=5.2,
            message="Se cosieron exitosamente 4 de 4 paneles en 5.2 segundos.",
        )
        tab._on_stitch_finished(mock_res)
        history = [h for h in log_hub.get_history() if h[1] == "Panorámicas"]
        assert any("Resultado final: 200x100 px" in h[2] for h in history)
        assert any("Recorte máximo inscrito (auto-crop): 160x80 px" in h[2] for h in history)

        tab._on_clear_panels()
        history = [h for h in log_hub.get_history() if h[1] == "Panorámicas"]
        assert any("Lista de paneles vaciada. Sesión restablecida" in h[2] for h in history)

        pano_logger.info("Test de logger automático de core/panorama")
        history = [h for h in log_hub.get_history() if h[1] == "Panorámicas"]
        assert any("Test de logger automático de core/panorama" in h[2] for h in history)
    finally:
        close_widget(tab, qapp)


def test_panorama_draft_preview_ui_and_settings(qapp, monkeypatch):
    """Verifica que Borrador Rápido configura preview_scale=0.25 en PanoramaSettings y Alta Resolución 1.0."""
    import tempfile, os
    import gui.tab_panorama as tab_pano_mod
    from gui.tab_panorama import PanoramaTab
    from tests.conftest import close_widget

    captured_scales = []

    class _FakeWorker:
        def __init__(self, panels, settings, *args, **kwargs):
            captured_scales.append(float(settings.preview_scale))
            self.progress = type("S", (), {"connect": lambda *_: None})()
            self.task_finished = type("S", (), {"connect": lambda *_: None})()
            self.error = type("S", (), {"connect": lambda *_: None})()
            self.cancelled = type("S", (), {"connect": lambda *_: None})()

        def isRunning(self):
            return False

        def start(self):
            pass

    monkeypatch.setattr(tab_pano_mod, "PanoramaStitchWorker", _FakeWorker)

    tab = PanoramaTab()
    try:
        assert "25%" in tab.btn_preview.text()
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f1, \
             tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f2:
            p1, p2 = f1.name, f2.name
        try:
            tab.load_filepaths([p1, p2])
            tab.btn_preview.click()
            tab.btn_stitch.click()
            assert captured_scales == [0.25, 1.0]
        finally:
            os.remove(p1)
            os.remove(p2)
    finally:
        close_widget(tab, qapp)


def test_stitch_draft_end_to_end():
    """Verifica que stitch_nightscape_panorama ejecute el modo borrador rápido (preview_scale=0.25)."""
    import tempfile, os
    import numpy as np
    import cv2
    from core.panorama import PanoramaSettings, stitch_nightscape_panorama

    # Generar 2 imágenes sintéticas con solape horizontal y estrellas
    h, w = 400, 600
    img1 = np.zeros((h, w, 3), dtype=np.uint8)
    img2 = np.zeros((h, w, 3), dtype=np.uint8)

    # Añadir estrellas en posiciones compartidas
    np.random.seed(42)
    for _ in range(50):
        y = np.random.randint(50, h - 50)
        x_base = np.random.randint(150, 450)
        r = np.random.randint(2, 5)
        # Dibujar en img1 (panel izquierdo)
        cv2.circle(img1, (x_base, y), r, (255, 255, 255), -1)
        # Dibujar en img2 desplazado horizontalmente 120 px a la izquierda
        if x_base - 120 >= 0:
            cv2.circle(img2, (x_base - 120, y), r, (255, 255, 255), -1)

    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f1, \
         tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f2:
        p1, p2 = f1.name, f2.name

    try:
        cv2.imwrite(p1, img1)
        cv2.imwrite(p2, img2)

        settings = PanoramaSettings(
            projection="spherical",
            preview_scale=0.25,
            min_inliers=4,
            star_matching=True,
            astro_mode=False
        )

        res = stitch_nightscape_panorama([p1, p2], settings=settings)
        assert res is not None
        assert "[Borrador Rápido]" in res.message
        assert res.image is not None
        assert res.resolution[0] > 0 and res.resolution[1] > 0
        # Verificar que el lienzo esté escalado acorde al modo borrador
        assert res.resolution[0] < w * 2
    finally:
        if os.path.exists(p1):
            os.remove(p1)
        if os.path.exists(p2):
            os.remove(p2)


def test_scatter_voronoi_panel_rs():
    """Verifica scatter_voronoi_panel_rs a escala 1:1 (paridad exacta) y escala reducida 1/4."""
    import numpy as np
    import cv2
    import astroloom_rs

    canvas_h, canvas_w = 24, 32
    best_idx = np.full((canvas_h, canvas_w), -1, dtype=np.int16)
    best_idx[2:20, 4:18] = 0
    best_idx[6:22, 14:28] = 1

    h_w, w_w = 16, 20
    gx, gy = -2, 4
    rng = np.random.default_rng(7)
    w_img = rng.random((h_w, w_w, 3), dtype=np.float32)
    w_mask_sky = rng.random((h_w, w_w), dtype=np.float32)

    # Referencia Python 1:1
    x1, x2 = max(0, gx), min(canvas_w, gx + w_w)
    y1, y2 = max(0, gy), min(canvas_h, gy + h_w)
    ix1, ix2 = x1 - gx, x2 - gx
    iy1, iy2 = y1 - gy, y2 - gy

    local_seam = np.zeros((h_w, w_w), dtype=np.uint8)
    local_part = (best_idx[y1:y2, x1:x2] == 1)
    local_seam[iy1:iy2, ix1:ix2] = np.where(local_part, 255, 0).astype(np.uint8)
    ref_dilated = cv2.dilate(local_seam, None)
    ref_ground = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
    ref_sky = np.zeros((canvas_h, canvas_w), dtype=np.float32)
    ref_ground[y1:y2, x1:x2][local_part] = w_img[iy1:iy2, ix1:ix2][local_part]
    ref_sky[y1:y2, x1:x2][local_part] = w_mask_sky[iy1:iy2, ix1:ix2][local_part]

    # Rust 1:1
    rs_ground = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
    rs_sky = np.zeros((canvas_h, canvas_w), dtype=np.float32)
    rs_dilated = astroloom_rs.scatter_voronoi_panel_rs(
        best_idx, w_img, 1, gx, gy, canvas_w, canvas_h, w_mask_sky, rs_ground, rs_sky
    )
    assert np.array_equal(rs_dilated, ref_dilated)
    assert np.allclose(rs_ground, ref_ground, atol=1e-6)
    assert np.allclose(rs_sky, ref_sky, atol=1e-6)

    # Rust con best_idx_sm a escala 1/4
    best_idx_sm = np.full((6, 8), -1, dtype=np.int16)
    best_idx_sm[1:5, 3:7] = 1
    rs_ground_sm = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
    rs_dilated_sm = astroloom_rs.scatter_voronoi_panel_rs(
        best_idx_sm, w_img, 1, gx, gy, canvas_w, canvas_h, None, rs_ground_sm, None
    )
    assert rs_dilated_sm.shape == (h_w, w_w)
    assert np.any(rs_dilated_sm == 255)
    assert np.any(rs_ground_sm != 0.0)


def test_multiband_blender_rs():
    """Verifica MultiBandBlenderRs con tamaños impares, solape suave y preservación float32."""
    import numpy as np
    import astroloom_rs

    canvas_h, canvas_w = 97, 131  # dimensiones impares intencionales
    blender = astroloom_rs.MultiBandBlenderRs(4)
    blender.prepare(canvas_w, canvas_h)

    # Panel izquierdo (azul tenue) y derecho (verde tenue) con zona de solape en el centro
    p0 = np.full((80, 75, 3), 0.2, dtype=np.float32)
    p0[:, :, 2] = 0.6
    m0 = np.zeros((80, 75), dtype=np.uint8)
    m0[:, :68] = 255

    p1 = np.full((80, 75, 3), 0.2, dtype=np.float32)
    p1[:, :, 1] = 0.6
    m1 = np.zeros((80, 75), dtype=np.uint8)
    m1[:, 7:] = 255

    blender.feed(p0, m0, -5, 10)
    blender.feed(p1, m1, 61, 10)
    out = blender.blend()

    assert out.shape == (canvas_h, canvas_w, 3)
    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))
    # Región izquierda pura de p0
    assert np.allclose(out[40, 15], [0.2, 0.2, 0.6], atol=0.05)
    # Región derecha pura de p1
    assert np.allclose(out[40, 115], [0.2, 0.6, 0.2], atol=0.05)
    # Transición suave en la costura (sin salto brusco)
    seam_slice = out[40, 50:80, 1]
    assert np.all(np.diff(seam_slice) >= -0.02)


def test_resolve_max_canvas_limits(monkeypatch):
    """Verifica el cálculo dinámico de límites según RAM y modos explícitos."""
    # Modo explícito y modo sin límite
    px_65, dim_65 = pano.resolve_max_canvas_limits(65)
    assert px_65 == 65_000_000 and dim_65 >= 24_000

    px_150, dim_150 = pano.resolve_max_canvas_limits(150)
    assert px_150 == 150_000_000 and dim_150 > 24_000

    px_unl, dim_unl = pano.resolve_max_canvas_limits(-1)
    assert px_unl >= 1_000_000_000 and dim_unl == 65_000

    # Fallback cuando no se puede leer la RAM
    monkeypatch.setattr(pano, "_get_system_ram_gb", lambda: (None, None))
    assert pano.resolve_max_canvas_limits(0) == (65_000_000, 24_000)

    # 8 GB RAM -> piso seguro >= 65 MP y <= 100 MP
    monkeypatch.setattr(pano, "_get_system_ram_gb", lambda: (8.0, 6.0))
    px_8, _ = pano.resolve_max_canvas_limits(0)
    assert 65_000_000 <= px_8 <= 100_000_000

    # 16 GB RAM -> ~90-130 MP
    monkeypatch.setattr(pano, "_get_system_ram_gb", lambda: (16.0, 12.0))
    px_16, _ = pano.resolve_max_canvas_limits(0)
    assert 80_000_000 <= px_16 <= 140_000_000

    # 64 GB RAM -> tope máximo automático de 320 MP
    monkeypatch.setattr(pano, "_get_system_ram_gb", lambda: (64.0, 50.0))
    px_64, dim_64 = pano.resolve_max_canvas_limits(0)
    assert px_64 == 320_000_000 and dim_64 >= 50_000


def test_compose_sky_ground_sdf_inplace_parity():
    """Verifica paridad exacta entre compose_sky_ground_sdf_rs y la versión in-place."""
    from core.stacking import compose_sky_ground_with_anti_ghosting

    rng = np.random.RandomState(123)
    h, w = 80, 120
    sky = rng.uniform(0.2, 0.8, (h, w, 3)).astype(np.float32)
    gnd = rng.uniform(0.01, 0.3, (h, w, 3)).astype(np.float32)
    mask = np.zeros((h, w), dtype=np.float32)
    mask[:45, :] = 1.0

    out_copy = compose_sky_ground_with_anti_ghosting(sky.copy(), gnd, mask.copy(), in_place=False)
    sky_in = sky.copy()
    mask_in = mask.copy()
    out_inplace = compose_sky_ground_with_anti_ghosting(sky_in, gnd, mask_in, in_place=True)

    if hasattr(astroloom_rs, "compose_sky_ground_sdf_inplace_rs"):
        assert out_inplace is sky_in
    np.testing.assert_allclose(out_inplace, out_copy, atol=1e-6)







