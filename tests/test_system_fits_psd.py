# tests/test_fase11_cleanup.py
"""
Pruebas de verificación de la Fase 11 / Prioridad 11 (Etapa 3):
- Reemplazo y eliminación completa de pytoshop (PSD nativo multicapa con Rust).
- Reemplazo y eliminación completa de astropy (Parser FITS nativo con Rust).
- Reemplazo y eliminación completa de psutil (Monitor de RAM nativo con Rust/Win32/Linux).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
from PIL import Image

import astroloom_rs
from core.system_info import get_system_memory, MemoryInfo
from core.fits_io import read_fits, get_fits_dimensions
from core.psd_export import export_developer_psd, HAS_PSD_ENGINE
from core.stacking import load_image_as_float32, evaluate_storage_mode


def test_system_info_ram():
    """Verifica que el monitor de memoria RAM en Rust y Python funcione sin psutil."""
    # 1. Llamada directa a Rust
    total_rs, avail_rs, used_rs, pct_rs = astroloom_rs.get_system_memory()
    assert total_rs > 0, "Total RAM en Rust debe ser > 0"
    assert avail_rs > 0, "RAM disponible en Rust debe ser > 0"
    assert 0.0 <= pct_rs <= 100.0, "Porcentaje de RAM debe estar entre 0 y 100"

    # 2. Llamada al helper core.system_info
    mem = get_system_memory()
    assert isinstance(mem, MemoryInfo)
    assert mem.total == total_rs
    assert abs(mem.available - avail_rs) < 100 * (1024 ** 2)
    assert 0.0 <= mem.percent <= 100.0

    # 3. Decisión de modo de almacenamiento en stacking
    decision = evaluate_storage_mode("auto", 10, 4000, 3000, 3, has_ground=False)
    assert decision.use_ram in (True, False)
    assert "RAM" in decision.description or "SSD" in decision.description


def _create_synthetic_fits(filepath: str, shape: tuple, bitpix: int, data_arr: np.ndarray):
    """Genera un archivo FITS estándar de 80 columnas por tarjeta sin requerir la librería astropy."""
    naxis = len(shape)
    cards = [
        "SIMPLE  =                    T / Standard FITS format",
        f"BITPIX  = {bitpix:20d} / Bits per pixel",
        f"NAXIS   = {naxis:20d} / Dimensionality",
    ]
    if naxis == 2:
        h, w = shape
        cards.append(f"NAXIS1  = {w:20d} / Width")
        cards.append(f"NAXIS2  = {h:20d} / Height")
    elif naxis == 3:
        c, h, w = shape
        cards.append(f"NAXIS1  = {w:20d} / Width")
        cards.append(f"NAXIS2  = {h:20d} / Height")
        cards.append(f"NAXIS3  = {c:20d} / Channels")

    cards.append("BSCALE  =                  1.0 / Default scale")
    cards.append("BZERO   =                  0.0 / Default zero offset")
    cards.append("END")

    lines = [f"{c:<80}"[:80] for c in cards]
    header_str = "".join(lines)
    pad_header = (2880 - (len(header_str) % 2880)) % 2880
    header_bytes = header_str.encode('ascii') + b' ' * pad_header

    dtype_map = {8: '>u1', 16: '>i2', 32: '>i4', -32: '>f4'}
    dt = dtype_map[bitpix]
    data_bytes = data_arr.astype(dt).tobytes()
    pad_data = (2880 - (len(data_bytes) % 2880)) % 2880
    data_padded = data_bytes + b'\x00' * pad_data

    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    with open(filepath, "wb") as f:
        f.write(header_bytes)
        f.write(data_padded)


def test_fits_io_reading(tmp_path):
    """Verifica que el lector FITS en Rust lea matrices 2D y 3D exactamente."""
    # 1. Probar FITS 2D de 16 bits
    h, w = 120, 160
    data_2d = (np.linspace(10, 5000, h * w).reshape((h, w))).astype(np.int16)
    fits_path_2d = str(tmp_path / "test_2d.fits")
    _create_synthetic_fits(fits_path_2d, (h, w), 16, data_2d)

    # Comprobar lectura de dimensiones rápida
    dims = get_fits_dimensions(fits_path_2d)
    assert dims == (h, w), f"Dimensiones esperadas {(h, w)}, obtenidas {dims}"

    # Comprobar lectura completa de matriz
    arr_2d = read_fits(fits_path_2d)
    assert arr_2d.shape == (h, w)
    np.testing.assert_allclose(arr_2d, data_2d, rtol=1e-4)

    # Comprobar carga a través de stacking.load_image_as_float32
    loaded = load_image_as_float32(fits_path_2d)
    assert loaded.shape == (h, w, 3)
    assert loaded.min() >= 0.0 and loaded.max() <= 1.0

    # 2. Probar FITS 3D float32 (-32)
    c = 3
    data_3d = np.random.rand(c, h, w).astype(np.float32)
    fits_path_3d = str(tmp_path / "test_3d.fits")
    _create_synthetic_fits(fits_path_3d, (c, h, w), -32, data_3d)

    arr_3d = read_fits(fits_path_3d)
    assert arr_3d.shape == (c, h, w)
    np.testing.assert_allclose(arr_3d, data_3d, rtol=1e-5)


def test_psd_export_rust(tmp_path):
    """Verifica la exportación PSD multicapa acelerada por Rust sin pytoshop."""
    assert HAS_PSD_ENGINE is True

    h, w = 80, 100
    comp = np.random.rand(h, w, 3).astype(np.float32)
    base = np.random.rand(h, w, 3).astype(np.float32)
    starless = np.random.rand(h, w, 3).astype(np.float32)
    stars = np.random.rand(h, w, 3).astype(np.float32)
    mask = np.ones((h, w), dtype=np.float32)

    psd_path = str(tmp_path / "test_revelado.psd")
    ok, desc, n_layers = export_developer_psd(
        filepath=psd_path,
        composite_image=comp,
        base_image=base,
        starless_image=starless,
        stars_image=stars,
        sky_mask=mask,
        depth=8,  # 8 bits para que Pillow pueda verificar la estructura
        icc_profile_bytes=b"ICC_ASTROLOOM_TEST"
    )

    assert ok is True
    assert n_layers >= 4
    assert os.path.exists(psd_path)
    assert os.path.getsize(psd_path) > 0

    # Verificar que Pillow puede abrir e identificar el archivo PSD nativo
    with Image.open(psd_path) as im:
        assert im.format == "PSD"
        assert im.size == (w, h)
        assert im.mode == "RGB"

    # Probar también exportación en 16 bits
    psd_path_16 = str(tmp_path / "test_revelado_16.psd")
    ok16, desc16, n16 = export_developer_psd(
        filepath=psd_path_16,
        composite_image=comp,
        base_image=base,
        depth=16
    )
    assert ok16 is True
    with open(psd_path_16, "rb") as f:
        header = f.read(26)
        assert header[:4] == b"8BPS"
        depth_in_hdr = int.from_bytes(header[22:24], "big")
        assert depth_in_hdr == 16


def test_export_developer_psd_parallel_adjustment_layers(tmp_path):
    """Verifica que el procesamiento multihilo de capas de ajuste funcione correctamente y emita progreso."""
    from core.psd_export import export_developer_psd, HAS_PSD_ENGINE
    if not HAS_PSD_ENGINE:
        pytest.skip("Motor PSD no disponible.")

    h, w = 60, 80
    comp = np.random.rand(h, w, 3).astype(np.float32)
    base = np.random.rand(h, w, 3).astype(np.float32)

    class DummyLayer:
        def __init__(self, name, exposure=0.0):
            self.name = name
            self.enabled = True
            self.opacity = 1.0
            self.exposure = exposure
            self.temp = 0.0
            self.tint = 0.0
            self.shadows = 0.0
            self.highlights = 0.0
            self.contrast = 0.0
            self.saturation = 1.0
            self.custom_mask = np.ones((h, w), dtype=np.float32)
            self.brush_mask = None
            self.mask_type = "adjustment"
            self.is_system_layer = False
        def is_curve_identity(self):
            return True

    layers = [DummyLayer(f"Ajuste {i}", exposure=0.1 * i) for i in range(4)]
    progress_history = []

    out_file = str(tmp_path / "test_parallel_layers.psd")
    ok, desc, n_layers = export_developer_psd(
        filepath=out_file,
        composite_image=comp,
        base_image=base,
        adjustment_layers=layers,
        depth=16,
        progress_fn=lambda pct, msg: progress_history.append((pct, msg))
    )

    assert ok is True
    assert n_layers == 6  # 01-Base, 4x Ajustes, 00-Referencia
    assert os.path.exists(out_file)
    assert len(progress_history) > 0
    # Comprobar que se notificó progreso de capas de ajuste
    adj_msgs = [msg for pct, msg in progress_history if "Ajuste" in msg]
    assert len(adj_msgs) == 4


def test_requirements_cleaned():
    """Verifica que requirements.txt no contenga pytoshop, astropy ni psutil."""
    req_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "requirements.txt")
    with open(req_path, "r", encoding="utf-8") as f:
        content = f.read()

    assert "pytoshop" not in content, "pytoshop no debe estar en requirements.txt"
    assert "astropy" not in content, "astropy no debe estar en requirements.txt"
    assert "psutil" not in content, "psutil no debe estar en requirements.txt"


def test_export_developer_psd_algorithmic_masks_and_order(tmp_path):
    """Verifica que Luminancia y Grad. Radial (sin brush_mask) se exporten y en orden UI top-to-bottom."""
    from unittest.mock import patch
    from core.psd_export import export_developer_psd, HAS_PSD_ENGINE
    from core.mask_layers import MaskLayer, MASK_TYPE_LUMA, MASK_TYPE_GRADIENT_RADIAL, MASK_TYPE_BRUSH

    if not HAS_PSD_ENGINE:
        pytest.skip("Motor PSD no disponible.")

    h, w = 48, 64
    comp = np.full((h, w, 3), 0.4, dtype=np.float32)
    l_luma = MaskLayer(name="Luminancia 8", mask_type=MASK_TYPE_LUMA, luma_min=0.1, luma_max=0.9)
    l_rad = MaskLayer(name="Grad. Radial 9", mask_type=MASK_TYPE_GRADIENT_RADIAL)
    l_brush = MaskLayer(name="Pincel 7", mask_type=MASK_TYPE_BRUSH, brush_mask=np.ones((h, w), dtype=np.float32))

    captured_records = []
    import astroloom_rs
    orig_write = astroloom_rs.write_psd_file

    def _spy_write(fp, ww, hh, depth, comp_arr, records, icc):
        captured_records.extend(records)
        return orig_write(fp, ww, hh, depth, comp_arr, records, icc)

    out_file = str(tmp_path / "alg_order.psd")
    with patch("core.psd_export.astroloom_rs.write_psd_file", side_effect=_spy_write):
        ok, _, n_layers = export_developer_psd(
            filepath=out_file,
            composite_image=comp,
            adjustment_layers=[l_luma, l_rad, l_brush],
            depth=16,
        )

    assert ok is True and n_layers == 5
    names = [r["name"] for r in captured_records]
    # Orden PSD bottom-to-top: Base -> Pincel 7 -> Grad. Radial 9 -> Luminancia 8 -> 00 Referencia
    assert names == [
        "01 - Imagen Revelada",
        "Ajuste - Pincel 7",
        "Ajuste - Grad. Radial 9",
        "Ajuste - Luminancia 8",
        "00 - Revelado Final (Referencia AstroLoom)",
    ]


def test_export_developer_psd_interleaved_system_layers_and_no_double_exposure(tmp_path):
    """Verifica el orden exacto de Suelo/Estrellas/Starless intercalados y que los ajustes usen el lienzo inferior."""
    from unittest.mock import patch
    from core.psd_export import export_developer_psd, HAS_PSD_ENGINE
    from core.mask_layers import (
        MaskLayer, LAYER_KIND_IMAGE,
        MASK_TYPE_IMAGE_STARLESS, MASK_TYPE_IMAGE_STARS, MASK_TYPE_IMAGE_GROUND,
        MASK_TYPE_GRADIENT_LINEAR, MASK_TYPE_BRUSH,
    )

    if not HAS_PSD_ENGINE:
        pytest.skip("Motor PSD no disponible.")

    h, w = 32, 32
    base = np.full((h, w, 3), 0.1, dtype=np.float32)
    sl = np.full((h, w, 3), 0.2, dtype=np.float32)
    st = np.full((h, w, 3), 0.1, dtype=np.float32)
    gnd = np.full((h, w, 3), 0.15, dtype=np.float32)
    sky_mask = np.ones((h, w), dtype=np.float32)
    sky_mask[16:, :] = 0.0

    # Pila UI (top-to-bottom): Grad. Lineal (+1 EV) -> Estrellas -> Suelo -> Pincel -> Starless
    l_grad = MaskLayer(name="Grad. Lineal 10", mask_type=MASK_TYPE_GRADIENT_LINEAR, exposure=1.0)
    l_stars = MaskLayer(name="Estrellas", layer_kind=LAYER_KIND_IMAGE, mask_type=MASK_TYPE_IMAGE_STARS, is_system_layer=True)
    l_ground = MaskLayer(name="Suelo", layer_kind=LAYER_KIND_IMAGE, mask_type=MASK_TYPE_IMAGE_GROUND, is_system_layer=True)
    l_brush = MaskLayer(name="Pincel 7", mask_type=MASK_TYPE_BRUSH, brush_mask=np.ones((h, w), dtype=np.float32), exposure=0.5)
    l_sl = MaskLayer(name="Starless", layer_kind=LAYER_KIND_IMAGE, mask_type=MASK_TYPE_IMAGE_STARLESS, is_system_layer=True)

    # Simulamos composite_image final muy brillante (0.9) para verificar que Grad. Lineal NO lo use de entrada
    comp_final = np.full((h, w, 3), 0.9, dtype=np.float32)
    captured = []
    import astroloom_rs
    orig_write = astroloom_rs.write_psd_file

    def _spy_write(fp, ww, hh, depth, comp_arr, records, icc):
        captured.extend(records)
        return orig_write(fp, ww, hh, depth, comp_arr, records, icc)

    out_file = str(tmp_path / "interleaved.psd")
    with patch("core.psd_export.astroloom_rs.write_psd_file", side_effect=_spy_write):
        ok, _, _ = export_developer_psd(
            filepath=out_file,
            composite_image=comp_final,
            base_image=base,
            starless_image=sl,
            stars_image=st,
            ground_image=gnd,
            sky_mask=sky_mask,
            adjustment_layers=[l_grad, l_stars, l_ground, l_brush, l_sl],
            depth=16,
        )

    assert ok is True
    assert [r["name"] for r in captured] == [
        "01 - Imagen Base Revelada",
        "02 - Fondo Starless",
        "Ajuste - Pincel 7",
        "04 - Suelo / Paisaje",
        "03 - Estrellas (Trama / Screen)",
        "Ajuste - Grad. Lineal 10",
        "00 - Revelado Final (Referencia AstroLoom)",
    ]
    # Grad. Lineal se calculó sobre el lienzo acumulado (~0.2-0.4) y NO sobre comp_final (0.9 -> 1.0)
    grad_rgb = captured[5]["rgb"]
    assert float(grad_rgb[0, 0, 0]) < 0.85
