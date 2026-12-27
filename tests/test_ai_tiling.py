# tests/test_fase16_ai_tiling.py
"""
Pruebas de verificación de la Fase 16 (Etapa 4):
- Tiling de redes neuronales y factor analítico MTF per-canal en Rust (astroloom_rs).
- Partición de baldosas con padding reflectivo y estirado MTF sin asignaciones temporales (prepare_starnet_tiles_rs).
- Recomposición de baldosas con Center-Crop y reversión MTF (assemble_starnet_tiles_rs).
- Soporte para mezcla de baldosas con ventana Hann 2D (use_hann=True).
- Compatibilidad de entrada tanto con tensores 4D como listas de arrays 3D.
- Integración en core.starnet_onnx y core.ai_denoise.
"""
import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import astroloom_rs
import core.starnet_onnx as starnet_mod


def test_prepare_starnet_tiles_linear_mtf_stretch_and_grid():
    """Verifica que prepare_starnet_tiles_rs estire datos lineales hacia fondo ~0.25 y cubra toda la rejilla."""
    np.random.seed(123)
    h, w = 300, 400
    # Datos lineales típicos con fondo tenue (~0.03)
    img = np.clip(np.random.normal(0.03, 0.005, (h, w, 3)), 0.001, 1.0).astype(np.float32)
    img[100:130, 150:180] = 0.85  # Objeto brillante

    tile_size = 128
    stride = 96

    tiles_4d, coords, bps_rs, ms_rs = astroloom_rs.prepare_starnet_tiles_rs(
        img, tile_size=tile_size, stride=stride, is_linear=True
    )

    y_steps = list(range(0, h, stride))
    x_steps = list(range(0, w, stride))
    assert len(coords) == len(y_steps) * len(x_steps)
    assert tiles_4d.shape == (len(coords), tile_size, tile_size, 3)
    assert all(0.0 <= b < 0.05 for b in bps_rs)
    assert all(0.0 < m < 0.5 for m in ms_rs)

    # El estirado MTF debe elevar el fondo tenue (~0.03 -> ~0.25) manteniendo el orden tonal
    border = (tile_size - stride) // 2
    tile0_center = tiles_4d[0, border : border + stride, border : border + stride]
    assert 0.15 < float(np.median(tile0_center)) < 0.35
    assert float(np.max(tiles_4d)) > 0.70


def test_prepare_starnet_tiles_non_linear():
    """Verifica que el modo no lineal preserve la imagen sin modificar su histograma."""
    np.random.seed(42)
    h, w = 200, 200
    img = np.random.uniform(0.1, 0.8, (h, w, 3)).astype(np.float32)

    tile_size = 64
    stride = 48
    border = (tile_size - stride) // 2

    tiles_4d, coords, bps, ms = astroloom_rs.prepare_starnet_tiles_rs(
        img, tile_size=tile_size, stride=stride, is_linear=False
    )

    # En modo no lineal bps son 0.0 y ms son 0.5
    assert all(b == 0.0 for b in bps)
    assert all(m == 0.5 for m in ms)

    # El núcleo central de la baldosa (0, 0) debe ser idéntico al corte original
    tile_0 = tiles_4d[0]
    center_0 = tile_0[border : border + stride, border : border + stride]
    assert np.allclose(center_0, img[:stride, :stride], atol=1e-5)


def test_assemble_starnet_tiles_center_crop_roundtrip():
    """Verifica el ciclo completo prepare -> inferencia simulada identidad -> assemble con Center-Crop."""
    h, w = 240, 320
    np.random.seed(99)
    orig_img = np.random.uniform(0.05, 0.9, (h, w, 3)).astype(np.float32)

    tile_size = 128
    stride = 96

    # 1. Preparar tiles (is_linear=True)
    tiles_4d, coords, bps, ms = astroloom_rs.prepare_starnet_tiles_rs(
        orig_img, tile_size=tile_size, stride=stride, is_linear=True
    )

    # 2. Inferencia simulada identidad: out_tiles = in_tiles
    out_tiles = tiles_4d.copy()

    # 3. Ensamblar tiles y revertir MTF
    reconstructed = astroloom_rs.assemble_starnet_tiles_rs(
        out_tiles,
        coords,
        orig_h=h,
        orig_w=w,
        stride=stride,
        tile_size=tile_size,
        is_linear=True,
        bps=bps,
        ms=ms,
        orig_img=orig_img,
        use_hann=False,
    )

    assert reconstructed.shape == (h, w, 3)
    # Al ser identidad, la imagen reconstruida debe coincidir numéricamente con el original
    max_err = float(np.max(np.abs(reconstructed - orig_img)))
    assert max_err < 1e-4, f"Error máximo en roundtrip ({max_err}) supera 1e-4"


def test_assemble_starnet_tiles_gradient_blending():
    """Verifica que prepare+assemble reconstruya un gradiente 2D continuo sin saltos de borde."""
    h, w = 180, 220
    gy = np.broadcast_to(np.linspace(0.1, 0.85, h, dtype=np.float32)[:, None], (h, w))
    gx = np.broadcast_to(np.linspace(0.2, 0.90, w, dtype=np.float32)[None, :], (h, w))
    orig_img = np.stack([gy * 0.6 + gx * 0.4, gx, 1.0 - gy * 0.5], axis=-1).astype(np.float32)

    tile_size = 64
    stride = 48

    tiles_4d, coords, _, _ = astroloom_rs.prepare_starnet_tiles_rs(
        orig_img, tile_size=tile_size, stride=stride, is_linear=False
    )

    reconstructed = astroloom_rs.assemble_starnet_tiles_rs(
        tiles_4d,
        coords,
        orig_h=h,
        orig_w=w,
        stride=stride,
        tile_size=tile_size,
        is_linear=False,
        use_hann=False,
    )

    assert reconstructed.shape == (h, w, 3)
    assert np.allclose(reconstructed, orig_img, atol=1e-4)


def test_assemble_starnet_tiles_hann_blending():
    """Verifica que use_hann=True mezcle solapes suavemente y reconstruya el gradiente."""
    h, w = 180, 220
    gy = np.broadcast_to(np.linspace(0.1, 0.85, h, dtype=np.float32)[:, None], (h, w))
    gx = np.broadcast_to(np.linspace(0.2, 0.90, w, dtype=np.float32)[None, :], (h, w))
    orig_img = np.stack([gy * 0.6 + gx * 0.4, gx, 1.0 - gy * 0.5], axis=-1).astype(np.float32)

    tile_size = 64
    stride = 32
    tiles_4d, coords, _, _ = astroloom_rs.prepare_starnet_tiles_rs(
        orig_img, tile_size=tile_size, stride=stride, is_linear=False
    )
    reconstructed = astroloom_rs.assemble_starnet_tiles_rs(
        tiles_4d,
        coords,
        orig_h=h,
        orig_w=w,
        stride=stride,
        tile_size=tile_size,
        is_linear=False,
        use_hann=True,
    )
    assert reconstructed.shape == (h, w, 3)
    assert np.isfinite(reconstructed).all()
    assert float(np.max(np.abs(reconstructed - orig_img))) < 1e-3


def test_assemble_starnet_tiles_accepts_list_of_3d():
    """Comprueba que assemble_starnet_tiles_rs acepte una lista de arrays 3D (H, W, 3)."""
    h, w = 150, 150
    test_val = np.array([0.2, 0.5, 0.7], dtype=np.float32)
    orig_img = np.tile(test_val, (h, w, 1))

    tile_size = 64
    stride = 48

    tiles_4d, coords, bps, ms = astroloom_rs.prepare_starnet_tiles_rs(
        orig_img, tile_size=tile_size, stride=stride, is_linear=False
    )

    # Convertir 4D a lista de 3D
    tiles_list = [tiles_4d[i] for i in range(len(coords))]

    reconstructed = astroloom_rs.assemble_starnet_tiles_rs(
        tiles_list,
        coords,
        orig_h=h,
        orig_w=w,
        stride=stride,
        tile_size=tile_size,
        is_linear=False,
        use_hann=False,
    )

    assert reconstructed.shape == (h, w, 3)
    assert np.allclose(reconstructed, test_val, atol=1e-4)


def test_assemble_starnet_tiles_accepts_2tuple_coords():
    """Comprueba que assemble_starnet_tiles_rs acepte coordenadas simplificadas de 2 elementos (y, x)."""
    h, w = 150, 150
    orig_img = np.full((h, w, 3), 0.35, dtype=np.float32)
    tile_size = 64
    stride = 48

    tiles_4d, coords, _, _ = astroloom_rs.prepare_starnet_tiles_rs(
        orig_img, tile_size=tile_size, stride=stride, is_linear=False
    )

    coords_2tuple = [(y, x) for (y, x, _, _) in coords]

    reconstructed = astroloom_rs.assemble_starnet_tiles_rs(
        tiles_4d,
        coords_2tuple,
        orig_h=h,
        orig_w=w,
        stride=stride,
        tile_size=tile_size,
        is_linear=False,
        use_hann=False,
    )

    assert reconstructed.shape == (h, w, 3)
    assert np.allclose(reconstructed, 0.35, atol=1e-4)


def test_starnet_streaming_batch_roundtrip():
    """Verifica la ruta streaming real (prepare_starnet_stream_rs -> extract_starnet_tile_batch_rs -> write_starnet_tile_batch_inplace_rs)."""
    rng = np.random.default_rng(7)
    h, w = 190, 230
    orig_img = rng.uniform(0.05, 0.90, (h, w, 3)).astype(np.float32)
    tile_size = 512
    stride = 128

    coords, bps, ms = astroloom_rs.prepare_starnet_stream_rs(
        orig_img, tile_size=tile_size, stride=stride, is_linear=True
    )
    out_img = np.zeros_like(orig_img)
    in_batch = astroloom_rs.extract_starnet_tile_batch_rs(
        orig_img, coords, tile_size=tile_size, stride=stride, is_linear=True, bps=bps, ms=ms
    )
    assert in_batch.shape == (len(coords), tile_size, tile_size, 3)
    astroloom_rs.write_starnet_tile_batch_inplace_rs(
        out_img, in_batch, coords, tile_size=tile_size, stride=stride, is_linear=True, bps=bps, ms=ms, orig_img=orig_img
    )
    assert float(np.max(np.abs(out_img - orig_img))) < 1e-4


def test_run_starnet_onnx_mocked_with_sky_mask(tmp_path, monkeypatch):
    """Verifica run_starnet_onnx extremo a extremo con sesión ONNX simulada y protección de suelo por sky_mask."""
    model_file = tmp_path / "starnet_dummy.onnx"
    model_file.write_bytes(b"dummy")

    class _FakeNode:
        shape = [None, 512, 512, 3]

    class _FakeStarnetSession:
        def get_inputs(self):
            return [_FakeNode()]

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def run(self, _, feeds):
            # Simula sustracción de estrellas manteniendo solo el 50% de fondo difuso
            return [(feeds["x:0"] * 0.5).astype(np.float32)]

    monkeypatch.setattr(starnet_mod, "HAS_ONNX", True)
    monkeypatch.setattr(starnet_mod, "_create_inference_session", lambda p, **kw: _FakeStarnetSession())

    img = np.full((120, 140, 3), 0.30, dtype=np.float32)
    sky_mask = np.zeros((120, 140), dtype=np.float32)
    sky_mask[:60, :] = 1.0  # Mitad superior cielo, mitad inferior suelo protegido

    starless, stars = starnet_mod.run_starnet_onnx(
        img, sky_mask=sky_mask, stride=128, model_path=str(model_file), is_linear=False
    )
    assert starless.shape == img.shape and stars.shape == img.shape
    # El cielo procesado baja respecto a 0.30 generando estrellas > 0, mientras el suelo queda intacto
    assert float(np.mean(starless[:50, :])) < 0.25
    assert float(np.mean(stars[:50, :])) > 0.05
    assert np.allclose(starless[70:, :], img[70:, :], atol=1e-4)
    assert np.allclose(stars[70:, :], 0.0, atol=1e-4)


def test_run_starnet_onnx_fills_ground_locally_without_global_cliff(tmp_path, monkeypatch):
    """Con gradiente fuerte de cielo izquierda/derecha, StarNet debe recibir relleno local en el suelo."""
    model_file = tmp_path / "starnet_local.onnx"
    model_file.write_bytes(b"dummy")
    seen_patches = []

    class _FakeNode:
        shape = [None, 512, 512, 3]

    class _FakeStarnetSession:
        def get_inputs(self):
            return [_FakeNode()]

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def run(self, _, feeds):
            seen_patches.append(feeds["x:0"].copy())
            return [feeds["x:0"].copy()]

    monkeypatch.setattr(starnet_mod, "HAS_ONNX", True)
    monkeypatch.setattr(starnet_mod, "_create_inference_session", lambda p, **kw: _FakeStarnetSession())

    img = np.zeros((128, 256, 3), dtype=np.float32)
    img[:64, :128] = 0.15  # Cielo oscuro izquierda
    img[:64, 128:] = 0.65  # Cielo brillante derecha
    sky_mask = np.zeros((128, 256), dtype=np.float32)
    sky_mask[:64, :] = 1.0

    starless, stars = starnet_mod.run_starnet_onnx(
        img, sky_mask=sky_mask, stride=384, model_path=str(model_file), is_linear=False
    )
    assert seen_patches
    patch = seen_patches[0][0]  # (512, 512, 3) con border=64
    # Centro interior (sin border): izquierda baja (~0.15), derecha alta (~0.65)
    gnd_left = float(patch[64 + 96 : 64 + 120, 64 + 8 : 64 + 48].mean())
    gnd_right = float(patch[64 + 96 : 64 + 120, 64 + 208 : 64 + 248].mean())
    assert gnd_left < 0.25 and gnd_right > 0.55
    assert np.allclose(starless[64:, :], 0.0, atol=1e-5)
    assert np.allclose(stars[64:, :], 0.0, atol=1e-5)
