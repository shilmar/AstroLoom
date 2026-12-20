"""Pruebas de exactitud matemática y caché espacial para el Bloque 2B (Eje 2)."""
from __future__ import annotations

import os
import sys
from unittest.mock import patch

import cv2
import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.display_transfer import apply_display_lut16, compute_combined_stf_lut
from core.dust import visualize_dust_spots
from core.stretch import adjust_contrast, manual_stretch
from gui.developer.developer_state import DeveloperState
from gui.developer.pipeline import apply_developer_pipeline
from gui.developer.pipeline_stages import process_starless_base_array


def test_2b_display_lut_contrast_matches_pipeline_adjust_contrast():
    x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    img = np.broadcast_to(x[:, None, None], (256, 4, 3)).copy()
    u16 = np.clip(img * 65535.0, 0, 65535).astype(np.uint16)

    for bp, mtf_hp in ((0.0, 0.0), (0.02, 0.50)):
        for c in (-0.40, 0.30, 0.60):
            lut = compute_combined_stf_lut(
                stretch_mode="mtf",
                bp=bp,
                mtf=0.15,
                mtf_hp=mtf_hp,
                contrast=c,
            )
            out_u8 = np.empty_like(u16, dtype=np.uint8)
            apply_display_lut16(u16, lut, out_u8)
            lut_f = out_u8.astype(np.float32) / 255.0

            ref_f = adjust_contrast(
                manual_stretch(img, black_point=bp, midtone=0.15, highlight_protection=mtf_hp),
                contrast=c,
                pivot=None,
            )
            max_diff = float(np.max(np.abs(lut_f - ref_f)))
            assert max_diff < 0.008, (
                f"Divergencia LUT vs pipeline demasiado alta ({max_diff:.5f}) para bp={bp}, mtf_hp={mtf_hp}, contrast={c}"
            )


def test_2b_no_double_orton_when_mask_layers_none():
    rng = np.random.default_rng(5)
    sl = rng.uniform(0.05, 0.5, (64, 64, 3)).astype(np.float32)
    target, _, _ = process_starless_base_array(sl, orton_strength=0.4, orton_radius=20.0)
    state = DeveloperState(orton_strength=40, orton_radius=20)

    # Con image_starless activo (incluso si mask_layers es None), Etapa 11 NO debe reaplicar Orton
    with patch("gui.developer.pipeline_stages.apply_astronomical_orton") as mock_orton:
        mock_orton.side_effect = lambda arr, **kw: arr
        apply_developer_pipeline(
            target,
            state,
            image_starless=sl,
            mask_layers=None,
            is_preview=True,
        )
        assert mock_orton.call_count == 0

    # Sin StarNet (image_starless is None), Etapa 11 SÍ debe aplicar Orton normalmente
    with patch("gui.developer.pipeline_stages.apply_astronomical_orton") as mock_orton:
        mock_orton.side_effect = lambda arr, **kw: arr
        apply_developer_pipeline(
            sl,
            state,
            image_starless=None,
            mask_layers=None,
            is_preview=True,
        )
        assert mock_orton.call_count == 1


def test_2b_shared_sharpening_luma():
    rng = np.random.default_rng(17)
    img = rng.uniform(0.05, 0.85, (96, 96, 3)).astype(np.float32)
    state = DeveloperState(sharp_amount=50, sharp_masking=20, sharp_radius=12, sharp_detail=25)

    # Verifica que el fast path fusionado en Rust evita extraer luminancia en Python
    import astroloom_rs
    import core.sharpening as sh

    orig_extract = sh._extract_sharpening_luma
    extract_calls = []
    rust_edge_calls = []
    rust_usm_calls = []
    orig_edge_rs = astroloom_rs.compute_edge_mask_rs
    orig_usm_rs = astroloom_rs.apply_unsharp_mask_rs

    def _spy_extract(arr):
        extract_calls.append(arr.shape)
        return orig_extract(arr)

    def _spy_edge_rs(*args, **kwargs):
        rust_edge_calls.append(args[0].shape)
        return orig_edge_rs(*args, **kwargs)

    def _spy_usm_rs(*args, **kwargs):
        rust_usm_calls.append(args[0].shape)
        return orig_usm_rs(*args, **kwargs)

    with (
        patch("core.sharpening._extract_sharpening_luma", side_effect=_spy_extract),
        patch.object(astroloom_rs, "compute_edge_mask_rs", side_effect=_spy_edge_rs),
        patch.object(astroloom_rs, "apply_unsharp_mask_rs", side_effect=_spy_usm_rs),
    ):
        out = apply_developer_pipeline(img, state, is_preview=True)
    assert out.shape == img.shape
    if sh.HAS_RUST:
        assert len(extract_calls) == 0
        assert len(rust_edge_calls) == 1
        assert len(rust_usm_calls) == 1
    else:
        assert len(extract_calls) >= 1


def test_2b_dust_visualize_cache_full_hash_invalidation():
    # visualize_dust_spots reutiliza high-pass ante cambios de threshold sobre la misma imagen
    orig_blur = cv2.GaussianBlur
    blur_calls = []

    def _spy_blur(*args, **kwargs):
        blur_calls.append(args[1])
        return orig_blur(*args, **kwargs)

    img_dust = np.full((128, 128, 3), 0.30, dtype=np.float32)
    img_dust[64, 64, :] = 0.95
    with patch("core.dust.cv2.GaussianBlur", side_effect=_spy_blur):
        v1 = visualize_dust_spots(img_dust, threshold=20.0)
        v2 = visualize_dust_spots(img_dust, threshold=90.0)
        assert len(blur_calls) == 1
        assert not np.array_equal(v1, v2)

        # Mutar un píxel fuera de cualquier rejilla de submuestreo 16x16 (stride 8 en 128x128) debe invalidar la caché
        img_other = img_dust.copy()
        img_other[17, 17, :] = 0.0
        v_other = visualize_dust_spots(img_other, threshold=90.0)
        assert len(blur_calls) == 2
        assert v2[17, 17, 0] == 0.0
        assert v_other[17, 17, 0] == 1.0
