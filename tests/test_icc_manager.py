"""Tests para core/icc_manager.py (conversión cromática Bradford en Rust para u8, u16 y float)."""
import numpy as np
import pytest

from core.icc_manager import convert_colorspace


@pytest.mark.parametrize("dtype,scale", [
    (np.uint8, 255.0),
    (np.uint16, 65535.0),
    (np.float32, 1.0),
])
@pytest.mark.parametrize("src,dst", [
    ("srgb", "adobe"),
    ("srgb", "prophoto"),
    ("adobe", "prophoto"),
])
def test_convert_colorspace_in_gamut_roundtrip(dtype, scale, src, dst):
    rng = np.random.default_rng(42)
    img_f = rng.uniform(0.05, 0.95, (32, 32, 3)).astype(np.float32)
    if np.issubdtype(dtype, np.integer):
        img = np.clip(img_f * scale + 0.5, 0, scale).astype(dtype)
    else:
        img = img_f

    converted = convert_colorspace(img, src_space=src, dst_space=dst)
    assert converted.dtype == dtype
    assert converted.shape == img.shape

    restored = convert_colorspace(converted, src_space=dst, dst_space=src)
    assert restored.dtype == dtype

    diff = np.abs(restored.astype(np.float32) / scale - img.astype(np.float32) / scale)
    if scale > 1.0:
        # En enteros, canales oscuros mezclados con canales saturados amplifican ±0.5 LSB en la matriz inversa
        assert np.mean(diff) < 1.5 / scale
        assert np.percentile(diff, 99) <= 5.0 / scale
        assert np.max(diff) <= 18.0 / scale
    else:
        assert np.max(diff) < 1e-4


@pytest.mark.parametrize("src,dst", [
    ("srgb", "adobe"),
    ("adobe", "srgb"),
    ("srgb", "prophoto"),
    ("prophoto", "srgb"),
    ("adobe", "prophoto"),
    ("prophoto", "adobe"),
])
def test_convert_colorspace_u8_matches_float32(src, dst):
    rng = np.random.default_rng(123)
    img_u8 = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
    img_f32 = img_u8.astype(np.float32) / 255.0

    out_u8 = convert_colorspace(img_u8, src_space=src, dst_space=dst)
    out_f32 = convert_colorspace(img_f32, src_space=src, dst_space=dst)

    assert out_u8.dtype == np.uint8
    assert np.max(np.abs(out_u8.astype(np.float32) / 255.0 - out_f32)) <= (1.5 / 255.0)


def test_convert_colorspace_uint8_preserves_alpha():
    rng = np.random.default_rng(7)
    rgba = rng.integers(0, 256, (24, 24, 4), dtype=np.uint8)
    out = convert_colorspace(rgba, src_space="srgb", dst_space="adobe")
    assert out.dtype == np.uint8
    assert out.shape == rgba.shape
    assert np.array_equal(out[..., 3], rgba[..., 3])


def test_convert_colorspace_noop_and_invalid_dtype():
    img = np.full((8, 8, 3), 128, dtype=np.uint8)
    assert convert_colorspace(img, "srgb", "srgb") is img

    bad = np.zeros((8, 8, 3), dtype=np.int32)
    with pytest.raises(TypeError):
        convert_colorspace(bad, "srgb", "adobe")
