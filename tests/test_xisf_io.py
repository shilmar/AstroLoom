import numpy as np
from xisf import XISF

from core.stacking import get_image_dimensions, load_image_as_float32


def test_load_xisf_uint16_grayscale_and_float32_rgb(tmp_path):
    gray_path = tmp_path / "gray.xisf"
    gray = np.array([[0, 32768, 65535], [16384, 49152, 0]], dtype=np.uint16)
    XISF.write(str(gray_path), gray)

    loaded_gray = load_image_as_float32(str(gray_path))
    assert loaded_gray.dtype == np.float32
    assert loaded_gray.shape == (2, 3, 3)
    assert np.isclose(loaded_gray[0, 2, 0], 1.0, atol=1e-5)
    assert np.allclose(loaded_gray[..., 0], loaded_gray[..., 1])
    assert get_image_dimensions(str(gray_path)) == (2, 3)

    rgb_path = tmp_path / "rgb.xisf"
    rgb = np.linspace(0.0, 1.0, 2 * 4 * 3, dtype=np.float32).reshape(2, 4, 3)
    XISF.write(str(rgb_path), rgb)

    loaded_rgb = load_image_as_float32(str(rgb_path))
    assert loaded_rgb.dtype == np.float32
    assert loaded_rgb.shape == (2, 4, 3)
    assert np.allclose(loaded_rgb, rgb, atol=1e-6)
    assert get_image_dimensions(str(rgb_path)) == (2, 4)


def test_load_xisf_outliers_and_corrupt_file(tmp_path):
    # 20x20 (400 px): un único rayo cósmico > 1.0 (<0.5% del frame) no debe reescalar por 65535
    hdr_path = tmp_path / "hdr_outliers.xisf"
    hdr = np.full((20, 20, 3), 0.1, dtype=np.float32)
    hdr[0, 0] = -0.02
    hdr[1, 1] = 2.5
    XISF.write(str(hdr_path), hdr)

    loaded = load_image_as_float32(str(hdr_path))
    assert loaded.dtype == np.float32
    assert loaded.shape == (20, 20, 3)
    assert np.isfinite(loaded).all()
    assert abs(float(loaded[10, 10, 0]) - 0.1) < 1e-5
    assert float(loaded[0, 0, 0]) == 0.0
    assert float(loaded[1, 1, 0]) == 1.0

    # Archivo corrupto/truncado debe fallar limpiamente (no devolver basura silenciosa)
    bad = tmp_path / "corrupt.xisf"
    bad.write_bytes(b"NOT_AN_XISF_FILE")
    import pytest
    with pytest.raises(Exception):
        load_image_as_float32(str(bad))
