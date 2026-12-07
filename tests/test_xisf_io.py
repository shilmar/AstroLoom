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
