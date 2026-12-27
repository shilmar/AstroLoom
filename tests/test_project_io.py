# tests/test_fase14_project_io.py
"""
Pruebas de verificación de la Fase 14 / Prioridad 14 (Etapa 3):
- Serialización y deserialización paralela de proyectos .devloom en Rust (astroloom_rs).
- Codificación y decodificación PNG de 16 bits nativa multihilo con Rayon.
- Integración en core/project_io.py con aceleración nativa y respaldo transparente.
- Compatibilidad bidireccional estricta con archivos .devloom creados con versiones previas (OpenCV/zipfile).
"""
import json
import os
import sys
import tempfile
import time
import zipfile

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import astroloom_rs
from core.project_io import (
    HAS_RUST_PROJECT_IO,
    load_devloom_project,
    resolve_source_image_path,
    save_devloom_project,
)


def test_roundtrip_save_and_load_devloom():
    """Prueba de ciclo completo (Roundtrip): Guardar y cargar una sesión completa de revelado."""
    h, w = 120, 160
    np.random.seed(42)

    master_sky = np.random.rand(h, w).astype(np.float32)
    brush_mask_0 = np.random.rand(h, w).astype(np.float32)
    starless = np.random.rand(h, w, 3).astype(np.float32)
    stars = np.random.rand(h, w, 3).astype(np.float32)
    raw_linear = np.random.rand(h, w, 3).astype(np.float32)
    cropped_base = np.random.rand(h, w, 3).astype(np.float32)

    developer_state = {
        "exposure": 0.85,
        "contrast": 1.15,
        "saturation": 0.95,
        "starless_is_stretched": True,
        "curves": [[0.0, 0.0], [0.5, 0.6], [1.0, 1.0]],
    }

    class MockLayer:
        def __init__(self, name, opacity, brush_arr):
            self.name = name
            self.opacity = opacity
            self.brush_mask = brush_arr

        def to_dict(self):
            return {"name": self.name, "opacity": self.opacity}

    layers = [
        MockLayer("Capa Cielo", 0.75, brush_mask_0),
        MockLayer("Capa General", 1.0, None),
    ]

    starnet_data = {
        "image_starless": starless,
        "image_stars": stars,
        "raw_linear_starless": raw_linear,
    }

    progress_log = []

    def on_progress(pct: int, msg: str):
        progress_log.append((pct, msg))

    with tempfile.TemporaryDirectory() as tmpdir:
        devloom_path = os.path.join(tmpdir, "test_session.devloom")
        source_img = os.path.join(tmpdir, "base_astrophoto.tif")
        with open(source_img, "wb") as f:
            f.write(b"MOCK_TIFF_CONTENT")

        # 1. Guardar proyecto acelerado por Rust
        ok = save_devloom_project(
            file_path=devloom_path,
            developer_state=developer_state,
            mask_layers=layers,
            master_sky_mask=master_sky,
            source_image_path=source_img,
            starnet_data=starnet_data,
            cropped_base_image=cropped_base,
            progress_callback=on_progress,
        )
        assert ok is True
        assert os.path.exists(devloom_path)
        assert any(pct == 100 for pct, _ in progress_log)

        # 2. Cargar proyecto acelerado por Rust
        load_log = []
        loaded = load_devloom_project(
            devloom_path,
            progress_callback=lambda p, m: load_log.append((p, m)),
        )
        assert any(pct == 100 for pct, _ in load_log)

        # 3. Comprobar fidelidad de manifiesto y metadatos
        manifest = loaded["manifest"]
        assert manifest["version"] == "1.0"
        assert manifest["app"] == "AstroLoom"
        assert manifest["has_starnet"] is True
        assert manifest["has_cropped_base"] is True
        assert manifest["starless_is_stretched"] is True
        assert loaded["developer_state"] == developer_state

        # 4. Comprobar máscaras e imágenes con precisión de 16-bit (tolerancia < 1.6e-5)
        tol = 1.6e-5
        assert loaded["master_sky_mask"] is not None
        assert np.max(np.abs(loaded["master_sky_mask"] - master_sky)) < tol

        loaded_layers = loaded["mask_layers"]
        assert len(loaded_layers) == 2
        assert loaded_layers[0]["name"] == "Capa Cielo"
        assert "brush_mask" in loaded_layers[0]
        assert np.max(np.abs(loaded_layers[0]["brush_mask"] - brush_mask_0)) < tol
        assert loaded_layers[1]["name"] == "Capa General"
        assert "brush_mask" not in loaded_layers[1]

        # Comprobar canales RGB StarNet
        st = loaded["starnet"]
        assert np.max(np.abs(st["image_starless"] - starless)) < tol
        assert np.max(np.abs(st["image_stars"] - stars)) < tol
        assert np.max(np.abs(st["raw_linear_starless"] - raw_linear)) < tol
        assert np.max(np.abs(loaded["cropped_base_image"] - cropped_base)) < tol

        # 5. Resolver imagen base
        resolved = resolve_source_image_path(loaded["source_image"], devloom_path)
        assert resolved is not None
        assert os.path.samefile(resolved, source_img)


def test_cross_compatibility_rust_written_python_read():
    """Verifica que un archivo .devloom escrito con Rust sea 100% legible con cv2 y zipfile."""
    h, w = 40, 50
    master_sky = np.full((h, w), 0.75, dtype=np.float32)
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    rgb[:, :, 0] = 0.9  # R
    rgb[:, :, 1] = 0.4  # G
    rgb[:, :, 2] = 0.1  # B

    with tempfile.TemporaryDirectory() as tmpdir:
        devloom_path = os.path.join(tmpdir, "rust_written.devloom")

        save_devloom_project(
            file_path=devloom_path,
            developer_state={"iso": 800},
            mask_layers=[],
            master_sky_mask=master_sky,
            starnet_data={"image_starless": rgb},
        )

        # Leer usando zipfile estándar de Python y OpenCV
        with zipfile.ZipFile(devloom_path, "r") as zf:
            namelist = set(zf.namelist())
            assert "project.json" in namelist
            assert "masks/master_sky.png" in namelist
            assert "starnet/starless.png" in namelist

            man = json.loads(zf.read("project.json").decode("utf-8"))
            assert man["developer_state"]["iso"] == 800

            # Decodificar PNG con OpenCV en Python
            raw_sky = zf.read("masks/master_sky.png")
            dec_sky = cv2.imdecode(np.frombuffer(raw_sky, np.uint8), cv2.IMREAD_UNCHANGED)
            assert dec_sky.dtype == np.uint16
            assert np.max(np.abs(dec_sky.astype(np.float32) / 65535.0 - master_sky)) < 1.6e-5

            raw_sl = zf.read("starnet/starless.png")
            dec_sl_bgr = cv2.imdecode(np.frombuffer(raw_sl, np.uint8), cv2.IMREAD_UNCHANGED)
            dec_sl_rgb = cv2.cvtColor(dec_sl_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 65535.0
            assert np.max(np.abs(dec_sl_rgb - rgb)) < 1.6e-5


def test_cross_compatibility_python_written_rust_read():
    """Verifica que un archivo .devloom escrito con Python tradicional sea leído fielmente por Rust."""
    h, w = 30, 45
    mask = np.full((h, w), 0.33, dtype=np.float32)
    stars = np.ones((h, w, 3), dtype=np.float32) * 0.82

    with tempfile.TemporaryDirectory() as tmpdir:
        legacy_path = os.path.join(tmpdir, "legacy_python.devloom")

        manifest = {
            "version": "1.0",
            "app": "AstroLoom",
            "module": "developer",
            "master_sky_mask": "masks/master_sky.png",
            "developer_state": {"zoom": 1.5},
            "mask_layers": [],
        }

        # Escribir manualmente con el formato legacy de Python
        with zipfile.ZipFile(legacy_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("project.json", json.dumps(manifest))

            u16_mask = np.clip(mask * 65535.0, 0, 65535).astype(np.uint16)
            _, buf_m = cv2.imencode(".png", u16_mask, [cv2.IMWRITE_PNG_COMPRESSION, 6])
            zf.writestr("masks/master_sky.png", buf_m.tobytes())

            u16_stars = np.clip(stars * 65535.0, 0, 65535).astype(np.uint16)
            bgr = cv2.cvtColor(u16_stars, cv2.COLOR_RGB2BGR)
            _, buf_s = cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, 6])
            zf.writestr("starnet/stars.png", buf_s.tobytes())

        # Leer con el deserializador de Rust en core/project_io.py
        loaded = load_devloom_project(legacy_path)
        assert loaded["manifest"]["developer_state"]["zoom"] == 1.5
        assert np.max(np.abs(loaded["master_sky_mask"] - mask)) < 1.6e-5
        assert np.max(np.abs(loaded["starnet"]["image_stars"] - stars)) < 1.6e-5


def test_invalid_devloom_file():
    """Comprueba el manejo de errores al intentar abrir archivos inválidos o inexistentes."""
    with pytest.raises(FileNotFoundError):
        load_devloom_project("non_existent_file.devloom")

    with tempfile.TemporaryDirectory() as tmpdir:
        corrupt_zip = os.path.join(tmpdir, "corrupt.devloom")
        with zipfile.ZipFile(corrupt_zip, "w") as zf:
            zf.writestr("other.txt", "not a devloom project")

        with pytest.raises(ValueError):
            load_devloom_project(corrupt_zip)


def test_save_with_mask_layers_in_developer_state_and_shape_resilience():
    """Verifica que developer_state limpia mask_layers al serializar y apply_local_adjustments tolera máscaras de otro tamaño."""
    from core.mask_layers import MaskLayer, apply_local_adjustments_to_image

    layer = MaskLayer(id="l1", name="Capa Prueba", opacity=0.8, exposure=1.0, texture_clarity=0.5)
    dev_state = {
        "stretch_mode": "ghs",
        "mask_layers": [layer.shallow_snapshot()],  # Objeto MaskLayer en developer_state
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        proj_path = os.path.join(tmpdir, "test_masklayer.devloom")
        ok = save_devloom_project(
            file_path=proj_path,
            developer_state=dev_state,
            mask_layers=[layer],
        )
        assert ok is True
        loaded = load_devloom_project(proj_path)
        assert loaded is not None
        assert "mask_layers" not in loaded["developer_state"]
        assert loaded["mask_layers"][0]["texture_clarity"] == pytest.approx(0.5, abs=1e-4)

    # Comprobar tolerancia a formas dispares y efecto tonal real en apply_local_adjustments_to_image
    img = np.full((120, 140, 3), 0.25, dtype=np.float32)
    mismatched_mask = np.ones((160, 100), dtype=np.float32)
    res = apply_local_adjustments_to_image(img, mismatched_mask, layer)
    assert res.shape == (120, 140, 3)
    assert float(res.mean()) > float(img.mean()) + 0.1


def test_roundtrip_ai_denoise_caches_and_raster_layers():
    """Verifica persistencia de cachés IA (Starless/Suelo), capas ráster y retrocompatibilidad."""
    from core.mask_layers import MaskLayer, LAYER_KIND_IMAGE, MASK_TYPE_IMAGE_RASTER

    h, w = 48, 64
    rng = np.random.RandomState(123)
    sl_ai = rng.rand(h, w, 3).astype(np.float32)
    gnd_ai = rng.rand(h, w, 3).astype(np.float32)
    raster_rgb = rng.rand(h, w, 3).astype(np.float32)
    raster_layer = MaskLayer(
        id="r1",
        name="Ráster",
        layer_kind=LAYER_KIND_IMAGE,
        mask_type=MASK_TYPE_IMAGE_RASTER,
        image_data=raster_rgb,
    )
    ai_payload = {
        "starless_ai": sl_ai,
        "ground_ai": gnd_ai,
        "starless_ai_enabled": True,
        "ground_ai_enabled": False,
    }

    tol = 1.6e-5
    with tempfile.TemporaryDirectory() as tmpdir:
        proj_path = os.path.join(tmpdir, "ai_denoise_and_raster.devloom")
        assert save_devloom_project(
            file_path=proj_path,
            developer_state={"denoise_val": 85},
            mask_layers=[raster_layer],
            ai_denoise_data=ai_payload,
        ) is True

        loaded = load_devloom_project(proj_path)
        ai_out = loaded["ai_denoise"]
        assert ai_out["starless_ai_enabled"] is True
        assert ai_out["ground_ai_enabled"] is False
        assert ai_out["starless_ai"] is not None
        assert ai_out["ground_ai"] is not None
        assert np.max(np.abs(ai_out["starless_ai"] - sl_ai)) < tol
        assert np.max(np.abs(ai_out["ground_ai"] - gnd_ai)) < tol
        assert loaded["mask_layers"][0].get("image_data") is not None
        assert np.max(np.abs(loaded["mask_layers"][0]["image_data"] - raster_rgb)) < tol

        # Retrocompatibilidad: proyecto sin ai_denoise_data devuelve valores vacíos/False
        legacy_path = os.path.join(tmpdir, "no_ai.devloom")
        assert save_devloom_project(file_path=legacy_path, developer_state={}, mask_layers=[]) is True
        loaded_legacy = load_devloom_project(legacy_path)
        assert loaded_legacy["ai_denoise"] == {
            "starless_ai": None,
            "ground_ai": None,
            "starless_ai_enabled": False,
            "ground_ai_enabled": False,
        }


def test_should_embed_base_image_for_temp_and_embedded_sessions():
    """Incrusta siempre la base en temporales de transferencia o sesiones ya incrustadas, sin afectar imágenes normales."""
    import tifffile
    from gui.developer.io_project_manager import _should_embed_base_image

    img = np.zeros((20, 30, 3), dtype=np.float32)
    cropped = np.zeros((10, 15, 3), dtype=np.float32)

    with tempfile.TemporaryDirectory() as tmpdir:
        eclipse_tif = os.path.join(tmpdir, "eclipse_hdr_base_32bit.tif")
        normal_tif = os.path.join(tmpdir, "andromeda.tif")
        tifffile.imwrite(eclipse_tif, img, photometric="rgb")
        tifffile.imwrite(normal_tif, img, photometric="rgb")

        assert _should_embed_base_image(eclipse_tif, img) is True
        assert _should_embed_base_image(os.path.join(tmpdir, "eclipse_processed_32bit.tif"), img) is True
        assert _should_embed_base_image(os.path.join(tmpdir, "eclipse_collage_temp_developer.tif"), img) is True
        assert _should_embed_base_image(os.path.join(tmpdir, "startrail_processed_32bit.tif"), img) is True
        assert _should_embed_base_image(os.path.join(tmpdir, "meteoros_transferencia_dev.tif"), img) is True
        assert _should_embed_base_image(os.path.join(tmpdir, "astroloom_panorama_1795703074.tif"), img) is True
        assert _should_embed_base_image(normal_tif, img) is False
        assert _should_embed_base_image(normal_tif, cropped) is True
        assert _should_embed_base_image(normal_tif, img, has_embedded_base=True) is True
        assert _should_embed_base_image(normal_tif, None, has_embedded_base=True) is False


def test_legacy_inverted_brush_mask_migrated_on_load():
    """Al cargar un .devloom con capa pincel e inverted=True, hornea (1 - mask), desactiva inverted y alterna brush_mode."""
    from core.mask_layers import MaskLayer, MASK_TYPE_BRUSH

    bm = np.full((16, 20), 0.25, dtype=np.float32)
    bm[:, 10:] = 1.0
    brush_layer = MaskLayer(
        id="b_inv",
        name="Pincel legacy",
        mask_type=MASK_TYPE_BRUSH,
        inverted=True,
        brush_mode="paint",
    )
    brush_layer.set_brush_mask(bm)

    with tempfile.TemporaryDirectory() as tmpdir:
        proj_path = os.path.join(tmpdir, "legacy_brush_inv.devloom")
        assert save_devloom_project(
            file_path=proj_path,
            developer_state={},
            mask_layers=[brush_layer],
        ) is True

        loaded = load_devloom_project(proj_path)
        l_out = loaded["mask_layers"][0]
        assert l_out["inverted"] is False
        assert l_out["brush_mode"] == "erase"
        assert np.max(np.abs(l_out["brush_mask"] - (1.0 - bm))) < 1e-4


def test_load_corrupt_devloom_raises():
    """Un .devloom truncado/corrupto debe fallar de forma controlada sin dejar estado inválido."""
    import zipfile

    with tempfile.TemporaryDirectory() as tmpdir:
        bad_zip = os.path.join(tmpdir, "corrupt.devloom")
        with open(bad_zip, "wb") as f:
            f.write(b"NOT_A_ZIP_ARCHIVE")
        try:
            load_devloom_project(bad_zip)
            raised = False
        except (zipfile.BadZipFile, ValueError, RuntimeError):
            raised = True
        assert raised is True

        no_manifest = os.path.join(tmpdir, "missing_manifest.devloom")
        with zipfile.ZipFile(no_manifest, "w") as zf:
            zf.writestr("other.txt", "hello")
        try:
            load_devloom_project(no_manifest)
            raised2 = False
        except (KeyError, ValueError, RuntimeError):
            raised2 = True
        assert raised2 is True



