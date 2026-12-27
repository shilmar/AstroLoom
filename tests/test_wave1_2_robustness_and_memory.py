"""Tests de verificación para Olas 1 y 2 del punto 2.1 (robustez IA, micro-pulido 1:1 y memoria)."""
from __future__ import annotations

import os
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Ola 1A: Validación de finitud fp16 en denoiser IA
# ---------------------------------------------------------------------------

def test_ai_denoise_detects_non_finite_gpu_and_falls_back_to_cpu(monkeypatch, tmp_path):
    import core.ai_denoise as ai_dn

    model_path = str(tmp_path / "dummy_nafnet.onnx")
    with open(model_path, "wb") as f:
        f.write(b"dummy")

    class _FakeIO:
        def __init__(self, name: str):
            self.name = name
            self.shape = [1, 3, 512, 512]

    class _BadGpuSession:
        def get_inputs(self):
            return [_FakeIO("in")]

        def get_outputs(self):
            return [_FakeIO("out")]

        def get_providers(self):
            return ["DmlExecutionProvider", "CPUExecutionProvider"]

        def run(self, _outs, feed):
            x = feed["in"]
            bad = np.full_like(x, 0.5, dtype=np.float32)
            bad[0, 0, 5, 5] = np.nan
            return [bad]

    class _GoodCpuSession:
        def get_inputs(self):
            return [_FakeIO("in")]

        def get_outputs(self):
            return [_FakeIO("out")]

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def run(self, _outs, feed):
            return [np.clip(feed["in"] * 0.9, 0.0, 1.0).astype(np.float32)]

    fallback_reasons = []
    monkeypatch.setattr(ai_dn, "notify_gpu_fallback", lambda r: fallback_reasons.append(r))
    monkeypatch.setattr(ai_dn, "evict_session", lambda *_a, **_kw: None)
    monkeypatch.setattr(ai_dn, "set_cached_session", lambda *_a, **_kw: None)
    monkeypatch.setattr(ai_dn, "_create_inference_session", lambda *_a, **_kw: _GoodCpuSession())

    img = np.full((64, 64, 3), 0.4, dtype=np.float32)
    out = ai_dn._run_single_scale_tiled(
        img,
        _BadGpuSession(),
        "in",
        "out",
        tile_size=64,
        overlap=16,
        model_path=model_path,
    )
    assert out.shape == img.shape
    assert np.isfinite(out).all()
    assert np.allclose(out, 0.36, atol=1e-3)
    assert len(fallback_reasons) == 1
    assert "no finita" in fallback_reasons[0].lower()


def test_ai_denoise_raises_when_cpu_output_also_non_finite():
    import core.ai_denoise as ai_dn

    class _FakeIO:
        def __init__(self, name: str):
            self.name = name
            self.shape = [1, 3, 64, 64]

    class _BadCpuSession:
        def get_inputs(self):
            return [_FakeIO("in")]

        def get_outputs(self):
            return [_FakeIO("out")]

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def run(self, _outs, feed):
            bad = np.zeros_like(feed["in"], dtype=np.float32)
            bad[0, 1, 2, 2] = np.inf
            return [bad]

    img = np.full((64, 64, 3), 0.3, dtype=np.float32)
    with pytest.raises(ValueError, match="no finita"):
        ai_dn._run_single_scale_tiled(
            img,
            _BadCpuSession(),
            "in",
            "out",
            tile_size=64,
            overlap=16,
        )


def test_save_devloom_skips_non_finite_ai_denoise_cache(tmp_path):
    from core.project_io import save_devloom_project, load_devloom_project

    out_path = str(tmp_path / "nan_guard.devloom")
    bad_sl = np.full((32, 32, 3), 0.25, dtype=np.float32)
    bad_sl[4, 4, 0] = np.nan
    good_gnd = np.full((32, 32, 3), 0.5, dtype=np.float32)

    ok = save_devloom_project(
        out_path,
        developer_state={"bp_val": 0.0},
        mask_layers=[],
        ai_denoise_data={
            "starless_ai": bad_sl,
            "starless_ai_enabled": True,
            "ground_ai": good_gnd,
            "ground_ai_enabled": True,
        },
    )
    assert ok
    loaded = load_devloom_project(out_path)
    assert loaded["ai_denoise"]["starless_ai"] is None
    assert loaded["ai_denoise"]["starless_ai_enabled"] is False
    assert loaded["ai_denoise"]["ground_ai"] is not None
    assert loaded["ai_denoise"]["ground_ai_enabled"] is True


# ---------------------------------------------------------------------------
# Ola 1B: Micro-pulido 1:1 (insignia de refinado y recorte borrador fuera de UI)
# ---------------------------------------------------------------------------

def test_zoom_refining_badge_draws_and_resets(qapp):
    from PySide6.QtGui import QImage, QPainter
    from gui.canvas import MaskCanvas

    canvas = MaskCanvas()
    try:
        canvas.resize(320, 240)
        canvas.is_zoomed = True

        assert canvas._zoom_refining_badge is False
        canvas.set_zoom_refining(True)
        assert canvas._zoom_refining_badge is True

        # Pintado directo del badge sobre QImage sin excepciones y alterando píxeles del borde inferior
        qimg = QImage(320, 240, QImage.Format_ARGB32)
        qimg.fill(0)
        painter = QPainter(qimg)
        canvas._draw_zoom_refining_badge(painter)
        painter.end()
        bottom_alpha = [qimg.pixelColor(x, 218).alpha() for x in range(120, 200)]
        assert max(bottom_alpha) > 150

        canvas.clear_image()
        assert canvas._zoom_refining_badge is False
    finally:
        canvas.deleteLater()
        qapp.processEvents()


def test_prepare_zoom_draft_crops_and_async_worker_non_blocking(qapp):
    import time
    from PySide6.QtCore import QObject, QThreadPool
    from gui.developer.render_engine import RenderController, _prepare_zoom_draft_crops

    h, w = 200, 240
    img = np.linspace(0.0, 1.0, h * w * 3, dtype=np.float32).reshape(h, w, 3)
    sl = img * 0.8
    st = img * 0.2
    mask_u8 = np.full((h, w), 255, dtype=np.uint8)
    rect = (20, 30, 180, 150)  # mw=160, mh=120 -> dw=80, dh=60

    b_d, sl_d, st_d, m_d = _prepare_zoom_draft_crops(img, sl, st, mask_u8, rect, 80, 60)
    assert b_d.shape == (60, 80, 3) and b_d.dtype == np.float32
    assert sl_d.shape == (60, 80, 3) and st_d.shape == (60, 80, 3)
    assert m_d.shape == (60, 80) and float(m_d.max()) <= 1.01

    class _DummyTab(QObject):
        def __init__(self):
            super().__init__()
            self.is_zoomed_100 = True
            self.image_32bit = img
            self.image_starless = None
            self.image_stars = None
            self.current_mask = mask_u8
            self._zoom_crop_rect = rect
            self.view_layer_mode = 0
            self.badge_history: list[bool] = []
            self.dispatched_shapes: list[tuple] = []
            self.canvas = SimpleNamespace(set_zoom_refining=lambda v: self.badge_history.append(bool(v)))
            self.async_pipeline = SimpleNamespace(_active_worker=None, thread_pool=QThreadPool())
            self.render_ctrl = RenderController(self)
            self.render_ctrl._apply_pipeline_on_image = lambda target_img, **_kw: self.dispatched_shapes.append(target_img.shape)

    tab = _DummyTab()
    # 1.ª llamada (cache miss): no ejecuta el pipeline aún, solo programa el worker off-thread y enciende insignia
    tab.render_ctrl._request_zoom_100_draft_scrub()
    assert tab.dispatched_shapes == []
    assert tab.badge_history[-1] is True

    # Esperar a que el worker termine y la señal en el hilo UI rellene la caché y despache el render
    deadline = time.monotonic() + 3.0
    while not tab.dispatched_shapes and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)

    assert tab.dispatched_shapes == [(64, 80, 3)]
    assert tab._zoom_draft_crop_cache is not None

    # 2.ª llamada (cache hit): despacha de inmediato sin worker extra
    tab.render_ctrl._request_zoom_100_draft_scrub()
    assert len(tab.dispatched_shapes) == 2
    tab.async_pipeline.thread_pool.waitForDone(1000)


# ---------------------------------------------------------------------------
# Ola 2A: Deduplicación en .devloom y conteo compartido en historial
# ---------------------------------------------------------------------------

def test_devloom_deduplicates_identical_masks_and_rasters(tmp_path):
    from core.project_io import save_devloom_project, load_devloom_project

    rng = np.random.default_rng(42)
    shared_mask = rng.uniform(0.0, 1.0, size=(64, 64)).astype(np.float32)
    other_mask = np.zeros((64, 64), dtype=np.float32)
    shared_raster = rng.uniform(0.0, 1.0, size=(64, 64, 3)).astype(np.float32)

    layers = [
        {"id": "l0", "name": "B1", "mask_type": "brush", "brush_mask": shared_mask.copy()},
        {"id": "l1", "name": "B2", "mask_type": "brush", "brush_mask": shared_mask.copy()},
        {"id": "l2", "name": "B3", "mask_type": "brush", "brush_mask": other_mask},
        {"id": "r0", "name": "R1", "mask_type": "image_raster", "image_data": shared_raster.copy()},
        {"id": "r1", "name": "R2", "mask_type": "image_raster", "image_data": shared_raster.copy()},
    ]

    path = str(tmp_path / "dedup.devloom")
    assert save_devloom_project(path, developer_state={}, mask_layers=layers)

    with zipfile.ZipFile(path, "r") as zf:
        names = set(zf.namelist())
    brush_pngs = [n for n in names if n.startswith("masks/brush_")]
    raster_pngs = [n for n in names if n.startswith("rasters/raster_")]
    # 3 capas pincel con 2 contenidos únicos -> solo 2 PNGs; 2 rasters idénticos -> 1 PNG
    assert len(brush_pngs) == 2
    assert len(raster_pngs) == 1

    loaded = load_devloom_project(path)
    out_layers = loaded["mask_layers"]
    assert len(out_layers) == 5
    assert out_layers[0]["mask_file"] == out_layers[1]["mask_file"]
    assert out_layers[3]["raster_file"] == out_layers[4]["raster_file"]
    assert np.allclose(out_layers[0]["brush_mask"], shared_mask, atol=1e-4)
    assert np.allclose(out_layers[1]["brush_mask"], shared_mask, atol=1e-4)
    assert np.allclose(out_layers[2]["brush_mask"], other_mask, atol=1e-4)
    assert np.allclose(out_layers[3]["image_data"], shared_raster, atol=1e-4)
    assert np.allclose(out_layers[4]["image_data"], shared_raster, atol=1e-4)


def test_history_byte_estimator_deduplicates_shared_arrays():
    from gui.developer.history_presets import HistoryPresetsController

    shared = np.zeros((100, 100, 3), dtype=np.float32)  # 120_000 B
    layer_like_a = SimpleNamespace(image_data=shared)
    layer_like_b = SimpleNamespace(image_data=shared)
    entry1 = {"mask_layers": [layer_like_a]}
    entry2 = {"mask_layers": [layer_like_b]}

    seen: set[int] = set()
    b1 = HistoryPresetsController._estimate_history_entry_bytes(entry1, seen)
    b2 = HistoryPresetsController._estimate_history_entry_bytes(entry2, seen)
    assert b1 == shared.nbytes
    assert b2 == 0


# ---------------------------------------------------------------------------
# Ola 2B: Spill LZ4 en undo_stack y SpillArrayStore
# ---------------------------------------------------------------------------

def test_spill_array_store_roundtrip_and_orphan_gc(tmp_path):
    from core.buffer_cache import SpillArrayStore

    store = SpillArrayStore(max_disk_bytes=16 * 1024 * 1024, spill_dir=str(tmp_path))
    a1 = np.arange(64 * 64 * 3, dtype=np.float32).reshape(64, 64, 3) / 1000.0
    a2 = np.ones((32, 32, 3), dtype=np.float32) * 0.42

    t1 = store.spill(a1)
    t2 = store.spill(a2)
    assert t1 is not None and t2 is not None
    assert len(store) == 2
    assert store.spill_writes == 2

    # Eliminar huérfano t2 conservando t1
    removed = store.retain_only({t1.slot_id})
    assert removed == 1
    assert len(store) == 1

    restored = store.restore(t1, delete=True)
    assert restored is not None
    assert np.array_equal(restored, a1)
    assert len(store) == 0
    assert store.disk_bytes == 0
    store.close()


def test_undo_stack_spills_old_heavy_snapshots_instead_of_dropping(tmp_path):
    from core.buffer_cache import SpillArrayStore, SpillToken
    from gui.developer.history_presets import HistoryPresetsController

    host = SimpleNamespace(
        MAX_UNDO_STEPS=20,
        MAX_UNDO_RAM_BYTES=180_000,  # Cabe ~1 snapshot de 120 KB en RAM
        UNDO_MIN_SPILL_BYTES=16_000,
        undo_stack=[],
        redo_stack=[],
        _undo_spill_store=SpillArrayStore(spill_dir=str(tmp_path)),
    )
    h = HistoryPresetsController(host)
    snap1 = np.full((100, 100, 3), 0.1, dtype=np.float32)  # 120_000 B
    snap2 = np.full((100, 100, 3), 0.2, dtype=np.float32)  # 120_000 B
    snap3 = np.full((100, 100, 3), 0.3, dtype=np.float32)  # 120_000 B

    host.undo_stack.append({"type": "crop", "image_32bit": snap1})
    host.undo_stack.append({"type": "crop", "image_32bit": snap2})
    host.undo_stack.append({"type": "crop", "image_32bit": snap3})

    h._trim_history_stacks()

    # Se conservan TODOS los 3 pasos: los 2 antiguos volcados a LZ4 y el más reciente en RAM
    assert len(host.undo_stack) == 3
    assert isinstance(host.undo_stack[0]["image_32bit"], SpillToken)
    assert isinstance(host.undo_stack[1]["image_32bit"], SpillToken)
    assert isinstance(host.undo_stack[2]["image_32bit"], np.ndarray)

    # Hidratar restaura los datos bit-exactos y borra los ficheros de disco
    assert h._hydrate_history_entry(host.undo_stack[0]) is True
    assert np.array_equal(host.undo_stack[0]["image_32bit"], snap1)
    assert h._hydrate_history_entry(host.undo_stack[1]) is True
    assert np.array_equal(host.undo_stack[1]["image_32bit"], snap2)
    assert len(host._undo_spill_store) == 0

    # Verificar trim_history_ram (para el coordinador de memoria)
    freed = h.trim_history_ram(200_000)
    assert freed >= 200_000
    assert len(host._undo_spill_store) >= 2
    h._close_undo_spill_store()


# ---------------------------------------------------------------------------
# Ola 2C: Coordinador central RAM/VRAM y trim en TileCache / PipelineBufferCache
# ---------------------------------------------------------------------------

def test_memory_coordinator_priority_domains_and_headroom(monkeypatch):
    from core.memory_coordinator import MemoryCoordinator

    mc = MemoryCoordinator()
    calls: list[tuple[str, int]] = []

    mc.register("tiles", lambda n: (calls.append(("tiles", n)) or 40), priority=10, domain="ram")
    mc.register("broken", lambda _n: (_ for _ in ()).throw(RuntimeError("boom")), priority=15, domain="ram")
    mc.register("buffers", lambda n: (calls.append(("buffers", n)) or 80), priority=20, domain="ram")
    mc.register("undo", lambda n: (calls.append(("undo", n)) or 100), priority=30, domain="ram")
    mc.register("vram_only", lambda n: (calls.append(("vram", n)) or 500), priority=5, domain="vram")

    # Con target=100 en RAM: ejecuta tiles (40) -> ignora error en broken -> buffers (80) -> para (120 >= 100)
    freed = mc.trim(100, domain="ram")
    assert freed == 120
    assert [c[0] for c in calls] == ["tiles", "buffers"]

    # Dominio VRAM solo llama a vram_only
    calls.clear()
    freed_vram = mc.trim(200, domain="vram")
    assert freed_vram == 500
    assert [c[0] for c in calls] == ["vram"]

    # ensure_headroom dispara trim cuando available - required < floor
    calls.clear()
    fake_mem = SimpleNamespace(total=8 * 1024**3, available=600 * 1024**2)
    monkeypatch.setattr("core.memory_coordinator.get_system_memory", lambda: fake_mem)
    freed_h = mc.ensure_headroom(500 * 1024**2, min_free_ratio=0.10, min_free_bytes=256 * 1024**2)
    assert freed_h == 220  # tiles(40) + buffers(80) + undo(100)
    assert [c[0] for c in calls] == ["tiles", "buffers", "undo"]


def test_tile_cache_and_buffer_cache_trim_ram(tmp_path):
    from core.buffer_cache import PipelineBufferCache
    from gui.developer.tile_engine import TileCache

    tc = TileCache(max_bytes=16 * 1024 * 1024, milestone_max_bytes=16 * 1024 * 1024)
    tile = np.zeros((128, 128, 3), dtype=np.uint8)  # 49_152 B
    ms = np.zeros((128, 128, 3), dtype=np.float32)  # 196_608 B
    tc.put(0, 0, "k1", tile)
    tc.put_milestone("linear", 0, 0, "m1", ms)
    freed_tc = tc.trim_bytes(ms.nbytes)
    assert freed_tc >= ms.nbytes
    assert tc.stats()["milestone_entries"] == 0
    assert tc.stats()["entries"] == 1  # No tocó las teselas u8 porque bastó con el hito

    bc = PipelineBufferCache(
        max_bytes=4 * 1024 * 1024,
        spill_to_disk=True,
        min_spill_bytes=1024,
        spill_dir=str(tmp_path),
    )
    arr = np.linspace(0.0, 1.0, 64 * 64 * 3, dtype=np.float32).reshape(64, 64, 3)
    bc.put("starless", "key1", arr.shape, arr, allow_spill=True)
    assert bc.current_bytes == arr.nbytes

    freed_bc = bc.trim_ram(arr.nbytes)
    assert freed_bc == arr.nbytes
    assert bc.current_bytes == 0
    assert bc.spill_writes == 1
    # Sigue siendo recuperable desde el spill LZ4
    restored = bc.get("starless", "key1", arr.shape)
    assert restored is not None and np.array_equal(restored, arr)
    bc.close()
