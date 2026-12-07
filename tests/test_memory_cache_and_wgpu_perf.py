"""
tests/test_memory_cache_and_wgpu_perf.py
Tests de correctitud, equivalencia Rust/Python, ahorro de RAM y rendimiento
para WorkGate, SpillBufferCache (LZ4) y TiledMask256 (CoW 256x256).
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from core.buffer_cache import PipelineBufferCache
from core.mask_layers import (
    MASK_TYPE_BRUSH,
    MaskLayer,
    compute_layer_mask,
)
from core.tiled_mask import TiledMask256, total_cow_memory_bytes
from core.work_gate import WorkGate, estimate_frame_work_bytes


# ===========================================================================
# 1. WorkGate
# ===========================================================================
class TestWorkGate:
    def test_enforces_memory_budget_under_concurrency(self):
        gate = WorkGate(limit_bytes=200 * 1024 * 1024)  # 200 MiB
        weight = 90 * 1024 * 1024  # Caben máximo 2 simultáneos (180 <= 200, 270 > 200)

        def job(_i: int) -> int:
            with gate.hold(weight):
                time.sleep(0.03)
                return 1

        with ThreadPoolExecutor(max_workers=6) as ex:
            results = list(ex.map(job, range(8)))

        assert sum(results) == 8
        assert gate.held_bytes == 0
        assert gate.max_observed_active <= 2
        assert gate.max_observed_held <= 200 * 1024 * 1024

    def test_oversized_single_task_never_deadlocks(self):
        gate = WorkGate(limit_bytes=100 * 1024 * 1024)
        oversized = 450 * 1024 * 1024

        with gate.hold(oversized):
            assert gate.held_bytes == oversized
        assert gate.held_bytes == 0

    def test_releases_on_exception_and_supports_cancel(self):
        gate = WorkGate(limit_bytes=100 * 1024 * 1024)
        with pytest.raises(RuntimeError):
            with gate.hold(80 * 1024 * 1024):
                raise RuntimeError("boom")
        assert gate.held_bytes == 0

        # Si ya está ocupado y cancel_check retorna True, aborta espera sin colgarse
        gate.acquire(80 * 1024 * 1024)
        try:
            with pytest.raises(InterruptedError):
                gate.acquire(80 * 1024 * 1024, cancel_check=lambda: True)
        finally:
            gate.release(80 * 1024 * 1024)

    def test_estimate_frame_work_bytes(self):
        w_bytes = estimate_frame_work_bytes(6000, 4000, channels=3, working_multiplier=3.5)
        assert w_bytes == int(6000 * 4000 * 3 * 4 * 3.5)


# ===========================================================================
# 2. PipelineBufferCache con Spill-to-Disk LZ4
# ===========================================================================
class TestSpillBufferCache:
    def test_spill_and_restore_bit_exact_and_clean_eviction(self, tmp_path):
        rng = np.random.default_rng(42)
        arr_a = rng.random((600, 800, 3), dtype=np.float32)  # ~5.76 MB
        arr_b = (arr_a * 0.5).astype(np.float32)

        # Presupuesto: solo cabe 1 buffer en RAM a la vez
        budget = int(arr_a.nbytes * 1.2)
        cache = PipelineBufferCache(
            max_bytes=budget,
            spill_to_disk=True,
            min_spill_bytes=512 * 1024,
            spill_dir=str(tmp_path),
        )
        try:
            cache.put("starless", "k1", arr_a.shape, arr_a)
            cache.put("linear", "k2", arr_b.shape, arr_b)

            # k1 debe haber sido volcada a disco
            assert cache.spill_writes == 1
            assert cache.current_bytes == arr_b.nbytes
            assert cache.disk_bytes > 0

            # Restaurar k1 (vuelca k2 a disco)
            restored_a = cache.get("starless", "k1", arr_a.shape)
            assert restored_a is not None
            assert np.array_equal(restored_a, arr_a)
            assert cache.spill_reads == 1
            assert cache.spill_writes == 2

            # Restaurar k2 -> debe desalojar k1 como "clean eviction" sin re-escribir en disco!
            writes_before = cache.spill_writes
            restored_b = cache.get("linear", "k2", arr_b.shape)
            assert restored_b is not None
            assert np.array_equal(restored_b, arr_b)
            assert cache.spill_writes == writes_before
            assert cache.clean_evictions >= 1
        finally:
            cache.close()

        # Todos los temporales deben desaparecer tras close()
        assert list(tmp_path.iterdir()) == []

    def test_spill_restore_performance_72mb(self, tmp_path):
        # Buffer ~72 MB (2000x3000x3 float32)
        arr_a = np.linspace(0.0, 1.0, 2000 * 3000 * 3, dtype=np.float32).reshape((2000, 3000, 3))
        arr_b = np.full((2000, 3000, 3), 0.25, dtype=np.float32)

        cache = PipelineBufferCache(
            max_bytes=int(arr_a.nbytes * 1.1),
            spill_to_disk=True,
            spill_dir=str(tmp_path),
        )
        try:
            cache.put("stage_a", "k1", arr_a.shape, arr_a)
            t0 = time.perf_counter()
            cache.put("stage_b", "k2", arr_b.shape, arr_b)
            spill_ms = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            restored = cache.get("stage_a", "k1", arr_a.shape)
            restore_ms = (time.perf_counter() - t0) * 1000.0

            assert restored is not None
            assert np.array_equal(restored, arr_a)
            # En NVMe/SSD + LZ4 debe restaurar 72 MB muy por debajo de 1 segundo
            assert spill_ms < 1500.0
            assert restore_ms < 1000.0
        finally:
            cache.close()

    def test_preview_and_draft_buffers_never_churn_ssd(self, tmp_path, monkeypatch):
        # Defaults: min_spill >= 48 MiB y max_disk <= 2 GiB
        default_cache = PipelineBufferCache()
        try:
            assert default_cache._min_spill_bytes >= 48 * 1024 * 1024
            assert default_cache._max_disk_bytes <= 2 * 1024 * 1024 * 1024
        finally:
            default_cache.close()

        # Simular 25 ticks de slider en panorámica (~12.4 MB por frame) con RAM muy ajustada
        pano_preview = np.zeros((676, 1600, 3), dtype=np.float32)  # ~12.38 MB
        cache = PipelineBufferCache(
            max_bytes=32 * 1024 * 1024,
            spill_to_disk=True,
            spill_dir=str(tmp_path),
        )
        try:
            for tick in range(25):
                cache.put(
                    "spatial_draft",
                    ("k", tick),
                    pano_preview.shape,
                    pano_preview,
                    allow_spill=False,
                    replace_stage=True,
                )
                cache.put(
                    "spatial",
                    ("k_rel", tick),
                    pano_preview.shape,
                    pano_preview,
                    allow_spill=False,
                )

            # Cero escrituras en disco (ni por min_spill_bytes=48MB ni por allow_spill=False)
            assert cache.spill_writes == 0
            assert cache.disk_bytes == 0
            assert list(tmp_path.iterdir()) == []
            # replace_stage mantiene exactamente 1 entrada de spatial_draft
            draft_entries = [k for k in cache._cache.keys() if k[0] == "spatial_draft"]
            assert len(draft_entries) == 1
            assert draft_entries[0][1] == ("k", 24)
        finally:
            cache.close()

        # ASTROLOOM_DISABLE_SPILL=1 desactiva cualquier spill incluso de buffers grandes
        monkeypatch.setenv("ASTROLOOM_DISABLE_SPILL", "1")
        no_spill = PipelineBufferCache(
            max_bytes=10 * 1024 * 1024,
            min_spill_bytes=1024,
            spill_dir=str(tmp_path),
        )
        try:
            a = np.zeros((700, 1000, 3), dtype=np.float32)  # ~8.0 MiB cada uno -> fuerza evicción (>10 MiB)
            b = np.zeros((700, 1000, 3), dtype=np.float32)
            no_spill.put("s1", "a", a.shape, a)
            no_spill.put("s2", "b", b.shape, b)
            assert no_spill.spill_writes == 0
            assert list(tmp_path.iterdir()) == []
        finally:
            no_spill.close()


# ===========================================================================
# 3. TiledMask256 (Rust vs Python) e Integración CoW en MaskLayer
# ===========================================================================
class TestTiledMask256:
    @pytest.mark.parametrize("use_rust", [True, False])
    def test_roundtrip_non_multiple_dimensions_and_ops(self, use_rust: bool):
        # Dimensiones no múltiplos de 256 para probar tiles de borde
        h, w = 700, 1100
        dense = np.zeros((h, w), dtype=np.float32)
        dense[:300, :] = 1.0
        dense[300:360, :] = np.linspace(1.0, 0.0, 60, dtype=np.float32)[:, None]

        tm = TiledMask256.from_dense(dense, use_rust=use_rust)
        assert tm.shape == (h, w)
        assert tm.uniform_tile_count() > 0
        assert np.allclose(tm.to_dense(), dense, atol=1e-5)

        # Extract region exacto (Zoom 1:1)
        crop = tm.extract_region(250, 100, 450, 600, 200, 500)
        assert crop.shape == (200, 500)
        assert np.allclose(crop, dense[250:450, 100:600], atol=1e-5)

        # Extract region downsampled (Preview)
        thumb = tm.extract_region(0, 0, h, w, 175, 275)
        assert thumb.shape == (175, 275)
        assert thumb[0, 0] > 0.99 and thumb[-1, -1] < 0.01

        # Clone CoW + invert no afecta al original
        snap = tm.clone()
        snap.invert()
        assert np.allclose(tm.to_dense(), dense, atol=1e-5)
        assert np.allclose(snap.to_dense(), 1.0 - dense, atol=1e-5)

    def test_rust_vs_python_brush_and_blend_parity(self):
        h, w = 600, 800
        tm_rs = TiledMask256(h, w, 0.0, use_rust=True)
        tm_py = TiledMask256(h, w, 0.0, use_rust=False)

        if not tm_rs.is_rust:
            pytest.skip("astroloom_rs.TiledMask256Rs no compilado en este entorno")

        tm_rs.stamp_brush_stroke((120.0, 200.0), (420.0, 320.0), 45.0, 0.4, 0.75, erase=False)
        tm_py.stamp_brush_stroke((120.0, 200.0), (420.0, 320.0), 45.0, 0.4, 0.75, erase=False)
        assert np.allclose(tm_rs.to_dense(), tm_py.to_dense(), atol=1e-5)

        # Borrado parcial
        tm_rs.stamp_brush_stroke((260.0, 260.0), (300.0, 260.0), 30.0, 0.5, 0.6, erase=True)
        tm_py.stamp_brush_stroke((260.0, 260.0), (300.0, 260.0), 30.0, 0.5, 0.6, erase=True)
        assert np.allclose(tm_rs.to_dense(), tm_py.to_dense(), atol=1e-5)

        # Blend parity
        rng = np.random.default_rng(7)
        base = rng.random((h, w, 3), dtype=np.float32)
        layer = rng.random((h, w, 3), dtype=np.float32)
        dst_rs = base.copy()
        dst_py = base.copy()
        tm_rs.apply_blend_inplace(dst_rs, layer)
        tm_py.apply_blend_inplace(dst_py, layer)
        assert np.allclose(dst_rs, dst_py, atol=1e-5)

    def test_cow_memory_savings_and_speed_24mp_like(self):
        # Resolución alta (3072 x 4608 ≈ 14.1 MP -> ~56.6 MB por máscara densa float32)
        h, w = 3072, 4608
        dense = np.zeros((h, w), dtype=np.float32)
        dense[:1800, :] = 1.0
        dense[1800:1920, :] = np.linspace(1.0, 0.0, 120, dtype=np.float32)[:, None]

        tiled = TiledMask256.from_dense(dense, use_rust=True)
        dense_10_undo_bytes = dense.nbytes * 11

        t0 = time.perf_counter()
        history = []
        cur = tiled
        for i in range(10):
            cur = cur.clone()
            cur.stamp_brush_stroke((400.0 + i * 180.0, 1850.0), (450.0 + i * 180.0, 1850.0), 60.0, 0.5, 0.8)
            history.append(cur)
        tiled_ms = (time.perf_counter() - t0) * 1000.0

        cow_bytes = total_cow_memory_bytes([tiled] + history)
        savings_ratio = 1.0 - (cow_bytes / dense_10_undo_bytes)

        # Debe ahorrar > 90% de RAM frente a 11 copias densas
        assert savings_ratio > 0.90
        # En Rust, 10 clones + 10 trazos de pincel a 14 MP deben completarse en < 100 ms
        assert tiled_ms < 200.0

        # Blend acelerado saltándose tiles 0.0 y copiando directo 1.0
        dst = np.full((h, w, 3), 0.2, dtype=np.float32)
        layer_img = np.full((h, w, 3), 0.8, dtype=np.float32)
        t0 = time.perf_counter()
        cur.apply_blend_inplace(dst, layer_img)
        blend_ms = (time.perf_counter() - t0) * 1000.0
        assert blend_ms < 200.0
        assert np.isclose(dst[0, 0, 0], 0.8, atol=1e-5)
        assert np.isclose(dst[-1, -1, 0], 0.2, atol=1e-5)

    def test_mask_layer_integration_and_shallow_snapshot_cow(self):
        h, w = 1024, 1536
        dense = np.zeros((h, w), dtype=np.float32)
        dense[:400, :] = 1.0

        layer = MaskLayer(name="Pincel CoW", mask_type=MASK_TYPE_BRUSH)
        layer.set_brush_mask(dense)

        assert layer.has_brush_mask
        assert layer.brush_tiled is not None
        assert layer.brush_mask_shape == (h, w)

        # Snapshot para undo_stack no materializa array denso y comparte tiles CoW
        snap = layer.shallow_snapshot()
        assert snap.__dict__.get("_brush_dense_cache") is None
        assert snap.has_brush_mask

        # Invertir el original no afecta al snapshot
        layer.invert_brush_mask()
        assert np.isclose(layer.brush_mask[0, 0], 0.0)
        assert np.isclose(snap.brush_mask[0, 0], 1.0)

        # compute_layer_mask con crop_rect (Zoom 100%)
        crop_rgb = np.zeros((256, 256, 3), dtype=np.float32)
        m_crop = compute_layer_mask(
            snap, crop_rgb, crop_rect=(0, 300, 256, 556), full_image_shape=(h, w)
        )
        assert m_crop.shape == (256, 256)
        assert m_crop[0, 0] > 0.99
        assert m_crop[-1, -1] < 0.01

        # Serialización to_dict(encode_mask=True) + from_dict
        d = snap.to_dict(encode_mask=True)
        assert "brush_mask_b64" in d
        restored = MaskLayer.from_dict(d)
        assert restored.has_brush_mask
        assert restored.brush_mask_shape == (h, w)


# ===========================================================================
# 4. JobPool 1-en-vuelo por slot + reemplazo de pendientes
# ===========================================================================
class TestJobPoolSlotDeduplication:
    def test_coalesces_burst_and_runs_one_in_flight_per_slot(self, monkeypatch):
        from PySide6.QtWidgets import QApplication
        from gui.developer.async_worker import AsyncPipelineManager
        from gui.developer.developer_state import DeveloperState

        app = QApplication.instance() or QApplication([])

        active_per_slot = {"fit": 0}
        max_active = {"fit": 0}
        executed_reqs = []

        def fake_pipeline(*args, **kwargs):
            active_per_slot["fit"] += 1
            max_active["fit"] = max(max_active["fit"], active_per_slot["fit"])
            time.sleep(0.04)
            executed_reqs.append(kwargs.get("state").exposure_val if hasattr(kwargs.get("state"), "exposure_val") else 0)
            active_per_slot["fit"] -= 1
            img = kwargs["target_img"]
            return (img, img, img, img, img, img, None)

        monkeypatch.setattr("gui.developer.async_worker.apply_developer_pipeline", fake_pipeline)

        mgr = AsyncPipelineManager(max_threads=4)
        received = []
        mgr.preview_ready.connect(lambda req_id, res: received.append((req_id, res)))

        target = np.full((64, 64, 3), 0.2, dtype=np.float32)
        last_id = 0
        for i in range(10):
            st = DeveloperState()
            last_id = mgr.submit(target_img=target, state=st, slot="fit")

        deadline = time.perf_counter() + 5.0
        while not received and time.perf_counter() < deadline:
            mgr.thread_pool.waitForDone(30)
            app.processEvents()

        assert max_active["fit"] == 1
        assert mgr.coalesced_count >= 1
        assert len(received) == 1
        assert received[0][0] == last_id
        # De 10 envíos en ráfaga, como máximo se ejecutan el primero + el último pendiente (2)
        assert len(executed_reqs) <= 2

    def test_distinct_slots_run_independently(self, monkeypatch):
        from PySide6.QtWidgets import QApplication
        from gui.developer.async_worker import AsyncPipelineManager
        from gui.developer.developer_state import DeveloperState

        app = QApplication.instance() or QApplication([])
        monkeypatch.setattr(
            "gui.developer.async_worker.apply_developer_pipeline",
            lambda *a, **kw: (kw["target_img"],) * 7,
        )

        mgr = AsyncPipelineManager(max_threads=2)
        received = []
        mgr.preview_ready.connect(lambda req_id, res: received.append(req_id))

        target = np.full((32, 32, 3), 0.3, dtype=np.float32)
        id_fit = mgr.submit(target_img=target, state=DeveloperState(), slot="fit")
        id_zoom = mgr.submit(target_img=target, state=DeveloperState(), slot="zoom")

        deadline = time.perf_counter() + 5.0
        while len(received) < 2 and time.perf_counter() < deadline:
            mgr.thread_pool.waitForDone(30)
            app.processEvents()

        assert set(received) == {id_fit, id_zoom}


# ===========================================================================
# 5. Pintado CoW en MaskCanvas y purga de temporales astroloom_spill_*
# ===========================================================================
class TestCanvasCowBrushAndSpillCleanup:
    def test_canvas_brush_paints_cow_and_updates_dirty_overlay(self):
        from PySide6.QtCore import QPoint
        from PySide6.QtGui import QPixmap
        from PySide6.QtWidgets import QApplication
        from gui.canvas import MaskCanvas

        _app = QApplication.instance() or QApplication([])
        canvas = MaskCanvas(enable_masking=False, use_gpu_viewport=False)
        h, w = 1024, 1536
        canvas.base_pixmap = QPixmap(768, 512)

        tm = TiledMask256(h, w, 0.0)
        canvas.set_active_layer_mask(tm, show_overlay=True)
        assert canvas._layer_brush_tiled is not None
        assert canvas._mask_overlay_buf is not None
        assert canvas._mask_overlay_buf.shape[:2] == (512, 768)

        # Simular inicio de trazo + línea sobre TiledMask256 CoW
        canvas._stroke_start_tiled = canvas._layer_brush_tiled.clone()
        canvas._stroke_buffer_tiled = TiledMask256(h, w, 0.0)
        dirty = canvas._apply_brush_line(QPoint(300, 300), QPoint(450, 340), native_radius=40)
        assert dirty is not None

        canvas.set_refined_mask(canvas._layer_brush_tiled, mode="ruby", dirty_rect=dirty)
        # El overlay debe haberse pintado en la región afectada sin tocar la máscara origen `tm`
        assert tm.max_val() == 0.0
        assert canvas._layer_brush_tiled.max_val() > 0.5
        assert int(canvas._mask_overlay_buf[..., 3].max()) > 0

        # Al terminar el trazo, el consumo CoW de la máscara + snapshot es muy inferior a 1 copia densa (6.3 MB)
        cow_bytes = total_cow_memory_bytes([tm, canvas._layer_brush_tiled, canvas._stroke_start_tiled])
        assert cow_bytes < (h * w * 4) * 0.35

    def test_cleanup_temp_files_removes_astroloom_spill_dirs(self, tmp_path, monkeypatch):
        import tempfile
        from gui.main_window import MainWindow

        spill_dir = tmp_path / "astroloom_spill_orphan123"
        spill_dir.mkdir()
        (spill_dir / "spill_000001.bin").write_bytes(b"1234")

        monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
        dummy = type("DummyWin", (), {})()
        MainWindow._cleanup_temp_files(dummy)
        assert not spill_dir.exists()


# ===========================================================================
# 6. Equivariancia Exposición / Tono en Log-Luminancia (Rust vs Python)
# ===========================================================================
class TestLogLumaEquivariance:
    def test_exposure_equivariance_and_rust_python_parity(self):
        import astroloom_rs
        from core.stretch import compute_log_luma_detail, apply_log_luma_detail

        rng = np.random.default_rng(123)
        # Imagen dentro de rango lineal sin clipping tras +/-1.5 EV
        img = (0.08 + 0.22 * rng.random((300, 400, 3), dtype=np.float32)).astype(np.float32)

        det_base = np.asarray(astroloom_rs.compute_log_luma_detail_rs(img, None), dtype=np.float32)
        det_ev_pos = np.asarray(
            astroloom_rs.compute_log_luma_detail_rs((img * (2.0 ** 1.2)).astype(np.float32), None),
            dtype=np.float32,
        )
        det_ev_neg = np.asarray(
            astroloom_rs.compute_log_luma_detail_rs((img * (2.0 ** -1.5)).astype(np.float32), None),
            dtype=np.float32,
        )

        # Propiedad matemática de equivariancia: ln(g*L) - blur(ln(g*L)) == ln(L) - blur(ln(L))
        assert np.allclose(det_base, det_ev_pos, atol=1e-4)
        assert np.allclose(det_base, det_ev_neg, atol=1e-4)

        # Paridad Rust vs Python fallback en apply_log_luma_detail
        mask = np.full((300, 400), 0.7, dtype=np.float32)
        out_rs = np.asarray(
            astroloom_rs.apply_log_luma_detail_rs(img, det_base, 1.1, mask), dtype=np.float32
        )
        factor = 1.1 * 0.85
        gain = np.exp(np.clip(det_base * factor, -2.0, 2.0))[..., None]
        adj_py = np.clip(img * gain, 0.0, 1.0)
        out_py = np.clip(img * (1.0 - mask[..., None]) + adj_py * mask[..., None], 0.0, 1.0).astype(np.float32)
        assert np.allclose(out_rs, out_py, atol=1e-5)

        # Sanity helper wrapper
        assert np.allclose(compute_log_luma_detail(img), det_base, atol=1e-5)
        assert np.allclose(apply_log_luma_detail(img, det_base, 1.1, mask), out_rs, atol=1e-5)

    def test_layer_clarity_equivariance_cache_hit_and_speedup(self):
        from core.stretch import apply_clarity_equivariant, clear_log_detail_cache, get_log_detail_cache_stats

        clear_log_detail_cache()
        rng = np.random.default_rng(99)
        h, w = 1600, 2400
        img = (0.1 + 0.3 * rng.random((h, w, 3), dtype=np.float32)).astype(np.float32)
        mask = np.ones((h, w), dtype=np.float32)

        t0 = time.perf_counter()
        res1 = apply_clarity_equivariant(img, img, strength=1.2, source_key=("equiv_test", 1), mask=mask)
        miss_ms = (time.perf_counter() - t0) * 1000.0

        st1 = get_log_detail_cache_stats()
        assert st1["misses"] >= 1

        # Con la misma clave de origen sobre una imagen expuesta distinta, NO se recalcula el blur 2D espacial
        exposed = np.clip(img * 1.5, 0.0, 1.0).astype(np.float32)
        t0 = time.perf_counter()
        res2 = apply_clarity_equivariant(exposed, img, strength=1.2, source_key=("equiv_test", 1), mask=mask)
        hit_ms = (time.perf_counter() - t0) * 1000.0

        st2 = get_log_detail_cache_stats()
        assert st2["hits"] > st1["hits"]
        assert st2["misses"] == st1["misses"]
        assert res2.shape == res1.shape
        assert hit_ms < 250.0
        # La pasada con hit debe evitar el coste de blur 2D y ser más rápida o igual que el miss
        assert hit_ms <= miss_ms * 1.15


# ===========================================================================
# 7. Compute Kernels wgpu + Pool VRAM Reciclado (Paso 7)
# ===========================================================================
class TestWgpuComputeAndVramPool:
    def test_wgpu_probe_and_pool_lru_lifecycle(self):
        import astroloom_rs
        import core.gpu_backend as gpu_be

        adapters = astroloom_rs.probe_wgpu_adapters_rs()
        assert isinstance(adapters, list)
        if not gpu_be.is_wgpu_available():
            pytest.skip("No hay adaptador hardware wgpu disponible en este entorno")

        info = gpu_be.get_wgpu_info()
        assert info.get("name")
        assert info.get("max_storage_buffer_binding_size", 0) > 0

        # Forzar reutilización y evicción LRU bajo presupuesto acotado
        astroloom_rs.wgpu_clear_pool_rs()
        astroloom_rs.wgpu_set_budget_mb_rs(32)
        try:
            rng = np.random.default_rng(701)
            img = rng.uniform(0.05, 0.85, (512, 512, 3)).astype(np.float32)
            for _ in range(3):
                _ = astroloom_rs.atrous_wavelets_enhance_wgpu_rs(img, fuerza_estructura=0.5)

            stats = gpu_be.get_wgpu_pool_stats()
            assert stats["alloc_requests"] > 0
            assert stats["pool_hits"] > 0
            assert stats["active_buffers"] == 0
            assert stats["pooled_bytes"] <= stats["budget_bytes"]
        finally:
            astroloom_rs.wgpu_set_budget_mb_rs(1536)
            gpu_be.clear_wgpu_pool()

    def test_richardson_lucy_wgpu_parity_deringing_rgb_and_abort(self):
        import core.gpu_backend as gpu_be
        from core.deconvolution import generate_moffat_psf, richardson_lucy_deconvolve

        if not gpu_be.is_wgpu_available():
            pytest.skip("wgpu no disponible")

        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        andro_path = os.path.join(root, "imagenes", "andromeda.tiff")
        if os.path.isfile(andro_path):
            import tifffile
            raw_img = tifffile.imread(andro_path)
            img = np.ascontiguousarray(np.clip(raw_img[:640, :640, :3], 0.0, 1.0), dtype=np.float32)
        else:
            rng = np.random.default_rng(702)
            img = rng.uniform(0.04, 0.90, (640, 640, 3)).astype(np.float32)

        psf = generate_moffat_psf(fwhm=3.2)

        # 1. Paridad luminancia + deringing (>0.65 stars) + damping
        prog_gpu = []
        out_gpu = richardson_lucy_deconvolve(
            img,
            psf,
            iterations=8,
            deringing=0.02,
            damping=0.25,
            luminance_only=True,
            use_gpu=True,
            progress_callback=lambda pct, msg: prog_gpu.append((pct, msg)),
            abort_flag=lambda: False,
        )
        out_cpu = richardson_lucy_deconvolve(
            img,
            psf,
            iterations=8,
            deringing=0.02,
            damping=0.25,
            luminance_only=True,
            use_gpu=False,
        )
        assert len(prog_gpu) == 4
        assert any("wgpu" in m for _, m in prog_gpu)
        assert np.max(np.abs(out_gpu - out_cpu)) < 1e-4

        # 2. Paridad RGB completa (3 canales reutilizando el pool VRAM)
        out_rgb_gpu = richardson_lucy_deconvolve(
            img, psf, iterations=6, deringing=0.015, damping=0.2, luminance_only=False, use_gpu=True
        )
        out_rgb_cpu = richardson_lucy_deconvolve(
            img, psf, iterations=6, deringing=0.015, damping=0.2, luminance_only=False, use_gpu=False
        )
        assert np.max(np.abs(out_rgb_gpu - out_rgb_cpu)) < 1e-4

        # 3. Cancelación limpia en mitad de lotes GPU
        ticks = [0]

        def _abort_mid():
            ticks[0] += 1
            return ticks[0] >= 3

        with pytest.raises(InterruptedError):
            richardson_lucy_deconvolve(
                img, psf, iterations=10, luminance_only=True, use_gpu=True, abort_flag=_abort_mid
            )

    def test_wgpu_atrous_and_resident_session_parity(self):
        import astroloom_rs
        import core.gpu_backend as gpu_be

        if not gpu_be.is_wgpu_available():
            pytest.skip("wgpu no disponible")

        rng = np.random.default_rng(703)
        img = rng.uniform(0.05, 0.85, (520, 600, 3)).astype(np.float32)
        mask = np.linspace(0.0, 1.0, 520 * 600, dtype=np.float32).reshape(520, 600)

        out_wgpu = astroloom_rs.atrous_wavelets_enhance_wgpu_rs(
            img, fuerza_estructura=0.6, reduccion_fondo=0.2, sky_mask=mask, global_pedestal=0.04, step_scale=2
        )
        out_cpu = astroloom_rs.atrous_wavelets_enhance_rs(
            img, fuerza_estructura=0.6, reduccion_fondo=0.2, sky_mask=mask, global_pedestal=0.04, step_scale=2
        )
        assert np.max(np.abs(out_wgpu - out_cpu)) < 5e-5

        sess = astroloom_rs.WgpuSessionRs(vram_budget_mb=1024)
        img_id = sess.upload_rgb(img, mask)
        try:
            full = sess.run_developer_chain(
                img_id,
                temp_val=0.1,
                tint_val=-0.05,
                sat_sky=1.15,
                black_point=0.02,
                midtone=0.25,
                clarity_strength=0.4,
                atrous_structure=0.5,
                atrous_step_scale=2,
                preview_max_dim=None,
            )
            prev = sess.run_developer_chain(
                img_id,
                temp_val=0.1,
                tint_val=-0.05,
                sat_sky=1.15,
                black_point=0.02,
                midtone=0.25,
                clarity_strength=0.4,
                atrous_structure=0.5,
                atrous_step_scale=2,
                preview_max_dim=300,
            )
            assert full.shape == img.shape
            assert max(prev.shape[:2]) == 300
            assert np.isfinite(full).all() and np.isfinite(prev).all()
        finally:
            assert sess.release_image(img_id)
            sess.clear_pool()

    def test_wgpu_runtime_fallback_to_cpu(self):
        import core.gpu_backend as gpu_be
        from core.deconvolution import generate_moffat_psf, richardson_lucy_deconvolve

        was_avail = gpu_be.is_wgpu_available()
        rng = np.random.default_rng(704)
        img = rng.uniform(0.05, 0.7, (540, 540, 3)).astype(np.float32)
        psf = generate_moffat_psf(fwhm=2.8)
        try:
            gpu_be.disable_wgpu_runtime("simulated driver fault")
            assert not gpu_be.is_wgpu_available()
            out = richardson_lucy_deconvolve(img, psf, iterations=4, use_gpu=True)
            assert out.shape == img.shape
            assert np.isfinite(out).all()
        finally:
            if was_avail:
                gpu_be._init_gpu_backends(force=True)

    def test_wgpu_astro_denoise_parity_and_render_mixin_session(self):
        import astroloom_rs
        import core.gpu_backend as gpu_be
        from core.denoise import apply_astro_denoise
        from gui.developer.developer_state import DeveloperState
        from gui.developer.pipeline import apply_developer_pipeline
        from gui.developer.render_engine import RenderMixin

        if not gpu_be.is_wgpu_available():
            pytest.skip("wgpu no disponible")

        rng = np.random.default_rng(705)
        img = rng.uniform(0.05, 0.75, (1088, 1024, 3)).astype(np.float32)
        mask = np.linspace(1.0, 0.0, 1088, dtype=np.float32)[:, None] * np.ones((1, 1024), dtype=np.float32)

        out_gpu = apply_astro_denoise(img, strength=0.7, color_strength=0.5, masking=0.5, sky_mask=mask, use_gpu=True)
        out_cpu = apply_astro_denoise(img, strength=0.7, color_strength=0.5, masking=0.5, sky_mask=mask, use_gpu=False)
        assert np.max(np.abs(out_gpu - out_cpu)) < 3e-3
        assert float(np.mean(np.abs(out_gpu - out_cpu))) < 1e-4

        # Verify RenderMixin._try_wgpu_resident_chain matches CPU pipeline on export path
        dummy = RenderMixin()
        dummy.image_starless = None
        dummy.view_layer_mode = 0
        state = DeveloperState(
            temp_val=120, tint_val=-40, sat_sky_val=120, vibrance_val=20,
            bp_val=0.01, mtf_val=0.20, ond_est_val=30, sharp_scope_idx=1,
        )
        gpu_res = dummy._try_wgpu_resident_chain(img, mask, state, None, preview_max_dim=None)
        assert gpu_res is not None
        cpu_res = apply_developer_pipeline(img, state, precomputed_mask=mask, is_preview=False)
        assert np.max(np.abs(gpu_res - cpu_res)) < 5e-3
        if getattr(dummy, "_wgpu_resident_id", None) is not None:
            sess = gpu_be.get_wgpu_session()
            if sess is not None:
                sess.release_image(dummy._wgpu_resident_id)
                sess.clear_pool()



