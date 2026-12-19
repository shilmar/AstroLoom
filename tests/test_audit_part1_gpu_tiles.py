# tests/test_audit_part1_gpu_tiles.py
"""
Verificación de la Parte 1 (ítem #10 pendiente):
- Fast-path GPU de teselas 1:1 activo en render_single_tile incluso cuando milestone_cache != None.
- Viewport OpenGL activo en zoom 1:1 cuando el recorte cubre el viewport, y fallback limpio
  a _zoom_background_pixmap únicamente al arrastrar más allá de los bordes de un recorte parcial.
"""
import numpy as np
from PySide6.QtCore import QPoint
from PySide6.QtGui import QPixmap


def test_tile_engine_invokes_wgpu_fast_path_even_with_milestone_cache(monkeypatch):
    """Con milestone_cache activo, una tesela fría con filtros pesados debe intentar la ruta GPU."""
    import gui.developer.tile_engine as te
    from gui.developer.pipeline import DeveloperState

    st = DeveloperState()
    st.clarity_log_val = 40.0

    img = np.full((128, 128, 3), 0.3, dtype=np.float32)
    ctx = te.TileContext(
        full_shape=(128, 128),
        image_32bit=img,
        state=st,
        state_key="state-k",
        current_mask=None,
        pad_margin=16,
        linear_key="lin-k",
        graded_key="grd-k",
        spatial_key="spt-k",
    )

    called = {"count": 0}
    sentinel = np.full((64, 64, 3), 123, dtype=np.uint8)

    def _fake_wgpu(target_img, mask_3d, ox1, oy1, out_h, out_w, ctx):
        called["count"] += 1
        assert (out_h, out_w) == (64, 64)
        return sentinel

    monkeypatch.setattr(te, "_try_render_tile_wgpu", _fake_wgpu)

    cache = te.TileCache()
    tile = te.render_single_tile(ctx, tx=0, ty=0, tile_size=64, milestone_cache=cache)
    assert called["count"] == 1
    assert tile is sentinel


def test_canvas_opengl_stays_active_in_zoom_100_and_falls_back_on_partial_pan(qapp):
    """OpenGL sigue activo en 1:1 en reposo y solo cae a CPU si un pan expone márgenes de un recorte parcial."""
    from gui.canvas.widget import MaskCanvas

    class _DummyGlViewport:
        def __init__(self):
            self._gl_ready = True
            self.after = None

        def set_after_image(self, arr, lut_u8=None):
            self.after = arr

        def set_before_image(self, arr, lut_u8=None):
            pass

        def has_after_texture(self):
            return self.after is not None

        def update(self):
            pass

    canvas = MaskCanvas(use_gpu_viewport=False)
    try:
        canvas.resize(200, 150)
        canvas._viewport_backend = "gpu"
        canvas._viewport = _DummyGlViewport()
        canvas._gpu_base_active = True
        canvas.external_zoom_handler = True
        canvas.is_zoomed = True
        canvas._zoom_background_pixmap = QPixmap(200, 150)

        # Recorte parcial (400x300 dentro de 1200x900) centrado en el viewport (cubre todo 200x150)
        crop_u8 = np.full((300, 400, 3), 120, dtype=np.uint8)
        raw = np.full((300, 400, 3), 0.5, dtype=np.float32)
        canvas.set_external_crop((200, 200, 600, 500), (900, 1200), sensor_center=(400.0, 350.0))
        canvas.load_image(raw, display_stretched=crop_u8)
        canvas._viewport.set_after_image(crop_u8)

        # En reposo 1:1 el target_rect cubre el widget -> OpenGL activo
        assert canvas._needs_zoom_background_fallback() is False
        assert canvas._is_gl_base_drawn() is True

        # Si el usuario arrastra (pan) fuera del recorte cargado exponiendo margen -> fallback temporal a CPU
        canvas._pan_visual_offset = QPoint(180, 0)
        assert canvas._needs_zoom_background_fallback() is True
        assert canvas._is_gl_base_drawn() is False
    finally:
        canvas.close()
        canvas.deleteLater()
        qapp.processEvents()
