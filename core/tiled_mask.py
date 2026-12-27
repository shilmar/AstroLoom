# core/tiled_mask.py
"""
core/tiled_mask.py - Máscaras 2D float32 en tiles 256x256 Copy-on-Write con internado de
tiles uniformes (superficie ráster por bloques).

Delega en `astroloom_rs.TiledMask256Rs` (Rayon + Arc CoW nativo) cuando el motor Rust
está compilado, y ofrece respaldo completo en Python/NumPy (`TiledMask256Py`) cuando no.
"""

from __future__ import annotations

from typing import Any, Iterable, List, Optional, Tuple, Union

import cv2
import numpy as np

try:
    import astroloom_rs
    _HAS_RUST_TILED = hasattr(astroloom_rs, "TiledMask256Rs")
except ImportError:
    astroloom_rs = None
    _HAS_RUST_TILED = False

TILE_SIZE = 256


class TiledMask256Py:
    """Respaldo puro Python/NumPy para TiledMask256Rs con idéntica semántica CoW."""

    def __init__(self, height: int, width: int, default_val: float = 0.0):
        if height <= 0 or width <= 0:
            raise ValueError("height and width must be > 0")
        self.height = int(height)
        self.width = int(width)
        self.ny = (self.height + TILE_SIZE - 1) // TILE_SIZE
        self.nx = (self.width + TILE_SIZE - 1) // TILE_SIZE
        v = float(np.clip(default_val, 0.0, 1.0))
        self.tiles: List[Union[float, np.ndarray]] = [v] * (self.nx * self.ny)

    @classmethod
    def from_dense(cls, arr: np.ndarray, tol: float = 1e-6) -> "TiledMask256Py":
        a = np.ascontiguousarray(arr, dtype=np.float32)
        h, w = a.shape[:2]
        obj = cls(h, w, 0.0)
        for ty in range(obj.ny):
            y0 = ty * TILE_SIZE
            y1 = min(h, y0 + TILE_SIZE)
            for tx in range(obj.nx):
                x0 = tx * TILE_SIZE
                x1 = min(w, x0 + TILE_SIZE)
                sub = a[y0:y1, x0:x1]
                vmin = float(sub.min())
                vmax = float(sub.max())
                if (vmax - vmin) <= tol:
                    obj.tiles[ty * obj.nx + tx] = 0.5 * (vmin + vmax)
                else:
                    t = np.ascontiguousarray(sub, dtype=np.float32)
                    t.setflags(write=False)
                    obj.tiles[ty * obj.nx + tx] = t
        return obj

    @property
    def shape(self) -> Tuple[int, int]:
        return (self.height, self.width)

    def clone_cow(self) -> "TiledMask256Py":
        c = TiledMask256Py.__new__(TiledMask256Py)
        c.height = self.height
        c.width = self.width
        c.nx = self.nx
        c.ny = self.ny
        c.tiles = self.tiles.copy()
        return c

    def to_dense(self) -> np.ndarray:
        out = np.empty((self.height, self.width), dtype=np.float32)
        for ty in range(self.ny):
            y0 = ty * TILE_SIZE
            y1 = min(self.height, y0 + TILE_SIZE)
            for tx in range(self.nx):
                x0 = tx * TILE_SIZE
                x1 = min(self.width, x0 + TILE_SIZE)
                out[y0:y1, x0:x1] = self.tiles[ty * self.nx + tx]
        return out

    def extract_region(
        self, y0: int, x0: int, y1: int, x1: int, out_h: int, out_w: int
    ) -> np.ndarray:
        if out_h <= 0 or out_w <= 0 or y1 <= y0 or x1 <= x0 or y1 > self.height or x1 > self.width:
            raise ValueError("invalid region or output size")
        sub = np.empty((y1 - y0, x1 - x0), dtype=np.float32)
        ty0 = y0 // TILE_SIZE
        ty1 = (y1 - 1) // TILE_SIZE
        tx0 = x0 // TILE_SIZE
        tx1 = (x1 - 1) // TILE_SIZE
        for ty in range(ty0, ty1 + 1):
            gy0 = ty * TILE_SIZE
            sy0 = max(y0, gy0)
            sy1 = min(y1, gy0 + TILE_SIZE, self.height)
            for tx in range(tx0, tx1 + 1):
                gx0 = tx * TILE_SIZE
                sx0 = max(x0, gx0)
                sx1 = min(x1, gx0 + TILE_SIZE, self.width)
                slot = self.tiles[ty * self.nx + tx]
                if isinstance(slot, float):
                    sub[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = slot
                else:
                    sub[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = slot[
                        sy0 - gy0 : sy1 - gy0, sx0 - gx0 : sx1 - gx0
                    ]
        if sub.shape == (out_h, out_w):
            return sub
        return np.ascontiguousarray(
            cv2.resize(sub, (out_w, out_h), interpolation=cv2.INTER_LINEAR), dtype=np.float32
        )

    def invert(self) -> None:
        for i, slot in enumerate(self.tiles):
            if isinstance(slot, float):
                self.tiles[i] = float(np.clip(1.0 - slot, 0.0, 1.0))
            else:
                inv = np.clip(1.0 - slot, 0.0, 1.0).astype(np.float32)
                inv.setflags(write=False)
                self.tiles[i] = inv

    def _tile_mut(self, idx: int, th: int, tw: int) -> np.ndarray:
        slot = self.tiles[idx]
        if isinstance(slot, float):
            return np.full((th, tw), slot, dtype=np.float32)
        return slot.copy()

    def stamp_brush_stroke(
        self,
        p0: Tuple[float, float],
        p1: Tuple[float, float],
        radius: float,
        hardness: float,
        flow: float,
        erase: bool = False,
        stroke_buf: Optional["TiledMask256Py"] = None,
        stroke_orig: Optional["TiledMask256Py"] = None,
    ) -> Optional[Tuple[int, int, int, int]]:
        r = max(1.0, float(radius))
        bx0 = max(0, min(self.width, int(np.floor(min(p0[0], p1[0]) - r))))
        bx1 = max(0, min(self.width, int(np.ceil(max(p0[0], p1[0]) + r + 1.0))))
        by0 = max(0, min(self.height, int(np.floor(min(p0[1], p1[1]) - r))))
        by1 = max(0, min(self.height, int(np.ceil(max(p0[1], p1[1]) + r + 1.0))))
        if bx0 >= bx1 or by0 >= by1:
            return None

        vx = float(p1[0] - p0[0])
        vy = float(p1[1] - p0[1])
        v_sq = vx * vx + vy * vy
        h_val = float(np.clip(hardness, 0.0, 0.999))
        r_sq = r * r
        inv_feather = 1.0 / max(1e-4, 1.0 - h_val)
        f = float(np.clip(flow, 0.01, 1.0))

        ty0 = by0 // TILE_SIZE
        ty1 = (by1 - 1) // TILE_SIZE
        tx0 = bx0 // TILE_SIZE
        tx1 = (bx1 - 1) // TILE_SIZE

        for ty in range(ty0, ty1 + 1):
            y0 = ty * TILE_SIZE
            th = min(TILE_SIZE, self.height - y0)
            ly0 = max(0, by0 - y0)
            ly1 = min(th, by1 - y0)
            yy = np.arange(y0 + ly0, y0 + ly1, dtype=np.float32)[:, None] - p0[1]

            for tx in range(tx0, tx1 + 1):
                x0 = tx * TILE_SIZE
                tw = min(TILE_SIZE, self.width - x0)
                idx = ty * self.nx + tx
                lx0 = max(0, bx0 - x0)
                lx1 = min(tw, bx1 - x0)

                if stroke_buf is None and isinstance(self.tiles[idx], float):
                    cur_v = self.tiles[idx]
                    if (not erase and cur_v >= 1.0 - 1e-6) or (erase and cur_v <= 1e-6):
                        continue

                xx = np.arange(x0 + lx0, x0 + lx1, dtype=np.float32)[None, :] - p0[0]
                if v_sq > 1e-6:
                    t = np.clip((xx * vx + yy * vy) / v_sq, 0.0, 1.0)
                else:
                    t = np.zeros_like(xx)
                dx = xx - t * vx
                dy = yy - t * vy
                dist_sq = dx * dx + dy * dy
                inside = dist_sq <= r_sq
                if not np.any(inside):
                    continue

                dist_norm = np.sqrt(dist_sq) / r
                tf = np.clip((dist_norm - h_val) * inv_feather, 0.0, 1.0)
                weight = np.where(dist_norm <= h_val, 1.0, 1.0 - (3.0 * tf * tf - 2.0 * tf * tf * tf))

                buf = self._tile_mut(idx, th, tw)
                roi = buf[ly0:ly1, lx0:lx1]
                if stroke_buf is not None and stroke_orig is not None:
                    s_buf = stroke_buf._tile_mut(idx, th, tw)
                    s_roi = s_buf[ly0:ly1, lx0:lx1]
                    s_roi[inside] = np.maximum(s_roi[inside], weight[inside])
                    eff = s_roi[inside] * f
                    o_slot = stroke_orig.tiles[idx]
                    if isinstance(o_slot, float):
                        orig_vals = np.full(eff.shape, o_slot, dtype=np.float32)
                    else:
                        orig_vals = o_slot[ly0:ly1, lx0:lx1][inside]
                    if erase:
                        roi[inside] = np.clip(orig_vals - eff, 0.0, 1.0)
                    else:
                        roi[inside] = np.clip(orig_vals + eff * (1.0 - orig_vals), 0.0, 1.0)
                    s_buf.setflags(write=False)
                    stroke_buf.tiles[idx] = s_buf
                else:
                    eff = weight[inside] * f
                    cur_vals = roi[inside]
                    if erase:
                        roi[inside] = np.clip(cur_vals * (1.0 - eff), 0.0, 1.0)
                    else:
                        roi[inside] = np.clip(cur_vals + eff * (1.0 - cur_vals), 0.0, 1.0)

                vmin = float(buf.min())
                vmax = float(buf.max())
                if vmax - vmin <= 1e-6:
                    self.tiles[idx] = 0.5 * (vmin + vmax)
                else:
                    buf.setflags(write=False)
                    self.tiles[idx] = buf

        return (bx0, by0, bx1, by1)

    def apply_blend_inplace(self, dst: np.ndarray, layer: np.ndarray) -> None:
        for ty in range(self.ny):
            y0 = ty * TILE_SIZE
            y1 = min(self.height, y0 + TILE_SIZE)
            for tx in range(self.nx):
                slot = self.tiles[ty * self.nx + tx]
                if isinstance(slot, float) and slot <= 1e-6:
                    continue
                x0 = tx * TILE_SIZE
                x1 = min(self.width, x0 + TILE_SIZE)
                if isinstance(slot, float) and slot >= 1.0 - 1e-6:
                    dst[y0:y1, x0:x1] = layer[y0:y1, x0:x1]
                else:
                    m = slot if isinstance(slot, float) else slot[..., None]
                    dst[y0:y1, x0:x1] = dst[y0:y1, x0:x1] * (1.0 - m) + layer[y0:y1, x0:x1] * m

    def unique_dense_tile_ids_and_bytes(self) -> List[Tuple[int, int]]:
        return [(id(t), t.nbytes) for t in self.tiles if isinstance(t, np.ndarray)]

    def memory_bytes(self) -> int:
        seen = set()
        total = len(self.tiles) * 8
        for tid, nb in self.unique_dense_tile_ids_and_bytes():
            if tid not in seen:
                seen.add(tid)
                total += nb
        return total

    def uniform_tile_count(self) -> int:
        return sum(1 for t in self.tiles if isinstance(t, float))

    def total_tile_count(self) -> int:
        return len(self.tiles)

    def max_val(self) -> float:
        m = 0.0
        for t in self.tiles:
            v = t if isinstance(t, float) else float(t.max())
            if v > m:
                m = v
        return m


class TiledMask256:
    """
    Fachada unificada sobre `TiledMask256Rs` (Rust) o `TiledMask256Py` (respaldo Python).
    """

    def __init__(
        self,
        height: int,
        width: int,
        default_val: float = 0.0,
        *,
        use_rust: bool = True,
        _backend: Optional[Any] = None,
    ):
        if _backend is not None:
            self._impl = _backend
            self.is_rust = _HAS_RUST_TILED and isinstance(_backend, astroloom_rs.TiledMask256Rs)
        elif use_rust and _HAS_RUST_TILED:
            self._impl = astroloom_rs.TiledMask256Rs(int(height), int(width), float(default_val))
            self.is_rust = True
        else:
            self._impl = TiledMask256Py(int(height), int(width), float(default_val))
            self.is_rust = False

    @classmethod
    def from_dense(cls, arr: np.ndarray, tol: float = 1e-6, *, use_rust: bool = True) -> "TiledMask256":
        a = np.ascontiguousarray(arr, dtype=np.float32)
        h, w = a.shape[:2]
        if use_rust and _HAS_RUST_TILED:
            backend = astroloom_rs.TiledMask256Rs.from_dense(a, float(tol))
        else:
            backend = TiledMask256Py.from_dense(a, float(tol))
        return cls(h, w, _backend=backend, use_rust=use_rust)

    @property
    def shape(self) -> Tuple[int, int]:
        return tuple(self._impl.shape)

    def clone(self) -> "TiledMask256":
        h, w = self.shape
        return TiledMask256(h, w, _backend=self._impl.clone_cow(), use_rust=self.is_rust)

    def to_dense(self) -> np.ndarray:
        return np.asarray(self._impl.to_dense(), dtype=np.float32)

    def extract_region(
        self, y0: int, x0: int, y1: int, x1: int, out_h: int, out_w: int
    ) -> np.ndarray:
        return np.asarray(
            self._impl.extract_region(int(y0), int(x0), int(y1), int(x1), int(out_h), int(out_w)),
            dtype=np.float32,
        )

    def invert(self) -> None:
        self._impl.invert()

    def stamp_brush_stroke(
        self,
        p0: Tuple[float, float],
        p1: Tuple[float, float],
        radius: float,
        hardness: float,
        flow: float,
        erase: bool = False,
        stroke_buf: Optional["TiledMask256"] = None,
        stroke_orig: Optional["TiledMask256"] = None,
    ) -> Optional[Tuple[int, int, int, int]]:
        sb = stroke_buf._impl if stroke_buf is not None else None
        so = stroke_orig._impl if stroke_orig is not None else None
        return self._impl.stamp_brush_stroke(
            (float(p0[0]), float(p0[1])),
            (float(p1[0]), float(p1[1])),
            float(radius),
            float(hardness),
            float(flow),
            bool(erase),
            sb,
            so,
        )

    def apply_blend_inplace(self, dst_rgb: np.ndarray, layer_rgb: np.ndarray) -> None:
        dst_c = dst_rgb if dst_rgb.flags["C_CONTIGUOUS"] else np.ascontiguousarray(dst_rgb, dtype=np.float32)
        layer_c = layer_rgb if layer_rgb.flags["C_CONTIGUOUS"] else np.ascontiguousarray(layer_rgb, dtype=np.float32)
        self._impl.apply_blend_inplace(dst_c, layer_c)
        if dst_c is not dst_rgb:
            dst_rgb[...] = dst_c

    def memory_bytes(self) -> int:
        return int(self._impl.memory_bytes())

    def unique_dense_tile_ids_and_bytes(self) -> List[Tuple[int, int]]:
        return list(self._impl.unique_dense_tile_ids_and_bytes())

    def uniform_tile_count(self) -> int:
        return int(self._impl.uniform_tile_count())

    def total_tile_count(self) -> int:
        return int(self._impl.total_tile_count())

    def max_val(self) -> float:
        return float(self._impl.max_val())


def total_cow_memory_bytes(masks: Iterable[TiledMask256]) -> int:
    """Calcula el consumo real de RAM deduplicando tiles Arc/CoW compartidos entre máscaras."""
    seen = set()
    total = 0
    for m in masks:
        total += m.total_tile_count() * 8
        for tid, nb in m.unique_dense_tile_ids_and_bytes():
            if tid not in seen:
                seen.add(tid)
                total += nb
    return total
