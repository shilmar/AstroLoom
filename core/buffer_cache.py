# core/buffer_cache.py
"""
core/buffer_cache.py - Caché LRU de búferes intermedios con presupuesto estricto de RAM
y vuelco comprimido a disco (Spill-to-Disk LZ4).

Almacena los hitos intermedios del pipeline de revelado asociados a una clave determinista
y forma dimensional, permitiendo retener vistas Fit y Zoom 1:1 sin desbordar la RAM.
Cuando la RAM supera su presupuesto, los búferes grandes se comprimen con LZ4 en un
directorio temporal y se restauran bajo demanda en milisegundos (evitando recalcular
etapas costosas como Starless, ABE/RBF o Deconvolución).
"""

from __future__ import annotations

import atexit
import logging
import os
import shutil
import tempfile
import threading
import weakref
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

from core.system_info import get_system_memory

try:
    import imagecodecs
    _HAS_LZ4 = hasattr(imagecodecs, "lz4_encode") and hasattr(imagecodecs, "lz4_decode")
except Exception:
    imagecodecs = None
    _HAS_LZ4 = False

logger = logging.getLogger("AstroLoom.BufferCache")

CacheKey = Tuple[str, Any, Tuple[int, ...]]


@dataclass
class _RamEntry:
    arr: np.ndarray
    nbytes: int
    disk_slot_id: Optional[int] = None  # Si ya existe copia limpia en disco (clean-on-disk)
    allow_spill: bool = True


@dataclass
class _DiskSlot:
    slot_id: int
    path: str
    shape: Tuple[int, ...]
    dtype: np.dtype
    raw_bytes: int
    disk_bytes: int
    compressed: bool


def _cleanup_dir(path: Optional[str]) -> None:
    if path and os.path.isdir(path):
        try:
            shutil.rmtree(path, ignore_errors=True)
        except Exception:
            pass


class PipelineBufferCache:
    """
    Caché LRU acotada por presupuesto de memoria física RAM con vuelco opcional a disco (LZ4).
    Thread-safe y tolerante a fallos de disco (si el disco falla, degrada a evicción estándar).
    """

    def __init__(
        self,
        max_bytes: Optional[int] = None,
        spill_to_disk: bool = True,
        max_disk_bytes: Optional[int] = None,
        min_spill_bytes: int = 48 * 1024 * 1024,
        spill_dir: Optional[str] = None,
    ):
        self._lock = threading.RLock()
        self._cache: OrderedDict[CacheKey, _RamEntry] = OrderedDict()
        self._current_bytes: int = 0

        if max_bytes is not None:
            self._max_bytes = max(1024, int(max_bytes))
        else:
            self._max_bytes = self._calc_default_budget()

        disable_spill_env = os.environ.get("ASTROLOOM_DISABLE_SPILL", "").strip().lower() in ("1", "true", "yes")
        self._spill_enabled = bool(spill_to_disk) and (not disable_spill_env)
        self._min_spill_bytes = max(4096, int(min_spill_bytes))
        if max_disk_bytes is not None:
            self._max_disk_bytes = max(0, int(max_disk_bytes))
        else:
            self._max_disk_bytes = min(self._max_bytes, 2 * 1024 * 1024 * 1024)

        self._custom_spill_dir = spill_dir
        self._spill_dir: Optional[str] = None
        self._owns_spill_dir: bool = False
        self._finalizer = None

        # Mapeo key -> _DiskSlot (para entradas actualmente solo en disco)
        # y slot_id -> _DiskSlot (para entradas clean-on-disk tanto en RAM como en disco)
        self._disk_lru: OrderedDict[CacheKey, _DiskSlot] = OrderedDict()
        self._slots_by_id: Dict[int, _DiskSlot] = {}
        self._disk_bytes: int = 0
        self._next_slot_id: int = 1

        # Contadores de observabilidad
        self.spill_writes: int = 0
        self.spill_reads: int = 0
        self.clean_evictions: int = 0

    @staticmethod
    def _calc_default_budget() -> int:
        """Calcula el presupuesto óptimo como el 25% de la RAM disponible (entre 512 MB y 4 GB)."""
        try:
            mem = get_system_memory()
            budget = int(mem.available * 0.25)
            return max(512 * 1024 * 1024, min(4096 * 1024 * 1024, budget))
        except Exception:
            return 1024 * 1024 * 1024

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    @property
    def current_bytes(self) -> int:
        with self._lock:
            return self._current_bytes

    @property
    def disk_bytes(self) -> int:
        with self._lock:
            return self._disk_bytes

    def _ensure_spill_dir(self) -> Optional[str]:
        if not self._spill_enabled or self._max_disk_bytes <= 0:
            return None
        if self._spill_dir and os.path.isdir(self._spill_dir):
            return self._spill_dir
        try:
            if self._custom_spill_dir:
                os.makedirs(self._custom_spill_dir, exist_ok=True)
                self._spill_dir = self._custom_spill_dir
                self._owns_spill_dir = False
            else:
                self._spill_dir = tempfile.mkdtemp(prefix="astroloom_spill_")
                self._owns_spill_dir = True
                self._finalizer = weakref.finalize(self, _cleanup_dir, self._spill_dir)
                atexit.register(_cleanup_dir, self._spill_dir)
            return self._spill_dir
        except Exception as exc:
            logger.debug(f"[SpillCache] No se pudo crear directorio temporal: {exc}")
            self._spill_enabled = False
            return None

    def _delete_disk_slot(self, slot_id: Optional[int]) -> None:
        if slot_id is None:
            return
        slot = self._slots_by_id.pop(slot_id, None)
        if slot is None:
            return
        self._disk_bytes = max(0, self._disk_bytes - slot.disk_bytes)
        try:
            if os.path.isfile(slot.path):
                os.remove(slot.path)
        except Exception:
            pass

    def _evict_disk_to_budget(self, incoming_bytes: int = 0) -> None:
        while (self._disk_bytes + incoming_bytes) > self._max_disk_bytes and self._disk_lru:
            _, old_slot = self._disk_lru.popitem(last=False)
            self._delete_disk_slot(old_slot.slot_id)

    def _spill_entry(self, cache_key: CacheKey, entry: _RamEntry) -> None:
        # Clean-on-disk: si ya tenía copia válida en disco, volver a desalojarlo de RAM cuesta 0 I/O
        if entry.disk_slot_id is not None and entry.disk_slot_id in self._slots_by_id:
            slot = self._slots_by_id[entry.disk_slot_id]
            self._disk_lru[cache_key] = slot
            self._disk_lru.move_to_end(cache_key)
            self.clean_evictions += 1
            return

        if not self._spill_enabled or not entry.allow_spill or entry.nbytes < self._min_spill_bytes:
            return

        sdir = self._ensure_spill_dir()
        if sdir is None:
            return

        try:
            arr_c = np.ascontiguousarray(entry.arr)
            raw_mv = memoryview(arr_c).cast("B")
            compressed = False
            if _HAS_LZ4:
                payload = imagecodecs.lz4_encode(raw_mv, level=1)
                compressed = True
            else:
                payload = bytes(raw_mv)

            payload_len = len(payload)
            if payload_len > self._max_disk_bytes:
                return

            self._evict_disk_to_budget(payload_len)

            slot_id = self._next_slot_id
            self._next_slot_id += 1
            fpath = os.path.join(sdir, f"spill_{slot_id:06d}.bin")
            with open(fpath, "wb") as f:
                f.write(payload)

            slot = _DiskSlot(
                slot_id=slot_id,
                path=fpath,
                shape=arr_c.shape,
                dtype=arr_c.dtype,
                raw_bytes=arr_c.nbytes,
                disk_bytes=payload_len,
                compressed=compressed,
            )
            self._slots_by_id[slot_id] = slot
            self._disk_lru[cache_key] = slot
            self._disk_bytes += payload_len
            self.spill_writes += 1
        except Exception as exc:
            logger.debug(f"[SpillCache] Error volcando búfer a disco (se degrada a evicción): {exc}")

    def _evict_ram_for(self, incoming_bytes: int) -> None:
        while (self._current_bytes + incoming_bytes) > self._max_bytes and self._cache:
            ev_key, ev_entry = self._cache.popitem(last=False)
            self._current_bytes = max(0, self._current_bytes - ev_entry.nbytes)
            self._spill_entry(ev_key, ev_entry)

    def get(self, stage: str, key: Any, shape: Tuple[int, ...]) -> Optional[np.ndarray]:
        """
        Recupera un búfer intermedio de la caché (RAM o restaurado desde spill en disco).
        Si existe y coincide en dimensiones, lo marca como recientemente usado y lo devuelve.
        """
        if key is None:
            return None
        cache_key: CacheKey = (stage, key, shape)
        with self._lock:
            entry = self._cache.get(cache_key)
            if entry is not None:
                self._cache.move_to_end(cache_key)
                return entry.arr

            slot = self._disk_lru.pop(cache_key, None)
            if slot is None:
                return None

            # Restaurar desde disco sin bloquear otras lecturas más de lo necesario
            try:
                with open(slot.path, "rb") as f:
                    payload = f.read()
                if slot.compressed and _HAS_LZ4:
                    raw = bytearray(slot.raw_bytes)
                    imagecodecs.lz4_decode(payload, out=raw)
                    arr = np.frombuffer(raw, dtype=slot.dtype).reshape(slot.shape)
                else:
                    arr = np.frombuffer(bytearray(payload), dtype=slot.dtype).reshape(slot.shape)

                self.spill_reads += 1
                item_bytes = arr.nbytes
                if item_bytes <= self._max_bytes:
                    self._evict_ram_for(item_bytes)
                    # Mantiene disk_slot_id -> si vuelve a salir de RAM sin cambiar, es clean eviction!
                    self._cache[cache_key] = _RamEntry(arr=arr, nbytes=item_bytes, disk_slot_id=slot.slot_id)
                    self._current_bytes += item_bytes
                else:
                    self._delete_disk_slot(slot.slot_id)
                return arr
            except Exception as exc:
                logger.debug(f"[SpillCache] Error restaurando desde disco {slot.path}: {exc}")
                self._delete_disk_slot(slot.slot_id)
                return None

    def put(
        self,
        stage: str,
        key: Any,
        shape: Tuple[int, ...],
        img: Optional[np.ndarray],
        *,
        allow_spill: bool = True,
        replace_stage: bool = False,
    ) -> None:
        """
        Almacena un búfer en la caché, volcando a disco o desalojando elementos antiguos
        si excede el presupuesto de RAM.

        allow_spill=False evita escribir búferes transitorios/preview en disco al desalojarlos.
        replace_stage=True sustituye entradas previas de la misma etapa (ideal para *_draft).
        """
        if img is None or key is None:
            return

        cache_key: CacheKey = (stage, key, shape)
        item_bytes = int(img.nbytes)

        with self._lock:
            if item_bytes > self._max_bytes:
                return

            if replace_stage:
                stale_ram = [k for k in self._cache.keys() if k[0] == stage and k != cache_key]
                for sk in stale_ram:
                    ent = self._cache.pop(sk, None)
                    if ent is not None:
                        self._current_bytes = max(0, self._current_bytes - ent.nbytes)
                        self._delete_disk_slot(ent.disk_slot_id)
                stale_disk = [k for k in self._disk_lru.keys() if k[0] == stage and k != cache_key]
                for sk in stale_disk:
                    slot = self._disk_lru.pop(sk, None)
                    if slot is not None:
                        self._delete_disk_slot(slot.slot_id)

            # Si ya existía en RAM o en disco, invalidar versión anterior (clean slot ya no es válido)
            old_ram = self._cache.pop(cache_key, None)
            if old_ram is not None:
                self._current_bytes = max(0, self._current_bytes - old_ram.nbytes)
                self._delete_disk_slot(old_ram.disk_slot_id)

            old_disk = self._disk_lru.pop(cache_key, None)
            if old_disk is not None:
                self._delete_disk_slot(old_disk.slot_id)

            self._evict_ram_for(item_bytes)
            self._cache[cache_key] = _RamEntry(
                arr=img, nbytes=item_bytes, disk_slot_id=None, allow_spill=bool(allow_spill)
            )
            self._current_bytes += item_bytes

    def clear(self) -> None:
        """Vacía completamente la caché en RAM y elimina los archivos de spill en disco."""
        from core.interaction_clock import drop_async
        with self._lock:
            old_cache = self._cache
            self._cache = OrderedDict()
            self._current_bytes = 0
            self._disk_lru.clear()
            for slot in list(self._slots_by_id.values()):
                try:
                    if os.path.isfile(slot.path):
                        os.remove(slot.path)
                except Exception:
                    pass
            self._slots_by_id.clear()
            self._disk_bytes = 0
        if old_cache:
            drop_async(old_cache)

    def trim_ram(self, target_bytes: int) -> int:
        """Libera al menos target_bytes de RAM volcando a disco (si aplica) o desalojando entradas LRU."""
        if target_bytes <= 0:
            return 0
        from core.interaction_clock import drop_async
        freed = 0
        evicted_arrays = []
        with self._lock:
            while freed < target_bytes and self._cache:
                ev_key, ev_entry = self._cache.popitem(last=False)
                self._current_bytes = max(0, self._current_bytes - ev_entry.nbytes)
                freed += ev_entry.nbytes
                self._spill_entry(ev_key, ev_entry)
                evicted_arrays.append(ev_entry.arr)
        if evicted_arrays:
            drop_async(evicted_arrays)
        return freed

    def close(self) -> None:
        """Libera RAM y elimina el directorio temporal de spill."""
        with self._lock:
            self.clear()
            if self._owns_spill_dir and self._spill_dir:
                _cleanup_dir(self._spill_dir)
                self._spill_dir = None

    def __len__(self) -> int:
        with self._lock:
            return len(self._cache) + len(self._disk_lru)


@dataclass(frozen=True)
class SpillToken:
    """Marcador ligero que sustituye a un np.ndarray volcado a disco con LZ4."""
    slot_id: int
    shape: Tuple[int, ...]
    dtype: np.dtype
    nbytes: int


class SpillArrayStore:
    """Almacén LZ4 temporal para volcar snapshots pesados (p. ej. undo_stack) fuera de RAM."""

    def __init__(
        self,
        max_disk_bytes: int = 4 * 1024 * 1024 * 1024,
        spill_dir: Optional[str] = None,
    ):
        self._lock = threading.RLock()
        disable_env = os.environ.get("ASTROLOOM_DISABLE_SPILL", "").strip().lower() in ("1", "true", "yes")
        self._enabled = not disable_env
        self._max_disk_bytes = max(0, int(max_disk_bytes))
        self._custom_spill_dir = spill_dir
        self._spill_dir: Optional[str] = None
        self._owns_spill_dir = False
        self._finalizer = None
        self._slots: Dict[int, _DiskSlot] = {}
        self._disk_bytes = 0
        self._next_slot_id = 1
        self.spill_writes = 0
        self.spill_reads = 0

    @property
    def disk_bytes(self) -> int:
        with self._lock:
            return self._disk_bytes

    def _ensure_dir(self) -> Optional[str]:
        if not self._enabled or self._max_disk_bytes <= 0:
            return None
        if self._spill_dir and os.path.isdir(self._spill_dir):
            return self._spill_dir
        try:
            if self._custom_spill_dir:
                os.makedirs(self._custom_spill_dir, exist_ok=True)
                self._spill_dir = self._custom_spill_dir
                self._owns_spill_dir = False
            else:
                self._spill_dir = tempfile.mkdtemp(prefix="astroloom_undo_spill_")
                self._owns_spill_dir = True
                self._finalizer = weakref.finalize(self, _cleanup_dir, self._spill_dir)
                atexit.register(_cleanup_dir, self._spill_dir)
            return self._spill_dir
        except Exception as exc:
            logger.debug(f"[SpillArrayStore] No se pudo crear directorio temporal: {exc}")
            self._enabled = False
            return None

    def _remove_slot_locked(self, slot_id: int) -> None:
        slot = self._slots.pop(slot_id, None)
        if slot is None:
            return
        self._disk_bytes = max(0, self._disk_bytes - slot.disk_bytes)
        try:
            if os.path.isfile(slot.path):
                os.remove(slot.path)
        except Exception:
            pass

    def spill(self, arr: np.ndarray) -> Optional[SpillToken]:
        """Comprime y escribe arr a disco devolviendo un SpillToken, o None si no cabe/falla."""
        if not isinstance(arr, np.ndarray) or arr.nbytes <= 0:
            return None
        with self._lock:
            sdir = self._ensure_dir()
            if sdir is None:
                return None
            try:
                arr_c = np.ascontiguousarray(arr)
                raw_mv = memoryview(arr_c).cast("B")
                if _HAS_LZ4:
                    payload = imagecodecs.lz4_encode(raw_mv, level=1)
                    compressed = True
                else:
                    payload = bytes(raw_mv)
                    compressed = False

                payload_len = len(payload)
                if self._disk_bytes + payload_len > self._max_disk_bytes:
                    return None

                slot_id = self._next_slot_id
                self._next_slot_id += 1
                fpath = os.path.join(sdir, f"undo_{slot_id:06d}.bin")
                with open(fpath, "wb") as f:
                    f.write(payload)

                self._slots[slot_id] = _DiskSlot(
                    slot_id=slot_id,
                    path=fpath,
                    shape=arr_c.shape,
                    dtype=arr_c.dtype,
                    raw_bytes=int(arr_c.nbytes),
                    disk_bytes=payload_len,
                    compressed=compressed,
                )
                self._disk_bytes += payload_len
                self.spill_writes += 1
                return SpillToken(slot_id=slot_id, shape=arr_c.shape, dtype=arr_c.dtype, nbytes=int(arr_c.nbytes))
            except Exception as exc:
                logger.debug(f"[SpillArrayStore] Error volcando array a disco: {exc}")
                return None

    def restore(self, token: SpillToken, *, delete: bool = True) -> Optional[np.ndarray]:
        """Restaura un array desde su SpillToken."""
        with self._lock:
            slot = self._slots.get(token.slot_id)
            if slot is None:
                return None
            try:
                with open(slot.path, "rb") as f:
                    payload = f.read()
                if slot.compressed and _HAS_LZ4:
                    raw = bytearray(slot.raw_bytes)
                    imagecodecs.lz4_decode(payload, out=raw)
                    arr = np.frombuffer(raw, dtype=slot.dtype).reshape(slot.shape)
                else:
                    arr = np.frombuffer(bytearray(payload), dtype=slot.dtype).reshape(slot.shape)
                self.spill_reads += 1
                if delete:
                    self._remove_slot_locked(token.slot_id)
                return arr
            except Exception as exc:
                logger.debug(f"[SpillArrayStore] Error restaurando slot {token.slot_id}: {exc}")
                self._remove_slot_locked(token.slot_id)
                return None

    def discard(self, token: SpillToken) -> None:
        with self._lock:
            self._remove_slot_locked(token.slot_id)

    def retain_only(self, live_slot_ids: set[int]) -> int:
        """Elimina del disco cualquier slot huérfano que ya no esté referenciado."""
        removed = 0
        with self._lock:
            orphans = [sid for sid in self._slots.keys() if sid not in live_slot_ids]
            for sid in orphans:
                self._remove_slot_locked(sid)
                removed += 1
        return removed

    def clear(self) -> None:
        with self._lock:
            for sid in list(self._slots.keys()):
                self._remove_slot_locked(sid)

    def close(self) -> None:
        with self._lock:
            self.clear()
            if self._owns_spill_dir and self._spill_dir:
                _cleanup_dir(self._spill_dir)
                self._spill_dir = None

    def __len__(self) -> int:
        with self._lock:
            return len(self._slots)
