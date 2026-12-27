# core/memory_coordinator.py
"""
core/memory_coordinator.py - Coordinador central ligero de presión RAM/VRAM.

Permite registrar callbacks `trim(bytes_needed) -> bytes_freed` con prioridad
para liberar cachés secundarias de forma ordenada (tiles 1:1 -> buffer_cache ->
undo_stack LZ4 spill -> sesiones ONNX / VRAM) antes de caer en swapping u OOM.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

from core.system_info import get_system_memory

logger = logging.getLogger("AstroLoom.MemoryCoordinator")

TrimCallback = Callable[[int], int]


@dataclass
class _Participant:
    name: str
    trim_cb: TrimCallback
    priority: int
    domain: str  # "ram", "vram" or "both"


class MemoryCoordinator:
    """Arbitra evicciones cruzadas de RAM/VRAM entre subsistemas independientes."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._participants: Dict[str, _Participant] = {}

    def register(
        self,
        name: str,
        trim_cb: TrimCallback,
        *,
        priority: int = 50,
        domain: str = "ram",
    ) -> None:
        if domain not in ("ram", "vram", "both"):
            raise ValueError(f"Dominio inválido: {domain}")
        with self._lock:
            self._participants[name] = _Participant(
                name=name,
                trim_cb=trim_cb,
                priority=int(priority),
                domain=domain,
            )

    def unregister(self, name: str) -> None:
        with self._lock:
            self._participants.pop(name, None)

    def registered_names(self) -> List[str]:
        with self._lock:
            return [p.name for p in sorted(self._participants.values(), key=lambda x: (x.priority, x.name))]

    def trim(self, bytes_needed: int, *, domain: str = "ram") -> int:
        """Solicita liberar `bytes_needed` en orden de prioridad ascendente."""
        target = int(bytes_needed)
        if target <= 0:
            return 0
        with self._lock:
            ordered = [
                p
                for p in sorted(self._participants.values(), key=lambda x: (x.priority, x.name))
                if domain == "both" or p.domain == "both" or p.domain == domain
            ]
        freed_total = 0
        for part in ordered:
            remaining = target - freed_total
            if remaining <= 0:
                break
            try:
                freed = int(part.trim_cb(remaining) or 0)
                if freed > 0:
                    freed_total += freed
            except Exception as exc:
                logger.debug(f"[MemoryCoordinator] Error en trim({part.name}): {exc}")
        return freed_total

    def ensure_headroom(
        self,
        required_bytes: int,
        *,
        min_free_ratio: float = 0.12,
        min_free_bytes: int = 256 * 1024 * 1024,
        domain: str = "ram",
    ) -> int:
        """
        Comprueba la RAM disponible del sistema y, si reservar `required_bytes` dejaría
        menos margen del umbral de seguridad, recorta cachés registradas por prioridad.
        """
        req = max(0, int(required_bytes))
        try:
            mem = get_system_memory()
            available = int(mem.available)
            total = int(mem.total)
        except Exception:
            return 0

        floor_bytes = max(int(min_free_bytes), int(total * float(min_free_ratio)))
        deficit = (req + floor_bytes) - available
        if deficit <= 0:
            return 0
        freed = self.trim(deficit, domain=domain)
        if freed > 0:
            logger.info(
                f"[MemoryCoordinator] Liberados {freed / (1024 * 1024):.1f} MB "
                f"(déficit={deficit / (1024 * 1024):.1f} MB, dominio={domain})"
            )
        return freed


memory_coordinator = MemoryCoordinator()
