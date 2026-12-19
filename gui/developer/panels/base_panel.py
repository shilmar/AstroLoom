"""Contrato base ligero para los paneles paramétricos del Revelador."""
from __future__ import annotations

from typing import Any, Dict, Iterable, Optional
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QWidget


class BaseDeveloperPanel(QWidget):
    """Clase base común para paneles paramétricos del Revelador.

    Define las 4 señales estándar de interacción/estado y el contrato
    `get_state()` / `set_state(state)` / `block_signals(blocked)`.
    """

    parameter_changed = Signal()
    action_committed = Signal()
    interaction_started = Signal()
    interaction_finished = Signal()

    def _managed_widgets(self) -> Iterable[Optional[QWidget]]:
        """Widgets cuyas señales se bloquean durante `set_state()`."""
        return ()

    def block_signals(self, blocked: bool) -> None:
        """Bloquea o desbloquea las señales de todos los controles gestionados."""
        for w in self._managed_widgets():
            if w is not None:
                w.blockSignals(blocked)

    def get_state(self) -> Dict[str, Any]:
        """Devuelve un dict serializable con los parámetros del panel."""
        return {}

    def set_state(self, state: Dict[str, Any]) -> None:
        """Restaura el estado del panel sin emitir señales espurias."""
        raise NotImplementedError
