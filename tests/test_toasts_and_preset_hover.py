# tests/test_toasts_and_preset_hover.py
"""Tests para ToastManager por ranura (§1000) y hover preview de presets (§327, §575)."""
from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication, QWidget

from gui.dialog_presets import PresetManagerDialog
from gui.widgets.toast import ToastManager


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_toast_replaces_same_slot_and_keeps_distinct_slots(qapp):
    host = QWidget()
    host.resize(800, 600)
    mgr = ToastManager(host)

    mgr.show_toast("Preset guardado: A", slot="preset", level="success", duration_ms=0)
    mgr.show_toast("Preset guardado: B", slot="preset", level="success", duration_ms=0)
    mgr.show_toast("PCC aplicado", slot="pcc", level="info", duration_ms=0)

    msgs = mgr.active_messages()
    assert msgs == {"preset": "Preset guardado: B", "pcc": "PCC aplicado"}
    assert len(mgr._slots) == 2
    host.deleteLater()


def test_toast_default_durations_and_auto_dismiss(qapp):
    host = QWidget()
    host.resize(800, 600)
    mgr = ToastManager(host)

    mgr.show_toast("Info msg", slot="s_info", level="info")
    mgr.show_toast("Warn msg", slot="s_warn", level="warning")
    mgr.show_toast("Err msg", slot="s_err", level="error")

    assert mgr._slots["s_info"][1].interval() == 4000
    assert mgr._slots["s_warn"][1].interval() == 8000
    assert mgr._slots["s_err"][1].interval() == 8000

    # Disparo manual de expiración de la ranura info
    mgr.dismiss("s_info")
    assert "s_info" not in mgr.active_messages()
    assert "s_warn" in mgr.active_messages()

    mgr.clear()
    assert mgr.active_messages() == {}
    assert not mgr.isVisible()
    host.deleteLater()


def test_toast_resizes_with_parent_and_transparent_to_mouse(qapp):
    from PySide6.QtCore import Qt

    host = QWidget()
    host.resize(900, 600)
    mgr = ToastManager(host)
    assert mgr.testAttribute(Qt.WA_TransparentForMouseEvents)

    mgr.show_toast("Exportación lista", slot="export", level="success", duration_ms=0)
    old_x = mgr.x()
    host.resize(500, 400)
    mgr.eventFilter(host, QEvent(QEvent.Resize))
    assert mgr.x() != old_x
    assert mgr.y() + mgr.height() <= 400
    mgr.clear()
    host.deleteLater()


def test_preset_manager_hover_preview_and_restore(qapp):
    dlg = PresetManagerDialog(current_params={})
    assert len(dlg.card_widgets) >= 2

    emitted = []
    cancelled = []
    dlg.preview_preset_requested.connect(lambda p, s, i: emitted.append((p.id, s, i)))
    dlg.preview_cancelled.connect(lambda: cancelled.append(True))

    selected_before = dlg.selected_preset
    other_card = next(c for c in dlg.card_widgets if c.preset.id != selected_before.id)

    # Hover dispara preview tras el debounce sin cambiar la selección
    dlg._hover_timer.setInterval(0)
    other_card.hovered.emit(other_card.preset)
    qapp.processEvents()
    dlg._apply_hover_preview() if not emitted else None

    assert dlg.selected_preset.id == selected_before.id
    assert emitted and emitted[-1][0] == other_card.preset.id

    # Al salir del card restauramos la vista del preset seleccionado
    other_card.unhovered.emit(other_card.preset)
    assert emitted[-1][0] == selected_before.id
    assert dlg.selected_preset.id == selected_before.id

    # Desactivar live preview cancela hover pendiente
    emitted.clear()
    dlg.chk_live_preview.setChecked(False)
    other_card.hovered.emit(other_card.preset)
    assert not dlg._hover_timer.isActive()
    assert not emitted

    dlg.reject()
    assert cancelled
    dlg.deleteLater()
