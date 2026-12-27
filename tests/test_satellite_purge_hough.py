# tests/test_satellite_purge_hough.py
"""
Pruebas exhaustivas para la Tarea 4: Purga Anti-Satélites por Transformada de Hough en Startrails.
Valida:
1. Detección y supresión de trazas rectilíneas de satélites artificiales (Starlink, etc.).
2. Discriminación estricta y preservación íntegra de arcos estelares circumpolares (curvos).
3. Detección y puenteo de luces estroboscópicas / aviones parpadeantes (maxLineGap).
4. Aislamiento por máscara de horizonte (exclusión de movimientos terrestres en suelo/árboles).
5. Comparación de algoritmos: Hough, Morfológico e Híbrido.
6. Integración de extremo a extremo en generate_startrail (apilado con supresión activa).
7. Integración de controles en StartrailsTab (PySide6 GUI).
"""

import os
import sys
import tempfile
import cv2
import numpy as np
import tifffile
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.startrails import clean_frame_streaks, generate_startrail
from gui.tab_startrails import StartrailsTab
from tests.conftest import close_widget


def test_hough_purge_straight_satellite_trail():
    """Verifica que la transformada de Hough detecta y suprime una traza rectilínea de satélite."""
    h, w = 150, 150
    # Fotograma actual con traza brillante de satélite diagonal
    curr = np.zeros((h, w, 3), dtype=np.float32)
    cv2.line(curr, (15, 20), (135, 130), (1.0, 1.0, 1.0), thickness=2)

    # Fotogramas vecinos limpios (sin satélite)
    prev_img = np.zeros((h, w, 3), dtype=np.float32)
    next_img = np.zeros((h, w, 3), dtype=np.float32)

    cleaned_img, num_streaks = clean_frame_streaks(
        curr, prev_img, next_img,
        sensitivity=0.6,
        method="hough",
        min_line_length=30
    )

    assert num_streaks >= 1, f"Se esperaba al menos 1 traza detectada, pero se obtuvieron {num_streaks}"
    # Toda la traza debe haber sido sustituida por el fondo limpio (valor 0.0)
    assert np.max(cleaned_img) < 0.05, f"La traza no fue eliminada completamente: max={np.max(cleaned_img)}"


def test_hough_purge_preserves_curved_star_arcs():
    """Verifica que la transformada de Hough no confunde un arco estelar circumpolar con un satélite."""
    h, w = 200, 200
    # Simular un arco estelar curvado generado por la rotación terrestre en un subframe
    curr = np.zeros((h, w, 3), dtype=np.float32)
    cv2.ellipse(curr, (100, 100), (70, 70), angle=0, startAngle=10, endAngle=25, color=(1.0, 1.0, 1.0), thickness=2)

    prev_img = np.zeros((h, w, 3), dtype=np.float32)
    next_img = np.zeros((h, w, 3), dtype=np.float32)

    cleaned_img, num_streaks = clean_frame_streaks(
        curr, prev_img, next_img,
        sensitivity=0.6,
        method="hough",
        min_line_length=35
    )

    # Los arcos estelares no deben ser clasificados como satélites por Hough
    assert num_streaks == 0, f"Un arco estelar fue erróneamente clasificado como satélite ({num_streaks} trazas)"
    # La estrella debe conservarse con su intensidad original intacta
    assert np.max(cleaned_img) >= 0.95, "El arco estelar fue atenuado o borrado accidentalmente"


def test_hough_purge_strobe_airplanes_and_gaps():
    """Verifica que el parámetro maxLineGap conecta y suprime luces parpadeantes o satélites tenues con saltos."""
    h, w = 180, 180
    curr = np.zeros((h, w, 3), dtype=np.float32)
    # Trazar puntos intermitentes alineados (luz estroboscópica de avión)
    for x in range(25, 155, 12):
        cv2.circle(curr, (x, x), radius=2, color=(1.0, 1.0, 1.0), thickness=-1)

    prev_img = np.zeros((h, w, 3), dtype=np.float32)
    next_img = np.zeros((h, w, 3), dtype=np.float32)

    cleaned_img, num_streaks = clean_frame_streaks(
        curr, prev_img, next_img,
        sensitivity=0.75,
        method="hough",
        min_line_length=30
    )

    assert num_streaks >= 1, "No se detectó la traza estroboscópica de avión"
    assert np.max(cleaned_img) < 0.10, "Los destellos estroboscópicos no se purgaron completamente"


def test_hough_purge_sky_mask_exclusion():
    """Verifica que la máscara de cielo/horizonte previene falsos positivos en el suelo terrestre."""
    h, w = 160, 160
    curr = np.zeros((h, w, 3), dtype=np.float32)
    # Trazado en la mitad inferior (zona de suelo, p. ej. faros de coche en carretera)
    cv2.line(curr, (10, 120), (150, 120), (1.0, 1.0, 1.0), thickness=3)

    prev_img = np.zeros((h, w, 3), dtype=np.float32)
    next_img = np.zeros((h, w, 3), dtype=np.float32)

    # Máscara donde la mitad superior es cielo (1) y la inferior es suelo (0)
    sky_mask = np.zeros((h, w), dtype=np.float32)
    sky_mask[:80, :] = 1.0

    cleaned_img, num_streaks = clean_frame_streaks(
        curr, prev_img, next_img,
        sky_mask=sky_mask,
        sensitivity=0.7,
        method="hough"
    )

    # El movimiento en el suelo no debe disparar la purga de satélites
    assert num_streaks == 0
    # La carretera / suelo permanece inalterada
    assert np.max(cleaned_img[120, :]) > 0.90


def test_hough_purge_methods_comparison():
    """Compara los modos de algoritmo: 'hough', 'morphological' e 'hybrid'."""
    h, w = 140, 140
    curr = np.zeros((h, w, 3), dtype=np.float32)
    cv2.line(curr, (10, 10), (120, 120), (1.0, 1.0, 1.0), thickness=2)

    prev_img = np.zeros((h, w, 3), dtype=np.float32)
    next_img = np.zeros((h, w, 3), dtype=np.float32)

    for m in ["hough", "morphological", "hybrid"]:
        cleaned, streaks = clean_frame_streaks(
            curr, prev_img, next_img,
            sensitivity=0.6,
            method=m,
            min_line_length=25
        )
        assert streaks >= 1, f"Modo {m} no detectó la traza lineal"
        assert np.max(cleaned) < 0.05, f"Modo {m} no eliminó la traza completamente"


@pytest.mark.perf
def test_generate_startrail_end_to_end_with_hough():
    """Prueba de integración de extremo a extremo: generate_startrail con purga Hough."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        files = []
        n_frames = 5
        for i in range(n_frames):
            fp = os.path.join(tmp_dir, f"frame_{i:02d}.tif")
            img = np.zeros((100, 100, 3), dtype=np.float32)

            # Estrellas fijas/recurrentes presentes en todos los fotogramas
            cv2.circle(img, (30, 30), 2, (0.8, 0.8, 0.8), -1)
            cv2.circle(img, (70, 70), 2, (0.9, 0.9, 0.9), -1)

            # Satélite que cruza ÚNICAMENTE en el fotograma 2
            if i == 2:
                cv2.line(img, (10, 80), (90, 80), (1.0, 1.0, 1.0), 2)

            tifffile.imwrite(fp, img, photometric="rgb")
            files.append(fp)

        # 1. Apilado con purga Hough activada
        out_purged, _, metrics_purged = generate_startrail(
            files=files,
            mode="lighten",
            suppress_streaks=True,
            streak_sensitivity=0.7,
            streak_method="hough",
            min_streak_length=30,
            return_metrics=True
        )

        # 2. Apilado estándar sin purga
        out_normal, _, _ = generate_startrail(
            files=files,
            mode="lighten",
            suppress_streaks=False,
            return_metrics=True
        )

        # Las estrellas fijas deben permanecer acumuladas en ambos modos
        assert out_purged[30, 30, 0] > 0.70
        assert out_purged[70, 70, 0] > 0.70

        # En la imagen sin purga, el satélite está presente en y=80
        assert np.max(out_normal[80, 20:80]) > 0.80

        # En la imagen purgada, el satélite en y=80 fue suprimido
        assert np.max(out_purged[80, 20:80]) < 0.15

        # Métricas de detección registradas
        assert metrics_purged["total_streaks"] >= 1
        assert metrics_purged["t_streak_detection"] > 0.0


def test_startrails_gui_algorithm_selector(qapp, monkeypatch):
    """Verifica que StartrailsTab propaga streak_method='hough' y 'hybrid' al StartrailWorker."""
    import gui.tab_startrails as st_mod

    captured_params = []

    class _FakeWorker:
        def __init__(self, params):
            captured_params.append(params)
            self.progress = type("S", (), {"connect": lambda *a: None})()
            self.task_finished = type("S", (), {"connect": lambda *a: None})()
            self.cancelled = type("S", (), {"connect": lambda *a: None})()
            self.error = type("S", (), {"connect": lambda *a: None})()

        def isRunning(self):
            return False

        def start(self):
            pass

    monkeypatch.setattr(st_mod, "StartrailWorker", _FakeWorker)
    tab = StartrailsTab()
    try:
        assert tab.combo_streak_method.count() >= 3
        assert tab.combo_streak_method.currentData() == "hough"
        tab.files_list = ["a.tif", "b.tif"]
        tab.chk_clean_ground.setChecked(False)
        tab._on_run_clicked()
        assert captured_params and captured_params[-1]["streak_method"] == "hough"

        idx_hybrid = tab.combo_streak_method.findData("hybrid")
        assert idx_hybrid >= 0
        tab.combo_streak_method.setCurrentIndex(idx_hybrid)
        tab._on_run_clicked()
        assert captured_params[-1]["streak_method"] == "hybrid"
    finally:
        close_widget(tab, qapp)


def test_hough_purge_50_percent_half_scale_faint_streak():
    """Verifica que imágenes de alta resolución (>800px) usan escala al 50% exacta y detectan trazas tenues."""
    h, w = 900, 1200
    curr = np.zeros((h, w, 3), dtype=np.float32)
    prev = np.zeros((h, w, 3), dtype=np.float32)
    nxt = np.zeros((h, w, 3), dtype=np.float32)

    # Traza tenue de satélite diagonal (delta de solo 0.04)
    cv2.line(curr, (100, 150), (1100, 750), (0.04, 0.04, 0.04), thickness=1)

    cleaned_img, num_streaks = clean_frame_streaks(
        curr, prev, nxt,
        sensitivity=0.6,
        method="hough",
        min_line_length=40
    )

    assert num_streaks >= 1, f"Se esperaba detectar la traza tenue a escala 50%, encontradas: {num_streaks}"
    # La traza debe haber sido sustituida por el fondo de referencia
    assert np.max(cleaned_img[300:600, 400:800]) < 0.01

