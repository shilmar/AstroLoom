import os
import sys
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from gui.widgets.drop_widgets import classify_astro_files, SUPPORTED_IMAGE_EXTENSIONS


def test_devloom_extensions_supported():
    """Verifica que .devloom y .loom estén explícitamente en las extensiones admitidas por Drag & Drop."""
    assert ".devloom" in SUPPORTED_IMAGE_EXTENSIONS
    assert ".loom" in SUPPORTED_IMAGE_EXTENSIONS
    assert ".fits" in SUPPORTED_IMAGE_EXTENSIONS
    assert ".cr2" in SUPPORTED_IMAGE_EXTENSIONS


def test_classify_astro_files_by_subfolder_and_name():
    """Verifica que la auto-clasificación distinga correctamente Lights, Darks, Flats, Bias y Suelo."""
    sample_paths = [
        r"C:\Astro\Sesion_Orion\lights\frame_001.fits",
        r"C:\Astro\Sesion_Orion\darks\dark_60s_001.fits",
        r"C:\Astro\Sesion_Orion\flats\flat_iso800_001.fits",
        r"C:\Astro\Sesion_Orion\bias\bias_001.fits",
        r"C:\Astro\Sesion_Orion\suelo\paisaje_base.tif",
        r"C:\Astro\Direct\Dark_300s_01.cr2",
        r"C:\Astro\Direct\Flat_01.nef",
        r"C:\Astro\Direct\Offset_01.fits",
        r"C:\Astro\Direct\M42_Light_001.fits",
        r"C:\Astro\Direct\random_unclassified_001.fits",
    ]

    classified = classify_astro_files(sample_paths)

    assert len(classified["Darks"]) == 2
    assert r"C:\Astro\Sesion_Orion\darks\dark_60s_001.fits" in classified["Darks"]
    assert r"C:\Astro\Direct\Dark_300s_01.cr2" in classified["Darks"]

    assert len(classified["Flats"]) == 2
    assert r"C:\Astro\Sesion_Orion\flats\flat_iso800_001.fits" in classified["Flats"]
    assert r"C:\Astro\Direct\Flat_01.nef" in classified["Flats"]

    assert len(classified["Bias"]) == 2
    assert r"C:\Astro\Sesion_Orion\bias\bias_001.fits" in classified["Bias"]
    assert r"C:\Astro\Direct\Offset_01.fits" in classified["Bias"]

    assert len(classified["Suelo"]) == 1
    assert r"C:\Astro\Sesion_Orion\suelo\paisaje_base.tif" in classified["Suelo"]

    assert len(classified["Lights"]) == 3
    assert r"C:\Astro\Sesion_Orion\lights\frame_001.fits" in classified["Lights"]
    assert r"C:\Astro\Direct\M42_Light_001.fits" in classified["Lights"]
    assert r"C:\Astro\Direct\random_unclassified_001.fits" in classified["Lights"]


def test_stacker_canvas_drop_active_tab():
    """Verifica que el lienzo del apilador añada archivos estrictamente a la pestaña de calibración activa."""
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from gui.tab_stacker import StackerTab
    tab = StackerTab()

    # Simular cambio a pestaña Flats (índice 2)
    tab.tabs_files.setCurrentIndex(2)
    added_to = []
    tab.add_files_to_tab = lambda t_name, paths: added_to.append((t_name, paths))

    tab._on_canvas_files_dropped(["C:/test/flat1.fits", "C:/test/flat2.fits"])
    assert len(added_to) == 1
    assert added_to[0][0] == "Flats"
    assert len(added_to[0][1]) == 2

    # Simular cambio a pestaña Darks (índice 1)
    tab.tabs_files.setCurrentIndex(1)
    tab._on_canvas_files_dropped(["C:/test/dark1.fits"])
    assert len(added_to) == 2
    assert added_to[1][0] == "Darks"
