# tests/test_viewer_toolbar.py
"""
Pruebas unitarias para ViewerToolbar y la integración de barras de herramientas
en los módulos de Startrails, Meteoros, Panorámicas y Eclipses.
"""
import numpy as np
from gui.widgets.viewer_toolbar import ViewerToolbar
from gui.canvas import MaskCanvas
from tests.conftest import close_widget


def test_viewer_toolbar_creation(qapp):
    tb = ViewerToolbar(
        show_left_toggle=True,
        show_right_toggle=False,
        show_view_mode=True,
        show_composite_btn=True,
        show_clipping=True,
        show_zoom=True,
        show_magnifier=True
    )
    try:
        assert hasattr(tb, 'btn_toggle_left_panel')
        assert not hasattr(tb, 'btn_toggle_right_panel')
        assert hasattr(tb, 'combo_view_mode')
        assert hasattr(tb, 'btn_composite')
        assert hasattr(tb, 'btn_clipping')
        assert hasattr(tb, 'btn_zoom_100')
        assert hasattr(tb, 'btn_zoom_fit')
        assert hasattr(tb, 'btn_magnifier')
    finally:
        close_widget(tb, qapp)

    tb_with_right = ViewerToolbar(show_left_toggle=True, show_right_toggle=True)
    try:
        assert hasattr(tb_with_right, 'btn_toggle_right_panel')
    finally:
        close_widget(tb_with_right, qapp)


def test_viewer_toolbar_canvas_integration(qapp):
    canvas = MaskCanvas(enable_masking=False)
    tb = ViewerToolbar(
        show_left_toggle=True,
        show_clipping=True,
        show_zoom=True,
        show_magnifier=True
    )
    try:
        canvas.resize(200, 200)
        canvas.load_image(np.full((400, 400, 3), 0.3, dtype=np.float32))
        tb.connect_canvas(canvas)

        assert not canvas.is_zoomed
        tb.btn_zoom_100.click()
        assert canvas.is_zoomed is True
        tb.btn_zoom_fit.click()
        assert not canvas.is_zoomed

        tb.btn_clipping.setChecked(True)
        assert canvas.show_clipping_shadows is True
        assert canvas.show_clipping_highlights is True
        tb.btn_clipping.setChecked(False)
        assert canvas.show_clipping_shadows is False
        assert canvas.show_clipping_highlights is False

        tb.btn_magnifier.setChecked(True)
        assert canvas.magnifier_active is True
        tb.btn_magnifier.setChecked(False)
        assert canvas.magnifier_active is False
    finally:
        close_widget(tb, qapp)
        close_widget(canvas, qapp)


def test_tabs_initialization(qapp):
    from gui.tab_startrails import StartrailsTab
    from gui.tab_meteors import MeteorTab
    from gui.tab_panorama import PanoramaTab
    from gui.tab_eclipse import EclipseTab
    from gui.tab_eclipse_collage import EclipseCollageTab

    tabs = []
    try:
        st = StartrailsTab(); tabs.append(st)
        assert not hasattr(st.toolbar, 'btn_toggle_right_panel')
        st.toggle_left_panel(False); assert st.left_container.isHidden()
        st.toggle_left_panel(True); assert not st.left_container.isHidden()

        mt = MeteorTab(); tabs.append(mt)
        mt.toggle_left_panel(False); assert mt.left_container.isHidden()
        mt.toggle_left_panel(True); assert not mt.left_container.isHidden()
        mt.toggle_cull_panel(False); assert mt.table_cull.isHidden()
        mt.toggle_cull_panel(True); assert not mt.table_cull.isHidden()

        pt = PanoramaTab(); tabs.append(pt)
        pt.toggle_left_panel(False); assert pt.scroll_area.isHidden()
        pt.toggle_left_panel(True); assert not pt.scroll_area.isHidden()

        et = EclipseTab(); tabs.append(et)
        et.toggle_left_panel(False); assert et.left_panel.isHidden()
        et.toggle_left_panel(True); assert not et.left_panel.isHidden()

        ect = EclipseCollageTab(); tabs.append(ect)
        ect.toggle_left_panel(False); assert ect.left_panel.isHidden()
        ect.toggle_left_panel(True); assert not ect.left_panel.isHidden()
    finally:
        for t in tabs:
            close_widget(t, qapp)


def test_blink_viewer_integration_across_tabs(qapp):
    """Verifica que el botón Visor Blink y la sincronización de exclusiones funcionen en todos los módulos."""
    from gui.tab_startrails import StartrailsTab
    from gui.tab_meteors import MeteorTab
    from gui.tab_panorama import PanoramaTab
    from gui.tab_eclipse import EclipseTab
    from gui.tab_eclipse_collage import EclipseCollageTab
    from core.panorama import PanoramaPanelMetadata
    from core.eclipse_collage import EclipseFrameMetadata

    tabs = []
    try:
        st = StartrailsTab(); tabs.append(st)
        st.table_widget_lights.files_list[:] = ["s1.fits", "s2.fits"]
        st.table_widget_lights._refresh_all_rows()
        st._on_blink_exclusion_changed("s1.fits", False)
        assert "s1.fits" in st.excluded_files
        st._on_blink_exclusion_changed("s1.fits", True)
        assert "s1.fits" not in st.excluded_files
        st._on_blink_selection_applied({"s2.fits"})
        assert st.excluded_files == {"s2.fits"}

        mt = MeteorTab(); tabs.append(mt)
        mt.table_widget_files.files_list[:] = ["m1.fits", "m2.fits"]
        mt.table_widget_files._refresh_all_rows()
        mt._on_blink_exclusion_changed("m1.fits", False)
        assert "m1.fits" in mt.excluded_files
        mt._on_blink_selection_applied({"m2.fits"})
        assert mt.excluded_files == {"m2.fits"}

        pt = PanoramaTab(); tabs.append(pt)
        p1 = PanoramaPanelMetadata(filepath="p1.tif", filename="p1.tif")
        p2 = PanoramaPanelMetadata(filepath="p2.tif", filename="p2.tif")
        pt.panels_metadata = [p1, p2]
        pt._refresh_table()
        pt._on_blink_exclusion_changed("p1.tif", False)
        assert p1.is_included is False
        pt._on_blink_selection_applied({"p2.tif"})
        assert p1.is_included is True
        assert p2.is_included is False

        ect = EclipseCollageTab(); tabs.append(ect)
        e1 = EclipseFrameMetadata(
            filepath="e1.cr2", filename="e1.cr2", timestamp=0.0, time_str="12:00:00",
            exp_time=0.01, iso=100, center_x=500.0, center_y=500.0, radius=200.0,
            sharpness_score=80.0, is_trepidated=False, obscuration_pct=50.0,
            is_ingress=True, phase_label="Parcial Entrada", is_recommended=True
        )
        e2 = EclipseFrameMetadata(
            filepath="e2.cr2", filename="e2.cr2", timestamp=10.0, time_str="12:00:10",
            exp_time=0.01, iso=100, center_x=500.0, center_y=500.0, radius=200.0,
            sharpness_score=85.0, is_trepidated=False, obscuration_pct=60.0,
            is_ingress=True, phase_label="Parcial Entrada", is_recommended=True
        )
        ect.frames_meta = [e1, e2]
        ect._populate_table()
        ect._on_blink_exclusion_changed("e1.cr2", False)
        assert e1.is_recommended is False
        ect._on_blink_selection_applied({"e2.cr2"})
        assert e1.is_recommended is True
        assert e2.is_recommended is False

        et = EclipseTab(); tabs.append(et)
        et.bracketing_files = [
            {"filepath": "b1.nef", "filename": "b1.nef", "shutter_str": "1/1000", "iso": 100, "is_ref": True, "is_included": True},
            {"filepath": "b2.nef", "filename": "b2.nef", "shutter_str": "1/250", "iso": 100, "is_ref": False, "is_included": True}
        ]
        et._refresh_table()
        et._on_blink_exclusion_changed("b1.nef", False)
        assert et.bracketing_files[0]["is_included"] is False
        et._on_blink_selection_applied({"b2.nef"})
        assert et.bracketing_files[0]["is_included"] is True
        assert et.bracketing_files[1]["is_included"] is False
    finally:
        for t in tabs:
            close_widget(t, qapp)

