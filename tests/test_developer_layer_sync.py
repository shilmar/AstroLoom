import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from tests.conftest import close_widget


def test_layer_sync_stars_intensity(qapp):
    from gui.tab_developer import DeveloperTab
    tab = DeveloperTab()
    try:
        tab._on_mask_widget_stars_intensity(75)
        assert tab.slider_stars.value() == 75
        assert tab.star_intensity == 0.75

        tab.slider_stars.setValue(40)
        assert tab.star_intensity == 0.40
        assert tab.slider_stars.value() == 40
    finally:
        close_widget(tab, qapp)


def test_layer_sync_starless_tone(qapp):
    from gui.tab_developer import DeveloperTab
    tab = DeveloperTab()
    try:
        tab._on_mask_widget_sl_texture_clarity(25)
        assert tab.slider_texture_clarity.value() == 25

        tab._on_mask_widget_sl_dehaze(15)
        assert tab.slider_dehaze.value() == 15

        tab._on_mask_widget_sl_contrast(30)
        assert tab.slider_contrast_starless.value() == 30
    finally:
        close_widget(tab, qapp)


def test_layer_sync_ground_tone(qapp):
    from gui.tab_developer import DeveloperTab
    tab = DeveloperTab()
    try:
        tab._on_mask_widget_gnd_ev(50)
        assert tab.slider_gnd_ev.value() == 50

        tab._on_mask_widget_gnd_sh(40)
        assert tab.slider_gnd_sh.value() == 40

        tab._on_mask_widget_gnd_bp(20)
        assert tab.slider_gnd_bp.value() == 20

        tab.reset_gnd_tone()
        assert tab.slider_gnd_ev.value() == 0
        assert tab.slider_gnd_sh.value() == 0
        assert tab.slider_gnd_bp.value() == 0
    finally:
        close_widget(tab, qapp)


def test_layer_sync_starnet_visibility(qapp):
    from gui.tab_developer import DeveloperTab
    tab = DeveloperTab()
    try:
        tab._on_mask_layer_starnet_visibility(False)
        assert tab.view_layer_mode == 1
        assert tab.combo_layer.currentIndex() == 1

        tab._on_mask_layer_starnet_visibility(True)
        assert tab.view_layer_mode == 0
        assert tab.combo_layer.currentIndex() == 0
    finally:
        close_widget(tab, qapp)


def test_layer_sync_reset_stars(qapp):
    from gui.tab_developer import DeveloperTab
    tab = DeveloperTab()
    try:
        tab.slider_stars.setValue(35)
        assert tab.slider_stars.value() == 35

        tab.reset_stars_intensity()
        assert tab.slider_stars.value() == 100
        assert tab.star_intensity == 1.0
    finally:
        close_widget(tab, qapp)


def test_ensure_starnet_layers_stack_order(qapp):
    from gui.widgets.mask_layers_widget import MaskLayersWidget
    from core.mask_layers import (
        MASK_TYPE_IMAGE_STARS, MASK_TYPE_IMAGE_GROUND,
        MASK_TYPE_IMAGE_STARLESS, MASK_TYPE_IMAGE_BASE, MASK_TYPE_BRUSH
    )

    w = MaskLayersWidget()
    # 1. Base layer added first
    w.ensure_base_layer()
    assert len(w.layers) == 1
    assert w.layers[0].mask_type == MASK_TYPE_IMAGE_BASE

    # 2. Add user adjustment layer
    brush_layer = w.add_new_layer(MASK_TYPE_BRUSH)
    assert len(w.layers) == 2
    assert w.layers[0].id == brush_layer.id
    assert w.layers[1].mask_type == MASK_TYPE_IMAGE_BASE

    # 3. Trigger StarNet separation with ground
    w.ensure_starnet_layers(has_ground=True)
    # Order must be: [Brush (Top), Stars, Ground, Starless (Bottom)]
    assert len(w.layers) == 4
    assert w.layers[0].mask_type == MASK_TYPE_BRUSH
    assert w.layers[1].mask_type == MASK_TYPE_IMAGE_STARS
    assert w.layers[2].mask_type == MASK_TYPE_IMAGE_GROUND
    assert w.layers[3].mask_type == MASK_TYPE_IMAGE_STARLESS

    # 4. Remove ground
    w.ensure_starnet_layers(has_ground=False)
    assert len(w.layers) == 3
    assert w.layers[0].mask_type == MASK_TYPE_BRUSH
    assert w.layers[1].mask_type == MASK_TYPE_IMAGE_STARS
    assert w.layers[2].mask_type == MASK_TYPE_IMAGE_STARLESS


def test_layer_curve_isolation_between_layers(qapp):
    import numpy as np
    from gui.widgets.mask_layers_widget import MaskLayersWidget

    w = MaskLayersWidget()
    w.ensure_starnet_layers(has_ground=False)
    # layers: [Stars (0), Starless (1)]
    assert len(w.layers) == 2
    stars_l = w.layers[0]
    starless_l = w.layers[1]

    # Select Stars
    w.select_layer_by_id(stars_l.id)
    assert w.get_selected_layer().id == stars_l.id
    curve_w = w.grp_local_adj.layer_curve_widget

    # Apply custom curve on Stars
    custom_pts = [(0.0, 0.0), (0.5, 0.8), (1.0, 1.0)]
    curve_w.set_state({"rgb": custom_pts})
    w.grp_local_adj._on_layer_curve_changed()

    assert stars_l.curve_points == custom_pts
    assert not stars_l.is_curve_identity()
    assert stars_l.curve_lut is not None

    # Switch to Starless (which has neutral curve)
    w.select_layer_by_id(starless_l.id)
    assert w.get_selected_layer().id == starless_l.id
    # Starless must remain identity and not inherit Stars' curve
    assert starless_l.is_curve_identity()
    pts = curve_w.points
    assert len(pts) == 2
    assert pts[0] == (0.0, 0.0)
    assert pts[1] == (1.0, 1.0)

    # Switch back to Stars
    w.select_layer_by_id(stars_l.id)
    assert w.get_selected_layer().id == stars_l.id
    assert curve_w.points == custom_pts


def test_stars_layer_mask_composition_and_ui(qapp):
    import numpy as np
    from core.mask_layers import (
        MaskLayer, LAYER_KIND_IMAGE, MASK_TYPE_IMAGE_STARLESS, MASK_TYPE_IMAGE_STARS,
        apply_all_mask_layers,
    )
    from gui.widgets.mask_layers_widget import MaskLayersWidget

    # 1. Compositing test: left half masked out (0.0), right half visible (1.0)
    h, w_px = 32, 32
    bg = np.full((h, w_px, 3), 0.2, dtype=np.float32)
    stars = np.full((h, w_px, 3), 0.5, dtype=np.float32)
    mask = np.zeros((h, w_px), dtype=np.float32)
    mask[:, w_px // 2:] = 1.0

    starless_l = MaskLayer(name="Starless", layer_kind=LAYER_KIND_IMAGE, mask_type=MASK_TYPE_IMAGE_STARLESS, is_system_layer=True)
    stars_l = MaskLayer(name="Estrellas", layer_kind=LAYER_KIND_IMAGE, mask_type=MASK_TYPE_IMAGE_STARS, is_system_layer=True)
    assert stars_l.supports_layer_mask
    assert stars_l.supports_brush
    stars_l.set_brush_mask(mask)

    out = apply_all_mask_layers(bg, [stars_l, starless_l], starless_image=bg, stars_image=stars, use_cache=False)
    # Left half keeps background 0.2; right half is Screen(0.2, 0.5) = 1 - 0.8*0.5 = 0.6
    assert np.allclose(out[:, :w_px // 2], 0.2, atol=1e-4)
    assert np.allclose(out[:, w_px // 2:], 0.6, atol=1e-4)

    # Inverted mask flips affected halves
    stars_l.inverted = True
    out_inv = apply_all_mask_layers(bg, [stars_l, starless_l], starless_image=bg, stars_image=stars, use_cache=False)
    assert np.allclose(out_inv[:, :w_px // 2], 0.6, atol=1e-4)
    assert np.allclose(out_inv[:, w_px // 2:], 0.2, atol=1e-4)

    # 2. UI test: MaskLayersWidget + MaskDefinitionWidget actions on Stars layer
    w = MaskLayersWidget()
    w.set_getters(img_getter=lambda: bg, stars_getter=lambda: stars, starless_getter=lambda: bg)
    w.ensure_starnet_layers(has_ground=False)
    w.select_layer_by_id(w.layers[0].id)
    sel = w.get_selected_layer()
    assert sel.mask_type == MASK_TYPE_IMAGE_STARS

    toggled_events = []
    w.brush_tool_toggled.connect(lambda active, lyr: toggled_events.append((active, lyr.id if lyr else None)))

    assert w.grp_mask_def.isVisibleTo(w) or not w.grp_mask_def.isHidden()
    assert not w.grp_mask_def.container_raster_mask_actions.isHidden()
    w._add_raster_layer_mask_white()
    assert sel.has_brush_mask
    assert sel.active_target == "mask"
    assert toggled_events[-1] == (True, sel.id)

    w._remove_raster_layer_mask()
    assert not sel.has_brush_mask
    assert sel.active_target == "image"
    assert toggled_events[-1][0] is False


def test_limit_mask_and_horizon_options_across_mask_types(qapp):
    import numpy as np
    from core.mask_layers import (
        MaskLayer, compute_effective_layer_mask,
        LAYER_KIND_IMAGE, MASK_TYPE_BRUSH, MASK_TYPE_LUMA, MASK_TYPE_COLOR,
        MASK_TYPE_GROUND, MASK_TYPE_IMAGE_RASTER, MASK_TYPE_IMAGE_STARS,
        LIMIT_MASK_NONE, LIMIT_MASK_SKY, LIMIT_MASK_GROUND,
    )
    from gui.widgets.mask_layers_widget import MaskLayersWidget

    h, w_px = 40, 40
    img = np.full((h, w_px, 3), 0.5, dtype=np.float32)
    img[:, :, 0] = 0.8
    img[:, :, 1] = 0.2
    img[:, :, 2] = 0.2
    master_sky = np.zeros((h, w_px), dtype=np.float32)
    master_sky[:20, :] = 1.0

    w = MaskLayersWidget()
    try:
        w.set_getters(img_getter=lambda: img, mask_getter=lambda: master_sky)
        md = w.grp_mask_def

        # Brush, Luma, and Color all expose Limitar a (Sky/Ground) and respect it
        for mtype in (MASK_TYPE_BRUSH, MASK_TYPE_LUMA, MASK_TYPE_COLOR):
            lyr = w.add_new_layer(mtype)
            if mtype == MASK_TYPE_BRUSH:
                lyr.set_brush_mask(np.ones((h, w_px), dtype=np.float32))
            elif mtype == MASK_TYPE_COLOR:
                lyr.color_hue = 0.0
                lyr.color_tolerance = 40.0
                lyr.color_min_sat = 0.1
            md.update_for_layer(lyr)
            assert not md.container_limit_mask.isHidden()

            idx_sky = md.combo_grad_limit.findData(LIMIT_MASK_SKY)
            md.combo_grad_limit.setCurrentIndex(idx_sky)
            assert lyr.limit_mask == LIMIT_MASK_SKY
            eff_sky = compute_effective_layer_mask(lyr, img, master_sky_mask=master_sky)
            assert np.all(eff_sky[:20, :] > 0.5)
            assert np.all(eff_sky[20:, :] < 1e-4)

            idx_gnd = md.combo_grad_limit.findData(LIMIT_MASK_GROUND)
            md.combo_grad_limit.setCurrentIndex(idx_gnd)
            assert lyr.limit_mask == LIMIT_MASK_GROUND
            eff_gnd = compute_effective_layer_mask(lyr, img, master_sky_mask=master_sky)
            assert np.all(eff_gnd[:20, :] < 1e-4)
            assert np.all(eff_gnd[20:, :] > 0.5)

        # Ground/Sky dedicated layers hide the redundant Limitar a combo
        gnd_lyr = w.add_new_layer(MASK_TYPE_GROUND)
        assert md.container_limit_mask.isHidden()
        assert gnd_lyr.limit_mask == LIMIT_MASK_NONE

        # Brush layer can initialize its mask from Sky/Ground horizon actions
        brush_lyr = w.add_new_layer(MASK_TYPE_BRUSH)
        assert not md.container_raster_mask_actions.isHidden()
        assert not md.row_rma_horizon.isHidden()
        md._add_raster_layer_mask_sky(source_choice="master")
        assert brush_lyr.brush_mask is not None
        assert np.all(brush_lyr.brush_mask[:18, :] > 0.9)
        assert np.all(brush_lyr.brush_mask[22:, :] < 0.1)

        # Raster layer keeps + Máscara Suelo / + Máscara Cielo visible even when a mask already exists
        raster_lyr = w.add_raster_layer(name="Raster Test", image_data=img.copy())
        md._add_raster_layer_mask_white()
        assert raster_lyr.has_brush_mask
        assert not md.row_rma_horizon.isHidden()
        assert not md.container_limit_mask.isHidden()
        md._add_raster_layer_mask_ground(source_choice="master")
        assert np.all(raster_lyr.brush_mask[:18, :] < 0.1)
        assert np.all(raster_lyr.brush_mask[22:, :] > 0.9)

        # Stars layer hides Limitar a and always ignores limit_mask (even on legacy projects)
        stars_lyr = MaskLayer(
            name="Estrellas",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_STARS,
            is_system_layer=True,
            limit_mask=LIMIT_MASK_GROUND,
        )
        md.update_for_layer(stars_lyr)
        assert md.container_limit_mask.isHidden()
        eff_stars = compute_effective_layer_mask(stars_lyr, img, master_sky_mask=master_sky)
        assert np.all(eff_stars == 1.0)
    finally:
        w.close()
        w.deleteLater()


