"""Tests de las mejoras inspiradas en AEL 1.5.0, 1.6.0 y 1.6.1 para el módulo Eclipse HDR."""
import cv2
import numpy as np
import pytest

import astroloom_rs
from core.eclipse import (
    align_eclipse_bracketing,
    apply_mgn,
    apply_nrgf,
    compute_common_valid_mask,
    compute_frame_gain_fields,
    compute_inner_limit_map,
    fuse_hdr_bracketing,
    limb_signal_status,
    select_shared_lunar_radius,
)
from gui.eclipse_worker import _dispatch_coronal_filter


def _make_corona_rgb(h=180, w=180, cx=90.0, cy=90.0, r_moon=35.0, scale=1.0):
    y, x = np.indices((h, w), dtype=np.float32)
    r = np.hypot(x - cx, y - cy)
    d = np.maximum(r - r_moon, 0.0)
    base = np.where(r >= r_moon, scale * 0.45 / (1.0 + d / 14.0) ** 2.2, 0.0).astype(np.float32)
    rgb = np.stack([base, base * 0.98, base * 0.96], axis=-1)
    return np.ascontiguousarray(rgb, dtype=np.float32), r


def test_point1_match_frames_removes_exposure_gain_step_and_avoids_noise_bias():
    """Punto 1: igualación fotométrica corrige errores de obturador/transparencia sin sesgo de ruido."""
    h, w = 160, 160
    cx, cy, r_moon = 80.0, 80.0, 28.0
    truth_rgb, r_map = _make_corona_rgb(h, w, cx, cy, r_moon, scale=0.8)
    exps = [0.05, 0.25, 1.0]
    # Introducir error de +18% en la toma intermedia (0.25 s)
    true_gains = [1.0, 1.18, 1.0]
    imgs = [
        np.clip(truth_rgb * (t / 0.25) * g, 0.0, 1.0).astype(np.float32)
        for t, g in zip(exps, true_gains)
    ]

    fields = compute_frame_gain_fields(
        imgs, exps, saturation_threshold=0.90, noise_floor=0.005, lunar_mask_params=(cx, cy, r_moon)
    )
    med_gains = [float(np.median(f)) for f in fields]
    # La toma intermedia debe estimarse ~18% por encima de las otras dos
    ratio_mid = med_gains[1] / max(0.5 * (med_gains[0] + med_gains[2]), 1e-6)
    assert abs(ratio_mid - 1.18) < 0.06, f"Ganancia estimada incorrecta: {ratio_mid:.3f}"

    hdr_unmatched = fuse_hdr_bracketing(
        imgs, exps, lunar_mask_params=(cx, cy, r_moon), subtract_sky=False,
        auto_wb_corona=False, match_frames=False, clip_highlights=True,
    )
    hdr_matched = fuse_hdr_bracketing(
        imgs, exps, lunar_mask_params=(cx, cy, r_moon), subtract_sky=False,
        auto_wb_corona=False, match_frames=True, clip_highlights=True,
    )
    # En la zona de relevo (r entre 36 y 52 px) la fusión igualada debe ser más suave respecto al perfil ideal
    ring = (r_map >= 36.0) & (r_map <= 52.0)
    lum_m = hdr_matched[..., 1][ring]
    lum_u = hdr_unmatched[..., 1][ring]
    ref_l = truth_rgb[..., 1][ring]
    err_m = float(np.std(lum_m / np.maximum(ref_l, 1e-4)))
    err_u = float(np.std(lum_u / np.maximum(ref_l, 1e-4)))
    assert err_m < err_u, f"match_frames debería reducir la variación en transición: {err_m:.4f} vs {err_u:.4f}"

    # Comprobar que umbral de ruido aplicado DESPUÉS de la mediana no sesga una toma corta ruidosa
    rng = np.random.RandomState(42)
    noisy_short = np.clip(truth_rgb * 0.2 + rng.normal(0.0, 0.015, truth_rgb.shape), 0.0, 1.0).astype(np.float32)
    clean_long = np.clip(truth_rgb * 1.0, 0.0, 1.0).astype(np.float32)
    fields_noise = compute_frame_gain_fields(
        [noisy_short, clean_long], [0.2, 1.0],
        saturation_threshold=0.90, noise_floor=0.015, lunar_mask_params=(cx, cy, r_moon),
    )
    g_ratio = float(np.median(fields_noise[0]) / np.median(fields_noise[1]))
    assert 0.90 <= g_ratio <= 1.12, f"Sesgo por suelo de ruido en toma corta: {g_ratio:.3f}"


def test_point2_select_shared_lunar_radius_prefers_shortest_unsaturated():
    """Punto 2: radio lunar único tomado de la exposición más corta no saturada."""
    r_sel, disagree = select_shared_lunar_radius([
        (1.0, 192.0, False),
        (0.002, 200.0, False),
        (0.1, 198.0, False),
    ])
    assert r_sel == pytest.approx(200.0)
    assert disagree is True

    r_sel2, disagree2 = select_shared_lunar_radius([
        (0.001, 205.0, True),
        (0.01, 200.0, False),
        (1.0, 194.0, False),
    ])
    assert r_sel2 == pytest.approx(200.0)
    assert disagree2 is True

    # Rechazar outlier falso (ej. toma ultracorta sin corona completa)
    r_sel3, _ = select_shared_lunar_radius([
        (0.00016, 99.4, False),
        (0.00031, 377.1, False),
        (0.005, 381.6, False),
        (0.04, 379.1, False),
    ])
    assert r_sel3 == pytest.approx(377.1)

    dark_img = np.full((64, 64, 3), 0.003, dtype=np.float32)
    too_dark, is_sat = limb_signal_status(dark_img)
    assert too_dark is True and is_sat is False


def test_point3_common_valid_mask_avoids_border_replicate_artifacts():
    """Punto 3: alineación sin BORDER_REPLICATE y máscara común estricta en HDR."""
    h, w = 96, 96
    y, x = np.indices((h, w), dtype=np.float32)
    img0 = np.stack([0.2 + 0.002 * x, 0.2 + 0.002 * y, np.full((h, w), 0.2, np.float32)], axis=-1)
    img1 = img0.copy()
    centers = [(48.0, 48.0), (40.0, 54.0)]  # shift (+8, -6)

    aligned, shifts, common_mask = align_eclipse_bracketing(
        [img0, img1], centers, ref_idx=0, return_common_mask=True, interp_margin=4
    )
    assert common_mask.shape == (h, w) and common_mask.dtype == bool
    # Borde izquierdo (< 8+4=12) e inferior (>= 96-6-4=86) deben quedar fuera de la máscara común
    assert not np.any(common_mask[:, :12])
    assert not np.any(common_mask[86:, :])
    # En aligned[1], el borde izquierdo desplazado debe ser 0 (BORDER_CONSTANT), no replicado
    assert float(np.max(np.abs(aligned[1][:, :6]))) == 0.0

    hdr = fuse_hdr_bracketing(
        aligned, [0.1, 0.5], subtract_sky=False, auto_wb_corona=False,
        valid_mask=common_mask, match_frames=False,
    )
    assert float(np.max(np.abs(hdr[~common_mask]))) == 0.0
    assert float(np.mean(hdr[common_mask])) > 0.05


def test_point4_nrgf_chain_anchors_on_first_whole_ring():
    """Punto 4: NRGF con partial_annuli='chain' ancla desde el primer anillo >= 90% hacia dentro y fuera."""
    h, w = 140, 140
    rgb, _ = _make_corona_rgb(h, w, cx=70.0, cy=70.0, r_moon=22.0, scale=1.0)
    # Cortar parcialmente los anillos interiores en un cuadrante para forzar diferencia en anillos cercanos
    valid = np.ones((h, w), dtype=bool)
    valid[38:68, 38:68] = False

    out_obs = apply_nrgf(rgb, 70.0, 70.0, radius_min=22.0, partial_annuli="observed", valid_mask=valid)
    out_chain = apply_nrgf(rgb, 70.0, 70.0, radius_min=22.0, partial_annuli="chain", valid_mask=valid)
    assert np.all(np.isfinite(out_chain))
    assert 0.0 <= float(out_chain.min()) <= float(out_chain.max()) <= 1.0
    assert float(np.max(np.abs(out_chain - out_obs))) > 1e-3


def test_point5_inner_limit_map_and_filter_preservation():
    """Punto 5: inner_limit detecta white rim, protuberancias y perlas, limpia neblina y protege la base."""
    h, w = 220, 220
    cx, cy, r_moon = 110.0, 110.0, 50.0
    rgb, r_map = _make_corona_rgb(h, w, cx, cy, r_moon, scale=0.6)

    # 1. White rim neutro en 0..1.5 px junto al limbo (ángulo superior)
    y, x = np.indices((h, w), dtype=np.float32)
    ang = np.degrees(np.arctan2(y - cy, x - cx)) % 360.0
    rim_zone = (r_map >= r_moon) & (r_map <= r_moon + 1.5) & (ang >= 20.0) & (ang <= 50.0)
    rgb[rim_zone] *= 1.65

    # 2. Protuberancia H-alfa roja (> 5% exceso no coronal, >= 6 px) + halo tenue
    prom_core = ((x - (cx + r_moon + 5.0)) ** 2 + (y - cy) ** 2) <= 9.0
    rgb[prom_core, 0] += 0.45
    rgb[prom_core, 2] += 0.08
    haze = ((x - (cx + r_moon + 5.0)) ** 2 + (y - cy) ** 2) <= 36.0
    haze_only = haze & (~prom_core) & (r_map >= r_moon)
    rgb[haze_only, 0] += 0.04

    # 3. Perla de Baily puntual (>= 3x mediana de su arco)
    bead_zone = ((x - cx) ** 2 + (y - (cy - r_moon - 3.0)) ** 2) <= 2.0
    rgb[bead_zone] = [0.95, 0.95, 0.95]

    info = compute_inner_limit_map(rgb, cx, cy, r_moon)
    assert np.any(info["white_rim"] & rim_zone), "Debe detectar el borde blanco del limbo"
    assert np.any(info["prominence_core"] & prom_core), "Debe detectar la protuberancia H-alfa"
    assert np.any(info["beads"] & bead_zone), "Debe detectar la perla de Baily"
    assert np.any(info["cleaned_haze"]), "Debe limpiar la neblina H-alfa alrededor de la protuberancia"
    assert float(info["clean_image"][haze_only, 0].max()) < float(rgb[haze_only, 0].max())

    # Al despachar MGN con límite interno, los píxeles de protuberancia conservan exactamente la base original
    out_mgn = _dispatch_coronal_filter(
        "mgn", rgb, cx, cy, r_moon,
        {"use_inner_limit": True, "mgn_edges": "unbiased", "blend": 0.6},
    )
    assert np.allclose(out_mgn[info["prominence_core"]], rgb[info["prominence_core"]], atol=1e-6)


def test_point6_mgn_local_fit_order2_reduces_limb_bias_and_keeps_scale_invariance():
    """Punto 6: ajuste polinómico local de orden 2 recupera tendencia cuadrática sin sesgo y reduce efecto de borde en MGN."""
    h, w = 140, 140
    cx, cy, r_moon = 70.0, 70.0, 28.0
    y, x = np.indices((h, w), dtype=np.float32)
    r = np.hypot(x - cx, y - cy)
    m_bool = r >= r_moon

    # 1. Polinomio cuadrático 2D exacto: local_fit debe reconstruir la media de kernel completo casi exactamente
    u = (x - cx) / 50.0
    v = (y - cy) / 50.0
    poly_full = (2.0 + 0.6 * u - 0.4 * v + 0.8 * u * u + 0.5 * v * v).astype(np.float32)
    poly_masked = np.where(m_bool, poly_full, 0.0).astype(np.float32)

    sigma = 6.0
    num = cv2.GaussianBlur(poly_masked, (0, 0), sigma)
    den = cv2.GaussianBlur(m_bool.astype(np.float32), (0, 0), sigma)
    mu_fit = np.asarray(astroloom_rs.local_fit_mean_order2_rs(poly_masked, m_bool, num, den, sigma), dtype=np.float32)
    mu_plain = np.where(den > 1e-4, num / np.maximum(den, 1e-4), 0.0)
    mu_truth = cv2.GaussianBlur(poly_full, (0, 0), sigma)

    near_edge = (r >= r_moon + 1.0) & (r <= r_moon + 6.0)
    err_fit = float(np.mean(np.abs(mu_fit[near_edge] - mu_truth[near_edge])))
    err_plain = float(np.mean(np.abs(mu_plain[near_edge] - mu_truth[near_edge])))
    assert err_fit < err_plain * 0.15, f"local_fit debería recuperar polinomio de orden 2: fit={err_fit:.4f}, plain={err_plain:.4f}"

    # 2. Test del falso agujero (AEL 1.5.0) sobre el término local de MGN con filamentos coronales
    d = np.maximum(r - r_moon, 0.0)
    lum_fil = np.where(
        r >= r_moon,
        0.45 / (1.0 + d / 14.0) ** 2.2
        + 0.02 * np.cos(8.0 * np.arctan2(y - cy, x - cx)) * np.exp(-d / 30.0),
        0.0,
    ).astype(np.float32)
    mgn_real_u = apply_mgn(lum_fil, sigmas=(2.0, 4.0, 8.0), blend_ratio=1.0, lunar_mask_params=(cx, cy, r_moon), edges="unbiased")
    mgn_hole_u = apply_mgn(lum_fil, sigmas=(2.0, 4.0, 8.0), blend_ratio=1.0, lunar_mask_params=(cx, cy, r_moon + 12.0), edges="unbiased")
    mgn_real_c = apply_mgn(lum_fil, sigmas=(2.0, 4.0, 8.0), blend_ratio=1.0, lunar_mask_params=(cx, cy, r_moon), edges="classic")
    mgn_hole_c = apply_mgn(lum_fil, sigmas=(2.0, 4.0, 8.0), blend_ratio=1.0, lunar_mask_params=(cx, cy, r_moon + 12.0), edges="classic")

    band = (r >= r_moon + 13.0) & (r <= r_moon + 18.0)
    diff_u = float(np.mean(np.abs(mgn_hole_u[band] - mgn_real_u[band])))
    diff_c = float(np.mean(np.abs(mgn_hole_c[band] - mgn_real_c[band])))
    assert diff_u < diff_c, f"edges='unbiased' debe reducir el artefacto de falso agujero: {diff_u:.4f} vs {diff_c:.4f}"

    # 3. Invarianza de escala en apply_mgn con edges='unbiased'
    out1 = apply_mgn(lum_fil, sigmas=(2.0, 4.0, 8.0), blend_ratio=0.5, lunar_mask_params=(cx, cy, r_moon), edges="unbiased")
    out2 = apply_mgn(lum_fil * 1e-4, sigmas=(2.0, 4.0, 8.0), blend_ratio=0.5, lunar_mask_params=(cx, cy, r_moon), edges="unbiased")
    assert float(np.max(np.abs(out1 - out2))) < 1e-4


def test_blink_viewer_reuses_bracketing_metadata_cache(qapp, tmp_path):
    """Verifica que open_blink_viewer pre-puebla metadata_cache evitando reescaneo EXIF en BlinkDialog."""
    from unittest.mock import patch
    from gui.tab_eclipse import EclipseTab

    tab = EclipseTab()
    fake_file = str(tmp_path / "shot_01.nef")
    tab.bracketing_files = [{
        "filepath": fake_file,
        "filename": "shot_01.nef",
        "exposure_s": 0.005,
        "shutter_str": "1/200s",
        "iso": 200,
        "timestamp": 1700000000.0,
        "time_str": "12:00:00",
        "cx": 100.0,
        "cy": 100.0,
        "radius": 50.0,
        "shift_x": 0.0,
        "shift_y": 0.0,
        "is_ref": True,
        "is_included": True,
    }]

    captured = {}

    class _FakeBlink:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.exclusion_changed = type("S", (), {"connect": lambda *a: None})()
            self.selection_applied = type("S", (), {"connect": lambda *a: None})()

        def exec(self):
            return 0

    try:
        with patch("gui.dialog_blink.BlinkDialog", _FakeBlink):
            tab.open_blink_viewer()
    finally:
        tab.close()
        tab.deleteLater()

    cache = captured.get("metadata_cache", {})
    assert fake_file in cache
    assert cache[fake_file]["exp_str"] == "1/200s"
    assert cache[fake_file]["iso_str"] == "200"


def test_session_timeline_tooltip_general_mode_no_nameerror(qapp):
    """Verifica que _update_hover_tooltip en modo general (Blink estándar) no lanza NameError por STATUS_ERROR."""
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from gui.widgets.session_timeline_widget import SessionTimelineWidget

    w = SessionTimelineWidget(mode="general")
    w.resize(500, 108)
    w.set_data(
        files=["a.nef", "b.nef"],
        metadata_cache={
            "a.nef": {"timestamp": 1000.0, "exp": 0.01, "time_str": "12:00:00"},
            "b.nef": {"timestamp": 1010.0, "exp": 0.02, "time_str": "12:00:10"},
        },
        excluded_files={"a.nef"},
        current_idx=0,
    )
    try:
        x_px = w._time_to_x(1000.0, w.width())
        ev = QMouseEvent(
            QMouseEvent.Type.MouseMove,
            QPointF(x_px, 60.0),
            QPointF(x_px, 60.0),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        w._update_hover_tooltip(ev)
    finally:
        w.close()
        w.deleteLater()


def test_hdr_reject_hot_pixels_removes_single_frame_spikes_and_keeps_stars():
    """Verifica que reject_hot_pixels elimina hot pixels aislados en 3D/2D sin borrar estrellas reales ni protuberancias."""
    h, w = 80, 80
    cx, cy, r_moon = 40.0, 40.0, 14.0
    rgb, r_map = _make_corona_rgb(h, w, cx, cy, r_moon, scale=0.4)
    exps = [0.001, 0.01, 0.05, 0.2]

    imgs = []
    for idx, t in enumerate(exps):
        im = np.clip(rgb * (t / 0.05), 0.0, 1.0).astype(np.float32)
        # Estrella real presente en TODAS las tomas en (12, 12)
        im[11:14, 11:14, :] = np.clip(im[11:14, 11:14, :] + 0.15 * (t / 0.05), 0.0, 1.0)
        # Protuberancia muy brillante cerca del limbo en (40, 56) (satura en tomas largas)
        im[39:42, 55:58, 0] = np.clip(im[39:42, 55:58, 0] + 0.4 * (t / 0.01), 0.0, 1.0)
        imgs.append(im)

    # Hot pixel azul aislado en la toma corta (0.001 s) y hot pixel rojo en la toma larga (0.2 s)
    imgs[0][10, 65, 2] = 0.25
    imgs[3][65, 15, 0] = 0.35

    hdr_off = fuse_hdr_bracketing(
        imgs, exps, lunar_mask_params=(cx, cy, r_moon), subtract_sky=False,
        auto_wb_corona=False, match_frames=False, reject_hot_pixels=False, clip_highlights=False,
    )
    hdr_on = fuse_hdr_bracketing(
        imgs, exps, lunar_mask_params=(cx, cy, r_moon), subtract_sky=False,
        auto_wb_corona=False, match_frames=False, reject_hot_pixels=True, clip_highlights=False,
    )

    # Ambos hot pixels deben desaparecer con reject_hot_pixels=True (igualando al vecino coronal limpio)
    assert float(hdr_on[10, 65, 2]) < float(hdr_off[10, 65, 2]) * 0.05
    assert float(hdr_on[65, 15, 0]) == pytest.approx(float(hdr_on[65, 14, 0]), rel=0.15)
    # La estrella real y la protuberancia deben conservarse intactas
    assert float(hdr_on[12, 12, 1]) > float(hdr_on[12, 20, 1]) * 3.0
    assert float(hdr_on[40, 56, 0]) > float(hdr_off[40, 56, 0]) * 0.85

    # Rama 2D monocroma
    imgs_2d = [im[..., 0].copy() for im in imgs]
    hdr2d_off = fuse_hdr_bracketing(
        imgs_2d, exps, lunar_mask_params=(cx, cy, r_moon), subtract_sky=False,
        auto_wb_corona=False, match_frames=False, reject_hot_pixels=False, clip_highlights=False,
    )
    hdr2d_on = fuse_hdr_bracketing(
        imgs_2d, exps, lunar_mask_params=(cx, cy, r_moon), subtract_sky=False,
        auto_wb_corona=False, match_frames=False, reject_hot_pixels=True, clip_highlights=False,
    )
    assert float(hdr2d_on[65, 15]) == pytest.approx(float(hdr2d_on[65, 14]), rel=0.15)
    assert float(hdr2d_on[12, 12]) > float(hdr2d_on[12, 20]) * 3.0
