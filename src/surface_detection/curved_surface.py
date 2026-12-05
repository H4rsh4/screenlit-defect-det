"""Rung 7: Curved painted metal inspection (motorcycle fuel tank / automotive paint line).

Solves the core challenges of inspecting doubly-curved clearcoat-painted metal panels:
1. Robust Huber-IRLS 2D Chebyshev polynomial base-form removal directly on slopes (p, q)
   and height z, stripping smooth macro-geometry without letting local dents bias the fit.
2. Residual height (um) and residual curvature (delta_H, delta_K, Hessian norm) extraction.
3. Automotive paint-line waviness metrics (Short-Wave orange peel, Long-Wave sag, DOI proxy).
4. Automated localized defect segmentation & classification: concave dents/dings vs.
   convex paint dust nibs vs. linear clearcoat scratches.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel
from scipy.ndimage import binary_erosion, gaussian_filter, label

from surface_detection.geometry import (
    CurvatureFields,
    SurfaceReconstruction,
    compute_curvatures_from_slopes,
)
from surface_detection.integration import integrate_slopes


class DetectedSurfaceDefect(BaseModel):
    """One localized surface defect segmented from residual curvature / height on a curved part."""

    defect_id: int
    kind: Literal["dent", "dust_nib", "scratch", "anomaly"]
    center_x_mm: float
    center_y_mm: float
    center_u_px: float
    center_v_px: float
    area_mm2: float
    equiv_diameter_mm: float
    elongation: float
    peak_height_um: float  # signed: <0 concave dent/scratch, >0 convex dust nib
    peak_curvature_inv_mm: float


class PaintWavinessMetrics(BaseModel):
    """Automotive paint-line clearcoat waviness metrics (BYK Wave-Scan inspired)."""

    total_residual_rms_um: float
    short_wave_rms_um: float  # Orange peel band
    long_wave_rms_um: float  # Macro leveling / sag band
    doi_proxy_score: float  # Distinctness-of-Image proxy in [0, 100]


class CurvedSurfaceInspectionReport(BaseModel):
    """Complete Rung 7 curved painted-metal inspection summary."""

    poly_degree: int
    macro_sag_mm: float
    valid_area_mm2: float
    waviness: PaintWavinessMetrics
    defects: list[DetectedSurfaceDefect]


@dataclass(frozen=True)
class CurvedSurfaceAnalysis:
    """Detailed spatial fields and structured report for a curved painted metal part."""

    report: CurvedSurfaceInspectionReport
    base_height_mm: NDArray[np.float64]
    residual_height_um: NDArray[np.float64]
    residual_slope_p: NDArray[np.float64]
    residual_slope_q: NDArray[np.float64]
    residual_curvature: CurvatureFields
    short_wave_map_um: NDArray[np.float64]
    long_wave_map_um: NDArray[np.float64]
    defect_label_map: NDArray[np.int32]
    interior_mask: NDArray[np.bool_]


def _chebyshev_1d(u: NDArray[np.float64], max_deg: int) -> list[NDArray[np.float64]]:
    """Evaluate Chebyshev polynomials T_0(u) .. T_max_deg(u) on u in [-1, 1]."""
    polys = [np.ones_like(u, dtype=np.float64)]
    if max_deg >= 1:
        polys.append(u.copy())
    for _k in range(2, max_deg + 1):
        polys.append(2.0 * u * polys[-1] - polys[-2])
    return polys


def _chebyshev_2d_design(
    x_mm: NDArray[np.float64],
    y_mm: NDArray[np.float64],
    mask: NDArray[np.bool_],
    degree: int,
) -> NDArray[np.float64]:
    """Build well-conditioned bivariate Chebyshev polynomial design matrix (H, W, K)."""
    xv = x_mm[mask]
    yv = y_mm[mask]
    x_min, x_max = float(np.min(xv)), float(np.max(xv))
    y_min, y_max = float(np.min(yv)), float(np.max(yv))
    x_span = max(0.5 * (x_max - x_min), 1e-6)
    y_span = max(0.5 * (y_max - y_min), 1e-6)
    x_mid = 0.5 * (x_max + x_min)
    y_mid = 0.5 * (y_max + y_min)

    xn = np.clip((x_mm - x_mid) / x_span, -1.2, 1.2)
    yn = np.clip((y_mm - y_mid) / y_span, -1.2, 1.2)

    tx = _chebyshev_1d(xn, degree)
    ty = _chebyshev_1d(yn, degree)
    basis: list[NDArray[np.float64]] = []
    for total_deg in range(degree + 1):
        for i in range(total_deg + 1):
            j = total_deg - i
            basis.append(tx[i] * ty[j])
    return np.stack(basis, axis=-1)


def fit_robust_chebyshev_surface(
    x_mm: NDArray[np.float64],
    y_mm: NDArray[np.float64],
    field: NDArray[np.float64],
    mask: NDArray[np.bool_],
    degree: int = 4,
    irls_iterations: int = 8,
    huber_k: float = 1.5,
) -> NDArray[np.float64]:
    """Fit a smooth degree-D bivariate Chebyshev surface using Huber IRLS.

    Downweights localized dents, dust nibs, and scratches so the macro-form fit
    tracks only the nominal smooth panel geometry.
    """
    valid = mask & np.isfinite(field)
    design = _chebyshev_2d_design(x_mm, y_mm, valid, degree)
    n_basis = design.shape[-1]
    if int(np.sum(valid)) <= n_basis + 4:
        return np.zeros_like(field)

    a_mat = design[valid]  # (P, K)
    b_vec = field[valid]  # (P,)
    weights = np.ones_like(b_vec, dtype=np.float64)
    coeffs = np.zeros(n_basis, dtype=np.float64)

    for _ in range(max(1, irls_iterations)):
        sw = np.sqrt(weights)
        aw = a_mat * sw[:, None]
        bw = b_vec * sw
        coeffs, _, _, _ = np.linalg.lstsq(aw, bw, rcond=None)
        resid = b_vec - a_mat @ coeffs
        mad = float(np.median(np.abs(resid - np.median(resid)))) * 1.4826
        scale = max(mad, 1e-9)
        delta = huber_k * scale
        abs_r = np.abs(resid)
        weights = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-12))

    fitted = np.einsum("hwk,k->hw", design, coeffs)
    return np.where(valid, fitted, 0.0)


def _masked_gaussian_smooth(
    field: NDArray[np.float64],
    mask: NDArray[np.bool_],
    sigma_px: float,
) -> NDArray[np.float64]:
    """Normalized Gaussian smoothing strictly respecting arbitrary boolean masks."""
    if sigma_px <= 0.1:
        return np.where(mask, field, 0.0)
    m_f = mask.astype(np.float64)
    num = gaussian_filter(np.where(mask, field, 0.0), sigma=sigma_px)
    den = gaussian_filter(m_f, sigma=sigma_px)
    return np.where(mask & (den > 1e-4), num / np.maximum(den, 1e-4), 0.0)


def inspect_curved_painted_surface(
    reconstruction: SurfaceReconstruction,
    poly_degree: int = 4,
    curvature_z_threshold: float = 5.5,
    min_defect_area_mm2: float = 2.0,
    border_erosion_px: int = 4,
) -> CurvedSurfaceAnalysis:
    """Analyze a curved painted metal part (e.g., motorcycle tank) from its 3D PMD reconstruction.

    Steps:
    1. Fit & subtract smooth macro-form slopes (p_base, q_base) via Huber-IRLS Chebyshev fit.
    2. Integrate residual slopes (dp, dq) via masked Southwell into residual height (um),
       plus compute residual differential curvatures (delta_H, delta_K, Hessian norm).
    3. Compute automotive SW (orange-peel) and LW waviness maps and DOI proxy.
    4. Segment & classify localized defects: concave dents, convex dust nibs, linear scratches.
    """
    mask = reconstruction.valid_mask
    x_mm = reconstruction.x_mm
    y_mm = reconstruction.y_mm
    dx = reconstruction.pixel_pitch_x_mm
    dy = reconstruction.pixel_pitch_y_mm
    pitch = 0.5 * (dx + dy)

    # 1. Robust macro-form removal on slopes (degree D-1 matches height degree D!)
    slope_deg = max(2, poly_degree - 1)
    base_p = fit_robust_chebyshev_surface(
        x_mm, y_mm, reconstruction.slope_p, mask, degree=slope_deg
    )
    base_q = fit_robust_chebyshev_surface(
        x_mm, y_mm, reconstruction.slope_q, mask, degree=slope_deg
    )
    res_p = np.where(mask, reconstruction.slope_p - base_p, 0.0)
    res_q = np.where(mask, reconstruction.slope_q - base_q, 0.0)

    # Base macro height for reporting total tank dome sag
    base_height_mm = fit_robust_chebyshev_surface(
        x_mm, y_mm, reconstruction.height_mm, mask, degree=poly_degree
    )
    macro_sag_mm = (
        float(np.max(base_height_mm[mask]) - np.min(base_height_mm[mask]))
        if bool(np.any(mask))
        else 0.0
    )

    # 2. Integrate residual slopes directly into clean residual height (um)
    res_height_mm = integrate_slopes(
        res_p, res_q, dx_mm=dx, dy_mm=dy, valid_mask=mask, method="southwell"
    )
    # Remove any residual piston/tilt with robust degree-1 Chebyshev fit
    res_plane = fit_robust_chebyshev_surface(x_mm, y_mm, res_height_mm, mask, degree=1)
    res_height_um = np.where(mask, (res_height_mm - res_plane) * 1000.0, 0.0)

    res_curv = compute_curvatures_from_slopes(
        res_p,
        res_q,
        dx_mm=dx,
        dy_mm=dy,
        valid_mask=mask,
    )

    # Erode outer tank mask slightly so finite-difference boundary noise never triggers false defects
    if border_erosion_px > 0:
        interior = binary_erosion(mask, iterations=border_erosion_px)
        if int(np.sum(interior)) < 50:
            interior = mask.copy()
    else:
        interior = mask.copy()

    # 3. Automotive clearcoat waviness decomposition (band-pass via normalized masked DoG)
    # Short-wave (orange peel): ~0.8 mm to ~3.5 mm spatial wavelengths
    # Long-wave (paint leveling/sag): ~3.5 mm to ~12 mm spatial wavelengths
    sig_nyq = max(0.6, 0.35 / max(pitch, 1e-3))
    sig_sw_hi = max(sig_nyq * 2.0, 1.3 / max(pitch, 1e-3))
    sig_lw_hi = max(sig_sw_hi * 2.5, 4.5 / max(pitch, 1e-3))

    hp_fine = _masked_gaussian_smooth(res_height_um, mask, sig_nyq)
    lp_sw = _masked_gaussian_smooth(res_height_um, mask, sig_sw_hi)
    lp_lw = _masked_gaussian_smooth(res_height_um, mask, sig_lw_hi)

    sw_map = np.where(interior, hp_fine - lp_sw, 0.0)
    lw_map = np.where(interior, lp_sw - lp_lw, 0.0)

    # Compute background paint waviness RMS (clipped at 95th percentile so isolated deep dents
    # don't dominate the overall panel orange-peel score)
    int_res = res_height_um[interior]
    int_sw = sw_map[interior]
    int_lw = lw_map[interior]

    def _trimmed_rms(vals: NDArray[np.float64], q: float = 0.96) -> float:
        if vals.size == 0:
            return 0.0
        cap = float(np.quantile(np.abs(vals), q))
        clipped = np.clip(vals, -cap, cap)
        return float(np.sqrt(np.mean(clipped**2)))

    total_rms_um = float(np.sqrt(np.mean(int_res**2))) if int_res.size > 0 else 0.0
    sw_rms_um = _trimmed_rms(int_sw)
    lw_rms_um = _trimmed_rms(int_lw)
    # DOI proxy: 100 = mirror-like clearcoat (<0.2 um SW), drops smoothly with SW/LW waviness
    doi_proxy = float(100.0 * np.exp(-0.35 * sw_rms_um - 0.08 * lw_rms_um))

    waviness = PaintWavinessMetrics(
        total_residual_rms_um=total_rms_um,
        short_wave_rms_um=sw_rms_um,
        long_wave_rms_um=lw_rms_um,
        doi_proxy_score=doi_proxy,
    )

    # 4. Localized defect segmentation & classification combining TWO physical channels:
    #    (a) Residual height anomaly z-score (catches wide, shallow hail dents cleanly even
    #        when high-frequency clearcoat orange peel is present elsewhere on the panel).
    #    (b) Residual curvature anomaly z-score (catches sharp dust nibs & fine scratches).
    abs_h_smooth = _masked_gaussian_smooth(np.abs(res_height_um), mask, sigma_px=1.0)
    h_vals = abs_h_smooth[interior]
    if h_vals.size > 20:
        h_med = float(np.median(h_vals))
        h_mad = float(np.median(np.abs(h_vals - h_med))) * 1.4826
        h_scale = max(h_mad, 1.0)
        z_height = np.where(interior, (abs_h_smooth - h_med) / h_scale, 0.0)
    else:
        z_height = np.zeros_like(abs_h_smooth)

    curv_mag = _masked_gaussian_smooth(res_curv.hessian_norm, mask, sigma_px=1.2)
    c_vals = curv_mag[interior]
    if c_vals.size > 20:
        c_med = float(np.median(c_vals))
        c_mad = float(np.median(np.abs(c_vals - c_med))) * 1.4826
        c_scale = max(c_mad, 1e-6)
        z_curv = np.where(interior, (curv_mag - c_med) / c_scale, 0.0)
    else:
        z_curv = np.zeros_like(curv_mag)

    # Require localized height deviation >= 10 um (above clearcoat orange-peel amplitude)
    # and either strong height anomaly or strong curvature anomaly
    raw_binary = (
        interior
        & (np.abs(res_height_um) >= 10.0)
        & ((z_height >= curvature_z_threshold) | (z_curv >= curvature_z_threshold))
    )
    labeled, n_comp = label(raw_binary)

    pixel_area_mm2 = dx * dy
    defects: list[DetectedSurfaceDefect] = []
    clean_labels = np.zeros_like(labeled, dtype=np.int32)
    next_id = 1

    for comp_id in range(1, int(n_comp) + 1):
        comp = labeled == comp_id
        n_pix = int(np.sum(comp))
        area_mm2 = n_pix * pixel_area_mm2
        if area_mm2 < min_defect_area_mm2:
            continue

        ys, xs = np.nonzero(comp)
        x_pts = x_mm[comp]
        y_pts = y_mm[comp]
        cx_mm = float(np.mean(x_pts))
        cy_mm = float(np.mean(y_pts))
        cu_px = float(np.mean(xs))
        cv_px = float(np.mean(ys))
        equiv_diam = float(2.0 * np.sqrt(area_mm2 / np.pi))

        # Shape elongation via 2D spatial covariance eigenvalues
        if n_pix >= 5:
            cov = np.cov(np.vstack([x_pts, y_pts]))
            eigvals = np.sort(np.maximum(np.linalg.eigvalsh(cov), 1e-9))
            elongation = float(np.sqrt(eigvals[1] / eigvals[0]))
        else:
            elongation = 1.0

        h_vals = res_height_um[comp]
        peak_idx = int(np.argmax(np.abs(h_vals)))
        peak_h_um = float(h_vals[peak_idx])

        curv_h_vals = res_curv.mean_curvature[comp]
        peak_curv_idx = int(np.argmax(np.abs(curv_h_vals)))
        peak_curv = float(curv_h_vals[peak_curv_idx])

        # Classify:
        # - High elongation (>= 3.2) & concave trough -> linear scratch
        # - Positive peak height & negative mean curvature -> convex dust nib / paint speck
        # - Negative peak height & positive mean curvature -> concave dent / ding
        kind: Literal["dent", "dust_nib", "scratch", "anomaly"]
        if elongation >= 3.2 and peak_h_um < 0.0:
            kind = "scratch"
        elif peak_h_um < 0.0:
            kind = "dent"
        elif peak_h_um > 0.0:
            kind = "dust_nib"
        else:
            kind = "anomaly"

        clean_labels[comp] = next_id
        defects.append(
            DetectedSurfaceDefect(
                defect_id=next_id,
                kind=kind,
                center_x_mm=cx_mm,
                center_y_mm=cy_mm,
                center_u_px=cu_px,
                center_v_px=cv_px,
                area_mm2=area_mm2,
                equiv_diameter_mm=equiv_diam,
                elongation=elongation,
                peak_height_um=peak_h_um,
                peak_curvature_inv_mm=peak_curv,
            )
        )
        next_id += 1

    # Sort defects by severity (largest absolute height deviation first)
    defects.sort(key=lambda d: abs(d.peak_height_um), reverse=True)

    valid_area = float(np.sum(mask)) * pixel_area_mm2
    report = CurvedSurfaceInspectionReport(
        poly_degree=poly_degree,
        macro_sag_mm=macro_sag_mm,
        valid_area_mm2=valid_area,
        waviness=waviness,
        defects=defects,
    )

    return CurvedSurfaceAnalysis(
        report=report,
        base_height_mm=base_height_mm,
        residual_height_um=res_height_um,
        residual_slope_p=res_p,
        residual_slope_q=res_q,
        residual_curvature=res_curv,
        short_wave_map_um=sw_map,
        long_wave_map_um=lw_map,
        defect_label_map=clean_labels,
        interior_mask=interior,
    )
