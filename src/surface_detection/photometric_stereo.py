"""Rung 5: Matte-surface inspection via monitor-based photometric stereo.

Lights a matte part (e.g., machined/stamped metal, injection-molded plastic, ceramic)
from sequential bright patches across the computer monitor in a dark room. Compensates
near-field inverse-square + screen cosine-emitter falloff, rejects shadows and metallic
specular glints via vectorized Huber IRLS, and recovers surface normals, albedo, curvature,
and height maps where stamped text and fine scratches stand out clearly.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter

from surface_detection.geometry import CurvatureFields, compute_curvatures_from_slopes
from surface_detection.integration import integrate_slopes
from surface_detection.linearization import MonitorLinearizer
from surface_detection.models import MonitorSpec, SystemCalibration


@dataclass(frozen=True)
class MonitorPatchSpec:
    """One illuminated monitor patch used for photometric stereo."""

    index: int
    center_x_px: float
    center_y_px: float
    radius_px: float


@dataclass(frozen=True)
class PhotometricStereoResult:
    """Recovered photometric stereo surface fields for a matte part."""

    albedo: NDArray[np.float64]  # (H, W)
    normals_camera: NDArray[np.float64]  # (H, W, 3), facing camera (n_z < 0)
    normal_map_rgb: NDArray[np.float64]  # (H, W, 3) visualization in [0, 1]
    slope_p: NDArray[np.float64]  # dh/dx
    slope_q: NDArray[np.float64]  # dh/dy
    height_mm: NDArray[np.float64]  # integrated height map (mm)
    curvature: CurvatureFields
    feature_enhancement: NDArray[np.float64]  # High-pass normal/curvature map for text & scratches
    valid_mask: NDArray[np.bool_]
    residual_rms: float


def generate_monitor_patch_layout(
    monitor: MonitorSpec,
    layout: Literal["ring8", "grid3x3", "ring8_center"] = "grid3x3",
    margin_fraction: float = 0.14,
    patch_radius_fraction: float = 0.11,
) -> list[MonitorPatchSpec]:
    """Generate monitor patch positions maximizing illumination angular baseline."""
    w = float(monitor.width_px)
    h = float(monitor.height_px)
    radius = patch_radius_fraction * min(w, h)
    specs: list[MonitorPatchSpec] = []

    if layout == "grid3x3":
        xs = np.linspace(margin_fraction * w, (1.0 - margin_fraction) * w, 3)
        ys = np.linspace(margin_fraction * h, (1.0 - margin_fraction) * h, 3)
        idx = 0
        for y in ys:
            for x in xs:
                specs.append(MonitorPatchSpec(idx, float(x), float(y), radius))
                idx += 1
    else:
        rx = (0.5 - margin_fraction) * w
        ry = (0.5 - margin_fraction) * h
        cx, cy = 0.5 * w, 0.5 * h
        angles = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
        for idx, ang in enumerate(angles):
            specs.append(
                MonitorPatchSpec(
                    index=idx,
                    center_x_px=float(cx + rx * np.cos(ang)),
                    center_y_px=float(cy + ry * np.sin(ang)),
                    radius_px=radius,
                )
            )
        if layout == "ring8_center":
            specs.append(MonitorPatchSpec(len(specs), cx, cy, radius))

    return specs


def render_monitor_light_patch(
    monitor: MonitorSpec,
    patch: MonitorPatchSpec,
    intensity_01: float = 1.0,
    linearizer: MonitorLinearizer | None = None,
) -> NDArray[np.uint8]:
    """Render an 8-bit fullscreen monitor image with one bright circular illumination patch."""
    yy, xx = np.mgrid[0 : monitor.height_px, 0 : monitor.width_px].astype(np.float64)
    dist2 = (xx - patch.center_x_px) ** 2 + (yy - patch.center_y_px) ** 2
    img_lin = np.where(dist2 <= patch.radius_px**2, float(intensity_01), 0.0)
    if linearizer is not None:
        return linearizer.apply_uint8(img_lin)
    return np.clip(np.round(img_lin * 255.0), 0, 255).astype(np.uint8)


def normals_to_rgb_visualization(normals_camera: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert Camera-frame normals (n_z < 0 toward camera) to standard tangent RGB in [0, 1].

    Flat surface normal (0, 0, -1) maps to classic photometric-stereo lavender-blue (0.5, 0.5, 1.0).
    """
    nx = normals_camera[..., 0]
    ny = -normals_camera[..., 1]  # flip image-down Y to visual-up green
    nz = -normals_camera[..., 2]  # positive toward camera
    rgb = np.stack([0.5 * (nx + 1.0), 0.5 * (ny + 1.0), 0.5 * (nz + 1.0)], axis=-1)
    return np.clip(rgb, 0.0, 1.0)


def reconstruct_photometric_stereo(
    images: Sequence[NDArray[Any]],
    light_positions_camera_mm: NDArray[np.float64] | None = None,
    light_directions_camera: NDArray[np.float64] | None = None,
    calibration: SystemCalibration | None = None,
    dark_frame: NDArray[Any] | None = None,
    valid_mask: NDArray[np.bool_] | None = None,
    shadow_threshold: float = 0.01,
    saturation_threshold: float = 0.98,
    irls_iterations: int = 6,
    huber_delta: float = 0.04,
    integration_method: Literal["southwell", "dct"] = "southwell",
) -> PhotometricStereoResult:
    """Recover matte surface normals, albedo, curvature, and height from monitor-lit images.

    Supports both:
    - **Near-field mode** (recommended for a desktop monitor): pass `light_positions_camera_mm`
      (M, 3) and `calibration`. Accounts per-pixel for exact light direction, inverse-square
      falloff, and monitor cosine-emitter directivity so flat parts stay truly flat.
    - **Distant-light mode**: pass unit `light_directions_camera` (M, 3) pointing from object
      toward each light source (z < 0 toward camera/monitor side).

    Uses vectorized Huber Iteratively Reweighted Least Squares (IRLS) to automatically reject
    cast shadows and sparse metallic specular glints.
    """
    if len(images) < 3:
        raise ValueError("Photometric stereo requires at least 3 lighting directions.")

    # Convert images to float64 grayscale in consistent scale
    frames = []
    for img in images:
        arr = np.asarray(img, dtype=np.float64)
        if arr.ndim == 3:
            arr = arr.mean(axis=-1)
        if arr.max() > 1.5:
            arr = arr / 255.0
        frames.append(arr)
    raw_stack = np.stack(frames, axis=0)  # (M, H, W)
    m_lights, h, w = raw_stack.shape

    if dark_frame is not None:
        dark = np.asarray(dark_frame, dtype=np.float64)
        if dark.ndim == 3:
            dark = dark.mean(axis=-1)
        if dark.max() > 1.5:
            dark = dark / 255.0
        obs = np.maximum(raw_stack - dark[None, :, :], 0.0)
    else:
        obs = raw_stack.copy()

    # Determine pixel spacing (mm) and per-pixel effective lighting tensor L_eff: (M, H, W, 3)
    if light_positions_camera_mm is not None:
        l_pos = np.asarray(light_positions_camera_mm, dtype=np.float64)
        if l_pos.shape != (m_lights, 3):
            raise ValueError(f"Expected light_positions shape ({m_lights}, 3), got {l_pos.shape}.")
        if calibration is not None:
            z0 = calibration.reference_plane_z_mm
            dx_mm = z0 / calibration.camera.fx
            dy_mm = z0 / calibration.camera.fy
            scr_normal = calibration.screen_pose.screen_normal_in_camera
        else:
            z0 = 500.0
            dx_mm = 0.5
            dy_mm = 0.5
            scr_normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        x_mm = (xx - (w - 1) / 2.0) * dx_mm
        y_mm = (yy - (h - 1) / 2.0) * dy_mm
        surf_pts = np.stack([x_mm, y_mm, np.full((h, w), z0, dtype=np.float64)], axis=-1)

        ref_dist2 = z0 * z0
        l_eff = np.empty((m_lights, h, w, 3), dtype=np.float64)
        for m in range(m_lights):
            vec = l_pos[m][None, None, :] - surf_pts  # surface -> light
            dist2 = np.sum(vec * vec, axis=-1)
            dist = np.sqrt(np.maximum(dist2, 1e-6))
            l_dir = vec / dist[..., None]
            cos_emit = np.clip(np.einsum("hwk,k->hw", -l_dir, scr_normal), 0.05, 1.0)
            irradiance = ref_dist2 * cos_emit / np.maximum(dist2, 1.0)
            l_eff[m] = l_dir * irradiance[..., None]
    elif light_directions_camera is not None:
        l_dirs = np.asarray(light_directions_camera, dtype=np.float64)
        if l_dirs.shape != (m_lights, 3):
            raise ValueError(
                f"Expected light_directions shape ({m_lights}, 3), got {l_dirs.shape}."
            )
        l_dirs = l_dirs / np.maximum(np.linalg.norm(l_dirs, axis=-1, keepdims=True), 1e-12)
        l_eff = np.broadcast_to(l_dirs[:, None, None, :], (m_lights, h, w, 3)).copy()
        dx_mm = (
            1.0 if calibration is None else calibration.reference_plane_z_mm / calibration.camera.fx
        )
        dy_mm = (
            1.0 if calibration is None else calibration.reference_plane_z_mm / calibration.camera.fy
        )
    else:
        raise ValueError(
            "Provide either `light_positions_camera_mm` (near-field) or `light_directions_camera`."
        )

    # Mask shadows and saturated pixels per light observation
    obs_valid = (obs >= shadow_threshold) & (raw_stack <= saturation_threshold)
    n_obs_valid = np.sum(obs_valid, axis=0)
    mask = n_obs_valid >= 3
    if valid_mask is not None:
        mask = mask & np.asarray(valid_mask, dtype=bool)

    weights = obs_valid.astype(np.float64)  # (M, H, W)
    # Reshape to (H*W, M, 3) and (H*W, M) for clean vectorized normal equations
    n_pix = h * w
    l_flat = np.transpose(l_eff, (1, 2, 0, 3)).reshape(n_pix, m_lights, 3)
    i_flat = np.transpose(obs, (1, 2, 0)).reshape(n_pix, m_lights)
    w_flat = np.transpose(weights, (1, 2, 0)).reshape(n_pix, m_lights)

    g_flat = np.zeros((n_pix, 3), dtype=np.float64)
    g_flat[:, 2] = -1.0
    reg = 1e-8 * np.eye(3, dtype=np.float64)[None, :, :]
    obs_f = np.transpose(obs_valid, (1, 2, 0)).reshape(n_pix, m_lights)

    # Specular highlights are strictly positive and localized to the brightest 1-2 light
    # directions per pixel. Downweight the top-k brightest irradiance-normalized observations
    # in iteration 0 (keeping >= 5 lights active) so the initial Lambertian fit is unbiased.
    k_trim = 2 if m_lights >= 8 else (1 if m_lights >= 5 else 0)
    if k_trim > 0:
        l_norm = np.maximum(np.linalg.norm(l_flat, axis=-1), 1e-6)
        norm_i = np.where(obs_f, i_flat / l_norm, -np.inf)
        top_idx = np.argpartition(norm_i, -k_trim, axis=1)[:, -k_trim:]
        init_w = obs_f.astype(np.float64)
        init_w[np.arange(n_pix)[:, None], top_idx] = 0.02
        w_flat = init_w

    n_iters = max(1, irls_iterations)
    for it in range(n_iters):
        # Normal equations: (L^T W L + reg) g = L^T W i
        lw = l_flat * w_flat[:, :, None]  # (P, M, 3)
        ata = np.einsum("pmi,pmj->pij", lw, l_flat) + reg  # (P, 3, 3)
        atb = np.einsum("pmi,pm->pi", lw, i_flat)  # (P, 3)
        g_flat = np.linalg.solve(ata, atb[:, :, None])[..., 0]

        if it < n_iters - 1:
            pred = np.einsum("pmi,pi->pm", l_flat, g_flat)
            resid = i_flat - pred
            abs_r = np.abs(resid)
            masked_abs = np.where(obs_f, abs_r, np.nan)
            med_abs = np.nanmedian(masked_abs, axis=1, keepdims=True)
            med_abs = np.where(np.isfinite(med_abs), med_abs, huber_delta)
            delta = np.maximum(1.4826 * med_abs * 1.35, 0.004)
            huber_w = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-9))
            # Asymmetric specular rejection: positive residuals > 2.0*delta are metallic glints
            spec_pen = np.where(resid > 2.0 * delta, 0.02, 1.0)
            w_flat = obs_f.astype(np.float64) * huber_w * spec_pen

    pred_final = np.einsum("pmi,pi->pm", l_flat, g_flat)
    resid_final = (i_flat - pred_final).reshape(h, w, m_lights)
    obs_mask_hwm = np.transpose(obs_valid, (1, 2, 0))
    valid_res = resid_final[obs_mask_hwm & mask[:, :, None]]
    residual_rms = float(np.sqrt(np.mean(valid_res**2))) if valid_res.size > 0 else 0.0

    g_map = g_flat.reshape(h, w, 3)
    albedo = np.linalg.norm(g_map, axis=-1)
    albedo_safe = np.maximum(albedo, 1e-9)
    normals = g_map / albedo_safe[..., None]

    # Ensure normals point toward camera (n_z < 0); invert if flipped
    flip = normals[..., 2] > 0.0
    normals = np.where(flip[..., None], -normals, normals)
    valid_n = mask & (albedo > 1e-4) & (normals[..., 2] < -0.15)
    normals = np.where(valid_n[..., None], normals, np.array([0.0, 0.0, -1.0]))

    nz_safe = np.where(valid_n, normals[..., 2], -1.0)
    slope_p = np.where(valid_n, normals[..., 0] / nz_safe, 0.0)
    slope_q = np.where(valid_n, normals[..., 1] / nz_safe, 0.0)

    height_mm = integrate_slopes(
        slope_p,
        slope_q,
        dx_mm=dx_mm,
        dy_mm=dy_mm,
        valid_mask=valid_n,
        method=integration_method,
    )
    curvature = compute_curvatures_from_slopes(
        slope_p,
        slope_q,
        dx_mm=dx_mm,
        dy_mm=dy_mm,
        valid_mask=valid_n,
    )

    # High-pass normal deviation map: strips smooth macro-shape & suppresses 1-px sensor noise
    # so stamped text & fine scratches jump out clearly
    clean_p = gaussian_filter(slope_p, sigma=0.7)
    clean_q = gaussian_filter(slope_q, sigma=0.7)
    smooth_p = gaussian_filter(clean_p, sigma=5.0)
    smooth_q = gaussian_filter(clean_q, sigma=5.0)
    hp_slope_mag = np.hypot(clean_p - smooth_p, clean_q - smooth_q)
    feature_enhancement = np.where(valid_n, hp_slope_mag, 0.0)

    return PhotometricStereoResult(
        albedo=np.where(valid_n, albedo, 0.0),
        normals_camera=normals,
        normal_map_rgb=normals_to_rgb_visualization(normals),
        slope_p=slope_p,
        slope_q=slope_q,
        height_mm=height_mm,
        curvature=curvature,
        feature_enhancement=feature_enhancement,
        valid_mask=valid_n,
        residual_rms=residual_rms,
    )


def compute_feature_contrast_snr(
    signal_map: NDArray[np.float64],
    feature_mask: NDArray[np.bool_],
    valid_mask: NDArray[np.bool_],
) -> float:
    """Compute contrast SNR of stamped text / scratches against surrounding matte background."""
    fg = feature_mask & valid_mask
    bg = (~feature_mask) & valid_mask
    if int(np.sum(fg)) < 5 or int(np.sum(bg)) < 20:
        return 0.0
    bg_vals = signal_map[bg]
    fg_vals = signal_map[fg]
    # Measure signal deviation relative to background distribution
    bg_med = float(np.median(bg_vals))
    bg_mad = float(np.median(np.abs(bg_vals - bg_med))) * 1.4826
    bg_std = max(float(np.std(bg_vals)), bg_mad, 1e-6)
    fg_dev = float(np.percentile(np.abs(fg_vals - bg_med), 85))
    return fg_dev / bg_std
