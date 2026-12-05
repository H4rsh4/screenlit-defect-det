"""Rung 3b: 3D deflectometry geometry — phase-to-normal, slope, curvature, and iterative shape.

Implements:
- Exact camera viewing rays (with lens undistortion support).
- Law-of-reflection normal & slope recovery from calibrated screen coordinates.
- Iterative height-slope PMD reconstruction (resolving single-camera height-slope coupling).
- Differential geometry curvature fields: mean curvature H, Gaussian curvature K,
  principal curvatures (kappa_1, kappa_2), and Frobenius Hessian norm.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from surface_detection.deflectometry import DeflectometryPhaseMap
from surface_detection.integration import integrate_slopes
from surface_detection.models import CameraIntrinsics, SystemCalibration


@dataclass(frozen=True)
class CurvatureFields:
    """Differential geometry curvature maps derived directly from slopes (p, q)."""

    mean_curvature: NDArray[np.float64]  # H (1/mm): >0 concave dent, <0 convex bump
    gaussian_curvature: NDArray[np.float64]  # K (1/mm^2)
    principal_k1: NDArray[np.float64]  # max principal curvature (1/mm)
    principal_k2: NDArray[np.float64]  # min principal curvature (1/mm)
    hessian_norm: NDArray[np.float64]  # sqrt(z_xx^2 + 2 z_xy^2 + z_yy^2) (1/mm)


@dataclass(frozen=True)
class SurfaceReconstruction:
    """Complete 3D deflectometry reconstruction for a glossy test surface."""

    x_mm: NDArray[np.float64]  # 3D X coordinate on surface in Camera frame (H, W)
    y_mm: NDArray[np.float64]  # 3D Y coordinate on surface in Camera frame (H, W)
    height_mm: NDArray[np.float64]  # Reconstructed height h(x, y) positive toward camera (H, W)
    normals_camera: NDArray[np.float64]  # Unit normals in Camera frame (H, W, 3), n_z < 0
    slope_p: NDArray[np.float64]  # dh/dx (unitless)
    slope_q: NDArray[np.float64]  # dh/dy (unitless)
    curvature: CurvatureFields
    valid_mask: NDArray[np.bool_]
    pixel_pitch_x_mm: float
    pixel_pitch_y_mm: float
    iterations_delta_rms_mm: list[float]


def compute_camera_rays(camera: CameraIntrinsics) -> NDArray[np.float64]:
    """Compute unit viewing ray directions (H, W, 3) in Camera frame C for every pixel."""
    h, w = camera.height_px, camera.width_px
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)

    has_dist = any(abs(c) > 1e-12 for c in camera.dist_coeffs)
    if has_dist:
        pts = np.stack([xx.ravel(), yy.ravel()], axis=-1).reshape(-1, 1, 2)
        undist = cv2.undistortPoints(pts, camera.matrix, camera.dist_array)
        ux = undist[:, 0, 0].reshape(h, w)
        uy = undist[:, 0, 1].reshape(h, w)
    else:
        ux = (xx - camera.cx) / camera.fx
        uy = (yy - camera.cy) / camera.fy

    rays = np.stack([ux, uy, np.ones((h, w), dtype=np.float64)], axis=-1)
    norms = np.linalg.norm(rays, axis=-1, keepdims=True)
    return np.asarray(rays / np.maximum(norms, 1e-12), dtype=np.float64)


def compute_curvatures_from_slopes(
    p: NDArray[np.float64],
    q: NDArray[np.float64],
    dx_mm: float,
    dy_mm: float,
    valid_mask: NDArray[np.bool_] | None = None,
) -> CurvatureFields:
    """Compute exact differential geometry curvatures directly from slope fields (p, q).

    Uses masked finite differences (falling back to one-sided differences at mask boundaries)
    so mask edges never inject artificial spikes into curvature maps.
    """
    p_arr = np.asarray(p, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.float64)
    mask = (
        np.ones_like(p_arr, dtype=bool)
        if valid_mask is None
        else np.asarray(valid_mask, dtype=bool)
    )

    z_xx = _masked_grad_x(p_arr, mask, dx_mm)
    z_yy = _masked_grad_y(q_arr, mask, dy_mm)
    p_y = _masked_grad_y(p_arr, mask, dy_mm)
    q_x = _masked_grad_x(q_arr, mask, dx_mm)
    z_xy = 0.5 * (p_y + q_x)

    w_sq = 1.0 + p_arr**2 + q_arr**2
    w_val = np.sqrt(w_sq)

    mean_h = ((1.0 + q_arr**2) * z_xx - 2.0 * p_arr * q_arr * z_xy + (1.0 + p_arr**2) * z_yy) / (
        2.0 * (w_val**3)
    )
    gauss_k = (z_xx * z_yy - z_xy**2) / (w_sq**2)

    disc = np.sqrt(np.maximum(mean_h**2 - gauss_k, 0.0))
    k1 = mean_h + disc
    k2 = mean_h - disc
    hess_norm = np.sqrt(z_xx**2 + 2.0 * (z_xy**2) + z_yy**2)

    return CurvatureFields(
        mean_curvature=np.where(mask, mean_h, 0.0),
        gaussian_curvature=np.where(mask, gauss_k, 0.0),
        principal_k1=np.where(mask, k1, 0.0),
        principal_k2=np.where(mask, k2, 0.0),
        hessian_norm=np.where(mask, hess_norm, 0.0),
    )


def _masked_grad_x(
    field: NDArray[np.float64],
    mask: NDArray[np.bool_],
    dx: float,
) -> NDArray[np.float64]:
    grad = np.zeros_like(field, dtype=np.float64)
    # Central difference where both left and right neighbors are valid
    central = np.zeros_like(mask, dtype=bool)
    central[:, 1:-1] = mask[:, :-2] & mask[:, 1:-1] & mask[:, 2:]
    grad[:, 1:-1] = np.where(
        central[:, 1:-1],
        (field[:, 2:] - field[:, :-2]) / (2.0 * dx),
        0.0,
    )
    # Forward difference where right is valid and central is not
    fwd = np.zeros_like(mask, dtype=bool)
    fwd[:, :-1] = (~central[:, :-1]) & mask[:, :-1] & mask[:, 1:]
    grad[:, :-1] = np.where(fwd[:, :-1], (field[:, 1:] - field[:, :-1]) / dx, grad[:, :-1])
    # Backward difference where left is valid and neither central nor fwd applied
    bwd = np.zeros_like(mask, dtype=bool)
    bwd[:, 1:] = (~central[:, 1:]) & (~fwd[:, 1:]) & mask[:, 1:] & mask[:, :-1]
    grad[:, 1:] = np.where(bwd[:, 1:], (field[:, 1:] - field[:, :-1]) / dx, grad[:, 1:])
    return np.where(mask, grad, 0.0)


def _masked_grad_y(
    field: NDArray[np.float64],
    mask: NDArray[np.bool_],
    dy: float,
) -> NDArray[np.float64]:
    grad = np.zeros_like(field, dtype=np.float64)
    central = np.zeros_like(mask, dtype=bool)
    central[1:-1, :] = mask[:-2, :] & mask[1:-1, :] & mask[2:, :]
    grad[1:-1, :] = np.where(
        central[1:-1, :],
        (field[2:, :] - field[:-2, :]) / (2.0 * dy),
        0.0,
    )
    fwd = np.zeros_like(mask, dtype=bool)
    fwd[:-1, :] = (~central[:-1, :]) & mask[:-1, :] & mask[1:, :]
    grad[:-1, :] = np.where(fwd[:-1, :], (field[1:, :] - field[:-1, :]) / dy, grad[:-1, :])
    bwd = np.zeros_like(mask, dtype=bool)
    bwd[1:, :] = (~central[1:, :]) & (~fwd[1:, :]) & mask[1:, :] & mask[:-1, :]
    grad[1:, :] = np.where(bwd[1:, :], (field[1:, :] - field[:-1, :]) / dy, grad[1:, :])
    return np.where(mask, grad, 0.0)


def reconstruct_surface_from_phase(
    phase_map: DeflectometryPhaseMap,
    calibration: SystemCalibration,
    num_iterations: int = 3,
    integration_method: Literal["southwell", "dct"] = "southwell",
    initial_height_mm: NDArray[np.float64] | None = None,
) -> SurfaceReconstruction:
    """Convert calibrated deflectometry screen coordinates into normals, slopes, height, and curvature.

    Performs iterative height-slope refinement:
      1. Intersect viewing rays with current surface z_c(u, v) = z_0 - h^(k)(u, v).
      2. Compute reflected screen point S(u, v) in Camera frame C.
      3. Apply Law of Reflection: n_c = normalize((-v) + normalize(S - M)).
      4. Convert to slopes p = n_cx / n_cz, q = n_cy / n_cz (for height h positive toward camera).
      5. Integrate (p, q) on local surface spacing (dx, dy) to update h^(k+1), keeping anchor z_0.
    """
    cam = calibration.camera
    mon = calibration.monitor
    z0 = calibration.reference_plane_z_mm
    mask = phase_map.valid_mask.copy()

    h, w = phase_map.screen_x_px.shape
    if (h, w) != (cam.height_px, cam.width_px):
        raise ValueError(
            f"Phase map shape {(h, w)} does not match camera calibration {(cam.height_px, cam.width_px)}."
        )

    rays = compute_camera_rays(cam)  # (H, W, 3) unit vectors, z > 0
    screen_pts_c = calibration.screen_pose.screen_px_to_camera_mm(
        phase_map.screen_x_px,
        phase_map.screen_y_px,
        mon,
    )  # (H, W, 3)

    height = (
        np.zeros((h, w), dtype=np.float64)
        if initial_height_mm is None
        else np.asarray(initial_height_mm, dtype=np.float64).copy()
    )

    # Nominal lateral spacing at reference plane z0
    dx_nom = z0 / cam.fx
    dy_nom = z0 / cam.fy

    deltas: list[float] = []
    normals = np.zeros((h, w, 3), dtype=np.float64)
    normals[..., 2] = -1.0
    slope_p = np.zeros((h, w), dtype=np.float64)
    slope_q = np.zeros((h, w), dtype=np.float64)
    surf_x = np.zeros((h, w), dtype=np.float64)
    surf_y = np.zeros((h, w), dtype=np.float64)

    n_iters = max(1, num_iterations)
    for _ in range(n_iters):
        # Surface depth along Z_c: z_c = z0 - height (height > 0 means closer to camera)
        z_c = np.clip(z0 - height, 10.0, 1e6)
        t_ray = z_c / np.maximum(rays[..., 2], 1e-6)
        surf_pts = rays * t_ray[..., None]  # (H, W, 3)
        surf_x = surf_pts[..., 0]
        surf_y = surf_pts[..., 1]

        d_cam = -rays  # unit vector from surface point M toward camera origin
        vec_scr = screen_pts_c - surf_pts
        dist_scr = np.linalg.norm(vec_scr, axis=-1, keepdims=True)
        d_scr = vec_scr / np.maximum(dist_scr, 1e-9)

        bisector = d_cam + d_scr
        b_norm = np.linalg.norm(bisector, axis=-1, keepdims=True)
        normals = bisector / np.maximum(b_norm, 1e-12)

        # Ensure normal faces camera (n_z < 0); degenerate grazing pixels are excluded
        valid_n = mask & (normals[..., 2] < -0.15)
        nz_safe = np.where(valid_n, normals[..., 2], -1.0)
        # Remember: M = (x, y, z0 - h) => n_c parallel to (-h_x, -h_y, -1) => p = +n_cx / n_cz
        slope_p = np.where(valid_n, normals[..., 0] / nz_safe, 0.0)
        slope_q = np.where(valid_n, normals[..., 1] / nz_safe, 0.0)

        # Spatially varying lateral grid step from perspective projection of current z_c
        dx_local = z_c / cam.fx
        dy_local = z_c / cam.fy

        new_height = integrate_slopes(
            slope_p,
            slope_q,
            dx_mm=dx_local,
            dy_mm=dy_local,
            valid_mask=valid_n,
            method=integration_method,
        )

        # Anchor mean height over valid mask to preserve z0 gauge
        if bool(np.any(valid_n)):
            if initial_height_mm is not None:
                anchor = float(np.mean(initial_height_mm[valid_n]))
            else:
                anchor = 0.0
            new_height = np.where(
                valid_n, new_height - float(np.mean(new_height[valid_n])) + anchor, 0.0
            )
            diff_rms = float(np.sqrt(np.mean((new_height[valid_n] - height[valid_n]) ** 2)))
        else:
            diff_rms = 0.0
        deltas.append(diff_rms)
        height = new_height
        mask = valid_n

    curvature = compute_curvatures_from_slopes(
        slope_p,
        slope_q,
        dx_mm=dx_nom,
        dy_mm=dy_nom,
        valid_mask=mask,
    )

    return SurfaceReconstruction(
        x_mm=surf_x,
        y_mm=surf_y,
        height_mm=height,
        normals_camera=normals,
        slope_p=slope_p,
        slope_q=slope_q,
        curvature=curvature,
        valid_mask=mask,
        pixel_pitch_x_mm=dx_nom,
        pixel_pitch_y_mm=dy_nom,
        iterations_delta_rms_mm=deltas,
    )
