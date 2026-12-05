"""Tests for Rung 3 (Mirror calibration, 3D phase-to-slope, curvature, and integration)."""

from __future__ import annotations

import cv2
import numpy as np

from surface_detection.calibration import (
    MirrorObservation,
    build_manual_system_calibration,
    calibrate_screen_from_mirrors,
    generate_screen_checkerboard,
)
from surface_detection.deflectometry import FringePatternConfig, decode_deflectometry_phase
from surface_detection.geometry import (
    compute_curvatures_from_slopes,
    reconstruct_surface_from_phase,
)
from surface_detection.integration import integrate_dct_neumann, integrate_southwell_sparse
from surface_detection.linearization import MonitorLinearizer
from surface_detection.models import CameraIntrinsics, MonitorSpec
from surface_detection.simulator import make_dented_flat_surface, simulate_deflectometry_capture


def test_sturm_bonfort_multi_mirror_calibration_exact_recovery() -> None:
    cal_true = build_manual_system_calibration(
        monitor=MonitorSpec(width_px=1280, height_px=720, width_mm=527.0, height_mm=296.5),
        camera=CameraIntrinsics.from_fov(800, 600, horizontal_fov_deg=45.0),
        screen_center_camera_mm=(15.0, 95.0, 10.0),
        screen_tilt_x_deg=8.0,
        screen_tilt_y_deg=-5.0,
        reference_plane_z_mm=520.0,
    )
    _, screen_pts = generate_screen_checkerboard(cal_true.monitor, inner_cols=7, inner_rows=5)

    r_true = cal_true.screen_pose.R
    t_true = cal_true.screen_pose.t
    pts_cam = (screen_pts @ r_true.T) + t_true

    # 4 tilted planar mirror poses with diverse non-coplanar normals
    mirror_poses = [
        (np.array([0.08, 0.04, 0.996]), 480.0),
        (np.array([-0.14, 0.06, 0.988]), 510.0),
        (np.array([0.04, -0.15, 0.988]), 500.0),
        (np.array([-0.10, -0.11, 0.989]), 540.0),
    ]

    observations: list[MirrorObservation] = []
    for n_raw, dist in mirror_poses:
        n = n_raw / np.linalg.norm(n_raw)
        h_mat = np.eye(3) - 2.0 * np.outer(n, n)
        pts_virt = (pts_cam @ h_mat.T) + 2.0 * dist * n
        proj, _ = cv2.projectPoints(
            pts_virt,
            np.zeros((3, 1)),
            np.zeros((3, 1)),
            cal_true.camera.matrix,
            cal_true.camera.dist_array,
        )
        observations.append(
            MirrorObservation(
                screen_points_mm=screen_pts,
                image_points_px=proj.reshape(-1, 2).astype(np.float64),
            )
        )

    res = calibrate_screen_from_mirrors(observations, cal_true.camera)
    assert res.reprojection_error_px < 1e-3

    # Verify recovered screen pose (R_s, t_s) matches ground truth
    rot_err_trace = np.clip((np.trace(res.screen_pose.R.T @ r_true) - 1.0) / 2.0, -1.0, 1.0)
    rot_err_deg = float(np.rad2deg(np.arccos(rot_err_trace)))
    trans_err_mm = float(np.linalg.norm(res.screen_pose.t - t_true))

    assert rot_err_deg < 0.02
    assert trans_err_mm < 0.05


def test_slope_integrators_and_curvature_sign_convention() -> None:
    h, w = 80, 96
    dx, dy = 0.8, 0.8
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    x = (xx - 0.5 * (w - 1)) * dx
    y = (yy - 0.5 * (h - 1)) * dy

    # Analytical test surface: tilted paraboloid + convex bump + concave dent
    bump = 0.08 * np.exp(-0.5 * ((x + 12.0) ** 2 + y**2) / 36.0)
    dent = -0.10 * np.exp(-0.5 * ((x - 14.0) ** 2 + y**2) / 36.0)
    z_true = 0.01 * x - 0.006 * y + bump + dent
    p_true = 0.01 + bump * (-(x + 12.0) / 36.0) + dent * (-(x - 14.0) / 36.0)
    q_true = -0.006 + bump * (-y / 36.0) + dent * (-y / 36.0)

    # 1. DCT-Neumann on full rectangle
    z_dct = integrate_dct_neumann(p_true, q_true, dx_mm=dx, dy_mm=dy)
    err_dct = (z_dct - np.mean(z_dct)) - (z_true - np.mean(z_true))
    assert float(np.sqrt(np.mean(err_dct**2))) < 2e-3

    # 2. Masked sparse Southwell on circular aperture with central hole
    r2 = x**2 + y**2
    mask = (r2 <= 28.0**2) & (r2 >= 4.0**2)
    z_sw = integrate_southwell_sparse(p_true, q_true, dx_mm=dx, dy_mm=dy, valid_mask=mask)
    err_sw = (z_sw[mask] - np.mean(z_sw[mask])) - (z_true[mask] - np.mean(z_true[mask]))
    assert float(np.sqrt(np.mean(err_sw**2))) < 1e-3

    # 3. Verify documented curvature signs: convex bump => H < 0, concave dent => H > 0
    curv = compute_curvatures_from_slopes(p_true, q_true, dx_mm=dx, dy_mm=dy)
    bump_iy, bump_ix = np.unravel_index(int(np.argmin((x + 12.0) ** 2 + y**2)), x.shape)
    dent_iy, dent_ix = np.unravel_index(int(np.argmin((x - 14.0) ** 2 + y**2)), x.shape)
    assert curv.mean_curvature[bump_iy, bump_ix] < -1e-3
    assert curv.mean_curvature[dent_iy, dent_ix] > 1e-3


def test_end_to_end_raytraced_deflectometry_3d_reconstruction_accuracy() -> None:
    cal = build_manual_system_calibration(
        monitor=MonitorSpec(width_px=960, height_px=540, width_mm=527.0, height_mm=296.5),
        camera=CameraIntrinsics.from_fov(160, 120, horizontal_fov_deg=22.0),
        screen_center_camera_mm=(0.0, 10.0, 0.0),
        reference_plane_z_mm=500.0,
    )
    cfg = FringePatternConfig(num_steps=4, frequencies=[1, 4, 16])
    lin = MonitorLinearizer.from_gamma(2.2)

    scene = simulate_deflectometry_capture(
        height_fn=make_dented_flat_surface(),
        calibration=cal,
        fringe_config=cfg,
        monitor_gamma=2.2,
        linearizer=lin,
        noise_std=0.001,
        seed=42,
    )
    pm = decode_deflectometry_phase(scene.captures, cal.monitor, cfg.frequencies)
    recon = reconstruct_surface_from_phase(
        pm, cal, num_iterations=3, integration_method="southwell"
    )

    valid = recon.valid_mask & scene.gt_valid_mask
    assert float(np.mean(valid)) > 0.95

    gt_h = scene.gt_height_mm[valid] - np.mean(scene.gt_height_mm[valid])
    rec_h = recon.height_mm[valid] - np.mean(recon.height_mm[valid])
    rms_err_um = float(np.sqrt(np.mean((rec_h - gt_h) ** 2))) * 1000.0
    # Must recover 35-65 um dents to well under 3 um RMS error
    assert rms_err_um < 3.0
