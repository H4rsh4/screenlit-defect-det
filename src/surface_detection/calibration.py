"""Rung 3a: Camera intrinsic calibration and camera-to-screen pose calibration.

Implements:
1. Standard pinhole camera calibration from printed checkerboards (`calibrate_camera_checkerboard`).
2. Sturm-Bonfort multi-mirror camera-to-screen calibration (`calibrate_screen_from_mirrors`):
   closed-form Householder-reflection initialization + Levenberg-Marquardt reprojection bundle
   adjustment for K >= 3 tilted planar mirror poses observing a displayed monitor target.
3. Direct manual/ruler geometry builder (`build_manual_system_calibration`) for fast desk setup.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

from surface_detection.models import (
    CameraIntrinsics,
    MonitorSpec,
    ScreenPose,
    SystemCalibration,
)


@dataclass(frozen=True)
class MirrorObservation:
    """Observed 2D image projections of known monitor target points reflected by a flat mirror."""

    screen_points_mm: NDArray[np.float64]  # (N, 3) points on screen plane Z_s = 0
    image_points_px: NDArray[np.float64]  # (N, 2) detected pixel coordinates (u, v)


@dataclass(frozen=True)
class MirrorCalibrationResult:
    """Output of multi-mirror Sturm-Bonfort calibration."""

    screen_pose: ScreenPose
    mirror_normals: list[NDArray[np.float64]]
    mirror_distances_mm: list[float]
    reprojection_error_px: float


def generate_screen_checkerboard(
    monitor: MonitorSpec,
    inner_cols: int = 9,
    inner_rows: int = 6,
    margin_fraction: float = 0.12,
) -> tuple[NDArray[np.uint8], NDArray[np.float64]]:
    """Generate a high-contrast monitor checkerboard and its exact 3D inner-corner coordinates (mm).

    Returns:
        (pattern_uint8, corners_screen_mm) where corners_screen_mm has shape (inner_rows*inner_cols, 3)
        ordered row-major matching OpenCV's `findChessboardCorners` convention.
    """
    squares_x = inner_cols + 1
    squares_y = inner_rows + 1

    avail_w = monitor.width_px * (1.0 - 2.0 * margin_fraction)
    avail_h = monitor.height_px * (1.0 - 2.0 * margin_fraction)
    square_px = int(min(avail_w / squares_x, avail_h / squares_y))
    if square_px < 12:
        raise ValueError("Monitor resolution too small for requested checkerboard dimensions.")

    board_w = square_px * squares_x
    board_h = square_px * squares_y
    x0 = (monitor.width_px - board_w) // 2
    y0 = (monitor.height_px - board_h) // 2

    img = np.full((monitor.height_px, monitor.width_px), 255, dtype=np.uint8)
    for r in range(squares_y):
        for c in range(squares_x):
            if (r + c) % 2 == 0:
                img[
                    y0 + r * square_px : y0 + (r + 1) * square_px,
                    x0 + c * square_px : x0 + (c + 1) * square_px,
                ] = 0

    corners_mm = []
    for r in range(1, squares_y):
        for c in range(1, squares_x):
            px_x = float(x0 + c * square_px)
            px_y = float(y0 + r * square_px)
            corners_mm.append(
                [px_x * monitor.pixel_pitch_x_mm, px_y * monitor.pixel_pitch_y_mm, 0.0]
            )

    return img, np.asarray(corners_mm, dtype=np.float64)


def detect_checkerboard_corners(
    image: NDArray[Any],
    inner_cols: int,
    inner_rows: int,
) -> NDArray[np.float64] | None:
    """Detect and sub-pixel refine checkerboard inner corners in a grayscale or BGR image."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    gray_u8 = np.ascontiguousarray(gray, dtype=np.uint8)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(gray_u8, (inner_cols, inner_rows), None, flags)
    if not found or corners is None:
        return None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4)
    refined = cv2.cornerSubPix(gray_u8, corners, (11, 11), (-1, -1), criteria)
    return refined.reshape(-1, 2).astype(np.float64)


def calibrate_camera_checkerboard(
    images: Sequence[NDArray[Any]],
    inner_cols: int,
    inner_rows: int,
    square_size_mm: float,
) -> tuple[CameraIntrinsics, float]:
    """Calibrate camera intrinsics from printed checkerboard photographs."""
    if len(images) < 3:
        raise ValueError("Need at least 3 checkerboard images for camera calibration.")

    objp = np.zeros((inner_rows * inner_cols, 3), dtype=np.float32)
    grid = np.mgrid[0:inner_cols, 0:inner_rows].T.reshape(-1, 2)
    objp[:, :2] = grid * float(square_size_mm)

    obj_points: list[NDArray[np.float32]] = []
    img_points: list[NDArray[np.float32]] = []
    img_shape: tuple[int, int] | None = None

    for img in images:
        h, w = img.shape[:2]
        img_shape = (w, h)
        corners = detect_checkerboard_corners(img, inner_cols, inner_rows)
        if corners is not None:
            obj_points.append(objp)
            img_points.append(corners.astype(np.float32))

    if len(obj_points) < 3 or img_shape is None:
        raise ValueError(
            f"Detected checkerboard in only {len(obj_points)} images; need at least 3."
        )

    rms, k_mat, dist, _, _ = cv2.calibrateCamera(
        obj_points,
        img_points,
        img_shape,
        None,
        None,
    )
    intrinsics = CameraIntrinsics(
        width_px=img_shape[0],
        height_px=img_shape[1],
        fx=float(k_mat[0, 0]),
        fy=float(k_mat[1, 1]),
        cx=float(k_mat[0, 2]),
        cy=float(k_mat[1, 2]),
        dist_coeffs=[float(v) for v in dist.ravel()[:5]],
    )
    return intrinsics, float(rms)


def _householder(normal: NDArray[np.float64]) -> NDArray[np.float64]:
    n = normal / np.linalg.norm(normal)
    return np.eye(3, dtype=np.float64) - 2.0 * np.outer(n, n)


def _project_to_so3(mat: NDArray[np.float64]) -> NDArray[np.float64]:
    u, _, vt = np.linalg.svd(mat)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1.0
        r = u @ vt
    return r


def _rotation_axis(rot: NDArray[np.float64]) -> NDArray[np.float64]:
    rvec, _ = cv2.Rodrigues(rot)
    vec = rvec.ravel().astype(np.float64)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-10:
        return np.zeros(3, dtype=np.float64)
    return vec / norm


def _solve_virtual_screen_pose(
    obs: MirrorObservation,
    camera: CameraIntrinsics,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Solve virtual screen pose via PnP, flipping screen X to turn reflection into proper SO(3).

    Because mirror reflection reverses handedness (det(H) = -1), multiplying screen X by -1
    (S_x = diag(-1, 1, 1)) yields a proper right-handed pose (R_tilde, t_tilde) where:
        R_tilde = H * R_s * S_x
        t_tilde = H * t_s + 2 * d * n
    """
    pts_flipped = obs.screen_points_mm.copy().astype(np.float64)
    pts_flipped[:, 0] *= -1.0

    ok, rvec, tvec = cv2.solvePnP(
        pts_flipped,
        obs.image_points_px.astype(np.float64),
        camera.matrix,
        camera.dist_array,
        flags=cv2.SOLVEPNP_IPPE,
    )
    if not ok:
        ok, rvec, tvec = cv2.solvePnP(
            pts_flipped,
            obs.image_points_px.astype(np.float64),
            camera.matrix,
            camera.dist_array,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
    if not ok:
        raise ValueError("solvePnP failed for a mirror calibration pose.")

    r_tilde, _ = cv2.Rodrigues(rvec)
    return r_tilde.astype(np.float64), tvec.ravel().astype(np.float64)


def _normal_to_spherical(n: NDArray[np.float64]) -> tuple[float, float]:
    n_u = n / np.linalg.norm(n)
    theta = float(np.arccos(np.clip(n_u[2], -1.0, 1.0)))
    phi = float(np.arctan2(n_u[1], n_u[0]))
    return theta, phi


def _spherical_to_normal(theta: float, phi: float) -> NDArray[np.float64]:
    st = np.sin(theta)
    return np.array([st * np.cos(phi), st * np.sin(phi), np.cos(theta)], dtype=np.float64)


def calibrate_screen_from_mirrors(
    observations: list[MirrorObservation],
    camera: CameraIntrinsics,
) -> MirrorCalibrationResult:
    """Calibrate camera-to-screen pose (R_s, t_s) from K >= 3 tilted planar mirror poses.

    Implements closed-form Sturm-Bonfort initialization using Householder reflection axis
    constraints + exact linear translation solve, followed by Levenberg-Marquardt nonlinear
    bundle adjustment over all observed 2D corner reprojections.
    """
    num_poses = len(observations)
    if num_poses < 3:
        raise ValueError("Multi-mirror calibration requires at least 3 non-parallel mirror poses.")

    sx = np.diag([-1.0, 1.0, 1.0])
    r_tildes: list[NDArray[np.float64]] = []
    t_tildes: list[NDArray[np.float64]] = []
    for obs in observations:
        rt, tt = _solve_virtual_screen_pose(obs, camera)
        r_tildes.append(rt)
        t_tildes.append(tt)

    # 1. Closed-form mirror normals: rotation axis of R_tilde_j @ R_tilde_k^T = H_j @ H_k is
    # perpendicular to both n_j and n_k.
    normals_init: list[NDArray[np.float64]] = []
    for j in range(num_poses):
        axes = []
        for k in range(num_poses):
            if k == j:
                continue
            rel = r_tildes[j] @ r_tildes[k].T
            axis = _rotation_axis(rel)
            if np.linalg.norm(axis) > 1e-6:
                axes.append(axis)
        if len(axes) < 2:
            raise ValueError(
                "Mirror poses have nearly parallel normals; tilt mirrors along two distinct axes."
            )
        _, _, vt = np.linalg.svd(np.stack(axes, axis=0))
        nj = vt[-1]
        # Orient normal so n_z > 0 (plane equation n . X = d with d > 0 in front of camera)
        if nj[2] < 0.0:
            nj = -nj
        normals_init.append(nj / np.linalg.norm(nj))

    # 2. Recover R_s = H_j @ R_tilde_j @ S_x and average on SO(3)
    rs_accum = np.zeros((3, 3), dtype=np.float64)
    for j in range(num_poses):
        hj = _householder(normals_init[j])
        rs_accum += hj @ r_tildes[j] @ sx
    r_s_init = _project_to_so3(rs_accum / float(num_poses))

    # 3. Linear least squares for t_s and mirror distances d_j:
    #    H_j @ t_s + (2 * n_j) * d_j = t_tilde_j
    a_rows = []
    b_rows = []
    for j in range(num_poses):
        hj = _householder(normals_init[j])
        block = np.zeros((3, 3 + num_poses), dtype=np.float64)
        block[:, :3] = hj
        block[:, 3 + j] = 2.0 * normals_init[j]
        a_rows.append(block)
        b_rows.append(t_tildes[j])
    a_mat = np.vstack(a_rows)
    b_vec = np.concatenate(b_rows)
    sol, _, _, _ = np.linalg.lstsq(a_mat, b_vec, rcond=None)
    t_s_init = sol[:3]
    d_init = sol[3:]

    # 4. Nonlinear Levenberg-Marquardt bundle adjustment minimizing 2D reprojection error
    rvec_init, _ = cv2.Rodrigues(r_s_init)
    param_list: list[float] = [*rvec_init.ravel().tolist(), *t_s_init.tolist()]
    for j in range(num_poses):
        th, ph = _normal_to_spherical(normals_init[j])
        param_list.extend([th, ph, float(d_init[j])])
    x0 = np.asarray(param_list, dtype=np.float64)

    k_mat = camera.matrix
    dist = camera.dist_array

    def _residuals(params: NDArray[np.float64]) -> NDArray[np.float64]:
        rvec = params[:3].reshape(3, 1)
        r_s, _ = cv2.Rodrigues(rvec)
        t_s = params[3:6]
        res_all = []
        for j, obs in enumerate(observations):
            th, ph, dj = params[6 + 3 * j : 6 + 3 * (j + 1)]
            nj = _spherical_to_normal(float(th), float(ph))
            hj = _householder(nj)

            pts_cam = (obs.screen_points_mm @ r_s.T) + t_s
            pts_virt = (pts_cam @ hj.T) + 2.0 * float(dj) * nj
            proj, _ = cv2.projectPoints(
                pts_virt.astype(np.float64),
                np.zeros((3, 1), dtype=np.float64),
                np.zeros((3, 1), dtype=np.float64),
                k_mat,
                dist,
            )
            diff = proj.reshape(-1, 2) - obs.image_points_px
            res_all.append(diff.ravel())
        return np.concatenate(res_all)

    opt = least_squares(_residuals, x0, method="lm", xtol=1e-10, ftol=1e-10, max_nfev=3000)
    p_opt = opt.x
    r_s_opt, _ = cv2.Rodrigues(p_opt[:3].reshape(3, 1))
    t_s_opt = p_opt[3:6]

    normals_opt: list[NDArray[np.float64]] = []
    dists_opt: list[float] = []
    for j in range(num_poses):
        th, ph, dj = p_opt[6 + 3 * j : 6 + 3 * (j + 1)]
        nj = _spherical_to_normal(float(th), float(ph))
        if nj[2] < 0.0:
            nj = -nj
            dj = -dj
        normals_opt.append(nj)
        dists_opt.append(float(dj))

    final_res = _residuals(p_opt).reshape(-1, 2)
    rms_px = float(np.sqrt(np.mean(np.sum(final_res**2, axis=1))))

    return MirrorCalibrationResult(
        screen_pose=ScreenPose(
            rotation_matrix=r_s_opt.tolist(),
            translation_mm=t_s_opt.tolist(),
        ),
        mirror_normals=normals_opt,
        mirror_distances_mm=dists_opt,
        reprojection_error_px=rms_px,
    )


def build_manual_system_calibration(
    monitor: MonitorSpec | None = None,
    camera: CameraIntrinsics | None = None,
    screen_center_camera_mm: tuple[float, float, float] = (0.0, 90.0, 0.0),
    screen_tilt_x_deg: float = 0.0,
    screen_tilt_y_deg: float = 0.0,
    reference_plane_z_mm: float = 500.0,
) -> SystemCalibration:
    """Build a physically consistent SystemCalibration from direct ruler/protractor measurements.

    Default geometry places a standard 24-inch 1080p monitor centered near the camera optical
    axis facing +Z_c toward a test surface at Z_c = 500 mm (e.g. camera mounted just above the
    monitor bezel looking straight along +Z_c).

    Args:
        monitor: Physical & pixel dimensions of the monitor.
        camera: Camera intrinsics (defaults to 640x480 with 40 deg horizontal FOV).
        screen_center_camera_mm: 3D position (x, y, z) of the monitor center in Camera frame C.
        screen_tilt_x_deg: Tilt around X_c (positive tilts bottom edge toward +Z_c / faces upward).
        screen_tilt_y_deg: Tilt around Y_c (yaw of monitor face).
        reference_plane_z_mm: Distance from camera optical center to nominal test surface (mm).
    """
    mon = monitor or MonitorSpec()
    cam = camera or CameraIntrinsics.from_fov(640, 480, horizontal_fov_deg=22.0)

    # Base screen orientation facing +Z_c (outward normal R @ (0, 0, -1) = (0, 0, +1)):
    # X_s -> -X_c, Y_s -> +Y_c, Z_s -> -Z_c (180 deg rotation about Y axis, det = +1).
    r_base = np.diag([-1.0, 1.0, -1.0])

    rx_rad = np.deg2rad(screen_tilt_x_deg)
    ry_rad = np.deg2rad(screen_tilt_y_deg)
    rot_x = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, np.cos(rx_rad), -np.sin(rx_rad)],
            [0.0, np.sin(rx_rad), np.cos(rx_rad)],
        ],
        dtype=np.float64,
    )
    rot_y = np.array(
        [
            [np.cos(ry_rad), 0.0, np.sin(ry_rad)],
            [0.0, 1.0, 0.0],
            [-np.sin(ry_rad), 0.0, np.cos(ry_rad)],
        ],
        dtype=np.float64,
    )
    r_s = rot_y @ rot_x @ r_base

    # Solve t_s so screen center (width_mm/2, height_mm/2, 0) maps to screen_center_camera_mm
    center_s = np.array([0.5 * mon.width_mm, 0.5 * mon.height_mm, 0.0], dtype=np.float64)
    center_c = np.asarray(screen_center_camera_mm, dtype=np.float64)
    t_s = center_c - r_s @ center_s

    return SystemCalibration(
        monitor=mon,
        camera=cam,
        screen_pose=ScreenPose(
            rotation_matrix=r_s.tolist(),
            translation_mm=t_s.tolist(),
        ),
        reference_plane_z_mm=reference_plane_z_mm,
        reprojection_error_px=None,
    )
