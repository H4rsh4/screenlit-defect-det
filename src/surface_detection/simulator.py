"""Physics-based forward simulators for specular deflectometry and matte photometric stereo.

Provides deterministic, ray-traced optical simulation so all 7 rungs can be tested,
verified against analytical ground truth, and benchmarked without physical hardware,
while running the exact same reconstruction algorithms used on real camera captures.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter

from surface_detection.deflectometry import FringePatternConfig
from surface_detection.geometry import compute_camera_rays
from surface_detection.linearization import MonitorLinearizer, simulate_monitor_emission
from surface_detection.models import SystemCalibration

HeightFunc = Callable[
    [NDArray[np.float64], NDArray[np.float64]],
    tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
]


@dataclass(frozen=True)
class SimulatedDeflectometryScene:
    """Ground-truth geometry + simulated camera images for a glossy surface."""

    captures: dict[tuple[Literal["x", "y"], int], list[NDArray[np.float64]]]
    plain_photo: NDArray[np.float64]  # Simulated plain ambient/diffuse photo (no stripes)
    gt_x_mm: NDArray[np.float64]
    gt_y_mm: NDArray[np.float64]
    gt_height_mm: NDArray[np.float64]
    gt_slope_p: NDArray[np.float64]
    gt_slope_q: NDArray[np.float64]
    gt_valid_mask: NDArray[np.bool_]
    defect_mask: NDArray[np.bool_]


@dataclass(frozen=True)
class SimulatedPhotometricScene:
    """Ground-truth matte surface + simulated monitor-patch photometric stereo images."""

    images: list[NDArray[np.float64]]
    dark_frame: NDArray[np.float64]
    light_positions_camera_mm: NDArray[np.float64]  # (M, 3)
    light_normals_camera: NDArray[np.float64]  # (M, 3)
    gt_x_mm: NDArray[np.float64]
    gt_y_mm: NDArray[np.float64]
    gt_height_mm: NDArray[np.float64]
    gt_normals_camera: NDArray[np.float64]  # (H, W, 3) pointing toward camera (n_z < 0)
    gt_albedo: NDArray[np.float64]
    plain_photo: NDArray[np.float64]
    feature_mask: NDArray[np.bool_]  # Ground-truth mask of stamped text + scratches


def numerical_height_func(
    height_only: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]],
    eps_mm: float = 1e-3,
) -> HeightFunc:
    """Wrap a scalar height function h(x, y) with central-difference analytical slopes (dh/dx, dh/dy)."""

    def _fn(
        x: NDArray[np.float64],
        y: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        h = height_only(x, y)
        hx = (height_only(x + eps_mm, y) - height_only(x - eps_mm, y)) / (2.0 * eps_mm)
        hy = (height_only(x, y + eps_mm) - height_only(x, y - eps_mm)) / (2.0 * eps_mm)
        return h, hx, hy

    return _fn


def raytrace_surface_to_screen(
    height_fn: HeightFunc,
    calibration: SystemCalibration,
    surface_mask_fn: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.bool_]]
    | None = None,
    newton_steps: int = 6,
) -> tuple[
    NDArray[np.float64],  # hit x_mm
    NDArray[np.float64],  # hit y_mm
    NDArray[np.float64],  # hit height_mm
    NDArray[np.float64],  # hit p = dh/dx
    NDArray[np.float64],  # hit q = dh/dy
    NDArray[np.float64],  # reflected screen_x_px
    NDArray[np.float64],  # reflected screen_y_px
    NDArray[np.bool_],  # valid_hit_mask
]:
    """Exact 3D ray-surface intersection (Newton's method) + law-of-reflection to monitor plane."""
    cam = calibration.camera
    mon = calibration.monitor
    z0 = calibration.reference_plane_z_mm
    rays = compute_camera_rays(cam)  # (H, W, 3)

    # Initial ray parameter t for flat plane z_c = z0
    t = z0 / np.maximum(rays[..., 2], 1e-6)
    vx, vy, vz = rays[..., 0], rays[..., 1], rays[..., 2]

    h_val = np.zeros_like(t)
    p_val = np.zeros_like(t)
    q_val = np.zeros_like(t)
    for _ in range(newton_steps):
        x = t * vx
        y = t * vy
        h_val, p_val, q_val = height_fn(x, y)
        # Solve F(t) = t * vz - (z0 - h(t*vx, t*vy)) = 0
        f_val = t * vz - (z0 - h_val)
        df_dt = vz + p_val * vx + q_val * vy
        step = f_val / np.where(np.abs(df_dt) > 1e-6, df_dt, 1.0)
        t = np.clip(t - step, 10.0, 1e6)

    x_hit = t * vx
    y_hit = t * vy
    h_val, p_val, q_val = height_fn(x_hit, y_hit)
    z_hit = z0 - h_val
    m_pts = np.stack([x_hit, y_hit, z_hit], axis=-1)

    # Outward surface normal in Camera frame pointing toward camera: n_c parallel to (-p, -q, -1)
    n_raw = np.stack([-p_val, -q_val, -np.ones_like(p_val)], axis=-1)
    n_c = n_raw / np.linalg.norm(n_raw, axis=-1, keepdims=True)

    # Reflected ray from surface toward monitor: r = v - 2 (v . n) n
    v_dot_n = np.sum(rays * n_c, axis=-1, keepdims=True)
    r_dir = rays - 2.0 * v_dot_n * n_c
    r_dir /= np.maximum(np.linalg.norm(r_dir, axis=-1, keepdims=True), 1e-12)

    # Intersect M + s * r_dir with monitor plane (point t_s, outward normal n_s_out)
    n_s_out = calibration.screen_pose.screen_normal_in_camera  # (3,)
    t_s = calibration.screen_pose.t
    r_s = calibration.screen_pose.R

    denom = np.einsum("hwk,k->hw", r_dir, n_s_out)
    numer = np.einsum("hwk,k->hw", t_s[None, None, :] - m_pts, n_s_out)
    # Ray must strike the front emitting face (denom < 0) with positive travel s > 0
    s_hit = np.where(denom < -1e-6, numer / np.where(np.abs(denom) > 1e-6, denom, -1.0), -1.0)
    scr_pts_c = m_pts + s_hit[..., None] * r_dir

    # Transform back to Screen frame S: P_s = R_s^T (P_c - t_s)
    scr_pts_s = np.einsum("ji,hwj->hwi", r_s, scr_pts_c - t_s[None, None, :])
    sx_px = scr_pts_s[..., 0] / mon.pixel_pitch_x_mm
    sy_px = scr_pts_s[..., 1] / mon.pixel_pitch_y_mm

    in_screen = (
        (s_hit > 0.0)
        & (denom < -1e-6)
        & (sx_px >= 0.0)
        & (sx_px <= mon.width_px - 1.0)
        & (sy_px >= 0.0)
        & (sy_px <= mon.height_px - 1.0)
    )
    if surface_mask_fn is not None:
        in_screen = in_screen & surface_mask_fn(x_hit, y_hit)

    return x_hit, y_hit, h_val, p_val, q_val, sx_px, sy_px, in_screen


def simulate_deflectometry_capture(
    height_fn: HeightFunc,
    calibration: SystemCalibration,
    fringe_config: FringePatternConfig | None = None,
    monitor_gamma: float = 2.2,
    linearizer: MonitorLinearizer | None = None,
    reflectivity: float = 0.85,
    ambient_level: float = 0.04,
    metallic_flake_std: float = 0.0,
    noise_std: float = 0.004,
    stain_map: NDArray[np.float64] | None = None,
    defect_mask: NDArray[np.bool_] | None = None,
    surface_mask_fn: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.bool_]]
    | None = None,
    seed: int = 42,
) -> SimulatedDeflectometryScene:
    """Simulate a full multi-frequency N-step PMD capture + plain photo via exact 3D ray-tracing."""
    rng = np.random.default_rng(seed)
    cfg = fringe_config or FringePatternConfig()
    mon = calibration.monitor

    x_hit, y_hit, h_val, p_val, q_val, sx_px, sy_px, valid = raytrace_surface_to_screen(
        height_fn=height_fn,
        calibration=calibration,
        surface_mask_fn=surface_mask_fn,
    )
    h_img, w_img = x_hit.shape

    # Optional metallic clearcoat flake sparkle (adds spatially static DC scatter)
    base_dc = np.full((h_img, w_img), ambient_level, dtype=np.float64)
    if metallic_flake_std > 0.0:
        flakes = rng.normal(0.0, metallic_flake_std, size=(h_img, w_img))
        base_dc = np.clip(base_dc + flakes, 0.0, 0.5)

    # Stain/discoloration modifies diffuse/albedo appearance in plain photo and local reflectance
    stain = np.zeros((h_img, w_img), dtype=np.float64) if stain_map is None else stain_map

    # Pre-compute 1D linear sampling indices along monitor X and Y axes
    # (fringe patterns vary purely along X for vertical stripes and purely along Y for horizontal)
    sx_c = np.clip(sx_px, 0.0, mon.width_px - 1.0001)
    sy_c = np.clip(sy_px, 0.0, mon.height_px - 1.0001)
    x0 = np.floor(sx_c).astype(np.int64)
    y0 = np.floor(sy_c).astype(np.int64)
    wx = sx_c - x0
    wy = sy_c - y0

    u_grid = np.arange(mon.width_px, dtype=np.float64) / float(mon.width_px)
    v_grid = np.arange(mon.height_px, dtype=np.float64) / float(mon.height_px)
    a_val = 0.5 * (cfg.min_intensity + cfg.max_intensity)
    b_val = 0.5 * (cfg.max_intensity - cfg.min_intensity)

    def _sample_1d_fringe(
        axis: Literal["x", "y"],
        freq: float,
        delta: float,
    ) -> NDArray[np.float64]:
        coord = u_grid if axis == "x" else v_grid
        lin_1d = a_val + b_val * np.cos(2.0 * np.pi * freq * coord - delta)
        if linearizer is not None:
            cmd_u8 = linearizer.apply_uint8(lin_1d)
        else:
            cmd_u8 = np.clip(np.round(lin_1d * 255.0), 0, 255).astype(np.uint8)
        emitted_1d = simulate_monitor_emission(
            cmd_u8.astype(np.float64) / 255.0,
            gamma=monitor_gamma,
        )
        if axis == "x":
            return (1.0 - wx) * emitted_1d[x0] + wx * emitted_1d[x0 + 1]
        return (1.0 - wy) * emitted_1d[y0] + wy * emitted_1d[y0 + 1]

    shifts = [2.0 * np.pi * k / cfg.num_steps for k in range(cfg.num_steps)]
    captures: dict[tuple[Literal["x", "y"], int], list[NDArray[np.float64]]] = {}
    refl_scale = np.clip(reflectivity * (1.0 - 0.15 * stain), 0.05, 1.0)
    for axis in ("x", "y"):
        ax: Literal["x", "y"] = axis
        for freq in cfg.frequencies:
            frames: list[NDArray[np.float64]] = []
            for delta in shifts:
                reflected = _sample_1d_fringe(ax, float(freq), delta)
                img = np.where(valid, base_dc + refl_scale * reflected, 0.02)
                if noise_std > 0.0:
                    img = img + rng.normal(0.0, noise_std, size=img.shape)
                frames.append(np.clip(img, 0.0, 1.0))
            captures[(ax, freq)] = frames

    # Simulate a realistic plain inspection photo (smooth room lighting + soft directional sheen +
    # stain/discoloration + subtle specular gradient from surface tilt).
    # Subtle micro-dents (~30 um) barely tilt the normal (~0.005 rad), creating almost zero
    # visibility under broad diffuse room illumination, while stains/deep scratches show clearly!
    n_raw = np.stack([-p_val, -q_val, -np.ones_like(p_val)], axis=-1)
    n_c = n_raw / np.linalg.norm(n_raw, axis=-1, keepdims=True)
    # Broad overhead room light direction (diffuse + gentle specular falloff)
    light_dir = np.array([0.25, -0.40, -0.88], dtype=np.float64)
    light_dir /= np.linalg.norm(light_dir)
    lambert = np.clip(np.einsum("hwk,k->hw", n_c, light_dir), 0.0, 1.0)
    # Soft studio reflection gradient (low spatial frequency, realistic for plain camera photo)
    studio_grad = 0.50 + 0.25 * lambert + 0.06 * np.sin(0.015 * x_hit + 0.01 * y_hit)
    if metallic_flake_std > 0.0:
        studio_grad = studio_grad + rng.normal(
            0.0, metallic_flake_std * 1.5, size=studio_grad.shape
        )
    plain = np.where(valid, studio_grad * (1.0 - 0.35 * stain), 0.08)
    if noise_std > 0.0:
        plain = plain + rng.normal(0.0, noise_std * 1.5, size=plain.shape)
    plain = np.clip(plain, 0.0, 1.0)

    d_mask = (
        np.zeros((h_img, w_img), dtype=bool)
        if defect_mask is None
        else np.asarray(defect_mask, dtype=bool)
    )

    return SimulatedDeflectometryScene(
        captures=captures,
        plain_photo=plain,
        gt_x_mm=x_hit,
        gt_y_mm=y_hit,
        gt_height_mm=h_val,
        gt_slope_p=p_val,
        gt_slope_q=q_val,
        gt_valid_mask=valid,
        defect_mask=d_mask,
    )


def make_dented_flat_surface(
    dents: list[tuple[float, float, float, float]] | None = None,
    base_tilt_x: float = 0.0,
    base_tilt_y: float = 0.0,
) -> HeightFunc:
    """Analytical glossy flat surface (e.g. phone back / glass) with Gaussian dents/bumps.

    Args:
        dents: List of (cx_mm, cy_mm, amplitude_mm, sigma_mm). Negative amplitude = concave dent,
            positive amplitude = convex bump.
    """
    dent_list = (
        dents
        if dents is not None
        else [
            (-22.0, -10.0, -0.065, 7.5),  # 65 um subtle dent
            (24.0, 12.0, -0.035, 5.5),  # 35 um micro-dent
            (2.0, -20.0, 0.045, 6.0),  # 45 um subtle bump
        ]
    )

    def _fn(
        x: NDArray[np.float64],
        y: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        h = base_tilt_x * x + base_tilt_y * y
        hx = np.full_like(x, base_tilt_x, dtype=np.float64)
        hy = np.full_like(y, base_tilt_y, dtype=np.float64)
        for cx, cy, amp, sig in dent_list:
            dx = x - cx
            dy = y - cy
            inv_s2 = 1.0 / (sig * sig)
            g = amp * np.exp(-0.5 * (dx * dx + dy * dy) * inv_s2)
            h = h + g
            hx = hx + g * (-dx * inv_s2)
            hy = hy + g * (-dy * inv_s2)
        return h, hx, hy

    return _fn


def make_clear_tape_staircase_surface(
    layer_thickness_mm: float = 0.050,
    layer_counts: tuple[int, ...] = (1, 2, 3, 4),
    strip_centers_x_mm: tuple[float, ...] = (-36.0, -12.0, 12.0, 36.0),
    strip_width_mm: float = 14.0,
    strip_half_length_y_mm: float = 34.0,
    edge_softness_mm: float = 1.2,
    base_tilt_x: float = 0.002,
    base_tilt_y: float = -0.001,
) -> HeightFunc:
    """Analytical clear-tape strips on flat glass (Rung 4), each layer ~= 0.050 mm thick.

    Models realistic smooth adhesive edge transitions using a logistic/tanh roll-off of width
    `edge_softness_mm`, leaving bare glass exposed around and between strips as reference.
    """
    if len(layer_counts) != len(strip_centers_x_mm):
        raise ValueError("layer_counts and strip_centers_x_mm must have equal length.")

    half_w = 0.5 * strip_width_mm
    k_edge = 2.0 / max(edge_softness_mm, 0.2)

    def _box_smooth(
        x: NDArray[np.float64],
        y: NDArray[np.float64],
        cx: float,
    ) -> NDArray[np.float64]:
        # Smooth 2D flat-top strip via product of sigmoids
        sx_l = 1.0 / (1.0 + np.exp(-k_edge * (x - (cx - half_w))))
        sx_r = 1.0 / (1.0 + np.exp(-k_edge * ((cx + half_w) - x)))
        sy_t = 1.0 / (1.0 + np.exp(-k_edge * (y + strip_half_length_y_mm)))
        sy_b = 1.0 / (1.0 + np.exp(-k_edge * (strip_half_length_y_mm - y)))
        return sx_l * sx_r * sy_t * sy_b

    def _height_only(x: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.float64]:
        h = base_tilt_x * x + base_tilt_y * y
        for layers, cx in zip(layer_counts, strip_centers_x_mm, strict=True):
            h = h + (float(layers) * layer_thickness_mm) * _box_smooth(x, y, cx)
        return h

    return numerical_height_func(_height_only, eps_mm=1e-3)


def make_motorcycle_tank_surface(
    radius_x_mm: float = 260.0,
    radius_y_mm: float = 420.0,
    asymmetry_cubic: float = 1.8e-7,
    defects: list[dict[str, float | str]] | None = None,
    orange_peel_amp_mm: float = 0.0022,
    orange_peel_patch_center: tuple[float, float] = (-22.0, 12.0),
    orange_peel_patch_sigma_mm: float = 14.0,
) -> tuple[HeightFunc, Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.bool_]]]:
    """Analytical doubly-curved motorcycle fuel tank shell with realistic paint-line defects.

    Base form is a smooth asymmetric convex teardrop dome (R_x ~ 260 mm across the tank width,
    R_y ~ 420 mm along the spine) with:
      - Shallow hail/door ding (concave ~65 um dent)
      - Subtle micro-dent (~38 um)
      - Clearcoat dust nib (convex ~34 um sharp bump)
      - Localized clearcoat orange-peel waviness patch (wavelength ~2.5 mm)
      - Fine clearcoat scratch groove (~24 um deep)
    """
    defect_specs: list[dict[str, float | str]] = (
        defects
        if defects is not None
        else [
            {"kind": "dent", "cx": -16.0, "cy": -10.0, "amp_mm": -0.065, "sigma_mm": 5.2},
            {"kind": "dent", "cx": 14.0, "cy": 13.0, "amp_mm": -0.038, "sigma_mm": 4.2},
            {"kind": "dust_nib", "cx": -6.0, "cy": 14.0, "amp_mm": 0.034, "sigma_mm": 2.3},
            {
                "kind": "scratch",
                "x0": 4.0,
                "y0": -17.0,
                "x1": 24.0,
                "y1": -2.0,
                "depth_mm": 0.024,
                "width_mm": 1.15,
            },
        ]
    )

    def _height_only(x: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.float64]:
        # Convex macro teardrop dome (height > 0 at crown, curving away from camera toward edges)
        # Note: Keep peak curvature well within monitor angular FOV so full tank patch reflects!
        h = (
            -(x * x) / (2.0 * radius_x_mm)
            - (y * y) / (2.0 * radius_y_mm)
            - asymmetry_cubic * (x * x * y)
            + 0.004 * x
            - 0.002 * y
        )

        # Localized automotive clearcoat orange-peel waviness patch
        if orange_peel_amp_mm > 0.0:
            ox, oy = orange_peel_patch_center
            env = np.exp(-0.5 * ((x - ox) ** 2 + (y - oy) ** 2) / (orange_peel_patch_sigma_mm**2))
            peel = 0.55 * np.sin(2.0 * np.pi * x / 2.8) * np.cos(
                2.0 * np.pi * y / 3.1
            ) + 0.45 * np.sin(2.0 * np.pi * (0.7 * x + 0.7 * y) / 1.9)
            h = h + orange_peel_amp_mm * env * peel

        for spec in defect_specs:
            kind = str(spec["kind"])
            if kind in ("dent", "dust_nib"):
                cx = float(spec["cx"])
                cy = float(spec["cy"])
                amp = float(spec["amp_mm"])
                sig = float(spec["sigma_mm"])
                h = h + amp * np.exp(-0.5 * ((x - cx) ** 2 + (y - cy) ** 2) / (sig * sig))
            elif kind == "scratch":
                x0 = float(spec["x0"])
                y0 = float(spec["y0"])
                x1 = float(spec["x1"])
                y1 = float(spec["y1"])
                depth = float(spec["depth_mm"])
                width = float(spec["width_mm"])
                vx, vy = x1 - x0, y1 - y0
                seg_len2 = max(vx * vx + vy * vy, 1e-6)
                t_proj = np.clip(((x - x0) * vx + (y - y0) * vy) / seg_len2, 0.0, 1.0)
                px = x0 + t_proj * vx
                py = y0 + t_proj * vy
                dist2 = (x - px) ** 2 + (y - py) ** 2
                # Smoothly taper endpoints
                end_taper = np.sin(np.pi * t_proj) ** 0.5
                h = h - depth * end_taper * np.exp(-0.5 * dist2 / (width * width))
        return h

    def _tank_mask(x: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.bool_]:
        # Teardrop tank silhouette within camera view
        return ((x / 46.0) ** 2 + (y / 36.0) ** 2) <= 1.0

    return numerical_height_func(_height_only, eps_mm=1e-3), _tank_mask


def simulate_matte_photometric_scene(
    calibration: SystemCalibration,
    light_patch_centers_px: list[tuple[float, float]],
    image_shape: tuple[int, int] | None = None,
    noise_std: float = 0.005,
    ambient_dark_level: float = 0.02,
    specular_strength: float = 0.08,
    seed: int = 7,
) -> SimulatedPhotometricScene:
    """Simulate a matte stamped metal plate lit by monitor patches (Rung 5, near-field physics).

    Creates a realistic machined matte metal plate featuring:
      - Debossed stamped serial text ("OK-42") ~0.08 mm deep (nearly invisible in plain albedo!)
      - Fine micro-scratches (~0.025-0.045 mm deep) at multiple orientations
      - Subtle spatially varying matte albedo (machining grain + slight oxidation stain)
      - Accurate near-field inverse-square + screen cosine-emitter lighting + sparse specular glints
    """
    rng = np.random.default_rng(seed)
    cam = calibration.camera
    mon = calibration.monitor
    z0 = calibration.reference_plane_z_mm
    h_img, w_img = image_shape if image_shape is not None else (cam.height_px, cam.width_px)

    # Physical surface grid (mm) at nominal z0
    dx_mm = z0 / cam.fx
    dy_mm = z0 / cam.fy
    yy_px, xx_px = np.mgrid[0:h_img, 0:w_img].astype(np.float64)
    x_mm = (xx_px - (w_img - 1) / 2.0) * dx_mm
    y_mm = (yy_px - (h_img - 1) / 2.0) * dy_mm

    # Build stamped text ("OK-42") & fine scratches on height map (mm)
    height = np.zeros((h_img, w_img), dtype=np.float64)
    feature_mask = np.zeros((h_img, w_img), dtype=bool)

    # Render crisp geometric stamped letters using cv2.putText then Gaussian-bevel into physical height
    import cv2

    text_canvas = np.zeros((h_img, w_img), dtype=np.uint8)
    font_scale = max(0.7, w_img / 340.0)
    thickness = max(2, round(w_img / 140.0))
    text_str = "LOT-42"
    (tw, th), _ = cv2.getTextSize(text_str, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    org = ((w_img - tw) // 2, int(0.45 * h_img + th // 2))
    cv2.putText(
        text_canvas,
        text_str,
        org,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        255,
        thickness,
        lineType=cv2.LINE_AA,
    )
    stamped_bevel = gaussian_filter(text_canvas.astype(np.float64) / 255.0, sigma=1.4)
    height -= 0.14 * stamped_bevel  # 140 um deep stamped characters
    feature_mask |= stamped_bevel > 0.15

    # Add fine linear & curved scratches (35-60 um deep)
    scratches = [
        (-42.0, 12.0, 38.0, 26.0, 0.060, 0.65),
        (-28.0, -28.0, 32.0, -18.0, 0.045, 0.55),
        (18.0, -30.0, 42.0, 24.0, 0.050, 0.55),
    ]
    for x0, y0, x1, y1, depth, width in scratches:
        vx, vy = x1 - x0, y1 - y0
        l2 = max(vx * vx + vy * vy, 1e-6)
        tp = np.clip(((x_mm - x0) * vx + (y_mm - y0) * vy) / l2, 0.0, 1.0)
        px = x0 + tp * vx
        py = y0 + tp * vy
        dist2 = (x_mm - px) ** 2 + (y_mm - py) ** 2
        groove = depth * np.exp(-0.5 * dist2 / (width * width))
        height -= groove
        feature_mask |= groove > (0.25 * depth)

    # Compute exact surface slopes and camera-frame normals n_c = normalize(-p, -q, -1)
    p = np.asarray(np.gradient(height, dx_mm, axis=1), dtype=np.float64)
    q = np.asarray(np.gradient(height, dy_mm, axis=0), dtype=np.float64)
    n_raw = np.stack([-p, -q, -np.ones_like(p)], axis=-1)
    normals_c = n_raw / np.linalg.norm(n_raw, axis=-1, keepdims=True)

    # Realistic brushed matte metal albedo (slightly mottled, independent of stamped geometry!)
    albedo = 0.62 + 0.06 * np.sin(0.06 * x_mm) * np.cos(0.05 * y_mm)
    albedo += gaussian_filter(rng.normal(0.0, 0.03, size=(h_img, w_img)), sigma=3.0)
    albedo = np.clip(albedo, 0.35, 0.85)

    # 3D surface positions in Camera frame C
    surf_pts = np.stack([x_mm, y_mm, z0 - height], axis=-1)
    view_dir = -surf_pts / np.maximum(np.linalg.norm(surf_pts, axis=-1, keepdims=True), 1e-9)

    # 3D monitor light patch centers in Camera frame C
    lx_px = np.asarray([pt[0] for pt in light_patch_centers_px], dtype=np.float64)
    ly_px = np.asarray([pt[1] for pt in light_patch_centers_px], dtype=np.float64)
    light_pos = calibration.screen_pose.screen_px_to_camera_mm(lx_px, ly_px, mon)  # (M, 3)
    scr_normal = calibration.screen_pose.screen_normal_in_camera
    light_normals = np.broadcast_to(scr_normal[None, :], light_pos.shape).copy()

    # Reference distance scale so intensities sit nicely in [0.1, 0.9]
    ref_dist2 = float(z0 * z0)

    dark_frame = np.clip(
        ambient_dark_level + rng.normal(0.0, noise_std * 0.5, size=(h_img, w_img)),
        0.0,
        1.0,
    )

    images: list[NDArray[np.float64]] = []
    for m_idx in range(light_pos.shape[0]):
        vec = light_pos[m_idx][None, None, :] - surf_pts  # surface -> light
        dist2 = np.sum(vec * vec, axis=-1)
        dist = np.sqrt(np.maximum(dist2, 1e-6))
        l_dir = vec / dist[..., None]

        # Cosine emitter falloff of monitor patch: (-l_dir) . n_screen_out
        cos_emit = np.clip(np.einsum("hwk,k->hw", -l_dir, scr_normal), 0.0, 1.0)
        irradiance = ref_dist2 * cos_emit / np.maximum(dist2, 1.0)

        # Lambertian shading
        n_dot_l = np.clip(np.sum(normals_c * l_dir, axis=-1), 0.0, 1.0)
        diffuse = albedo * irradiance * n_dot_l

        # Localized Blinn-Phong metallic glint to test IRLS outlier rejection
        half_vec = l_dir + view_dir
        half_vec /= np.maximum(np.linalg.norm(half_vec, axis=-1, keepdims=True), 1e-9)
        spec = (
            specular_strength
            * irradiance
            * (np.clip(np.sum(normals_c * half_vec, axis=-1), 0.0, 1.0) ** 120.0)
        )

        img = ambient_dark_level + diffuse + spec + rng.normal(0.0, noise_std, size=(h_img, w_img))
        images.append(np.clip(img, 0.0, 1.0))

    # Plain diffuse overhead photo (uniform screen illumination -> sum/mean of all patches):
    # Stamped text & shallow scratches nearly vanish under uniform lighting!
    plain_photo = np.clip(np.mean(images, axis=0), 0.0, 1.0)

    return SimulatedPhotometricScene(
        images=images,
        dark_frame=dark_frame,
        light_positions_camera_mm=light_pos,
        light_normals_camera=light_normals,
        gt_x_mm=x_mm,
        gt_y_mm=y_mm,
        gt_height_mm=height,
        gt_normals_camera=normals_c,
        gt_albedo=albedo,
        plain_photo=plain_photo,
        feature_mask=feature_mask,
    )
