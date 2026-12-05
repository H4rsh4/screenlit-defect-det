"""Tests for Rung 4 (Clear Tape Detection Limit) and Rung 5 (Matte Photometric Stereo)."""

from __future__ import annotations

import numpy as np

from surface_detection.calibration import build_manual_system_calibration
from surface_detection.detection_limit import run_simulated_tape_experiment
from surface_detection.models import CameraIntrinsics, MonitorSpec
from surface_detection.photometric_stereo import (
    compute_feature_contrast_snr,
    generate_monitor_patch_layout,
    reconstruct_photometric_stereo,
)
from surface_detection.simulator import simulate_matte_photometric_scene


def test_clear_tape_staircase_detection_limit_accuracy() -> None:
    cal = build_manual_system_calibration(
        monitor=MonitorSpec(width_px=960, height_px=540, width_mm=527.0, height_mm=296.5),
        camera=CameraIntrinsics.from_fov(180, 135, horizontal_fov_deg=22.0),
        screen_center_camera_mm=(0.0, 10.0, 0.0),
        reference_plane_z_mm=500.0,
    )
    outputs, _, _, _ = run_simulated_tape_experiment(
        calibration=cal,
        layer_thickness_mm=0.050,
        layer_counts=(1, 2, 3, 4),
        noise_std=0.003,
        seed=42,
    )
    rep = outputs.report

    # Linearity across 1, 2, 3, 4 layers (50, 100, 150, 200 um)
    assert rep.linearity_r2 > 0.995
    assert 44.0 <= rep.estimated_um_per_layer <= 56.0
    # 3-sigma Limit of Detection must be comfortably below a single 50 um tape layer
    assert rep.lod_3sigma_um < 25.0
    assert rep.layers[0].snr > 5.0
    for m in rep.layers:
        assert abs(m.error_um) < 12.0


def test_photometric_stereo_recovers_normals_and_reveals_stamped_text() -> None:
    cal = build_manual_system_calibration(
        monitor=MonitorSpec(width_px=960, height_px=540, width_mm=527.0, height_mm=296.5),
        camera=CameraIntrinsics.from_fov(180, 135, horizontal_fov_deg=24.0),
        screen_center_camera_mm=(0.0, 10.0, 0.0),
        reference_plane_z_mm=300.0,
    )
    patches = generate_monitor_patch_layout(cal.monitor, layout="grid3x3")
    centers = [(p.center_x_px, p.center_y_px) for p in patches]

    scene = simulate_matte_photometric_scene(
        calibration=cal,
        light_patch_centers_px=centers,
        noise_std=0.004,
        specular_strength=0.08,
        seed=7,
    )
    res = reconstruct_photometric_stereo(
        images=scene.images,
        light_positions_camera_mm=scene.light_positions_camera_mm,
        calibration=cal,
        dark_frame=scene.dark_frame,
    )

    assert float(np.mean(res.valid_mask)) > 0.98
    cos_ang = np.clip(np.sum(res.normals_camera * scene.gt_normals_camera, axis=-1), -1.0, 1.0)
    mean_ang_err_deg = float(np.mean(np.rad2deg(np.arccos(cos_ang[res.valid_mask]))))
    # Near-field + Huber IRLS must recover normals accurately despite specular glints
    assert mean_ang_err_deg < 2.0

    # Stamped text & fine scratches must stand out strongly vs. plain uniform-lit photo
    plain_snr = compute_feature_contrast_snr(scene.plain_photo, scene.feature_mask, res.valid_mask)
    feat_snr = compute_feature_contrast_snr(
        res.feature_enhancement, scene.feature_mask, res.valid_mask
    )
    assert feat_snr > plain_snr * 2.0
    assert feat_snr > 5.0
