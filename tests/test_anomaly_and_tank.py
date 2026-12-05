"""Tests for Rung 6 (Anomaly Detector Comparison) and Rung 7 (Curved Motorcycle Tank)."""

from __future__ import annotations

import pytest

from surface_detection.anomaly import (
    evaluate_detector_comparison,
    generate_inspection_benchmark_dataset,
)
from surface_detection.calibration import build_manual_system_calibration
from surface_detection.curved_surface import inspect_curved_painted_surface
from surface_detection.deflectometry import FringePatternConfig, decode_deflectometry_phase
from surface_detection.geometry import reconstruct_surface_from_phase
from surface_detection.linearization import MonitorLinearizer
from surface_detection.models import CameraIntrinsics, MonitorSpec
from surface_detection.simulator import make_motorcycle_tank_surface, simulate_deflectometry_capture


def test_anomaly_comparison_curvature_beats_plain_on_geometric_defects() -> None:
    # Fast PatchMahalanobis verification across all 4 defect categories
    dataset = generate_inspection_benchmark_dataset(
        image_size=(64, 80),
        num_train_ok=10,
        num_test_ok=6,
        num_per_defect_category=4,
        noise_std=0.003,
        seed=123,
    )
    report, _ = evaluate_detector_comparison(
        dataset,
        model_type="patch_mahalanobis",
        modalities=("plain_photo", "curvature_map", "fused"),
        seed=123,
    )

    by_mod = {m.modality: m for m in report.modalities}
    plain_cats = {c.category: c.image_auroc for c in by_mod["plain_photo"].per_category}
    curv_cats = {c.category: c.image_auroc for c in by_mod["curvature_map"].per_category}
    fused_cats = {c.category: c.image_auroc for c in by_mod["fused"].per_category}

    # Curvature maps crush plain photos on micro-dents & waviness
    assert curv_cats["micro_dent"] >= 0.90
    assert curv_cats["waviness"] >= 0.90
    assert curv_cats["micro_dent"] > plain_cats["micro_dent"] + 0.15

    # Plain photos catch pure photometric stains well
    assert plain_cats["stain"] >= 0.85

    # Fused modality catches BOTH geometric and photometric defects
    assert by_mod["fused"].image_auroc >= 0.85
    assert fused_cats["micro_dent"] >= 0.85
    assert fused_cats["stain"] >= 0.85


@pytest.mark.slow
def test_pytorch_conv_autoencoder_detector_comparison() -> None:
    dataset = generate_inspection_benchmark_dataset(
        image_size=(64, 80),
        num_train_ok=12,
        num_test_ok=6,
        num_per_defect_category=4,
        noise_std=0.003,
        seed=42,
    )
    report, _ = evaluate_detector_comparison(
        dataset,
        model_type="conv_autoencoder",
        modalities=("plain_photo", "curvature_map", "fused"),
        epochs=30,
        seed=42,
    )
    by_mod = {m.modality: m for m in report.modalities}
    curv_cats = {c.category: c.image_auroc for c in by_mod["curvature_map"].per_category}
    plain_cats = {c.category: c.image_auroc for c in by_mod["plain_photo"].per_category}

    assert curv_cats["micro_dent"] >= 0.85
    assert curv_cats["micro_dent"] > plain_cats["micro_dent"]
    assert by_mod["fused"].image_auroc >= 0.85


def test_curved_motorcycle_tank_form_removal_and_defect_classification() -> None:
    cal = build_manual_system_calibration(
        monitor=MonitorSpec(width_px=960, height_px=540, width_mm=620.0, height_mm=360.0),
        camera=CameraIntrinsics.from_fov(200, 150, horizontal_fov_deg=16.0),
        screen_center_camera_mm=(0.0, 10.0, 210.0),
        reference_plane_z_mm=500.0,
    )
    cfg = FringePatternConfig(num_steps=4, frequencies=[1, 4, 16])
    lin = MonitorLinearizer.from_gamma(2.2)
    tank_fn, tank_mask_fn = make_motorcycle_tank_surface()

    scene = simulate_deflectometry_capture(
        height_fn=tank_fn,
        calibration=cal,
        fringe_config=cfg,
        monitor_gamma=2.2,
        linearizer=lin,
        reflectivity=0.78,
        ambient_level=0.06,
        metallic_flake_std=0.01,
        noise_std=0.003,
        surface_mask_fn=tank_mask_fn,
        seed=99,
    )
    pm = decode_deflectometry_phase(scene.captures, cal.monitor, cfg.frequencies)
    recon = reconstruct_surface_from_phase(
        pm, cal, num_iterations=4, integration_method="southwell"
    )
    analysis = inspect_curved_painted_surface(recon, poly_degree=4)
    rep = analysis.report

    # Macro curved tank dome has several millimeters of sag, cleanly separated from um defects
    assert rep.macro_sag_mm > 4.0
    assert 0.0 < rep.waviness.doi_proxy_score < 100.0
    assert rep.waviness.short_wave_rms_um > 0.2

    # Must detect concave dent(s) and convex dust nib with correct signs
    kinds = [d.kind for d in rep.defects]
    assert "dent" in kinds
    assert "dust_nib" in kinds
    for d in rep.defects:
        if d.kind == "dent":
            assert d.peak_height_um < -15.0
        elif d.kind == "dust_nib":
            assert d.peak_height_um > 12.0
