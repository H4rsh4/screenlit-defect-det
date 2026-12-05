"""Tests for Rung 1 (Deflectometry) and Rung 2 (Monitor Gamma Linearization)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from surface_detection.calibration import build_manual_system_calibration
from surface_detection.deflectometry import (
    FringePatternConfig,
    compute_phase_residual,
    compute_wrapped_phase,
    decode_deflectometry_phase,
    generate_fringe_pattern,
    unwrap_multifrequency_phase,
)
from surface_detection.linearization import (
    GammaCalibration,
    MonitorLinearizer,
    analyze_fringe_ripple,
    fit_gamma_curve,
    generate_gamma_calibration_levels,
    simulate_monitor_emission,
)
from surface_detection.models import CameraIntrinsics, MonitorSpec
from surface_detection.simulator import make_dented_flat_surface, simulate_deflectometry_capture


@pytest.mark.parametrize("true_gamma", [1.8, 2.2, 2.6])
@pytest.mark.parametrize("method", ["pchip", "parametric"])
def test_gamma_curve_fit_and_inverse_linearization(
    true_gamma: float,
    method: str,
    tmp_path: Path,
) -> None:
    levels = generate_gamma_calibration_levels(21)
    radiance = simulate_monitor_emission(levels, gamma=true_gamma, black_level=0.02, gain=0.98)
    cal = fit_gamma_curve(levels, radiance, method=method)  # type: ignore[arg-type]

    assert abs(cal.gamma - true_gamma) < 0.02
    assert cal.fit_r2 > 0.9999

    # JSON round-trip check
    cal_path = tmp_path / "gamma.json"
    cal.save_json(cal_path)
    reloaded = GammaCalibration.load_json(cal_path)
    assert reloaded.gamma == pytest.approx(cal.gamma)

    # Verify inverse LUT actually linearizes physical monitor emission
    lin = MonitorLinearizer(reloaded)
    desired = np.linspace(0.05, 0.95, 50)
    cmd = lin.apply_float(desired)
    emitted = simulate_monitor_emission(cmd, gamma=true_gamma, black_level=0.02, gain=0.98)
    emitted_norm = (emitted - 0.02) / 0.98
    assert float(np.max(np.abs(emitted_norm - desired))) < 0.015


def test_linearization_suppresses_4phi_phase_ripple() -> None:
    cal = build_manual_system_calibration(
        monitor=MonitorSpec(width_px=640, height_px=360, width_mm=527.0, height_mm=296.5),
        camera=CameraIntrinsics.from_fov(160, 120, horizontal_fov_deg=22.0),
        screen_center_camera_mm=(0.0, 10.0, 0.0),
        reference_plane_z_mm=500.0,
    )
    flat_fn = make_dented_flat_surface(dents=[])
    cfg = FringePatternConfig(num_steps=4, frequencies=[1, 4, 16])

    levels = generate_gamma_calibration_levels(25)
    measured = simulate_monitor_emission(levels, gamma=2.4)
    gamma_cal = fit_gamma_curve(levels, measured, method="pchip")
    lin = MonitorLinearizer(gamma_cal)

    scene_raw = simulate_deflectometry_capture(
        flat_fn, cal, cfg, monitor_gamma=2.4, linearizer=None, noise_std=0.0, seed=0
    )
    scene_lin = simulate_deflectometry_capture(
        flat_fn, cal, cfg, monitor_gamma=2.4, linearizer=lin, noise_std=0.0, seed=0
    )

    pm_raw = decode_deflectometry_phase(scene_raw.captures, cal.monitor, cfg.frequencies)
    pm_lin = decode_deflectometry_phase(scene_lin.captures, cal.monitor, cfg.frequencies)

    mid = 60
    sl = slice(15, -15)
    rep_raw = analyze_fringe_ripple(
        scene_raw.captures[("x", 16)][0][mid, sl], pm_raw.unwrapped_phase_x[mid, sl]
    )
    rep_lin = analyze_fringe_ripple(
        scene_lin.captures[("x", 16)][0][mid, sl], pm_lin.unwrapped_phase_x[mid, sl]
    )

    # Gamma = 2.4 introduces >10 mrad 4*phi ripple; inverse LUT must crush ripple & THD by >5x
    assert rep_raw.phase_ripple_rms_rad > 0.010
    assert rep_lin.phase_ripple_rms_rad < rep_raw.phase_ripple_rms_rad / 5.0
    assert rep_lin.thd_percent < rep_raw.thd_percent / 4.0


@pytest.mark.parametrize("n_steps", [3, 4, 5, 8])
def test_n_step_wrapped_phase_and_multifrequency_unwrapping(n_steps: int) -> None:
    h, w = 64, 96
    _yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    u_true = (xx + 0.5) / w  # in (0, 1)
    freqs = [1, 4, 16]
    shifts = [2.0 * np.pi * k / n_steps for k in range(n_steps)]

    wrapped: dict[int, np.ndarray] = {}
    for f in freqs:
        frames = [0.5 + 0.4 * np.cos(2.0 * np.pi * f * u_true - d) for d in shifts]
        res = compute_wrapped_phase(frames, modulation_threshold=0.1)
        assert np.all(res.valid_mask)
        assert float(np.max(np.abs(res.background - 0.5))) < 1e-12
        assert float(np.max(np.abs(res.modulation - 0.4))) < 1e-12
        wrapped[f] = res.wrapped_phase

    unwrapped = unwrap_multifrequency_phase(wrapped, freqs)
    expected = 2.0 * np.pi * freqs[-1] * u_true
    assert float(np.max(np.abs(unwrapped - expected))) < 1e-10


def test_phase_residual_exposes_dent_invisible_in_plain_photo() -> None:
    mon = MonitorSpec(width_px=320, height_px=240)
    pat = generate_fringe_pattern(mon, axis="x", frequency=4.0, phase_shift_rad=0.0, as_uint8=True)
    assert pat.shape == (240, 320) and pat.dtype == np.uint8

    h, w = 80, 100
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    carrier = 0.25 * xx + 0.05 * yy + 2.0
    dent_bump = 0.8 * np.exp(-0.5 * ((xx - 50) ** 2 + (yy - 40) ** 2) / 36.0)
    mask = np.ones((h, w), dtype=bool)
    resid = compute_phase_residual(carrier + dent_bump, mask, poly_degree=2)
    assert float(np.max(resid)) > 0.5
    assert float(np.std(resid[:10, :10])) < 0.08
