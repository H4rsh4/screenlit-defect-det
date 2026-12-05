"""Rung 4: Detection-limit metrology using layers of clear tape on glass (~0.05 mm/layer).

Measures calibrated step heights from a reconstructed height map after fitting & removing
the bare-glass reference plane, quantifies linearity against nominal tape thickness,
measures the bare-glass noise floor sigma_z, and computes 3-sigma / 5-sigma Limits of Detection.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field

from surface_detection.deflectometry import FringePatternConfig, decode_deflectometry_phase
from surface_detection.geometry import reconstruct_surface_from_phase
from surface_detection.linearization import MonitorLinearizer
from surface_detection.models import SystemCalibration
from surface_detection.simulator import (
    make_clear_tape_staircase_surface,
    simulate_deflectometry_capture,
)


class TapeLayerMeasurement(BaseModel):
    """Measured step height statistics for a single clear-tape stack."""

    num_layers: int = Field(ge=1)
    nominal_height_um: float
    measured_height_um: float
    measured_std_um: float
    error_um: float
    snr: float


class DetectionLimitReport(BaseModel):
    """Complete Rung 4 detection-limit characterization report."""

    nominal_layer_thickness_um: float
    noise_floor_rms_um: float
    lod_3sigma_um: float
    lod_5sigma_um: float
    lod_3sigma_layers: float
    estimated_um_per_layer: float
    linearity_r2: float
    layers: list[TapeLayerMeasurement]


@dataclass(frozen=True)
class TapeAnalysisOutputs:
    """Report plus detrended height map (um) for plotting."""

    report: DetectionLimitReport
    detrended_height_um: NDArray[np.float64]
    reference_mask: NDArray[np.bool_]
    layer_masks: dict[int, NDArray[np.bool_]]


def fit_and_subtract_reference_plane(
    x_mm: NDArray[np.float64],
    y_mm: NDArray[np.float64],
    height_mm: NDArray[np.float64],
    reference_mask: NDArray[np.bool_],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Fit plane z = c0 + cx*x + cy*y strictly on bare-glass `reference_mask` and subtract it."""
    mask = reference_mask & np.isfinite(height_mm)
    if int(np.sum(mask)) < 10:
        raise ValueError("Reference bare-glass mask must contain at least 10 valid pixels.")

    a_mat = np.column_stack([np.ones(int(np.sum(mask)), dtype=np.float64), x_mm[mask], y_mm[mask]])
    coeffs, _, _, _ = np.linalg.lstsq(a_mat, height_mm[mask], rcond=None)
    plane = coeffs[0] + coeffs[1] * x_mm + coeffs[2] * y_mm
    return height_mm - plane, coeffs


def analyze_tape_steps(
    x_mm: NDArray[np.float64],
    y_mm: NDArray[np.float64],
    height_mm: NDArray[np.float64],
    valid_mask: NDArray[np.bool_],
    reference_mask: NDArray[np.bool_],
    layer_masks: dict[int, NDArray[np.bool_]],
    nominal_layer_thickness_mm: float = 0.050,
) -> TapeAnalysisOutputs:
    """Measure clear-tape layer heights, noise floor, linearity, and detection limit (LoD)."""
    ref = reference_mask & valid_mask
    detrended_mm, _ = fit_and_subtract_reference_plane(x_mm, y_mm, height_mm, ref)
    detrended_um = np.where(valid_mask, detrended_mm * 1000.0, 0.0)

    # Bare-glass RMS height noise floor (um)
    ref_vals = detrended_um[ref]
    noise_floor_um = float(np.sqrt(np.mean(ref_vals**2)))
    noise_safe = max(noise_floor_um, 1e-6)

    nom_um = nominal_layer_thickness_mm * 1000.0
    measurements: list[TapeLayerMeasurement] = []
    clean_masks: dict[int, NDArray[np.bool_]] = {}

    for layers in sorted(layer_masks.keys()):
        m = layer_masks[layers] & valid_mask
        if int(np.sum(m)) < 5:
            raise ValueError(f"Mask for {layers} tape layers has fewer than 5 valid pixels.")
        clean_masks[layers] = m
        vals = detrended_um[m]
        meas_um = float(np.median(vals))
        std_um = float(np.std(vals))
        expected = float(layers) * nom_um
        measurements.append(
            TapeLayerMeasurement(
                num_layers=layers,
                nominal_height_um=expected,
                measured_height_um=meas_um,
                measured_std_um=std_um,
                error_um=meas_um - expected,
                snr=meas_um / noise_safe,
            )
        )

    xs = np.asarray([0.0] + [float(m.num_layers) for m in measurements], dtype=np.float64)
    ys = np.asarray([0.0] + [m.measured_height_um for m in measurements], dtype=np.float64)
    slope, intercept = np.polyfit(xs, ys, 1)
    y_pred = slope * xs + intercept
    ss_res = float(np.sum((ys - y_pred) ** 2))
    ss_tot = float(np.sum((ys - np.mean(ys)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)

    lod_3 = 3.0 * noise_floor_um
    lod_5 = 5.0 * noise_floor_um

    report = DetectionLimitReport(
        nominal_layer_thickness_um=nom_um,
        noise_floor_rms_um=noise_floor_um,
        lod_3sigma_um=lod_3,
        lod_5sigma_um=lod_5,
        lod_3sigma_layers=lod_3 / nom_um,
        estimated_um_per_layer=float(slope),
        linearity_r2=r2,
        layers=measurements,
    )

    return TapeAnalysisOutputs(
        report=report,
        detrended_height_um=detrended_um,
        reference_mask=ref,
        layer_masks=clean_masks,
    )


def run_simulated_tape_experiment(
    calibration: SystemCalibration,
    layer_thickness_mm: float = 0.050,
    layer_counts: tuple[int, ...] = (1, 2, 3, 4),
    noise_std: float = 0.004,
    monitor_gamma: float = 2.2,
    seed: int = 42,
) -> tuple[TapeAnalysisOutputs, NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Run the complete simulated Rung 4 clear-tape-on-glass metrology benchmark.

    Returns:
        (TapeAnalysisOutputs, x_mm, y_mm, gt_detrended_um)
    """
    strip_centers = tuple(np.linspace(-36.0, 36.0, len(layer_counts)).tolist())
    strip_width = 13.0
    strip_half_len = 32.0

    height_fn = make_clear_tape_staircase_surface(
        layer_thickness_mm=layer_thickness_mm,
        layer_counts=layer_counts,
        strip_centers_x_mm=strip_centers,
        strip_width_mm=strip_width,
        strip_half_length_y_mm=strip_half_len,
        edge_softness_mm=1.2,
    )
    linearizer = MonitorLinearizer.from_gamma(monitor_gamma)
    fringe_cfg = FringePatternConfig(num_steps=4, frequencies=[1, 4, 16])

    scene = simulate_deflectometry_capture(
        height_fn=height_fn,
        calibration=calibration,
        fringe_config=fringe_cfg,
        monitor_gamma=monitor_gamma,
        linearizer=linearizer,
        noise_std=noise_std,
        seed=seed,
    )
    phase_map = decode_deflectometry_phase(
        scene.captures,
        monitor=calibration.monitor,
        frequencies=fringe_cfg.frequencies,
    )
    recon = reconstruct_surface_from_phase(
        phase_map,
        calibration=calibration,
        num_iterations=3,
        integration_method="southwell",
    )

    x = recon.x_mm
    y = recon.y_mm

    # Interior ROI masks for each tape plateau (well inside the smooth edge rolloff)
    layer_masks: dict[int, NDArray[np.bool_]] = {}
    any_tape = np.zeros_like(recon.valid_mask, dtype=bool)
    for layers, cx in zip(layer_counts, strip_centers, strict=True):
        plateau = (np.abs(x - cx) <= 0.28 * strip_width) & (np.abs(y) <= 0.72 * strip_half_len)
        layer_masks[layers] = plateau
        broad = (np.abs(x - cx) <= 0.80 * strip_width) & (np.abs(y) <= 1.15 * strip_half_len)
        any_tape |= broad

    # Bare glass reference mask (clear margins outside all tape strips and away from image edge)
    edge_margin = np.zeros_like(recon.valid_mask, dtype=bool)
    edge_margin[6:-6, 6:-6] = True
    ref_mask = recon.valid_mask & edge_margin & (~any_tape)

    outputs = analyze_tape_steps(
        x_mm=x,
        y_mm=y,
        height_mm=recon.height_mm,
        valid_mask=recon.valid_mask,
        reference_mask=ref_mask,
        layer_masks=layer_masks,
        nominal_layer_thickness_mm=layer_thickness_mm,
    )

    gt_detrended_mm, _ = fit_and_subtract_reference_plane(
        scene.gt_x_mm, scene.gt_y_mm, scene.gt_height_mm, ref_mask
    )
    gt_detrended_um = np.where(recon.valid_mask, gt_detrended_mm * 1000.0, 0.0)

    return outputs, x, y, gt_detrended_um
