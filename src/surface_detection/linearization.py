"""Rung 2: Monitor radiometric linearization (gamma curve measurement & inverse LUT).

A monitor with gamma ~= 2.2 distorts sinusoidal deflectometry stripes, introducing
2nd/3rd harmonics that alias into periodic 4*phi phase ripple on every phase, slope,
and height map. Measuring the camera-observed monitor response curve and inverting it
with a LUT restores clean sinusoidal emission.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field
from scipy.interpolate import PchipInterpolator
from scipy.optimize import curve_fit


class GammaCalibration(BaseModel):
    """Serializable monitor gamma calibration and inverse linearization LUT."""

    input_levels: list[float] = Field(description="Normalized display command levels in [0, 1].")
    measured_radiance: list[float] = Field(
        description="Measured camera intensity (dark-offset included) at each input level."
    )
    normalized_radiance: list[float] = Field(
        description="Monotonically normalized radiance in [0, 1]."
    )
    gamma: float = Field(gt=0.0, description="Fitted parametric exponent in a + b * u^gamma.")
    black_level: float = Field(description="Fitted black level offset a.")
    gain: float = Field(gt=0.0, description="Fitted gain scale b.")
    fit_r2: float = Field(description="Coefficient of determination R^2 of the parametric fit.")
    method: Literal["pchip", "parametric"] = Field(
        default="pchip",
        description="Inversion strategy used to construct the 256-entry inverse LUT.",
    )
    inverse_lut_uint8: list[int] = Field(
        min_length=256,
        max_length=256,
        description="256-entry uint8 LUT mapping desired linear intensity [0..255] -> display u8.",
    )
    inverse_lut_float: list[float] = Field(
        min_length=256,
        max_length=256,
        description="256-entry float LUT mapping desired linear intensity [0..1] -> display [0..1].",
    )

    def save_json(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> GammaCalibration:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


@dataclass(frozen=True)
class HarmonicRippleReport:
    """Quantitative measurement of fringe nonlinearity and 4*phi phase ripple."""

    phase_ripple_rms_rad: float
    phase_ripple_p2v_rad: float
    harmonic_2_ratio_db: float
    harmonic_3_ratio_db: float
    thd_percent: float


def generate_gamma_calibration_levels(num_levels: int = 17) -> NDArray[np.float64]:
    """Generate evenly spaced normalized display levels in [0, 1] for gamma calibration."""
    if num_levels < 5:
        raise ValueError("num_levels must be at least 5 for reliable gamma fitting.")
    return np.linspace(0.0, 1.0, num_levels, dtype=np.float64)


def generate_uniform_gray_pattern(
    width_px: int,
    height_px: int,
    level_01: float,
    border_px: int = 0,
) -> NDArray[np.uint8]:
    """Generate an 8-bit uniform gray screen patch for radiometric calibration."""
    val = int(np.clip(np.round(level_01 * 255.0), 0, 255))
    img = np.full((height_px, width_px), val, dtype=np.uint8)
    if border_px > 0 and 2 * border_px < min(height_px, width_px):
        # Optional dark outer frame reduces room-bounce stray light
        framed = np.zeros((height_px, width_px), dtype=np.uint8)
        framed[border_px:-border_px, border_px:-border_px] = val
        return framed
    return img


def measure_roi_means(
    images: Sequence[NDArray[Any]],
    roi: tuple[int, int, int, int] | None = None,
) -> NDArray[np.float64]:
    """Compute mean intensity inside an ROI (y0, y1, x0, x1) across calibration frames.

    If `roi` is None, uses the central 40% box of each image to avoid edge vignetting.
    """
    if not images:
        raise ValueError("images list must not be empty.")
    means = []
    for img in images:
        arr = np.asarray(img, dtype=np.float64)
        if arr.ndim == 3:
            arr = arr.mean(axis=-1)
        h, w = arr.shape
        if roi is None:
            y0, y1 = int(0.3 * h), int(0.7 * h)
            x0, x1 = int(0.3 * w), int(0.7 * w)
        else:
            y0, y1, x0, x1 = roi
        means.append(float(arr[y0:y1, x0:x1].mean()))
    return np.asarray(means, dtype=np.float64)


def _isotonic_nondecreasing(y: NDArray[np.float64]) -> NDArray[np.float64]:
    """Pool-Adjacent-Violators (PAVA) algorithm for exact L2 monotonic projection."""
    values = [float(v) for v in y]
    weights = [1.0] * len(values)
    i = 0
    while i < len(values) - 1:
        if values[i] > values[i + 1]:
            merged_w = weights[i] + weights[i + 1]
            merged_v = (values[i] * weights[i] + values[i + 1] * weights[i + 1]) / merged_w
            values[i] = merged_v
            weights[i] = merged_w
            del values[i + 1]
            del weights[i + 1]
            if i > 0:
                i -= 1
        else:
            i += 1
    out = np.empty(len(y), dtype=np.float64)
    idx = 0
    for v, w in zip(values, weights, strict=True):
        count = round(w)
        out[idx : idx + count] = v
        idx += count
    return out


def _power_law(u: NDArray[np.float64], a: float, b: float, gamma: float) -> NDArray[np.float64]:
    return a + b * np.power(np.clip(u, 0.0, 1.0), gamma)


def fit_gamma_curve(
    input_levels: NDArray[np.float64],
    measured_radiance: NDArray[np.float64],
    method: Literal["pchip", "parametric"] = "pchip",
) -> GammaCalibration:
    """Fit monitor radiometric response curve and construct its inverse linearization LUT.

    Args:
        input_levels: Normalized display inputs in [0, 1], sorted ascending.
        measured_radiance: Mean camera intensities for each level.
        method: "pchip" builds a monotonic spline inverse LUT (handles panel toes/kinks);
            "parametric" uses the analytical power-law inverse L^(1/gamma).
    """
    u = np.asarray(input_levels, dtype=np.float64)
    y = np.asarray(measured_radiance, dtype=np.float64)
    if u.ndim != 1 or y.ndim != 1 or u.size != y.size or u.size < 4:
        raise ValueError("input_levels and measured_radiance must be 1D arrays of length >= 4.")

    order = np.argsort(u)
    u = u[order]
    y = y[order]

    # Fit parametric model a + b * u^gamma
    a_init = float(y[0])
    b_init = max(float(y[-1] - y[0]), 1e-6)
    popt, _ = curve_fit(
        _power_law,
        u,
        y,
        p0=[a_init, b_init, 2.2],
        bounds=([-np.inf, 1e-9, 0.2], [np.inf, np.inf, 6.0]),
        maxfev=10_000,
    )
    a_fit, b_fit, gamma_fit = float(popt[0]), float(popt[1]), float(popt[2])
    y_pred = _power_law(u, a_fit, b_fit, gamma_fit)
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)

    # Normalize monotonically to [0, 1] for non-parametric LUT inversion
    y_mono = _isotonic_nondecreasing(y)
    span = float(y_mono[-1] - y_mono[0])
    if span <= 1e-12:
        raise ValueError("Measured radiance is flat; check camera exposure and screen visibility.")
    y_norm = np.clip((y_mono - y_mono[0]) / span, 0.0, 1.0)

    target_grid = np.linspace(0.0, 1.0, 256, dtype=np.float64)
    if method == "parametric":
        inv_float = np.power(target_grid, 1.0 / gamma_fit)
    else:
        # Ensure strictly increasing knots for PchipInterpolator
        keep_mask = np.ones_like(y_norm, dtype=bool)
        for i in range(1, y_norm.size):
            if y_norm[i] <= y_norm[i - 1] + 1e-6:
                keep_mask[i] = False
        # Guarantee endpoints 0 and 1 are preserved
        u_clean = u[keep_mask]
        y_clean = y_norm[keep_mask]
        if y_clean[0] > 0.0:
            y_clean = np.concatenate([[0.0], y_clean])
            u_clean = np.concatenate([[0.0], u_clean])
        if y_clean[-1] < 1.0:
            y_clean = np.concatenate([y_clean, [1.0]])
            u_clean = np.concatenate([u_clean, [1.0]])
        if y_clean.size < 2:
            inv_float = np.power(target_grid, 1.0 / gamma_fit)
        else:
            pchip = PchipInterpolator(y_clean, u_clean)
            inv_float = np.clip(pchip(target_grid), 0.0, 1.0)
            inv_float[0] = 0.0
            inv_float[-1] = 1.0

    inv_u8 = np.clip(np.round(inv_float * 255.0), 0, 255).astype(np.uint8)

    return GammaCalibration(
        input_levels=u.tolist(),
        measured_radiance=y.tolist(),
        normalized_radiance=y_norm.tolist(),
        gamma=gamma_fit,
        black_level=a_fit,
        gain=b_fit,
        fit_r2=r2,
        method=method,
        inverse_lut_uint8=inv_u8.tolist(),
        inverse_lut_float=inv_float.tolist(),
    )


class MonitorLinearizer:
    """Applies an inverse radiometric LUT to desired linear intensities in [0, 1]."""

    def __init__(self, calibration: GammaCalibration) -> None:
        self.calibration = calibration
        self._grid = np.linspace(0.0, 1.0, 256, dtype=np.float64)
        self._lut_float = np.asarray(calibration.inverse_lut_float, dtype=np.float64)
        self._lut_u8 = np.asarray(calibration.inverse_lut_uint8, dtype=np.uint8)

    @classmethod
    def identity(cls) -> MonitorLinearizer:
        """Pass-through linearizer with gamma = 1.0 (no pre-distortion)."""
        u = np.linspace(0.0, 1.0, 17, dtype=np.float64)
        return cls(fit_gamma_curve(u, u, method="parametric"))

    @classmethod
    def from_gamma(cls, gamma: float) -> MonitorLinearizer:
        """Construct an analytical inverse-gamma linearizer directly from known gamma."""
        u = np.linspace(0.0, 1.0, 33, dtype=np.float64)
        y = np.power(u, gamma)
        return cls(fit_gamma_curve(u, y, method="parametric"))

    def apply_float(self, linear_intensity: NDArray[np.float64]) -> NDArray[np.float64]:
        """Map desired linear radiance in [0, 1] to pre-compensated display commands in [0, 1]."""
        clipped = np.clip(np.asarray(linear_intensity, dtype=np.float64), 0.0, 1.0)
        return np.interp(clipped, self._grid, self._lut_float)

    def apply_uint8(self, linear_intensity: NDArray[np.float64]) -> NDArray[np.uint8]:
        """Map desired linear radiance in [0, 1] to 8-bit display pixel values in [0, 255]."""
        compensated = self.apply_float(linear_intensity)
        return np.clip(np.round(compensated * 255.0), 0, 255).astype(np.uint8)


def simulate_monitor_emission(
    command_01: NDArray[np.float64],
    gamma: float = 2.2,
    black_level: float = 0.015,
    gain: float = 0.985,
) -> NDArray[np.float64]:
    """Forward physical model of monitor luminance for a normalized command image."""
    u = np.clip(np.asarray(command_01, dtype=np.float64), 0.0, 1.0)
    return black_level + gain * np.power(u, gamma)


def analyze_fringe_ripple(
    fringe_profile_1d: NDArray[np.float64],
    unwrapped_phase_1d: NDArray[np.float64],
) -> HarmonicRippleReport:
    """Quantify harmonic distortion and periodic phase ripple on a flat reference mirror.

    Args:
        fringe_profile_1d: 1D intensity slice across several sinusoidal fringe cycles.
        unwrapped_phase_1d: Corresponding 1D unwrapped phase slice (linear for a flat mirror).
    """
    sig = np.asarray(fringe_profile_1d, dtype=np.float64)
    phi = np.asarray(unwrapped_phase_1d, dtype=np.float64)

    # Remove linear trend from unwrapped phase -> residual is pure ripple + noise
    x = np.arange(phi.size, dtype=np.float64)
    slope, intercept = np.polyfit(x, phi, 1)
    residual = phi - (slope * x + intercept)
    ripple_rms = float(np.sqrt(np.mean(residual**2)))
    ripple_p2v = float(np.max(residual) - np.min(residual))

    # Harmonic spectrum of the intensity slice using Hann window
    sig_ac = sig - np.mean(sig)
    window = np.hanning(sig_ac.size)
    spectrum = np.abs(np.fft.rfft(sig_ac * window))
    # Skip DC and very-low-frequency leakage bins
    spectrum[:3] = 0.0
    fund_idx = int(np.argmax(spectrum))
    fund_amp = max(float(spectrum[fund_idx]), 1e-12)

    def _peak_near(target_bin: int) -> float:
        if target_bin >= spectrum.size:
            return 1e-12
        lo = max(1, target_bin - 2)
        hi = min(spectrum.size, target_bin + 3)
        return max(float(np.max(spectrum[lo:hi])), 1e-12)

    h2 = _peak_near(2 * fund_idx)
    h3 = _peak_near(3 * fund_idx)
    h4 = _peak_near(4 * fund_idx)

    h2_db = float(20.0 * np.log10(h2 / fund_amp))
    h3_db = float(20.0 * np.log10(h3 / fund_amp))
    thd = float(100.0 * np.sqrt(h2**2 + h3**2 + h4**2) / fund_amp)

    return HarmonicRippleReport(
        phase_ripple_rms_rad=ripple_rms,
        phase_ripple_p2v_rad=ripple_p2v,
        harmonic_2_ratio_db=h2_db,
        harmonic_3_ratio_db=h3_db,
        thd_percent=thd,
    )
