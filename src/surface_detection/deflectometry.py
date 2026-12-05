"""Rung 1: Phase-shifting deflectometry (PMD) fringe generation & phase recovery.

Generates N-step phase-shifted sinusoidal patterns along screen X and Y axes (with optional
monitor gamma linearization), recovers wrapped phase, background intensity A, and fringe
modulation B, and unwraps absolute phase via multi-frequency temporal unwrapping (robust
on steep dents and disconnected/curved parts) or spatial unwrapping fallback.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field, model_validator
from skimage.restoration import unwrap_phase as skimage_unwrap_phase

from surface_detection.linearization import MonitorLinearizer
from surface_detection.models import MonitorSpec


class FringePatternConfig(BaseModel):
    """Configuration for multi-frequency N-step phase-shifting deflectometry."""

    num_steps: int = Field(default=4, ge=3, description="Number of phase shifts per frequency.")
    frequencies: list[int] = Field(
        default_factory=lambda: [1, 4, 16],
        description="Ascending fringe frequencies in cycles per full screen width/height.",
    )
    min_intensity: float = Field(default=0.05, ge=0.0, lt=0.5)
    max_intensity: float = Field(default=0.95, gt=0.5, le=1.0)

    @model_validator(mode="after")
    def _validate_frequencies(self) -> FringePatternConfig:
        if not self.frequencies:
            raise ValueError("frequencies must be non-empty.")
        if any(f <= 0 for f in self.frequencies):
            raise ValueError("All fringe frequencies must be positive integers.")
        if self.frequencies != sorted(self.frequencies):
            raise ValueError("frequencies must be sorted in ascending order.")
        if len(set(self.frequencies)) != len(self.frequencies):
            raise ValueError("frequencies must be strictly increasing without duplicates.")
        return self


@dataclass(frozen=True)
class PhaseShiftResult:
    """Single-frequency N-step phase shifting output."""

    wrapped_phase: NDArray[np.float64]  # in (-pi, pi]
    background: NDArray[np.float64]  # DC intensity A
    modulation: NDArray[np.float64]  # AC fringe amplitude B
    valid_mask: NDArray[np.bool_]


@dataclass(frozen=True)
class DeflectometryPhaseMap:
    """Full 2-axis absolute screen coordinates recovered from deflectometry."""

    unwrapped_phase_x: NDArray[np.float64]  # radians in [0, 2*pi*f_max]
    unwrapped_phase_y: NDArray[np.float64]  # radians in [0, 2*pi*f_max]
    screen_x_px: NDArray[np.float64]  # continuous monitor column coordinate
    screen_y_px: NDArray[np.float64]  # continuous monitor row coordinate
    background: NDArray[np.float64]  # mean DC reflection (plain-like photo)
    modulation: NDArray[np.float64]  # fringe contrast B
    valid_mask: NDArray[np.bool_]


def generate_fringe_pattern(
    monitor: MonitorSpec,
    axis: Literal["x", "y"],
    frequency: float,
    phase_shift_rad: float,
    min_intensity: float = 0.05,
    max_intensity: float = 0.95,
    linearizer: MonitorLinearizer | None = None,
    as_uint8: bool = True,
) -> NDArray[np.uint8] | NDArray[np.float64]:
    """Generate one phase-shifted sinusoidal fringe image for display on the monitor.

    The pattern encodes monitor position along `axis`:
    - axis="x": vertical stripes encoding horizontal monitor coordinate x_px in [0, width_px).
    - axis="y": horizontal stripes encoding vertical monitor coordinate y_px in [0, height_px).
    """
    a = 0.5 * (min_intensity + max_intensity)
    b = 0.5 * (max_intensity - min_intensity)

    if axis == "x":
        u = np.arange(monitor.width_px, dtype=np.float64) / float(monitor.width_px)
        profile = a + b * np.cos(2.0 * np.pi * frequency * u - phase_shift_rad)
        linear_img = np.broadcast_to(profile[None, :], (monitor.height_px, monitor.width_px)).copy()
    elif axis == "y":
        v = np.arange(monitor.height_px, dtype=np.float64) / float(monitor.height_px)
        profile = a + b * np.cos(2.0 * np.pi * frequency * v - phase_shift_rad)
        linear_img = np.broadcast_to(profile[:, None], (monitor.height_px, monitor.width_px)).copy()
    else:
        raise ValueError(f"Unsupported axis '{axis}'; expected 'x' or 'y'.")

    if linearizer is not None:
        if as_uint8:
            return linearizer.apply_uint8(linear_img)
        return linearizer.apply_float(linear_img)

    if as_uint8:
        return np.clip(np.round(linear_img * 255.0), 0, 255).astype(np.uint8)
    return linear_img


def generate_fringe_sequence(
    monitor: MonitorSpec,
    config: FringePatternConfig,
    linearizer: MonitorLinearizer | None = None,
) -> dict[tuple[Literal["x", "y"], int], list[NDArray[np.uint8]]]:
    """Generate the complete multi-frequency N-step fringe pattern sequence for X and Y axes."""
    sequence: dict[tuple[Literal["x", "y"], int], list[NDArray[np.uint8]]] = {}
    shifts = [2.0 * np.pi * k / config.num_steps for k in range(config.num_steps)]
    for axis in ("x", "y"):
        ax: Literal["x", "y"] = axis
        for freq in config.frequencies:
            frames: list[NDArray[np.uint8]] = []
            for delta in shifts:
                pat = generate_fringe_pattern(
                    monitor=monitor,
                    axis=ax,
                    frequency=float(freq),
                    phase_shift_rad=delta,
                    min_intensity=config.min_intensity,
                    max_intensity=config.max_intensity,
                    linearizer=linearizer,
                    as_uint8=True,
                )
                pat_u8 = np.asarray(pat, dtype=np.uint8)
                frames.append(pat_u8)
            sequence[(ax, freq)] = frames
    return sequence


def compute_wrapped_phase(
    images: NDArray[Any] | Sequence[NDArray[Any]],
    modulation_threshold: float = 0.02,
) -> PhaseShiftResult:
    """Compute wrapped phase, background A, and modulation B from N phase-shifted images.

    Expects frames sampled at shifts delta_k = 2*pi*k / N for k = 0, ..., N-1:
        I_k = A + B * cos(phi - 2*pi*k / N)

    Args:
        images: Stack of shape (N, H, W) or sequence of N grayscale/RGB images.
        modulation_threshold: Minimum fringe amplitude B for a pixel to be marked valid.
    """
    if isinstance(images, np.ndarray):
        stack = np.asarray(images, dtype=np.float64)
        if stack.ndim == 4:
            stack = stack.mean(axis=-1)
    else:
        converted = []
        for img in images:
            arr = np.asarray(img, dtype=np.float64)
            if arr.ndim == 3:
                arr = arr.mean(axis=-1)
            converted.append(arr)
        stack = np.stack(converted, axis=0)

    if stack.ndim != 3:
        raise ValueError(f"Expected 3D stack (N, H, W), got shape {stack.shape}.")
    n_steps = stack.shape[0]
    if n_steps < 3:
        raise ValueError(f"Need at least 3 phase-shifted images, got {n_steps}.")

    # Normalize uint8-like inputs automatically only if max > 1.5? Keep caller scale explicit!
    # We compute in input intensity units so threshold is consistent with input scale.
    shifts = 2.0 * np.pi * np.arange(n_steps, dtype=np.float64) / float(n_steps)
    sin_w = np.sin(shifts)[:, None, None]
    cos_w = np.cos(shifts)[:, None, None]

    sine_sum = np.sum(stack * sin_w, axis=0)
    cos_sum = np.sum(stack * cos_w, axis=0)

    wrapped = np.arctan2(sine_sum, cos_sum)
    background = np.mean(stack, axis=0)
    modulation = (2.0 / float(n_steps)) * np.hypot(sine_sum, cos_sum)
    valid_mask = modulation >= modulation_threshold

    return PhaseShiftResult(
        wrapped_phase=wrapped,
        background=background,
        modulation=modulation,
        valid_mask=valid_mask,
    )


def unwrap_multifrequency_phase(
    wrapped_phases: dict[int, NDArray[np.float64]],
    frequencies: list[int] | None = None,
) -> NDArray[np.float64]:
    """Temporal hierarchical multi-frequency phase unwrapping (pixel-independent).

    Requires the lowest frequency to be f_0 = 1 cycle across the full screen so that
    phi_0 mod 2*pi is globally unambiguous across [0, 2*pi). Each subsequent frequency
    f_m is unwrapped directly from f_{m-1} with zero spatial error propagation.
    """
    freqs = sorted(wrapped_phases.keys()) if frequencies is None else sorted(frequencies)
    if not freqs:
        raise ValueError("wrapped_phases must not be empty.")
    if freqs[0] != 1:
        raise ValueError(
            f"Hierarchical temporal unwrapping requires lowest frequency = 1, got {freqs[0]}."
        )

    # Map base frequency wrapped phase from (-pi, pi] to [0, 2*pi)
    unwrapped = np.mod(wrapped_phases[freqs[0]], 2.0 * np.pi)
    prev_f = float(freqs[0])

    for freq in freqs[1:]:
        phi_w = np.asarray(wrapped_phases[freq], dtype=np.float64)
        ratio = float(freq) / prev_f
        predicted = ratio * unwrapped
        k_order = np.round((predicted - phi_w) / (2.0 * np.pi))
        unwrapped = phi_w + 2.0 * np.pi * k_order
        prev_f = float(freq)

    return unwrapped


def unwrap_single_frequency_spatial(
    wrapped_phase: NDArray[np.float64],
    valid_mask: NDArray[np.bool_] | None = None,
) -> NDArray[np.float64]:
    """Spatial 2D phase unwrapping fallback when only a single frequency was captured."""
    if valid_mask is not None:
        masked = np.ma.array(wrapped_phase, mask=~valid_mask)
        unwrapped = skimage_unwrap_phase(masked)
        out = np.asarray(unwrapped.filled(0.0), dtype=np.float64)
        return out
    return np.asarray(skimage_unwrap_phase(wrapped_phase), dtype=np.float64)


def decode_deflectometry_phase(
    captures: Mapping[tuple[Literal["x", "y"], int], Sequence[NDArray[Any]]],
    monitor: MonitorSpec,
    frequencies: list[int],
    modulation_threshold: float = 0.02,
) -> DeflectometryPhaseMap:
    """Decode multi-frequency X and Y phase-shifted captures into monitor coordinates."""
    freqs = sorted(frequencies)
    wrapped_x: dict[int, NDArray[np.float64]] = {}
    wrapped_y: dict[int, NDArray[np.float64]] = {}
    modulations: list[NDArray[np.float64]] = []
    backgrounds: list[NDArray[np.float64]] = []
    combined_mask: NDArray[np.bool_] | None = None

    for freq in freqs:
        res_x = compute_wrapped_phase(captures[("x", freq)], modulation_threshold)
        res_y = compute_wrapped_phase(captures[("y", freq)], modulation_threshold)
        wrapped_x[freq] = res_x.wrapped_phase
        wrapped_y[freq] = res_y.wrapped_phase
        modulations.extend([res_x.modulation, res_y.modulation])
        backgrounds.extend([res_x.background, res_y.background])
        step_mask = res_x.valid_mask & res_y.valid_mask
        combined_mask = step_mask if combined_mask is None else (combined_mask & step_mask)

    assert combined_mask is not None
    f_max = float(freqs[-1])

    if len(freqs) == 1 and freqs[0] > 1:
        unwrapped_x = unwrap_single_frequency_spatial(wrapped_x[freqs[0]], combined_mask)
        unwrapped_y = unwrap_single_frequency_spatial(wrapped_y[freqs[0]], combined_mask)
    else:
        unwrapped_x = unwrap_multifrequency_phase(wrapped_x, freqs)
        unwrapped_y = unwrap_multifrequency_phase(wrapped_y, freqs)

    screen_x_px = (unwrapped_x / (2.0 * np.pi * f_max)) * float(monitor.width_px)
    screen_y_px = (unwrapped_y / (2.0 * np.pi * f_max)) * float(monitor.height_px)

    # Also exclude pixels whose decoded screen coordinates fall outside the physical monitor
    in_bounds = (
        (screen_x_px >= -0.5)
        & (screen_x_px <= monitor.width_px + 0.5)
        & (screen_y_px >= -0.5)
        & (screen_y_px <= monitor.height_px + 0.5)
    )
    valid_mask = combined_mask & in_bounds

    return DeflectometryPhaseMap(
        unwrapped_phase_x=unwrapped_x,
        unwrapped_phase_y=unwrapped_y,
        screen_x_px=screen_x_px,
        screen_y_px=screen_y_px,
        background=np.mean(backgrounds, axis=0),
        modulation=np.min(modulations, axis=0),
        valid_mask=valid_mask,
    )


def compute_phase_residual(
    unwrapped_phase: NDArray[np.float64],
    valid_mask: NDArray[np.bool_],
    poly_degree: int = 2,
) -> NDArray[np.float64]:
    """Remove smooth low-order polynomial carrier from a phase map to highlight dents immediately.

    Useful on Rung 1 (before 3D calibration) so subtle dents immediately pop out from raw phase.
    """
    h, w = unwrapped_phase.shape
    yy, xx = np.mgrid[0:h, 0:w]
    xn = (xx - 0.5 * (w - 1)) / max(0.5 * w, 1.0)
    yn = (yy - 0.5 * (h - 1)) / max(0.5 * h, 1.0)

    terms = []
    for deg in range(poly_degree + 1):
        for i in range(deg + 1):
            j = deg - i
            terms.append((xn**i) * (yn**j))
    design = np.stack(terms, axis=-1)  # (H, W, K)

    mask = valid_mask & np.isfinite(unwrapped_phase)
    if int(np.sum(mask)) < len(terms) + 1:
        return np.zeros_like(unwrapped_phase)

    a_mat = design[mask]
    b_vec = unwrapped_phase[mask]
    coeffs, _, _, _ = np.linalg.lstsq(a_mat, b_vec, rcond=None)
    fitted = np.einsum("hwk,k->hw", design, coeffs)
    residual = np.where(mask, unwrapped_phase - fitted, 0.0)
    return residual
