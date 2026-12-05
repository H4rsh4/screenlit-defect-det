"""Hardware capture & dataset I/O layer for real monitor + camera inspection workflows.

Supports two real-world acquisition workflows:
1. **Live camera capture** (`manual_trigger=False`): displays fullscreen patterns on the
   monitor via OpenCV, waits `settle_ms` for display refresh, and averages multiple camera
   frames per pattern to suppress sensor shot noise.
2. **Manual / Phone / DSLR trigger mode** (`manual_trigger=True`): steps through fullscreen
   monitor patterns on keypress (`Space`) or timer while the user shoots photos on a phone
   or DSLR mounted on a tripod, saving a structured JSON capture manifest for subsequent
   folder loading and decoding.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from surface_detection.calibration import generate_screen_checkerboard
from surface_detection.deflectometry import FringePatternConfig, generate_fringe_sequence
from surface_detection.linearization import (
    MonitorLinearizer,
    generate_gamma_calibration_levels,
    generate_uniform_gray_pattern,
)
from surface_detection.models import MonitorSpec
from surface_detection.photometric_stereo import (
    MonitorPatchSpec,
    generate_monitor_patch_layout,
    render_monitor_light_patch,
)

WINDOW_NAME = "surface-detection-light-source"


class FullscreenPatternDisplay:
    """Context manager displaying 8-bit structured-light patterns fullscreen on a monitor."""

    def __init__(self, monitor: MonitorSpec, window_name: str = WINDOW_NAME) -> None:
        self.monitor = monitor
        self.window_name = window_name

    def __enter__(self) -> FullscreenPatternDisplay:
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(self.window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        return self

    def show(self, pattern_u8: NDArray[np.uint8], settle_ms: int = 250) -> None:
        cv2.imshow(self.window_name, pattern_u8)
        cv2.waitKey(max(1, settle_ms))

    def wait_manual_trigger(self, prompt: str = "") -> bool:
        """Wait for Space/Enter to advance or Esc/'q' to abort. Returns False if aborted."""
        if prompt:
            print(prompt, flush=True)
        while True:
            key = cv2.waitKey(50) & 0xFF
            if key in (27, ord("q")):
                return False
            if key in (32, 13, ord("n")):  # Space, Enter, or 'n'
                return True

    def __exit__(self, *_: object) -> None:
        cv2.destroyWindow(self.window_name)


def _open_camera(
    camera_index: int = 0,
    exposure: float | None = None,
    width_px: int | None = None,
    height_px: int | None = None,
) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open camera index {camera_index}. Use --manual-trigger to shoot with a phone/DSLR."
        )
    if width_px is not None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width_px))
    if height_px is not None:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height_px))
    if exposure is not None:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # manual mode on DirectShow/V4L2
        cap.set(cv2.CAP_PROP_EXPOSURE, float(exposure))
    return cap


def _capture_averaged_frame(cap: cv2.VideoCapture, num_frames: int = 4) -> NDArray[np.uint8]:
    # Flush buffered stale frame before capturing fresh display state
    for _ in range(2):
        cap.grab()
    acc: NDArray[np.float64] | None = None
    for _ in range(max(1, num_frames)):
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError("Failed to read frame from camera.")
        f64 = frame.astype(np.float64)
        acc = f64 if acc is None else (acc + f64)
    assert acc is not None
    return np.clip(np.round(acc / float(max(1, num_frames))), 0, 255).astype(np.uint8)


def capture_gamma_sequence(
    output_dir: str | Path,
    monitor: MonitorSpec,
    num_levels: int = 17,
    camera_index: int = 0,
    manual_trigger: bool = False,
    settle_ms: int = 300,
    frames_per_step: int = 4,
    exposure: float | None = None,
) -> Path:
    """Display uniform gray levels fullscreen and capture frames for Rung 2 gamma calibration."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    levels = generate_gamma_calibration_levels(num_levels)

    cap = None if manual_trigger else _open_camera(camera_index, exposure=exposure)
    records: list[dict[str, Any]] = []
    try:
        with FullscreenPatternDisplay(monitor) as disp:
            for idx, lvl in enumerate(levels):
                pat = generate_uniform_gray_pattern(monitor.width_px, monitor.height_px, float(lvl))
                disp.show(pat, settle_ms=settle_ms)
                fname = f"gamma_{idx:03d}_lvl_{round(lvl * 255):03d}.png"
                if manual_trigger:
                    cont = disp.wait_manual_trigger(
                        f"[{idx + 1}/{len(levels)}] Level {lvl:.3f} ({round(lvl * 255)}/255). "
                        f"Snap photo as '{fname}', then press SPACE (ESC to abort)..."
                    )
                    if not cont:
                        break
                else:
                    assert cap is not None
                    frame = _capture_averaged_frame(cap, frames_per_step)
                    cv2.imwrite(str(out / fname), frame)
                records.append({"index": idx, "level_01": float(lvl), "filename": fname})
    finally:
        if cap is not None:
            cap.release()

    manifest = {
        "kind": "gamma_calibration",
        "monitor": monitor.model_dump(),
        "frames": records,
    }
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def capture_deflectometry_sequence(
    output_dir: str | Path,
    monitor: MonitorSpec,
    config: FringePatternConfig,
    linearizer: MonitorLinearizer | None = None,
    camera_index: int = 0,
    manual_trigger: bool = False,
    settle_ms: int = 300,
    frames_per_step: int = 4,
    exposure: float | None = None,
) -> Path:
    """Display multi-frequency phase-shifted stripes and capture reflections (Rungs 1, 3, 4, 7)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    seq = generate_fringe_sequence(monitor, config, linearizer=linearizer)

    cap = None if manual_trigger else _open_camera(camera_index, exposure=exposure)
    records: list[dict[str, Any]] = []
    total = sum(len(v) for v in seq.values())
    step_counter = 0

    try:
        with FullscreenPatternDisplay(monitor) as disp:
            for (axis, freq), frames in seq.items():
                for step_idx, pat in enumerate(frames):
                    step_counter += 1
                    disp.show(pat, settle_ms=settle_ms)
                    fname = f"pmd_{axis}_f{freq:02d}_s{step_idx:02d}.png"
                    if manual_trigger:
                        cont = disp.wait_manual_trigger(
                            f"[{step_counter}/{total}] Axis={axis} Freq={freq} Step={step_idx}. "
                            f"Snap photo as '{fname}', press SPACE..."
                        )
                        if not cont:
                            break
                    else:
                        assert cap is not None
                        frame = _capture_averaged_frame(cap, frames_per_step)
                        cv2.imwrite(str(out / fname), frame)
                    records.append(
                        {
                            "axis": axis,
                            "frequency": freq,
                            "step": step_idx,
                            "filename": fname,
                        }
                    )
    finally:
        if cap is not None:
            cap.release()

    manifest = {
        "kind": "deflectometry",
        "monitor": monitor.model_dump(),
        "fringe_config": config.model_dump(),
        "linearized": linearizer is not None,
        "frames": records,
    }
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def capture_mirror_calibration_sequence(
    output_dir: str | Path,
    monitor: MonitorSpec,
    num_poses: int = 5,
    inner_cols: int = 9,
    inner_rows: int = 6,
    camera_index: int = 0,
    manual_trigger: bool = False,
    exposure: float | None = None,
) -> Path:
    """Display a monitor checkerboard while user holds a flat mirror at K tilted poses."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pattern, corners_mm = generate_screen_checkerboard(monitor, inner_cols, inner_rows)
    cap = None if manual_trigger else _open_camera(camera_index, exposure=exposure)
    records: list[dict[str, Any]] = []

    try:
        with FullscreenPatternDisplay(monitor) as disp:
            disp.show(pattern, settle_ms=250)
            for pose_idx in range(num_poses):
                fname = f"mirror_pose_{pose_idx:02d}.png"
                cont = disp.wait_manual_trigger(
                    f"[Mirror pose {pose_idx + 1}/{num_poses}] Tilt the flat mirror to a new angle "
                    "so all checkerboard corners are visible in camera. Press SPACE to capture..."
                )
                if not cont:
                    break
                if not manual_trigger:
                    assert cap is not None
                    time.sleep(0.15)
                    frame = _capture_averaged_frame(cap, num_frames=3)
                    cv2.imwrite(str(out / fname), frame)
                records.append({"pose_index": pose_idx, "filename": fname})
    finally:
        if cap is not None:
            cap.release()

    manifest = {
        "kind": "mirror_calibration",
        "monitor": monitor.model_dump(),
        "inner_cols": inner_cols,
        "inner_rows": inner_rows,
        "screen_corners_mm": corners_mm.tolist(),
        "poses": records,
    }
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def capture_photometric_stereo_sequence(
    output_dir: str | Path,
    monitor: MonitorSpec,
    layout: Literal["ring8", "grid3x3", "ring8_center"] = "grid3x3",
    linearizer: MonitorLinearizer | None = None,
    camera_index: int = 0,
    manual_trigger: bool = False,
    settle_ms: int = 350,
    frames_per_step: int = 4,
    exposure: float | None = None,
) -> Path:
    """Capture dark frame + sequential monitor light patches for matte photometric stereo (Rung 5)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    patches: list[MonitorPatchSpec] = generate_monitor_patch_layout(monitor, layout=layout)
    cap = None if manual_trigger else _open_camera(camera_index, exposure=exposure)
    records: list[dict[str, Any]] = []

    try:
        with FullscreenPatternDisplay(monitor) as disp:
            # 1. Dark frame first (all black monitor)
            black = np.zeros((monitor.height_px, monitor.width_px), dtype=np.uint8)
            disp.show(black, settle_ms=settle_ms)
            dark_fname = "ps_dark.png"
            if manual_trigger:
                disp.wait_manual_trigger(
                    f"[0/{len(patches)}] Ambient dark frame. Snap '{dark_fname}', press SPACE..."
                )
            else:
                assert cap is not None
                cv2.imwrite(str(out / dark_fname), _capture_averaged_frame(cap, frames_per_step))

            # 2. Lit patches
            for p in patches:
                pat = render_monitor_light_patch(monitor, p, linearizer=linearizer)
                disp.show(pat, settle_ms=settle_ms)
                fname = f"ps_patch_{p.index:02d}.png"
                if manual_trigger:
                    cont = disp.wait_manual_trigger(
                        f"[{p.index + 1}/{len(patches)}] Patch at ({p.center_x_px:.0f}, {p.center_y_px:.0f}). "
                        f"Snap '{fname}', press SPACE..."
                    )
                    if not cont:
                        break
                else:
                    assert cap is not None
                    cv2.imwrite(str(out / fname), _capture_averaged_frame(cap, frames_per_step))
                records.append(
                    {
                        "index": p.index,
                        "center_x_px": p.center_x_px,
                        "center_y_px": p.center_y_px,
                        "radius_px": p.radius_px,
                        "filename": fname,
                    }
                )
    finally:
        if cap is not None:
            cap.release()

    manifest = {
        "kind": "photometric_stereo",
        "monitor": monitor.model_dump(),
        "layout": layout,
        "dark_filename": dark_fname,
        "patches": records,
    }
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def load_grayscale_float(path: str | Path) -> NDArray[np.float64]:
    """Load an 8-bit or 16-bit image file as float64 grayscale in [0, 1]."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Unable to read image: {path}")
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype == np.uint16:
        return img.astype(np.float64) / 65535.0
    return img.astype(np.float64) / 255.0


def load_deflectometry_folder(
    capture_dir: str | Path,
) -> tuple[
    dict[tuple[Literal["x", "y"], int], list[NDArray[np.float64]]],
    MonitorSpec,
    FringePatternConfig,
]:
    """Load a captured deflectometry sequence folder using its manifest.json."""
    root = Path(capture_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    monitor = MonitorSpec.model_validate(manifest["monitor"])
    cfg = FringePatternConfig.model_validate(manifest["fringe_config"])

    grouped: dict[tuple[Literal["x", "y"], int], list[tuple[int, NDArray[np.float64]]]] = {}
    for entry in manifest["frames"]:
        ax: Literal["x", "y"] = entry["axis"]
        freq = int(entry["frequency"])
        step = int(entry["step"])
        img = load_grayscale_float(root / entry["filename"])
        grouped.setdefault((ax, freq), []).append((step, img))

    captures: dict[tuple[Literal["x", "y"], int], list[NDArray[np.float64]]] = {}
    for key, items in grouped.items():
        items.sort(key=lambda t: t[0])
        captures[key] = [im for _, im in items]

    return captures, monitor, cfg
