"""Shared Pydantic data models for optical hardware geometry and calibration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field, model_validator


class MonitorSpec(BaseModel):
    """Physical and pixel specification of the display monitor used as light source."""

    width_px: int = Field(default=1920, gt=0)
    height_px: int = Field(default=1080, gt=0)
    width_mm: float = Field(default=527.0, gt=0.0, description="Active display width in mm.")
    height_mm: float = Field(default=296.5, gt=0.0, description="Active display height in mm.")

    @property
    def pixel_pitch_x_mm(self) -> float:
        return self.width_mm / float(self.width_px)

    @property
    def pixel_pitch_y_mm(self) -> float:
        return self.height_mm / float(self.height_px)


class CameraIntrinsics(BaseModel):
    """Pinhole camera intrinsic calibration following OpenCV conventions."""

    width_px: int = Field(gt=0)
    height_px: int = Field(gt=0)
    fx: float = Field(gt=0.0)
    fy: float = Field(gt=0.0)
    cx: float
    cy: float
    dist_coeffs: list[float] = Field(
        default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0],
        description="OpenCV radial/tangential distortion coefficients [k1, k2, p1, p2, k3].",
    )

    @property
    def matrix(self) -> NDArray[np.float64]:
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    @property
    def dist_array(self) -> NDArray[np.float64]:
        return np.asarray(self.dist_coeffs, dtype=np.float64)

    @classmethod
    def from_fov(
        cls,
        width_px: int,
        height_px: int,
        horizontal_fov_deg: float = 50.0,
    ) -> CameraIntrinsics:
        """Create an approximate pinhole camera from horizontal field of view."""
        fov_rad = np.deg2rad(horizontal_fov_deg)
        fx = (width_px / 2.0) / float(np.tan(fov_rad / 2.0))
        return cls(
            width_px=width_px,
            height_px=height_px,
            fx=fx,
            fy=fx,
            cx=(width_px - 1) / 2.0,
            cy=(height_px - 1) / 2.0,
        )


class ScreenPose(BaseModel):
    """Rigid transformation mapping Screen frame S to Camera frame C: P_c = R @ P_s + t."""

    rotation_matrix: list[list[float]] = Field(description="3x3 rotation matrix R_s (S -> C).")
    translation_mm: list[float] = Field(description="3-vector t_s in mm (screen origin in C).")

    @model_validator(mode="after")
    def _validate_shapes(self) -> ScreenPose:
        r = np.asarray(self.rotation_matrix, dtype=np.float64)
        t = np.asarray(self.translation_mm, dtype=np.float64)
        if r.shape != (3, 3):
            raise ValueError(f"rotation_matrix must be 3x3, got {r.shape}")
        if t.shape != (3,):
            raise ValueError(f"translation_mm must be length 3, got {t.shape}")
        det = float(np.linalg.det(r))
        if abs(det - 1.0) > 1e-2:
            raise ValueError(f"rotation_matrix must have det ~= +1, got {det:.6f}")
        return self

    @property
    def R(self) -> NDArray[np.float64]:
        return np.asarray(self.rotation_matrix, dtype=np.float64)

    @property
    def t(self) -> NDArray[np.float64]:
        return np.asarray(self.translation_mm, dtype=np.float64)

    @property
    def screen_normal_in_camera(self) -> NDArray[np.float64]:
        """Outward light emission normal of the monitor face in Camera frame C."""
        outward_s = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        n = self.R @ outward_s
        return n / np.linalg.norm(n)

    def screen_px_to_camera_mm(
        self,
        x_px: NDArray[np.float64],
        y_px: NDArray[np.float64],
        monitor: MonitorSpec,
    ) -> NDArray[np.float64]:
        """Map monitor pixel coordinates (x_px, y_px) to 3D points (..., 3) in Camera frame C."""
        x_mm = np.asarray(x_px, dtype=np.float64) * monitor.pixel_pitch_x_mm
        y_mm = np.asarray(y_px, dtype=np.float64) * monitor.pixel_pitch_y_mm
        z_mm = np.zeros_like(x_mm)
        pts_s = np.stack([x_mm, y_mm, z_mm], axis=-1)
        return np.asarray(np.einsum("ij,...j->...i", self.R, pts_s) + self.t, dtype=np.float64)


class SystemCalibration(BaseModel):
    """Complete calibrated camera-monitor deflectometry & photometric stereo geometry."""

    monitor: MonitorSpec
    camera: CameraIntrinsics
    screen_pose: ScreenPose
    reference_plane_z_mm: float = Field(
        default=500.0,
        gt=0.0,
        description="Nominal distance from camera optical center to test surface along Z_c (mm).",
    )
    reprojection_error_px: float | None = Field(
        default=None,
        description="RMS reprojection error from bundle adjustment if calibrated via mirrors.",
    )

    def save_json(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> SystemCalibration:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))
