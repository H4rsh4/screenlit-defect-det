"""Rung 6: Learned anomaly detection comparing Plain Photos vs. Curvature Maps vs. Fused.

Trains identical unsupervised one-class anomaly detectors strictly on defect-free ("OK")
surfaces and compares what each modality catches across distinct manufacturing defect
categories (`micro_dent`, `waviness`, `scratch`, `stain`):

1. `ConvAutoencoderDetector` — PyTorch convolutional autoencoder trained on defect-free
   samples; per-pixel reconstruction residual forms the anomaly heatmap.
2. `PatchMahalanobisDetector` — PaDiM-style multi-scale convolutional/filter-bank patch
   feature extractor with Ledoit-Wolf shrinkage Mahalanobis distance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, cast

import numpy as np
import torch
import torch.nn as nn
from numpy.typing import NDArray
from pydantic import BaseModel
from scipy.ndimage import binary_erosion, gaussian_filter, laplace, sobel
from sklearn.covariance import LedoitWolf
from sklearn.metrics import average_precision_score, roc_auc_score

from surface_detection.deflectometry import FringePatternConfig, decode_deflectometry_phase
from surface_detection.geometry import reconstruct_surface_from_phase
from surface_detection.linearization import MonitorLinearizer
from surface_detection.models import CameraIntrinsics, MonitorSpec, SystemCalibration
from surface_detection.simulator import (
    numerical_height_func,
    simulate_deflectometry_capture,
)


class DefectCategoryMetrics(BaseModel):
    """Per-defect-category detection performance against normal test parts."""

    category: str
    count: int
    image_auroc: float
    recall_at_5pct_fpr: float
    mean_anomaly_score: float


class ModalityEvaluation(BaseModel):
    """Aggregate and per-category evaluation metrics for one detector modality."""

    modality: str
    model_name: str
    image_auroc: float
    image_ap: float
    pixel_auroc: float
    pixel_ap: float
    threshold_at_5pct_fpr: float
    overall_recall_at_5pct_fpr: float
    per_category: list[DefectCategoryMetrics]


class DetectorComparisonReport(BaseModel):
    """Side-by-side comparison of Plain Photo vs. Curvature Map vs. Fused anomaly detectors."""

    model_name: str
    num_train_ok: int
    num_test_ok: int
    num_test_defects: int
    modalities: list[ModalityEvaluation]


@dataclass(frozen=True)
class InspectionSample:
    """One inspected part with aligned plain photo, curvature channels, and optional GT mask."""

    sample_id: str
    category: str  # "ok", "micro_dent", "waviness", "scratch", "stain"
    is_defect: bool
    plain_photo: NDArray[np.float64]  # (H, W) in [0, 1]
    curvature_map: NDArray[np.float64]  # (H, W, 2): [mean_curvature, hessian_norm]
    valid_mask: NDArray[np.bool_]  # (H, W)
    gt_defect_mask: NDArray[np.bool_]  # (H, W)


@dataclass(frozen=True)
class BenchmarkDataset:
    """Train (strictly OK) and test (OK + multi-category defects) splits."""

    train_ok: list[InspectionSample]
    test_samples: list[InspectionSample]


class BaseAnomalyDetector(Protocol):
    """Common interface for unsupervised one-class anomaly detectors."""

    name: str

    def fit(
        self,
        images: list[NDArray[np.float64]],
        masks: list[NDArray[np.bool_]] | None = None,
    ) -> None: ...

    def predict_anomaly_map(
        self,
        image: NDArray[np.float64],
        mask: NDArray[np.bool_] | None = None,
    ) -> NDArray[np.float64]: ...

    def score_image(
        self,
        anomaly_map: NDArray[np.float64],
        mask: NDArray[np.bool_] | None = None,
    ) -> float: ...


def _ensure_hwc(img: NDArray[np.float64]) -> NDArray[np.float64]:
    arr = np.asarray(img, dtype=np.float64)
    if arr.ndim == 2:
        return arr[:, :, None]
    if arr.ndim == 3:
        return arr
    raise ValueError(f"Expected 2D or 3D array, got shape {arr.shape}.")


def _erode_border_mask(mask: NDArray[np.bool_], margin: int = 4) -> NDArray[np.bool_]:
    out = mask.copy()
    if margin > 0 and min(out.shape) > 2 * margin:
        eroded = binary_erosion(out, iterations=margin)
        if bool(np.any(eroded)):
            out = eroded
        out[:margin, :] = False
        out[-margin:, :] = False
        out[:, :margin] = False
        out[:, -margin:] = False
    return out


class _ConvAutoencoderNet(nn.Module):
    """Lightweight checkerboard-free convolutional autoencoder for surface anomaly detection."""

    def __init__(self, in_channels: int, base_channels: int = 16) -> None:
        super().__init__()
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True),
            nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(c3),
            nn.SiLU(inplace=True),
            nn.Conv2d(c3, c2, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(c2, c2, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(c2, c1, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(c1, in_channels, kernel_size=3, stride=1, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        out = cast(torch.Tensor, self.decoder(z))
        if out.shape[-2:] != x.shape[-2:]:
            out = nn.functional.interpolate(
                out, size=x.shape[-2:], mode="bilinear", align_corners=False
            )
        return out


class ConvAutoencoderDetector:
    """PyTorch Convolutional Autoencoder trained strictly on defect-free normal samples."""

    name: str = "conv_autoencoder"

    def __init__(
        self,
        epochs: int = 45,
        lr: float = 3e-3,
        batch_size: int = 8,
        base_channels: int = 16,
        smooth_sigma: float = 1.2,
        seed: int = 42,
        device: str | None = None,
    ) -> None:
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.base_channels = base_channels
        self.smooth_sigma = smooth_sigma
        self.seed = seed
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._net: _ConvAutoencoderNet | None = None
        self._mean: NDArray[np.float64] | None = None
        self._std: NDArray[np.float64] | None = None
        self._err_med: NDArray[np.float64] | None = None
        self._err_scale: NDArray[np.float64] | None = None
        self._in_channels: int = 1

    def _standardize(self, arr_hwc: NDArray[np.float64]) -> NDArray[np.float64]:
        assert self._mean is not None and self._std is not None
        z = (arr_hwc - self._mean[None, None, :]) / self._std[None, None, :]
        return np.clip(z, -12.0, 12.0)

    def fit(
        self,
        images: list[NDArray[np.float64]],
        masks: list[NDArray[np.bool_]] | None = None,
    ) -> None:
        if not images:
            raise ValueError("Training image list must not be empty.")

        torch.manual_seed(self.seed)

        stack = np.stack([_ensure_hwc(im) for im in images], axis=0)  # (N, H, W, C)
        n_samples, h, w, c = stack.shape
        self._in_channels = c

        if masks is not None:
            m_stack = np.stack([_erode_border_mask(m, 3) for m in masks], axis=0)
            valid_pix = stack[m_stack]  # (P, C)
        else:
            valid_pix = stack.reshape(-1, c)

        self._mean = np.mean(valid_pix, axis=0)
        self._std = np.maximum(np.std(valid_pix, axis=0), 1e-5)

        norm_stack = np.stack([self._standardize(im) for im in stack], axis=0)
        # Convert to (N, C, H, W)
        x_tensor = torch.from_numpy(np.transpose(norm_stack, (0, 3, 1, 2)).astype(np.float32)).to(
            self.device
        )
        if masks is not None:
            w_arr = np.stack([_erode_border_mask(m, 3).astype(np.float32) for m in masks], axis=0)
            w_tensor = torch.from_numpy(w_arr[:, None, :, :]).to(self.device)
        else:
            w_tensor = torch.ones((n_samples, 1, h, w), dtype=torch.float32, device=self.device)

        net = _ConvAutoencoderNet(in_channels=c, base_channels=self.base_channels).to(self.device)
        optimizer = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-4)

        net.train()
        rng = np.random.default_rng(self.seed)
        for _ in range(self.epochs):
            perm = rng.permutation(n_samples)
            for start in range(0, n_samples, self.batch_size):
                idx = perm[start : start + self.batch_size]
                xb = x_tensor[idx]
                wb = w_tensor[idx]
                optimizer.zero_grad()
                recon = net(xb)
                diff = (recon - xb) * wb
                l1 = torch.abs(diff).sum() / torch.clamp(wb.sum() * c, min=1.0)
                l2 = (diff * diff).sum() / torch.clamp(wb.sum() * c, min=1.0)
                loss = 0.6 * l1 + 0.4 * l2
                loss.backward()
                optimizer.step()

        net.eval()
        self._net = net

        # Calibrate per-channel normal reconstruction error baseline so fused multi-channel
        # scoring weighs each channel in calibrated normal-sigma units.
        with torch.no_grad():
            recon_all = net(x_tensor).cpu().numpy()  # (N, C, H, W)
        recon_hwc = np.transpose(recon_all, (0, 2, 3, 1))
        err_all = np.abs(norm_stack - recon_hwc)  # (N, H, W, C)
        if masks is not None:
            em = np.stack([_erode_border_mask(m, 4) for m in masks], axis=0)
            err_valid = err_all[em]  # (P, C)
        else:
            err_valid = err_all.reshape(-1, c)
        med = np.median(err_valid, axis=0)
        mad = np.median(np.abs(err_valid - med[None, :]), axis=0) * 1.4826
        self._err_med = med.astype(np.float64)
        self._err_scale = np.maximum(mad, 0.05).astype(np.float64)

    @torch.no_grad()
    def predict_anomaly_map(
        self,
        image: NDArray[np.float64],
        mask: NDArray[np.bool_] | None = None,
    ) -> NDArray[np.float64]:
        if self._net is None or self._err_med is None or self._err_scale is None:
            raise RuntimeError("Detector must be fitted before calling predict_anomaly_map.")

        arr = self._standardize(_ensure_hwc(image))
        xt = torch.from_numpy(np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)).to(
            self.device
        )
        recon = self._net(xt).cpu().numpy()[0]  # (C, H, W)
        recon_hwc = np.transpose(recon, (1, 2, 0))
        abs_err = np.abs(arr - recon_hwc)  # (H, W, C)
        z_err = np.maximum(
            (abs_err - self._err_med[None, None, :]) / self._err_scale[None, None, :],
            0.0,
        )
        # Max calibrated sigma across channels catches anomalies in ANY modality
        err_map = np.max(z_err, axis=-1)
        if self.smooth_sigma > 0.0:
            err_map = gaussian_filter(err_map, sigma=self.smooth_sigma)
        if mask is not None:
            err_map = np.where(_erode_border_mask(mask, 4), err_map, 0.0)
        return np.asarray(err_map, dtype=np.float64)

    def score_image(
        self,
        anomaly_map: NDArray[np.float64],
        mask: NDArray[np.bool_] | None = None,
    ) -> float:
        m = _erode_border_mask(mask, 4) if mask is not None else np.ones_like(anomaly_map, bool)
        vals = anomaly_map[m]
        if vals.size == 0:
            return 0.0
        # Robust top-0.5% mean score catches localized micro-dents & scratches cleanly
        k = max(5, int(0.005 * vals.size))
        top_k = np.partition(vals, -k)[-k:]
        return float(np.mean(top_k))


class PatchMahalanobisDetector:
    """PaDiM-style multi-scale patch embedding anomaly detector with per-channel Mahalanobis."""

    name: str = "patch_mahalanobis"

    def __init__(
        self,
        scales: tuple[float, ...] = (1.0, 2.5, 5.0),
        smooth_sigma: float = 1.0,
        subsample_stride: int = 2,
    ) -> None:
        self.scales = scales
        self.smooth_sigma = smooth_sigma
        self.subsample_stride = subsample_stride
        self._ch_models: list[
            tuple[
                NDArray[np.float64],  # feat_mean
                NDArray[np.float64],  # feat_std
                NDArray[np.float64],  # lw_mean
                NDArray[np.float64],  # lw_precision
                float,  # normal distance median
                float,  # normal distance MAD scale
            ]
        ] = []

    def _extract_channel_features(self, plane: NDArray[np.float64]) -> NDArray[np.float64]:
        """Extract multi-scale spatial & differential features (H, W, F) for one channel."""
        feats: list[NDArray[np.float64]] = []
        broad = gaussian_filter(plane, sigma=max(self.scales) * 2.5)
        feats.append(plane - broad)
        for sig in self.scales:
            sm = gaussian_filter(plane, sigma=sig)
            gx = sobel(sm, axis=1)
            gy = sobel(sm, axis=0)
            gmag = np.hypot(gx, gy)
            lap = laplace(sm)
            loc_var = np.sqrt(np.maximum(gaussian_filter((plane - sm) ** 2, sigma=sig), 0.0))
            feats.extend([sm - broad, gmag, np.abs(lap), loc_var])
        return np.stack(feats, axis=-1)

    def fit(
        self,
        images: list[NDArray[np.float64]],
        masks: list[NDArray[np.bool_]] | None = None,
    ) -> None:
        if not images:
            raise ValueError("Training image list must not be empty.")
        stack = [_ensure_hwc(img) for img in images]
        n_channels = stack[0].shape[2]
        stride = max(1, self.subsample_stride)
        self._ch_models = []

        for ch in range(n_channels):
            samples: list[NDArray[np.float64]] = []
            for idx, arr in enumerate(stack):
                feat = self._extract_channel_features(arr[:, :, ch])
                sub_f = feat[::stride, ::stride, :]
                if masks is not None:
                    m = _erode_border_mask(masks[idx], 7)[::stride, ::stride]
                    samples.append(sub_f[m])
                else:
                    samples.append(sub_f.reshape(-1, feat.shape[-1]))

            all_feats = np.vstack(samples)
            f_mean = np.mean(all_feats, axis=0)
            f_std = np.maximum(np.std(all_feats, axis=0), 1e-6)
            z_feats = (all_feats - f_mean[None, :]) / f_std[None, :]

            lw = LedoitWolf(store_precision=True).fit(z_feats)
            lw_mean = np.asarray(lw.location_, dtype=np.float64)
            lw_prec = np.asarray(lw.precision_, dtype=np.float64)

            diff = z_feats - lw_mean[None, :]
            d_train = np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", diff, lw_prec, diff), 0.0))
            d_med = float(np.median(d_train))
            # Tail-calibrated scaling puts every channel's normal 99th percentile at 1.0
            d_q99 = float(np.quantile(d_train, 0.99))
            d_scale = max(d_q99 - d_med, 0.5)
            self._ch_models.append((f_mean, f_std, lw_mean, lw_prec, d_med, d_scale))

    def predict_anomaly_map(
        self,
        image: NDArray[np.float64],
        mask: NDArray[np.bool_] | None = None,
    ) -> NDArray[np.float64]:
        if not self._ch_models:
            raise RuntimeError("Detector must be fitted before prediction.")

        arr = _ensure_hwc(image)
        ch_maps: list[NDArray[np.float64]] = []
        for ch, (f_mean, f_std, lw_mean, lw_prec, d_med, d_mad) in enumerate(self._ch_models):
            feat = self._extract_channel_features(arr[:, :, ch])
            z = (feat - f_mean[None, None, :]) / f_std[None, None, :]
            diff = z - lw_mean[None, None, :]
            dist2 = np.einsum("hwi,ij,hwj->hw", diff, lw_prec, diff)
            dist = np.sqrt(np.maximum(dist2, 0.0))
            ch_maps.append(np.maximum((dist - d_med) / d_mad, 0.0))

        amap = np.max(np.stack(ch_maps, axis=-1), axis=-1)
        if self.smooth_sigma > 0.0:
            amap = gaussian_filter(amap, sigma=self.smooth_sigma)
        if mask is not None:
            amap = np.where(_erode_border_mask(mask, 7), amap, 0.0)
        return np.asarray(amap, dtype=np.float64)

    def score_image(
        self,
        anomaly_map: NDArray[np.float64],
        mask: NDArray[np.bool_] | None = None,
    ) -> float:
        m = _erode_border_mask(mask, 7) if mask is not None else np.ones_like(anomaly_map, bool)
        vals = anomaly_map[m]
        if vals.size == 0:
            return 0.0
        k = max(5, int(0.005 * vals.size))
        top_k = np.partition(vals, -k)[-k:]
        return float(np.mean(top_k))


def _modality_array(
    sample: InspectionSample,
    modality: Literal["plain_photo", "curvature_map", "fused"],
) -> NDArray[np.float64]:
    if modality == "plain_photo":
        return sample.plain_photo[:, :, None]
    if modality == "curvature_map":
        return sample.curvature_map
    if modality == "fused":
        return np.concatenate([sample.plain_photo[:, :, None], sample.curvature_map], axis=-1)
    raise ValueError(f"Unknown modality '{modality}'.")


def generate_inspection_benchmark_dataset(
    calibration: SystemCalibration | None = None,
    image_size: tuple[int, int] = (96, 128),
    num_train_ok: int = 16,
    num_test_ok: int = 10,
    num_per_defect_category: int = 6,
    noise_std: float = 0.004,
    seed: int = 42,
) -> BenchmarkDataset:
    """Generate a physics-simulated manufacturing dataset through the full PMD pipeline.

    Creates realistic part-to-part variations (base tilt, slight bow, illumination/noise)
    for normal parts, and 4 defect types: `micro_dent`, `waviness`, `scratch`, and `stain`.
    """
    from surface_detection.calibration import build_manual_system_calibration

    rng = np.random.default_rng(seed)
    h_px, w_px = image_size
    if calibration is None:
        cam = CameraIntrinsics.from_fov(w_px, h_px, horizontal_fov_deg=22.0)
        cal = build_manual_system_calibration(
            monitor=MonitorSpec(width_px=640, height_px=480, width_mm=527.0, height_mm=296.5),
            camera=cam,
            screen_center_camera_mm=(0.0, 10.0, 0.0),
            reference_plane_z_mm=500.0,
        )
    else:
        cal = calibration

    fringe_cfg = FringePatternConfig(num_steps=4, frequencies=[1, 4, 16])
    linearizer = MonitorLinearizer.from_gamma(2.2)

    def _make_sample(sample_id: str, category: str) -> InspectionSample:
        # Part-to-part natural geometric tolerances (normal smooth bow + slight placement tilt)
        tilt_x = float(rng.uniform(-0.008, 0.008))
        tilt_y = float(rng.uniform(-0.008, 0.008))
        bow_x = float(rng.uniform(-1.5e-5, 1.5e-5))
        bow_y = float(rng.uniform(-1.5e-5, 1.5e-5))
        refl = float(rng.uniform(0.78, 0.92))

        dent_params: tuple[float, float, float, float] | None = None
        wave_params: tuple[float, float, float, float, float] | None = None
        scratch_params: tuple[float, float, float, float, float, float] | None = None
        stain_params: tuple[float, float, float, float] | None = None

        if category == "micro_dent":
            cx = float(rng.uniform(-35.0, 35.0))
            cy = float(rng.uniform(-24.0, 24.0))
            amp = float(rng.uniform(-0.055, -0.028))  # 28-55 um shallow dent
            sig = float(rng.uniform(4.5, 7.0))
            dent_params = (cx, cy, amp, sig)
        elif category == "waviness":
            cx = float(rng.uniform(-28.0, 28.0))
            cy = float(rng.uniform(-18.0, 18.0))
            amp = float(rng.uniform(0.0055, 0.0095))  # 5.5-9.5 um ripple
            sig = float(rng.uniform(13.0, 18.0))
            wavelength = float(rng.uniform(5.0, 7.0))
            wave_params = (cx, cy, amp, sig, wavelength)
        elif category == "scratch":
            x0 = float(rng.uniform(-36.0, -5.0))
            y0 = float(rng.uniform(-24.0, 24.0))
            angle = float(rng.uniform(-0.9, 0.9))
            length = float(rng.uniform(22.0, 42.0))
            x1 = x0 + length * np.cos(angle)
            y1 = y0 + length * np.sin(angle)
            depth = float(rng.uniform(0.022, 0.038))
            width = float(rng.uniform(1.4, 2.0))
            scratch_params = (x0, y0, x1, y1, depth, width)
        elif category == "stain":
            cx = float(rng.uniform(-32.0, 32.0))
            cy = float(rng.uniform(-22.0, 22.0))
            strength = float(rng.uniform(0.45, 0.75))
            sig = float(rng.uniform(5.0, 9.0))
            stain_params = (cx, cy, strength, sig)

        def _h_only(x: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.float64]:
            h = tilt_x * x + tilt_y * y + bow_x * (x**2) + bow_y * (y**2)
            if dent_params is not None:
                cx, cy, amp, sig = dent_params
                h = h + amp * np.exp(-0.5 * ((x - cx) ** 2 + (y - cy) ** 2) / (sig**2))
            if wave_params is not None:
                cx, cy, amp, sig, wl = wave_params
                env = np.exp(-0.5 * ((x - cx) ** 2 + (y - cy) ** 2) / (sig**2))
                h = h + amp * env * np.sin(2.0 * np.pi * (x - cx) / wl) * np.cos(
                    2.0 * np.pi * (y - cy) / (1.15 * wl)
                )
            if scratch_params is not None:
                x0, y0, x1, y1, depth, width = scratch_params
                vx, vy = x1 - x0, y1 - y0
                l2 = max(vx * vx + vy * vy, 1e-6)
                tp = np.clip(((x - x0) * vx + (y - y0) * vy) / l2, 0.0, 1.0)
                dist2 = (x - (x0 + tp * vx)) ** 2 + (y - (y0 + tp * vy)) ** 2
                h = h - depth * (np.sin(np.pi * tp) ** 0.5) * np.exp(-0.5 * dist2 / (width**2))
            return h

        # Pre-compute approximate (x, y) grid on nominal plane to create aligned stain & GT masks
        dx_nom = cal.reference_plane_z_mm / cal.camera.fx
        dy_nom = cal.reference_plane_z_mm / cal.camera.fy
        yy, xx = np.mgrid[0 : cal.camera.height_px, 0 : cal.camera.width_px].astype(np.float64)
        xg = (xx - cal.camera.cx) * dx_nom
        yg = (yy - cal.camera.cy) * dy_nom

        stain_map = np.zeros_like(xg)
        gt_mask = np.zeros_like(xg, dtype=bool)
        if dent_params is not None:
            cx, cy, _, sig = dent_params
            gt_mask = ((xg - cx) ** 2 + (yg - cy) ** 2) <= (1.7 * sig) ** 2
        elif wave_params is not None:
            cx, cy, _, sig, _ = wave_params
            gt_mask = ((xg - cx) ** 2 + (yg - cy) ** 2) <= (1.35 * sig) ** 2
        elif scratch_params is not None:
            x0, y0, x1, y1, _, width = scratch_params
            vx, vy = x1 - x0, y1 - y0
            l2 = max(vx * vx + vy * vy, 1e-6)
            tp = np.clip(((xg - x0) * vx + (yg - y0) * vy) / l2, 0.0, 1.0)
            dist2 = (xg - (x0 + tp * vx)) ** 2 + (yg - (y0 + tp * vy)) ** 2
            gt_mask = dist2 <= (1.8 * width) ** 2
            # Scratches scatter slightly in plain photos too (weak visual trace)
            stain_map = 0.14 * np.exp(-0.5 * dist2 / (width**2))
        elif stain_params is not None:
            cx, cy, strength, sig = stain_params
            stain_map = strength * np.exp(-0.5 * ((xg - cx) ** 2 + (yg - cy) ** 2) / (sig**2))
            gt_mask = ((xg - cx) ** 2 + (yg - cy) ** 2) <= (1.6 * sig) ** 2

        sample_seed = int(rng.integers(0, 1_000_000))
        scene = simulate_deflectometry_capture(
            height_fn=numerical_height_func(_h_only, eps_mm=1e-3),
            calibration=cal,
            fringe_config=fringe_cfg,
            monitor_gamma=2.2,
            linearizer=linearizer,
            reflectivity=refl,
            noise_std=noise_std,
            stain_map=stain_map,
            defect_mask=gt_mask,
            seed=sample_seed,
        )
        phase_map = decode_deflectometry_phase(
            scene.captures,
            monitor=cal.monitor,
            frequencies=fringe_cfg.frequencies,
        )
        # Single-iteration fast reconstruction is exact within <1% for near-flat glossy parts
        recon = reconstruct_surface_from_phase(
            phase_map,
            calibration=cal,
            num_iterations=1,
            integration_method="dct",
        )
        curv = np.stack([recon.curvature.mean_curvature, recon.curvature.hessian_norm], axis=-1)

        return InspectionSample(
            sample_id=sample_id,
            category=category,
            is_defect=(category != "ok"),
            plain_photo=scene.plain_photo,
            curvature_map=curv,
            valid_mask=recon.valid_mask,
            gt_defect_mask=gt_mask & recon.valid_mask,
        )

    train_ok = [_make_sample(f"train_ok_{i:02d}", "ok") for i in range(num_train_ok)]
    test_samples = [_make_sample(f"test_ok_{i:02d}", "ok") for i in range(num_test_ok)]
    for cat in ("micro_dent", "waviness", "scratch", "stain"):
        for i in range(num_per_defect_category):
            test_samples.append(_make_sample(f"test_{cat}_{i:02d}", cat))

    return BenchmarkDataset(train_ok=train_ok, test_samples=test_samples)


def evaluate_detector_comparison(
    dataset: BenchmarkDataset,
    model_type: Literal["patch_mahalanobis", "conv_autoencoder"] = "conv_autoencoder",
    modalities: tuple[Literal["plain_photo", "curvature_map", "fused"], ...] = (
        "plain_photo",
        "curvature_map",
        "fused",
    ),
    epochs: int = 45,
    seed: int = 42,
) -> tuple[
    DetectorComparisonReport,
    dict[str, list[NDArray[np.float64]]],
]:
    """Train and compare identical anomaly detectors across Plain Photo, Curvature, and Fused."""
    evaluations: list[ModalityEvaluation] = []
    anomaly_maps_by_modality: dict[str, list[NDArray[np.float64]]] = {}

    for modality in modalities:
        detector: BaseAnomalyDetector
        if model_type == "conv_autoencoder":
            detector = ConvAutoencoderDetector(epochs=epochs, seed=seed)
        else:
            detector = PatchMahalanobisDetector()

        train_imgs = [_modality_array(s, modality) for s in dataset.train_ok]
        train_masks = [s.valid_mask for s in dataset.train_ok]
        detector.fit(train_imgs, train_masks)

        # Calibrate 5% FPR threshold on normal training + test OK? Calibrate strictly on test_ok
        # or 95th percentile of normal scores (using train_ok leave-in / test_ok quantile).
        test_maps: list[NDArray[np.float64]] = []
        y_true_img: list[int] = []
        y_score_img: list[float] = []
        px_true_all: list[NDArray[np.int32]] = []
        px_score_all: list[NDArray[np.float64]] = []

        for sample in dataset.test_samples:
            amap = detector.predict_anomaly_map(
                _modality_array(sample, modality), sample.valid_mask
            )
            score = detector.score_image(amap, sample.valid_mask)
            test_maps.append(amap)
            y_true_img.append(1 if sample.is_defect else 0)
            y_score_img.append(score)

            eval_mask = _erode_border_mask(sample.valid_mask, 4)
            px_true_all.append(sample.gt_defect_mask[eval_mask].astype(np.int32))
            px_score_all.append(amap[eval_mask])

        anomaly_maps_by_modality[modality] = test_maps

        y_true_arr = np.asarray(y_true_img, dtype=np.int32)
        y_score_arr = np.asarray(y_score_img, dtype=np.float64)
        ok_scores = y_score_arr[y_true_arr == 0]
        defect_scores = y_score_arr[y_true_arr == 1]

        thresh = float(np.quantile(ok_scores, 0.95)) if ok_scores.size > 0 else 0.0
        img_auroc = float(roc_auc_score(y_true_arr, y_score_arr))
        img_ap = float(average_precision_score(y_true_arr, y_score_arr))
        overall_recall = float(np.mean(defect_scores > thresh)) if defect_scores.size > 0 else 0.0

        px_true = np.concatenate(px_true_all)
        px_score = np.concatenate(px_score_all)
        px_auroc = float(roc_auc_score(px_true, px_score)) if np.any(px_true > 0) else 0.0
        px_ap = float(average_precision_score(px_true, px_score)) if np.any(px_true > 0) else 0.0

        # Per-category breakdown: compare each defect category vs. normal test parts
        categories = sorted({s.category for s in dataset.test_samples if s.is_defect})
        per_cat: list[DefectCategoryMetrics] = []
        for cat in categories:
            cat_scores = np.asarray(
                [
                    sc
                    for s, sc in zip(dataset.test_samples, y_score_img, strict=True)
                    if s.category == cat
                ],
                dtype=np.float64,
            )
            cat_y = np.concatenate([np.zeros(ok_scores.size), np.ones(cat_scores.size)])
            cat_s = np.concatenate([ok_scores, cat_scores])
            cat_auroc = float(roc_auc_score(cat_y, cat_s)) if ok_scores.size > 0 else 0.0
            cat_recall = float(np.mean(cat_scores > thresh))
            per_cat.append(
                DefectCategoryMetrics(
                    category=cat,
                    count=int(cat_scores.size),
                    image_auroc=cat_auroc,
                    recall_at_5pct_fpr=cat_recall,
                    mean_anomaly_score=float(np.mean(cat_scores)),
                )
            )

        evaluations.append(
            ModalityEvaluation(
                modality=modality,
                model_name=detector.name,
                image_auroc=img_auroc,
                image_ap=img_ap,
                pixel_auroc=px_auroc,
                pixel_ap=px_ap,
                threshold_at_5pct_fpr=thresh,
                overall_recall_at_5pct_fpr=overall_recall,
                per_category=per_cat,
            )
        )

    num_test_ok = sum(1 for s in dataset.test_samples if not s.is_defect)
    num_test_def = len(dataset.test_samples) - num_test_ok
    report = DetectorComparisonReport(
        model_name=model_type,
        num_train_ok=len(dataset.train_ok),
        num_test_ok=num_test_ok,
        num_test_defects=num_test_def,
        modalities=evaluations,
    )
    return report, anomaly_maps_by_modality
