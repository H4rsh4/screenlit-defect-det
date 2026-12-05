"""Non-interactive Matplotlib diagnostic visualizations for all 7 inspection rungs."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from numpy.typing import NDArray

from surface_detection.anomaly import BenchmarkDataset, DetectorComparisonReport
from surface_detection.curved_surface import CurvedSurfaceAnalysis
from surface_detection.deflectometry import DeflectometryPhaseMap
from surface_detection.detection_limit import TapeAnalysisOutputs
from surface_detection.geometry import SurfaceReconstruction
from surface_detection.linearization import GammaCalibration, HarmonicRippleReport
from surface_detection.photometric_stereo import PhotometricStereoResult


def _save_fig(fig: plt.Figure, output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_gamma_linearization(
    calibration: GammaCalibration,
    ripple_before: HarmonicRippleReport,
    ripple_after: HarmonicRippleReport,
    phase_resid_before: NDArray[np.float64],
    phase_resid_after: NDArray[np.float64],
    output_path: str | Path,
) -> Path:
    """Rung 2 figure: Gamma curve, inverse LUT, and before/after 4*phi phase ripple."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))

    u = np.asarray(calibration.input_levels)
    y_norm = np.asarray(calibration.normalized_radiance)
    lut_grid = np.linspace(0.0, 1.0, 256)
    lut_vals = np.asarray(calibration.inverse_lut_float)

    ax = axes[0]
    ax.plot(u, y_norm, "o-", label=f"Measured ($\\gamma={calibration.gamma:.2f}$)", color="#d62728")
    ax.plot(lut_grid, lut_vals, "--", label="Inverse LUT $f^{-1}(L)$", color="#1f77b4")
    ax.plot([0, 1], [0, 1], ":", color="gray", label="Ideal linear")
    ax.set_title("Monitor Gamma & Inverse LUT")
    ax.set_xlabel("Normalized Command / Target")
    ax.set_ylabel("Normalized Response / Output")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    px = np.arange(phase_resid_before.size)
    ax.plot(
        px,
        phase_resid_before * 1000.0,
        label=f"Raw gamma (RMS={ripple_before.phase_ripple_rms_rad * 1e3:.2f} mrad)",
        color="#d62728",
        alpha=0.85,
    )
    ax.plot(
        px,
        phase_resid_after * 1000.0,
        label=f"Linearized (RMS={ripple_after.phase_ripple_rms_rad * 1e3:.2f} mrad)",
        color="#2ca02c",
        linewidth=1.5,
    )
    ax.set_title("Flat-Mirror 4φ Phase Ripple Suppression")
    ax.set_xlabel("Pixel Column")
    ax.set_ylabel("Phase Residual (mrad)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[2]
    labels = ["Phase RMS\n(mrad)", "Phase P2V\n(mrad)", "Fringe THD\n(%)"]
    before_vals = [
        ripple_before.phase_ripple_rms_rad * 1e3,
        ripple_before.phase_ripple_p2v_rad * 1e3,
        ripple_before.thd_percent,
    ]
    after_vals = [
        ripple_after.phase_ripple_rms_rad * 1e3,
        ripple_after.phase_ripple_p2v_rad * 1e3,
        ripple_after.thd_percent,
    ]
    x_pos = np.arange(len(labels))
    w = 0.36
    ax.bar(x_pos - w / 2, before_vals, width=w, label="Unlinearized", color="#d62728", alpha=0.85)
    ax.bar(x_pos + w / 2, after_vals, width=w, label="Linearized LUT", color="#2ca02c", alpha=0.85)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.set_title("Distortion Metrics Before vs. After")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Rung 2 — Monitor Linearization (Gamma Inversion)", fontsize=13, fontweight="bold")
    return _save_fig(fig, output_path)


def plot_deflectometry_overview(
    plain_photo: NDArray[np.float64],
    sample_fringe: NDArray[np.float64],
    phase_map: DeflectometryPhaseMap,
    reconstruction: SurfaceReconstruction,
    phase_residual: NDArray[np.float64],
    output_path: str | Path,
) -> Path:
    """Rungs 1 & 3 figure: Plain photo vs. stripes, phase residual, height (um), and curvature."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.8))
    mask = reconstruction.valid_mask

    im0 = axes[0, 0].imshow(plain_photo, cmap="gray", vmin=0, vmax=1)
    axes[0, 0].set_title("Plain Photo (Dents Nearly Invisible)")
    fig.colorbar(im0, ax=axes[0, 0], fraction=0.046)

    im1 = axes[0, 1].imshow(sample_fringe, cmap="gray")
    axes[0, 1].set_title("Reflected Monitor Stripes (Bent by Dents)")
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.046)

    res_vis = np.where(mask, phase_residual, np.nan)
    vmax_p = float(np.nanpercentile(np.abs(res_vis), 99)) if np.any(mask) else 1.0
    im2 = axes[0, 2].imshow(res_vis, cmap="RdBu_r", vmin=-vmax_p, vmax=vmax_p)
    axes[0, 2].set_title("Detrended Phase Residual (rad)")
    fig.colorbar(im2, ax=axes[0, 2], fraction=0.046)

    sx_vis = np.where(mask, reconstruction.slope_p * 1000.0, np.nan)
    im3 = axes[1, 0].imshow(sx_vis, cmap="coolwarm")
    axes[1, 0].set_title("Surface Slope p = dh/dx (mrad)")
    fig.colorbar(im3, ax=axes[1, 0], fraction=0.046)

    h_um = np.where(mask, reconstruction.height_mm * 1000.0, np.nan)
    im4 = axes[1, 1].imshow(h_um, cmap="viridis")
    axes[1, 1].set_title("Integrated Height Map (um)")
    fig.colorbar(im4, ax=axes[1, 1], fraction=0.046)

    curv = np.where(mask, reconstruction.curvature.mean_curvature * 1000.0, np.nan)
    vc = float(np.nanpercentile(np.abs(curv), 99)) if np.any(mask) else 1.0
    im5 = axes[1, 2].imshow(curv, cmap="RdBu_r", vmin=-vc, vmax=vc)
    axes[1, 2].set_title("Mean Curvature H (1/m)")
    fig.colorbar(im5, ax=axes[1, 2], fraction=0.046)

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        "Rungs 1 & 3 — Phase-Measuring Deflectometry: Stripes -> Phase -> Slope -> Height & Curvature",
        fontsize=13,
        fontweight="bold",
    )
    return _save_fig(fig, output_path)


def plot_tape_detection_limit(
    outputs: TapeAnalysisOutputs,
    x_mm: NDArray[np.float64],
    gt_height_um: NDArray[np.float64] | None,
    output_path: str | Path,
) -> Path:
    """Rung 4 figure: Detrended tape height map, cross-section profile, and linearity/LoD plot."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6), gridspec_kw={"wspace": 0.34})
    h_um = outputs.detrended_height_um
    rep = outputs.report

    im = axes[0].imshow(h_um, cmap="inferno")
    axes[0].set_title(
        f"Clear Tape on Glass Height (um)\nNoise floor = {rep.noise_floor_rms_um:.2f} um"
    )
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    fig.colorbar(im, ax=axes[0], fraction=0.046)

    # Central horizontal cross-section
    mid_row = h_um.shape[0] // 2
    x_slice = x_mm[mid_row, :]
    axes[1].plot(x_slice, h_um[mid_row, :], label="PMD Reconstructed", color="#1f77b4", lw=1.6)
    if gt_height_um is not None:
        axes[1].plot(
            x_slice,
            gt_height_um[mid_row, :],
            "--",
            label="Ground Truth",
            color="#ff7f0e",
            lw=1.3,
        )
    axes[1].axhline(
        rep.lod_3sigma_um,
        color="#2ca02c",
        ls=":",
        label=f"3-sigma LoD ({rep.lod_3sigma_um:.1f} um)",
    )
    axes[1].set_title("Horizontal Cross-Section Across Tape Steps")
    axes[1].set_xlabel("X Position on Glass (mm)")
    axes[1].set_ylabel("Height Above Bare Glass (um)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    # Linearity plot
    layers = [m.num_layers for m in rep.layers]
    nom = [m.nominal_height_um for m in rep.layers]
    meas = [m.measured_height_um for m in rep.layers]
    errs = [m.measured_std_um for m in rep.layers]
    axes[2].errorbar(
        layers, meas, yerr=errs, fmt="o-", color="#1f77b4", capsize=4, label="Measured"
    )
    axes[2].plot(
        [0, *layers],
        [0.0, *nom],
        "--",
        color="#d62728",
        label=f"Nominal ({rep.nominal_layer_thickness_um:.0f} um/layer)",
    )
    axes[2].axhline(
        rep.lod_3sigma_um,
        color="#2ca02c",
        ls=":",
        label=f"3-sigma LoD = {rep.lod_3sigma_um:.1f} um",
    )
    axes[2].axhline(
        rep.lod_5sigma_um,
        color="#9467bd",
        ls="-.",
        label=f"5-sigma LoD = {rep.lod_5sigma_um:.1f} um",
    )
    axes[2].set_title(
        f"Step Linearity ($R^2={rep.linearity_r2:.4f}$, {rep.estimated_um_per_layer:.1f} um/layer)"
    )
    axes[2].set_xlabel("Tape Layers")
    axes[2].set_ylabel("Measured Step Height (um)")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)

    fig.suptitle(
        "Rung 4 — Clear Tape on Glass Detection Limit Metrology", fontsize=13, fontweight="bold"
    )
    return _save_fig(fig, output_path)


def plot_photometric_stereo(
    plain_photo: NDArray[np.float64],
    result: PhotometricStereoResult,
    plain_snr: float | None,
    normal_snr: float | None,
    output_path: str | Path,
) -> Path:
    """Rung 5 figure: Plain matte photo vs. albedo, RGB normals, high-pass slope, and height."""
    fig, axes = plt.subplots(
        2, 3, figsize=(16.0, 8.8), gridspec_kw={"wspace": 0.28, "hspace": 0.22}
    )

    axes[0, 0].imshow(plain_photo, cmap="gray")
    snr_txt = f" (SNR={plain_snr:.1f})" if plain_snr is not None else ""
    axes[0, 0].set_title(f"Plain Uniform-Lit Matte Photo{snr_txt}")

    axes[0, 1].imshow(result.albedo, cmap="gray")
    axes[0, 1].set_title("Recovered Albedo (Geometry Separated)")

    axes[0, 2].imshow(result.normal_map_rgb)
    axes[0, 2].set_title("Recovered Surface Normals (RGB)")

    im3 = axes[1, 0].imshow(result.feature_enhancement, cmap="magma")
    nsnr_txt = f" (SNR={normal_snr:.1f})" if normal_snr is not None else ""
    axes[1, 0].set_title(f"High-Pass Normal Feature Map{nsnr_txt}")
    fig.colorbar(im3, ax=axes[1, 0], fraction=0.046)

    curv = result.curvature.mean_curvature * 1000.0
    vc = (
        float(np.percentile(np.abs(curv[result.valid_mask]), 99))
        if np.any(result.valid_mask)
        else 1.0
    )
    im4 = axes[1, 1].imshow(curv, cmap="RdBu_r", vmin=-vc, vmax=vc)
    axes[1, 1].set_title("Mean Curvature (Stamped Text & Scratches)")
    fig.colorbar(im4, ax=axes[1, 1], fraction=0.046)

    im5 = axes[1, 2].imshow(result.height_mm * 1000.0, cmap="viridis")
    axes[1, 2].set_title("Integrated Height Map (um)")
    fig.colorbar(im5, ax=axes[1, 2], fraction=0.046)

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        "Rung 5 — Matte-Part Inspection via Monitor Photometric Stereo",
        fontsize=13,
        fontweight="bold",
    )
    return _save_fig(fig, output_path)


def plot_anomaly_comparison(
    report: DetectorComparisonReport,
    dataset: BenchmarkDataset,
    anomaly_maps: dict[str, list[NDArray[np.float64]]],
    output_path: str | Path,
) -> Path:
    """Rung 6 figure: Per-defect-category AUROC bars + side-by-side qualitative heatmaps."""
    categories = [c.category for c in report.modalities[0].per_category]
    n_cats = len(categories)

    fig = plt.figure(figsize=(15.5, 3.2 * (n_cats + 1)))
    gs = fig.add_gridspec(
        n_cats + 1, 5, height_ratios=[1.25] + [1.0] * n_cats, hspace=0.35, wspace=0.18
    )

    # Top row spans columns 0..2 (Per-category AUROC) and 3..4 (Overall AUROC/Pixel AUROC)
    ax_cat = fig.add_subplot(gs[0, :3])
    x = np.arange(n_cats)
    width = 0.25
    colors = {"plain_photo": "#e07a5f", "curvature_map": "#3d85c6", "fused": "#2a9d8f"}
    for m_idx, mod in enumerate(report.modalities):
        vals = [c.image_auroc for c in mod.per_category]
        offset = (m_idx - 0.5 * (len(report.modalities) - 1)) * width
        ax_cat.bar(
            x + offset,
            vals,
            width=width,
            label=mod.modality.replace("_", " ").title(),
            color=colors.get(mod.modality, "#555555"),
        )
    ax_cat.set_xticks(x)
    ax_cat.set_xticklabels([c.replace("_", "\n") for c in categories])
    ax_cat.set_ylim(0.0, 1.08)
    ax_cat.set_ylabel("Image AUROC")
    ax_cat.set_title("What Each Detector Catches — Per Defect Category AUROC")
    ax_cat.legend(fontsize=8, loc="lower right")
    ax_cat.grid(axis="y", alpha=0.3)

    ax_ov = fig.add_subplot(gs[0, 3:])
    metric_names = ["Image\nAUROC", "Pixel\nAUROC", "Recall\n@5%FPR"]
    xm = np.arange(len(metric_names))
    for m_idx, mod in enumerate(report.modalities):
        vals = [mod.image_auroc, mod.pixel_auroc, mod.overall_recall_at_5pct_fpr]
        offset = (m_idx - 0.5 * (len(report.modalities) - 1)) * width
        ax_ov.bar(
            xm + offset,
            vals,
            width=width,
            label=mod.modality.replace("_", " ").title(),
            color=colors.get(mod.modality, "#555555"),
        )
    ax_ov.set_xticks(xm)
    ax_ov.set_xticklabels(metric_names)
    ax_ov.set_ylim(0.0, 1.08)
    ax_ov.set_title(f"Overall Comparison ({report.model_name})")
    ax_ov.grid(axis="y", alpha=0.3)

    # Qualitative rows: 1 representative sample from each defect category
    for row_idx, cat in enumerate(categories, start=1):
        sample_idx = next(i for i, s in enumerate(dataset.test_samples) if s.category == cat)
        sample = dataset.test_samples[sample_idx]
        plain_map = anomaly_maps.get(
            "plain_photo", [np.zeros_like(sample.plain_photo)] * len(dataset.test_samples)
        )[sample_idx]
        curv_map = anomaly_maps.get(
            "curvature_map", [np.zeros_like(sample.plain_photo)] * len(dataset.test_samples)
        )[sample_idx]

        panels = [
            (sample.plain_photo, "gray", f"{cat}: Plain Photo"),
            (sample.curvature_map[:, :, 0], "RdBu_r", f"{cat}: Mean Curvature"),
            (sample.gt_defect_mask.astype(np.float64), "gray", "Ground Truth Mask"),
            (plain_map, "hot", "Plain-Photo Detector"),
            (curv_map, "hot", "Curvature Detector"),
        ]
        for col_idx, (img, cmap, title) in enumerate(panels):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            if cmap == "RdBu_r":
                vm = max(float(np.percentile(np.abs(img), 99)), 1e-6)
                ax.imshow(img, cmap=cmap, vmin=-vm, vmax=vm)
            else:
                ax.imshow(img, cmap=cmap)
            ax.set_title(title, fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        "Rung 6 — Learned Anomaly Detectors: Plain Photos vs. Curvature Maps",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    return _save_fig(fig, output_path)


def plot_motorcycle_tank_inspection(
    plain_photo: NDArray[np.float64],
    sample_fringe: NDArray[np.float64],
    reconstruction: SurfaceReconstruction,
    analysis: CurvedSurfaceAnalysis,
    output_path: str | Path,
) -> Path:
    """Rung 7 figure: Full curved painted motorcycle tank inspection dashboard."""
    fig, axes = plt.subplots(
        2, 3, figsize=(16.2, 9.2), gridspec_kw={"wspace": 0.26, "hspace": 0.22}
    )
    mask = reconstruction.valid_mask
    rep = analysis.report

    axes[0, 0].imshow(plain_photo, cmap="gray")
    axes[0, 0].set_title("Curved Metallic Tank — Plain Photo")

    axes[0, 1].imshow(sample_fringe, cmap="gray")
    axes[0, 1].set_title("Reflected Stripes (Bent by Tank + Defects)")

    full_h = np.where(mask, reconstruction.height_mm, np.nan)
    im2 = axes[0, 2].imshow(full_h, cmap="viridis")
    axes[0, 2].set_title(f"Full 3D Tank Shape (mm, Sag={rep.macro_sag_mm:.1f} mm)")
    fig.colorbar(im2, ax=axes[0, 2], fraction=0.046)

    res_h = np.where(analysis.interior_mask, analysis.residual_height_um, np.nan)
    vh = float(np.nanpercentile(np.abs(res_h), 99.2)) if np.any(analysis.interior_mask) else 10.0
    im3 = axes[1, 0].imshow(res_h, cmap="RdBu_r", vmin=-vh, vmax=vh)
    axes[1, 0].set_title("Base-Form Removed Residual Height (um)")
    fig.colorbar(im3, ax=axes[1, 0], fraction=0.046)

    curv = np.where(
        analysis.interior_mask, analysis.residual_curvature.mean_curvature * 1000.0, np.nan
    )
    vc = float(np.nanpercentile(np.abs(curv), 99.2)) if np.any(analysis.interior_mask) else 1.0
    im4 = axes[1, 1].imshow(curv, cmap="RdBu_r", vmin=-vc, vmax=vc)
    axes[1, 1].set_title(f"Residual Curvature & Detected Defects ({len(rep.defects)})")
    fig.colorbar(im4, ax=axes[1, 1], fraction=0.046)

    h_img, w_img = mask.shape
    cx_img, cy_img = 0.5 * w_img, 0.5 * h_img
    kind_colors = {
        "dent": "#00e5ff",
        "dust_nib": "#ffea00",
        "scratch": "#ff00ff",
        "anomaly": "#00ff00",
    }
    for d in rep.defects:
        rad_px = max(6.0, 0.5 * d.equiv_diameter_mm / max(reconstruction.pixel_pitch_x_mm, 1e-3))
        circ = Circle(
            (d.center_u_px, d.center_v_px),
            radius=rad_px,
            fill=False,
            edgecolor=kind_colors.get(d.kind, "lime"),
            linewidth=1.8,
        )
        axes[1, 1].add_patch(circ)
        # Place label radially outward from tank center so nearby defect callouts never overlap
        on_left = d.center_u_px < cx_img
        dx_lbl = -(rad_px + 4.0) if on_left else (rad_px + 4.0)
        dy_lbl = -8.0 if d.center_v_px < cy_img else 8.0
        axes[1, 1].text(
            d.center_u_px + dx_lbl,
            d.center_v_px + dy_lbl,
            f"#{d.defect_id} {d.kind}\n({d.peak_height_um:+.0f} um)",
            color="black",
            fontsize=7.5,
            ha="right" if on_left else "left",
            va="center",
            bbox={"facecolor": "white", "alpha": 0.84, "edgecolor": "#888888", "pad": 1.4},
        )

    sw = np.where(analysis.interior_mask, analysis.short_wave_map_um, np.nan)
    vsw = float(np.nanpercentile(np.abs(sw), 99.5)) if np.any(analysis.interior_mask) else 2.0
    im5 = axes[1, 2].imshow(sw, cmap="PuOr", vmin=-vsw, vmax=vsw)
    axes[1, 2].set_title(
        f"Orange Peel (SW={rep.waviness.short_wave_rms_um:.2f} um, DOI={rep.waviness.doi_proxy_score:.1f})"
    )
    fig.colorbar(im5, ax=axes[1, 2], fraction=0.046)

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        "Rung 7 — Curved Painted Metal Inspection (Motorcycle Tank / Automotive Paint Line)",
        fontsize=13,
        fontweight="bold",
    )
    return _save_fig(fig, output_path)
