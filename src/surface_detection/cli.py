"""Typer CLI (`surface-inspect`) exposing real hardware capture, analysis, and 7-rung demos."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Literal

import cv2
import numpy as np
import typer
from numpy.typing import NDArray
from rich.console import Console
from rich.table import Table

from surface_detection.anomaly import (
    evaluate_detector_comparison,
    generate_inspection_benchmark_dataset,
)
from surface_detection.calibration import (
    MirrorObservation,
    build_manual_system_calibration,
    calibrate_camera_checkerboard,
    calibrate_screen_from_mirrors,
    detect_checkerboard_corners,
)
from surface_detection.curved_surface import inspect_curved_painted_surface
from surface_detection.deflectometry import (
    FringePatternConfig,
    compute_phase_residual,
    decode_deflectometry_phase,
)
from surface_detection.detection_limit import run_simulated_tape_experiment
from surface_detection.geometry import reconstruct_surface_from_phase
from surface_detection.hardware import (
    capture_deflectometry_sequence,
    capture_gamma_sequence,
    capture_mirror_calibration_sequence,
    capture_photometric_stereo_sequence,
    load_deflectometry_folder,
    load_grayscale_float,
)
from surface_detection.linearization import (
    GammaCalibration,
    MonitorLinearizer,
    analyze_fringe_ripple,
    fit_gamma_curve,
    generate_gamma_calibration_levels,
    measure_roi_means,
    simulate_monitor_emission,
)
from surface_detection.models import CameraIntrinsics, MonitorSpec, SystemCalibration
from surface_detection.photometric_stereo import (
    compute_feature_contrast_snr,
    generate_monitor_patch_layout,
    reconstruct_photometric_stereo,
)
from surface_detection.simulator import (
    make_dented_flat_surface,
    make_motorcycle_tank_surface,
    simulate_deflectometry_capture,
    simulate_matte_photometric_scene,
)
from surface_detection.visualization import (
    plot_anomaly_comparison,
    plot_deflectometry_overview,
    plot_gamma_linearization,
    plot_motorcycle_tank_inspection,
    plot_photometric_stereo,
    plot_tape_detection_limit,
)

app = typer.Typer(
    name="surface-inspect",
    help="Screenlit inspects glossy and matte surfaces using your monitor as the light source.",
    no_args_is_help=True,
)
capture_app = typer.Typer(help="Capture structured-light sequences using monitor + camera.")
calibrate_app = typer.Typer(help="Calibrate camera intrinsics and camera-to-screen pose.")
demo_app = typer.Typer(help="Run physics-simulated end-to-end verification demos for all 7 rungs.")

app.add_typer(capture_app, name="capture")
app.add_typer(calibrate_app, name="calibrate")
app.add_typer(demo_app, name="demo")

console = Console()


# ---------------------------------------------------------------------------
# Hardware Capture Commands
# ---------------------------------------------------------------------------


@capture_app.command("gamma")
def cmd_capture_gamma(
    output_dir: Annotated[Path, typer.Option(help="Directory to save frames.")] = Path(
        "captures/gamma"
    ),
    monitor_width_px: Annotated[int, typer.Option()] = 1920,
    monitor_height_px: Annotated[int, typer.Option()] = 1080,
    monitor_width_mm: Annotated[float, typer.Option()] = 527.0,
    monitor_height_mm: Annotated[float, typer.Option()] = 296.5,
    num_levels: Annotated[int, typer.Option(min=5, max=65)] = 17,
    camera_index: Annotated[int, typer.Option()] = 0,
    manual_trigger: Annotated[
        bool, typer.Option(help="Step with SPACE for phone/DSLR capture.")
    ] = False,
    exposure: Annotated[
        float | None, typer.Option(help="Manual camera exposure value (optional).")
    ] = None,
) -> None:
    """Capture uniform monitor gray levels for Rung 2 gamma linearization."""
    mon = MonitorSpec(
        width_px=monitor_width_px,
        height_px=monitor_height_px,
        width_mm=monitor_width_mm,
        height_mm=monitor_height_mm,
    )
    manifest = capture_gamma_sequence(
        output_dir=output_dir,
        monitor=mon,
        num_levels=num_levels,
        camera_index=camera_index,
        manual_trigger=manual_trigger,
        exposure=exposure,
    )
    console.print(f"[green]Saved gamma capture manifest:[/green] {manifest}")


@capture_app.command("deflectometry")
def cmd_capture_deflectometry(
    output_dir: Annotated[Path, typer.Option(help="Directory to save fringe frames.")] = Path(
        "captures/pmd"
    ),
    gamma_cal: Annotated[
        Path | None, typer.Option(help="Path to gamma_cal.json from `linearize`.")
    ] = None,
    monitor_width_px: Annotated[int, typer.Option()] = 1920,
    monitor_height_px: Annotated[int, typer.Option()] = 1080,
    monitor_width_mm: Annotated[float, typer.Option()] = 527.0,
    monitor_height_mm: Annotated[float, typer.Option()] = 296.5,
    num_steps: Annotated[int, typer.Option(min=3)] = 4,
    frequencies: Annotated[
        str, typer.Option(help="Comma-separated fringe frequencies.")
    ] = "1,4,16",
    camera_index: Annotated[int, typer.Option()] = 0,
    manual_trigger: Annotated[
        bool, typer.Option(help="Step with SPACE for phone/DSLR capture.")
    ] = False,
    exposure: Annotated[float | None, typer.Option()] = None,
) -> None:
    """Capture multi-frequency phase-shifted stripes for glossy surface deflectometry."""
    mon = MonitorSpec(
        width_px=monitor_width_px,
        height_px=monitor_height_px,
        width_mm=monitor_width_mm,
        height_mm=monitor_height_mm,
    )
    freqs = [int(x.strip()) for x in frequencies.split(",") if x.strip()]
    cfg = FringePatternConfig(num_steps=num_steps, frequencies=freqs)
    lin = MonitorLinearizer(GammaCalibration.load_json(gamma_cal)) if gamma_cal else None
    manifest = capture_deflectometry_sequence(
        output_dir=output_dir,
        monitor=mon,
        config=cfg,
        linearizer=lin,
        camera_index=camera_index,
        manual_trigger=manual_trigger,
        exposure=exposure,
    )
    console.print(f"[green]Saved deflectometry capture manifest:[/green] {manifest}")


@capture_app.command("mirror-cal")
def cmd_capture_mirror_cal(
    output_dir: Annotated[Path, typer.Option()] = Path("captures/mirror_cal"),
    num_poses: Annotated[int, typer.Option(min=3)] = 5,
    monitor_width_px: Annotated[int, typer.Option()] = 1920,
    monitor_height_px: Annotated[int, typer.Option()] = 1080,
    monitor_width_mm: Annotated[float, typer.Option()] = 527.0,
    monitor_height_mm: Annotated[float, typer.Option()] = 296.5,
    camera_index: Annotated[int, typer.Option()] = 0,
    manual_trigger: Annotated[bool, typer.Option()] = False,
) -> None:
    """Display monitor checkerboard and capture K >= 3 tilted flat-mirror poses."""
    mon = MonitorSpec(
        width_px=monitor_width_px,
        height_px=monitor_height_px,
        width_mm=monitor_width_mm,
        height_mm=monitor_height_mm,
    )
    manifest = capture_mirror_calibration_sequence(
        output_dir=output_dir,
        monitor=mon,
        num_poses=num_poses,
        camera_index=camera_index,
        manual_trigger=manual_trigger,
    )
    console.print(f"[green]Saved mirror calibration manifest:[/green] {manifest}")


@capture_app.command("photometric")
def cmd_capture_photometric(
    output_dir: Annotated[Path, typer.Option()] = Path("captures/photometric"),
    gamma_cal: Annotated[Path | None, typer.Option()] = None,
    layout: Annotated[Literal["ring8", "grid3x3", "ring8_center"], typer.Option()] = "grid3x3",
    monitor_width_px: Annotated[int, typer.Option()] = 1920,
    monitor_height_px: Annotated[int, typer.Option()] = 1080,
    monitor_width_mm: Annotated[float, typer.Option()] = 527.0,
    monitor_height_mm: Annotated[float, typer.Option()] = 296.5,
    camera_index: Annotated[int, typer.Option()] = 0,
    manual_trigger: Annotated[bool, typer.Option()] = False,
) -> None:
    """Capture sequential monitor light patches + dark frame for matte photometric stereo."""
    mon = MonitorSpec(
        width_px=monitor_width_px,
        height_px=monitor_height_px,
        width_mm=monitor_width_mm,
        height_mm=monitor_height_mm,
    )
    lin = MonitorLinearizer(GammaCalibration.load_json(gamma_cal)) if gamma_cal else None
    manifest = capture_photometric_stereo_sequence(
        output_dir=output_dir,
        monitor=mon,
        layout=layout,
        linearizer=lin,
        camera_index=camera_index,
        manual_trigger=manual_trigger,
    )
    console.print(f"[green]Saved photometric stereo capture manifest:[/green] {manifest}")


# ---------------------------------------------------------------------------
# Calibration & Real-Data Analysis Commands
# ---------------------------------------------------------------------------


@app.command("linearize")
def cmd_linearize(
    capture_dir: Annotated[Path, typer.Argument(help="Folder containing gamma manifest.json.")],
    output: Annotated[Path, typer.Option()] = Path("captures/gamma_cal.json"),
    method: Annotated[Literal["pchip", "parametric"], typer.Option()] = "pchip",
) -> None:
    """Fit monitor gamma curve from captured gray frames and save inverse LUT JSON."""
    manifest = json.loads((capture_dir / "manifest.json").read_text(encoding="utf-8"))
    levels = np.asarray([f["level_01"] for f in manifest["frames"]], dtype=np.float64)
    imgs = [load_grayscale_float(capture_dir / f["filename"]) for f in manifest["frames"]]
    radiances = measure_roi_means(imgs)
    cal = fit_gamma_curve(levels, radiances, method=method)
    cal.save_json(output)
    console.print(
        f"[green]Monitor linearized:[/green] gamma={cal.gamma:.3f}, R^2={cal.fit_r2:.5f} -> {output}"
    )


@calibrate_app.command("manual")
def cmd_calibrate_manual(
    output: Annotated[Path, typer.Option()] = Path("captures/system_cal.json"),
    monitor_width_px: Annotated[int, typer.Option()] = 1920,
    monitor_height_px: Annotated[int, typer.Option()] = 1080,
    monitor_width_mm: Annotated[float, typer.Option()] = 527.0,
    monitor_height_mm: Annotated[float, typer.Option()] = 296.5,
    camera_width_px: Annotated[int, typer.Option()] = 640,
    camera_height_px: Annotated[int, typer.Option()] = 480,
    camera_hfov_deg: Annotated[float, typer.Option()] = 40.0,
    screen_center_x_mm: Annotated[float, typer.Option()] = 0.0,
    screen_center_y_mm: Annotated[float, typer.Option()] = 90.0,
    screen_center_z_mm: Annotated[float, typer.Option()] = 0.0,
    screen_tilt_x_deg: Annotated[float, typer.Option()] = 0.0,
    surface_z_mm: Annotated[float, typer.Option()] = 500.0,
) -> None:
    """Build a calibrated SystemCalibration JSON from direct ruler/protractor measurements."""
    cal = build_manual_system_calibration(
        monitor=MonitorSpec(
            width_px=monitor_width_px,
            height_px=monitor_height_px,
            width_mm=monitor_width_mm,
            height_mm=monitor_height_mm,
        ),
        camera=CameraIntrinsics.from_fov(camera_width_px, camera_height_px, camera_hfov_deg),
        screen_center_camera_mm=(screen_center_x_mm, screen_center_y_mm, screen_center_z_mm),
        screen_tilt_x_deg=screen_tilt_x_deg,
        reference_plane_z_mm=surface_z_mm,
    )
    cal.save_json(output)
    console.print(f"[green]Saved manual system calibration:[/green] {output}")


@calibrate_app.command("camera")
def cmd_calibrate_camera(
    images_dir: Annotated[Path, typer.Argument(help="Directory of printed checkerboard photos.")],
    output: Annotated[Path, typer.Option()] = Path("captures/camera_intrinsics.json"),
    inner_cols: Annotated[int, typer.Option()] = 9,
    inner_rows: Annotated[int, typer.Option()] = 6,
    square_size_mm: Annotated[float, typer.Option()] = 24.0,
) -> None:
    """Calibrate pinhole camera intrinsics from printed checkerboard photographs."""
    paths = sorted(
        p for p in images_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
    )
    imgs = [cv2.imread(str(p)) for p in paths]
    valid_imgs = [im for im in imgs if im is not None]
    intrinsics, rms = calibrate_camera_checkerboard(
        valid_imgs, inner_cols, inner_rows, square_size_mm
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(intrinsics.model_dump_json(indent=2), encoding="utf-8")
    console.print(f"[green]Camera calibrated:[/green] RMS={rms:.3f} px -> {output}")


@calibrate_app.command("mirrors")
def cmd_calibrate_mirrors(
    capture_dir: Annotated[Path, typer.Argument(help="Mirror calibration capture folder.")],
    camera_intrinsics: Annotated[Path, typer.Option(help="Path to camera_intrinsics.json.")],
    output: Annotated[Path, typer.Option()] = Path("captures/system_cal.json"),
    surface_z_mm: Annotated[float, typer.Option()] = 500.0,
) -> None:
    """Solve Sturm-Bonfort camera-to-screen calibration from captured tilted mirror poses."""
    manifest = json.loads((capture_dir / "manifest.json").read_text(encoding="utf-8"))
    monitor = MonitorSpec.model_validate(manifest["monitor"])
    camera = CameraIntrinsics.model_validate_json(camera_intrinsics.read_text(encoding="utf-8"))
    screen_corners = np.asarray(manifest["screen_corners_mm"], dtype=np.float64)
    inner_cols = int(manifest["inner_cols"])
    inner_rows = int(manifest["inner_rows"])

    observations: list[MirrorObservation] = []
    for pose in manifest["poses"]:
        img = cv2.imread(str(capture_dir / pose["filename"]))
        if img is None:
            continue
        corners = detect_checkerboard_corners(img, inner_cols, inner_rows)
        if corners is not None:
            observations.append(
                MirrorObservation(screen_points_mm=screen_corners, image_points_px=corners)
            )

    res = calibrate_screen_from_mirrors(observations, camera)
    sys_cal = SystemCalibration(
        monitor=monitor,
        camera=camera,
        screen_pose=res.screen_pose,
        reference_plane_z_mm=surface_z_mm,
        reprojection_error_px=res.reprojection_error_px,
    )
    sys_cal.save_json(output)
    console.print(
        f"[green]Mirror calibration complete:[/green] RMS={res.reprojection_error_px:.3f} px -> {output}"
    )


@app.command("deflectometry")
def cmd_analyze_deflectometry(
    capture_dir: Annotated[Path, typer.Argument(help="Folder with deflectometry manifest.json.")],
    system_cal: Annotated[Path, typer.Option(help="Path to system_cal.json.")],
    output_dir: Annotated[Path, typer.Option()] = Path("outputs/deflectometry"),
    curved: Annotated[
        bool, typer.Option(help="Enable Rung 7 curved-surface form removal & defect report.")
    ] = False,
    poly_degree: Annotated[
        int, typer.Option(help="Chebyshev base-form degree when --curved is set.")
    ] = 4,
    iterations: Annotated[int, typer.Option(min=1, max=8)] = 3,
) -> None:
    """Decode a real deflectometry capture folder into phase, slope, height, and curvature."""
    captures, _, cfg = load_deflectometry_folder(capture_dir)
    cal = SystemCalibration.load_json(system_cal)
    phase_map = decode_deflectometry_phase(captures, cal.monitor, cfg.frequencies)
    recon = reconstruct_surface_from_phase(phase_map, cal, num_iterations=iterations)
    phase_res = compute_phase_residual(phase_map.unwrapped_phase_x, phase_map.valid_mask)

    output_dir.mkdir(parents=True, exist_ok=True)
    sample_fringe = captures[("x", cfg.frequencies[-1])][0]
    plot_deflectometry_overview(
        plain_photo=phase_map.background,
        sample_fringe=sample_fringe,
        phase_map=phase_map,
        reconstruction=recon,
        phase_residual=phase_res,
        output_path=output_dir / "deflectometry_overview.png",
    )
    np.savez_compressed(
        output_dir / "reconstruction.npz",
        x_mm=recon.x_mm,
        y_mm=recon.y_mm,
        height_mm=recon.height_mm,
        slope_p=recon.slope_p,
        slope_q=recon.slope_q,
        mean_curvature=recon.curvature.mean_curvature,
        hessian_norm=recon.curvature.hessian_norm,
        valid_mask=recon.valid_mask,
    )

    if curved:
        analysis = inspect_curved_painted_surface(recon, poly_degree=poly_degree)
        plot_motorcycle_tank_inspection(
            plain_photo=phase_map.background,
            sample_fringe=sample_fringe,
            reconstruction=recon,
            analysis=analysis,
            output_path=output_dir / "curved_inspection.png",
        )
        (output_dir / "curved_report.json").write_text(
            analysis.report.model_dump_json(indent=2), encoding="utf-8"
        )
        console.print(
            f"[green]Curved surface inspection finished:[/green] "
            f"{len(analysis.report.defects)} defects found -> {output_dir}"
        )
    else:
        console.print(f"[green]Deflectometry reconstruction saved to:[/green] {output_dir}")


@app.command("photometric")
def cmd_analyze_photometric(
    capture_dir: Annotated[
        Path, typer.Argument(help="Folder with photometric stereo manifest.json.")
    ],
    system_cal: Annotated[Path, typer.Option(help="Path to system_cal.json.")],
    output_dir: Annotated[Path, typer.Option()] = Path("outputs/photometric"),
) -> None:
    """Reconstruct matte-part surface normals, albedo, curvature, and height (Rung 5)."""
    manifest = json.loads((capture_dir / "manifest.json").read_text(encoding="utf-8"))
    cal = SystemCalibration.load_json(system_cal)
    dark = load_grayscale_float(capture_dir / manifest["dark_filename"])
    imgs = [load_grayscale_float(capture_dir / p["filename"]) for p in manifest["patches"]]
    lx = np.asarray([p["center_x_px"] for p in manifest["patches"]], dtype=np.float64)
    ly = np.asarray([p["center_y_px"] for p in manifest["patches"]], dtype=np.float64)
    light_pos = cal.screen_pose.screen_px_to_camera_mm(lx, ly, cal.monitor)

    res = reconstruct_photometric_stereo(
        images=imgs,
        light_positions_camera_mm=light_pos,
        calibration=cal,
        dark_frame=dark,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    plain = np.mean(imgs, axis=0)
    plot_photometric_stereo(plain, res, None, None, output_dir / "photometric_stereo.png")
    np.savez_compressed(
        output_dir / "photometric_result.npz",
        albedo=res.albedo,
        normals_camera=res.normals_camera,
        height_mm=res.height_mm,
        feature_enhancement=res.feature_enhancement,
        valid_mask=res.valid_mask,
    )
    console.print(f"[green]Photometric stereo reconstruction saved to:[/green] {output_dir}")


# ---------------------------------------------------------------------------
# Physics-Simulated End-to-End Verification Demos (All 7 Rungs)
# ---------------------------------------------------------------------------


def _default_demo_calibration(width_px: int = 240, height_px: int = 180) -> SystemCalibration:
    return build_manual_system_calibration(
        monitor=MonitorSpec(width_px=960, height_px=540, width_mm=527.0, height_mm=296.5),
        camera=CameraIntrinsics.from_fov(width_px, height_px, horizontal_fov_deg=22.0),
        screen_center_camera_mm=(0.0, 10.0, 0.0),
        reference_plane_z_mm=500.0,
    )


@demo_app.command("gamma")
def cmd_demo_gamma(
    output_dir: Annotated[Path, typer.Option()] = Path("outputs/demo_gamma"),
    gamma: Annotated[float, typer.Option()] = 2.2,
) -> None:
    """Rung 2 Demo: Measure & invert monitor gamma and prove 4*phi phase ripple disappears."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    levels = generate_gamma_calibration_levels(17)
    measured = simulate_monitor_emission(levels, gamma=gamma) + rng.normal(0.0, 0.0015, levels.size)
    gamma_cal = fit_gamma_curve(levels, measured, method="pchip")
    gamma_cal.save_json(output_dir / "gamma_calibration.json")
    linearizer = MonitorLinearizer(gamma_cal)

    cal = _default_demo_calibration(200, 150)
    flat_fn = make_dented_flat_surface(dents=[])
    cfg = FringePatternConfig(num_steps=4, frequencies=[1, 4, 16])

    scene_raw = simulate_deflectometry_capture(
        flat_fn, cal, cfg, monitor_gamma=gamma, linearizer=None, noise_std=0.001, seed=1
    )
    scene_lin = simulate_deflectometry_capture(
        flat_fn, cal, cfg, monitor_gamma=gamma, linearizer=linearizer, noise_std=0.001, seed=1
    )
    pm_raw = decode_deflectometry_phase(scene_raw.captures, cal.monitor, cfg.frequencies)
    pm_lin = decode_deflectometry_phase(scene_lin.captures, cal.monitor, cfg.frequencies)

    mid = cal.camera.height_px // 2
    sl = slice(20, -20)
    rep_raw = analyze_fringe_ripple(
        scene_raw.captures[("x", 16)][0][mid, sl], pm_raw.unwrapped_phase_x[mid, sl]
    )
    rep_lin = analyze_fringe_ripple(
        scene_lin.captures[("x", 16)][0][mid, sl], pm_lin.unwrapped_phase_x[mid, sl]
    )

    def _detrend_1d(phi: NDArray[np.float64]) -> NDArray[np.float64]:
        x = np.arange(phi.size, dtype=np.float64)
        m, b = np.polyfit(x, phi, 1)
        return np.asarray(phi - (m * x + b), dtype=np.float64)

    plot_gamma_linearization(
        gamma_cal,
        rep_raw,
        rep_lin,
        _detrend_1d(pm_raw.unwrapped_phase_x[mid, sl]),
        _detrend_1d(pm_lin.unwrapped_phase_x[mid, sl]),
        output_dir / "rung2_gamma_linearization.png",
    )

    table = Table(title="Rung 2 - Monitor Linearization Results")
    table.add_column("Metric")
    table.add_column("Unlinearized (raw gamma)", justify="right")
    table.add_column("Linearized (inverse LUT)", justify="right")
    table.add_row("Fitted Gamma", f"{gamma_cal.gamma:.3f} (true {gamma:.2f})", "1.000 (effective)")
    table.add_row(
        "4*phi Phase Ripple RMS (mrad)",
        f"{rep_raw.phase_ripple_rms_rad * 1e3:.2f}",
        f"{rep_lin.phase_ripple_rms_rad * 1e3:.2f}",
    )
    table.add_row(
        "4*phi Phase Ripple P2V (mrad)",
        f"{rep_raw.phase_ripple_p2v_rad * 1e3:.2f}",
        f"{rep_lin.phase_ripple_p2v_rad * 1e3:.2f}",
    )
    table.add_row("Fringe THD (%)", f"{rep_raw.thd_percent:.2f}%", f"{rep_lin.thd_percent:.2f}%")
    console.print(table)


@demo_app.command("deflectometry")
def cmd_demo_deflectometry(
    output_dir: Annotated[Path, typer.Option()] = Path("outputs/demo_deflectometry"),
) -> None:
    """Rungs 1 & 3 Demo: Dented glossy surface -> phase map -> slope -> 3D height & curvature."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cal = _default_demo_calibration(240, 180)
    linearizer = MonitorLinearizer.from_gamma(2.2)
    cfg = FringePatternConfig(num_steps=4, frequencies=[1, 4, 16])

    scene = simulate_deflectometry_capture(
        height_fn=make_dented_flat_surface(),
        calibration=cal,
        fringe_config=cfg,
        monitor_gamma=2.2,
        linearizer=linearizer,
        noise_std=0.003,
        seed=42,
    )
    pm = decode_deflectometry_phase(scene.captures, cal.monitor, cfg.frequencies)
    recon = reconstruct_surface_from_phase(
        pm, cal, num_iterations=3, integration_method="southwell"
    )
    phase_res = compute_phase_residual(pm.unwrapped_phase_x, pm.valid_mask)

    valid = recon.valid_mask & scene.gt_valid_mask
    gt_zm = scene.gt_height_mm[valid] - np.mean(scene.gt_height_mm[valid])
    rec_zm = recon.height_mm[valid] - np.mean(recon.height_mm[valid])
    err_rms_um = float(np.sqrt(np.mean((rec_zm - gt_zm) ** 2))) * 1000.0

    plot_deflectometry_overview(
        plain_photo=scene.plain_photo,
        sample_fringe=scene.captures[("x", 16)][0],
        phase_map=pm,
        reconstruction=recon,
        phase_residual=phase_res,
        output_path=output_dir / "rung1_3_deflectometry.png",
    )
    console.print(
        f"[green]Rungs 1 & 3 Complete:[/green] Height reconstruction RMS error = {err_rms_um:.2f} um "
        f"(convergence deltas mm: {[round(d, 5) for d in recon.iterations_delta_rms_mm]})"
    )


@demo_app.command("tape-limit")
def cmd_demo_tape_limit(
    output_dir: Annotated[Path, typer.Option()] = Path("outputs/demo_tape_limit"),
) -> None:
    """Rung 4 Demo: Clear tape layers (~0.05 mm each) on glass detection-limit metrology."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cal = _default_demo_calibration(240, 180)
    outputs, x_mm, _, gt_um = run_simulated_tape_experiment(cal, seed=42)
    rep = outputs.report
    (output_dir / "tape_detection_limit.json").write_text(
        rep.model_dump_json(indent=2), encoding="utf-8"
    )
    plot_tape_detection_limit(outputs, x_mm, gt_um, output_dir / "rung4_tape_detection_limit.png")

    table = Table(title="Rung 4 - Clear Tape on Glass Detection Limit")
    table.add_column("Layers", justify="right")
    table.add_column("Nominal (um)", justify="right")
    table.add_column("Measured (um)", justify="right")
    table.add_column("Error (um)", justify="right")
    table.add_column("SNR", justify="right")
    for m in rep.layers:
        table.add_row(
            str(m.num_layers),
            f"{m.nominal_height_um:.1f}",
            f"{m.measured_height_um:.1f} +/- {m.measured_std_um:.1f}",
            f"{m.error_um:+.1f}",
            f"{m.snr:.1f}x",
        )
    console.print(table)
    console.print(
        f"Noise floor: [bold]{rep.noise_floor_rms_um:.2f} um[/bold] | "
        f"3-sigma LoD: [bold]{rep.lod_3sigma_um:.2f} um[/bold] ({rep.lod_3sigma_layers:.2f} tape layers) | "
        f"5-sigma LoD: [bold]{rep.lod_5sigma_um:.2f} um[/bold] | Linearity R^2 = {rep.linearity_r2:.5f}"
    )


@demo_app.command("photometric")
def cmd_demo_photometric(
    output_dir: Annotated[Path, typer.Option()] = Path("outputs/demo_photometric"),
) -> None:
    """Rung 5 Demo: Matte stamped metal plate lit by monitor patches (near-field photometric stereo)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    # Matte part sits close (~300 mm) to the monitor in a dark room for wide lighting azimuth angles
    cal = build_manual_system_calibration(
        monitor=MonitorSpec(width_px=960, height_px=540, width_mm=527.0, height_mm=296.5),
        camera=CameraIntrinsics.from_fov(240, 180, horizontal_fov_deg=24.0),
        screen_center_camera_mm=(0.0, 10.0, 0.0),
        reference_plane_z_mm=300.0,
    )
    patches = generate_monitor_patch_layout(cal.monitor, layout="grid3x3")
    centers = [(p.center_x_px, p.center_y_px) for p in patches]

    scene = simulate_matte_photometric_scene(cal, centers, seed=7)
    res = reconstruct_photometric_stereo(
        images=scene.images,
        light_positions_camera_mm=scene.light_positions_camera_mm,
        calibration=cal,
        dark_frame=scene.dark_frame,
    )

    cos_ang = np.clip(np.sum(res.normals_camera * scene.gt_normals_camera, axis=-1), -1.0, 1.0)
    ang_err_deg = float(np.mean(np.rad2deg(np.arccos(cos_ang[res.valid_mask]))))
    plain_snr = compute_feature_contrast_snr(scene.plain_photo, scene.feature_mask, res.valid_mask)
    feat_snr = compute_feature_contrast_snr(
        res.feature_enhancement, scene.feature_mask, res.valid_mask
    )

    plot_photometric_stereo(
        scene.plain_photo,
        res,
        plain_snr=plain_snr,
        normal_snr=feat_snr,
        output_path=output_dir / "rung5_photometric_stereo.png",
    )
    console.print(
        f"[green]Rung 5 Complete:[/green] Mean normal error = {ang_err_deg:.2f} deg | "
        f"Stamped text & scratch SNR: Plain photo = {plain_snr:.1f}x -> Photometric normals = {feat_snr:.1f}x"
    )


@demo_app.command("anomaly")
def cmd_demo_anomaly(
    output_dir: Annotated[Path, typer.Option()] = Path("outputs/demo_anomaly"),
    model: Annotated[
        Literal["conv_autoencoder", "patch_mahalanobis"], typer.Option()
    ] = "conv_autoencoder",
    epochs: Annotated[int, typer.Option(min=10)] = 40,
) -> None:
    """Rung 6 Demo: Compare learned anomaly detectors on Plain Photos vs. Curvature Maps."""
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = generate_inspection_benchmark_dataset(
        image_size=(96, 128),
        num_train_ok=16,
        num_test_ok=10,
        num_per_defect_category=6,
        seed=42,
    )
    report, amaps = evaluate_detector_comparison(dataset, model_type=model, epochs=epochs, seed=42)
    (output_dir / "anomaly_comparison.json").write_text(
        report.model_dump_json(indent=2), encoding="utf-8"
    )
    plot_anomaly_comparison(report, dataset, amaps, output_dir / "rung6_anomaly_comparison.png")

    table = Table(title=f"Rung 6 - Anomaly Detector Comparison ({model})")
    table.add_column("Modality")
    table.add_column("Img AUROC", justify="right")
    table.add_column("Pix AUROC", justify="right")
    table.add_column("micro_dent", justify="right")
    table.add_column("waviness", justify="right")
    table.add_column("scratch", justify="right")
    table.add_column("stain", justify="right")
    for mod in report.modalities:
        by_cat = {c.category: c.image_auroc for c in mod.per_category}
        table.add_row(
            mod.modality,
            f"{mod.image_auroc:.3f}",
            f"{mod.pixel_auroc:.3f}",
            f"{by_cat.get('micro_dent', 0.0):.3f}",
            f"{by_cat.get('waviness', 0.0):.3f}",
            f"{by_cat.get('scratch', 0.0):.3f}",
            f"{by_cat.get('stain', 0.0):.3f}",
        )
    console.print(table)


@demo_app.command("tank")
def cmd_demo_tank(
    output_dir: Annotated[Path, typer.Option()] = Path("outputs/demo_tank"),
) -> None:
    """Rung 7 Demo: Curved metallic painted motorcycle tank inspection (dents, nibs, orange peel)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cal = build_manual_system_calibration(
        monitor=MonitorSpec(width_px=960, height_px=540, width_mm=620.0, height_mm=360.0),
        camera=CameraIntrinsics.from_fov(240, 180, horizontal_fov_deg=16.0),
        screen_center_camera_mm=(0.0, 10.0, 210.0),
        reference_plane_z_mm=500.0,
    )
    linearizer = MonitorLinearizer.from_gamma(2.2)
    cfg = FringePatternConfig(num_steps=4, frequencies=[1, 4, 16])
    tank_fn, tank_mask_fn = make_motorcycle_tank_surface()

    scene = simulate_deflectometry_capture(
        height_fn=tank_fn,
        calibration=cal,
        fringe_config=cfg,
        monitor_gamma=2.2,
        linearizer=linearizer,
        reflectivity=0.78,
        ambient_level=0.06,
        metallic_flake_std=0.012,
        noise_std=0.003,
        surface_mask_fn=tank_mask_fn,
        seed=99,
    )
    pm = decode_deflectometry_phase(scene.captures, cal.monitor, cfg.frequencies)
    recon = reconstruct_surface_from_phase(
        pm, cal, num_iterations=4, integration_method="southwell"
    )
    analysis = inspect_curved_painted_surface(recon, poly_degree=4)

    (output_dir / "tank_inspection_report.json").write_text(
        analysis.report.model_dump_json(indent=2), encoding="utf-8"
    )
    plot_motorcycle_tank_inspection(
        plain_photo=scene.plain_photo,
        sample_fringe=scene.captures[("x", 16)][0],
        reconstruction=recon,
        analysis=analysis,
        output_path=output_dir / "rung7_motorcycle_tank.png",
    )

    rep = analysis.report
    table = Table(title="Rung 7 - Motorcycle Tank Detected Defects")
    table.add_column("ID", justify="right")
    table.add_column("Type")
    table.add_column("Center (mm)")
    table.add_column("Diam (mm)", justify="right")
    table.add_column("Peak Height (um)", justify="right")
    for d in rep.defects:
        table.add_row(
            str(d.defect_id),
            d.kind,
            f"({d.center_x_mm:+.1f}, {d.center_y_mm:+.1f})",
            f"{d.equiv_diameter_mm:.1f}",
            f"{d.peak_height_um:+.1f}",
        )
    console.print(table)
    console.print(
        f"Macro tank sag: {rep.macro_sag_mm:.2f} mm | "
        f"Orange-peel SW RMS: {rep.waviness.short_wave_rms_um:.2f} um | "
        f"DOI proxy: {rep.waviness.doi_proxy_score:.1f}/100"
    )


@demo_app.command("all")
def cmd_demo_all(
    output_dir: Annotated[Path, typer.Option()] = Path("outputs/demo_all"),
    anomaly_model: Annotated[
        Literal["conv_autoencoder", "patch_mahalanobis"], typer.Option()
    ] = "conv_autoencoder",
) -> None:
    """Run all 7 rungs end-to-end and write every report & diagnostic plot into output_dir."""
    console.rule("[bold cyan]Running Complete 7-Rung Optical Inspection Suite[/bold cyan]")
    cmd_demo_gamma(output_dir / "rung2_gamma")
    cmd_demo_deflectometry(output_dir / "rung1_3_deflectometry")
    cmd_demo_tape_limit(output_dir / "rung4_tape_limit")
    cmd_demo_photometric(output_dir / "rung5_photometric")
    cmd_demo_anomaly(output_dir / "rung6_anomaly", model=anomaly_model, epochs=40)
    cmd_demo_tank(output_dir / "rung7_tank")
    console.rule(f"[bold green]All 7 rungs completed -> {output_dir}[/bold green]")


if __name__ == "__main__":
    app()
