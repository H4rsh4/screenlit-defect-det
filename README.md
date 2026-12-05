# Screenlit

**Measure surface shape and find shallow defects with a computer monitor and a camera.**

Screenlit is a Python research prototype for optical inspection of glossy and matte parts. The screen displays phase-shifted fringes for reflective parts and lights matte parts from several directions. The software reconstructs surface geometry and tests whether it helps an anomaly detector find defects.

[Run the demo](#quickstart) · [See the results](#results-so-far) · [Explore the methods](#methods) · [Download the visual guide](docs/surface-inspection-guide.html?raw=true)

![Four views of a simulated glossy panel. Defects are faint in the plain image, distort reflected stripes, and stand out in the reconstructed height and curvature maps.](docs/images/deflectometry-demo.png)

*Simulated glossy panel. Each view shows the same part, with two shallow dents and a raised spot.*

## Motivation

A shallow dent can leave a part's color almost unchanged while bending the reflections on it. That makes defect visibility in a single photo depend on where the light happens to fall. A monitor provides a programmable light source using equipment already found on many workbenches.

The project asks which defects become easier to detect when the camera measures shape, and which still benefit from an ordinary intensity image. The simulator provides known geometry so reconstruction error and detection performance can be measured separately.

## Results so far

### Simulated inspection

These results come from the default end-to-end demo. The error and detection-limit figures apply to its simulated camera, screen, and noise model. Physical accuracy, repeatability, and detection limits for a monitor-and-camera rig are still unmeasured here.

| Experiment | Result |
| --- | --- |
| Monitor response correction | The inverse lookup table reduced RMS phase ripple from **7.47 to 2.51 mrad**. |
| Glossy-surface reconstruction | Height RMS error was **0.04 µm** against the simulated surface after removing the mean height from both maps. |
| Clear-tape staircase | Recovered **49.9 µm per layer** for nominal 50 µm steps. The simulated 3σ detection limit was **0.63 µm**. |
| Matte-surface reconstruction | Mean normal error was **1.67°**. Feature contrast SNR for stamped text and a scratch rose from **2.0× to 6.4×**. |
| Painted motorcycle tank | The demo located **two dents, a scratch, and a raised paint nib** after removing the tank's overall shape. Short- and long-wave residual RMS were **0.55 µm** and **2.56 µm**. |

<details>
<summary>See the simulated motorcycle tank reconstruction</summary>

![The simulated tank shown as a plain photo, reflected stripes, full 3D shape, residual height, annotated curvature, and orange-peel texture.](docs/images/painted-tank-demo.webp)

</details>

### Does curvature help detection?

The simulated benchmark trains a convolutional autoencoder on 16 defect-free examples and evaluates it on 10 defect-free and 24 defective examples, six per defect type. The curvature inputs are reconstructed from simulated fringe captures. Higher area under the ROC curve (AUROC) means better ranking of defects.

| Input | Image AUROC | Pixel AUROC | Micro-dent AUROC | Waviness AUROC | Scratch AUROC | Stain AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain image | 0.800 | 0.611 | 0.633 | 0.567 | 1.000 | 1.000 |
| Curvature | 0.929 | 0.928 | 1.000 | 1.000 | 1.000 | 0.717 |
| Image + curvature | **1.000** | **0.990** | **1.000** | **1.000** | **1.000** | **1.000** |

On this small synthetic split, curvature helped most on micro-dents and waviness. The image carried a stronger signal for stains, and the combined input retained both advantages.

### Single-image baseline on real metal plates

In a separate exploratory study, both detectors took one grayscale frame at a time. They trained on 24 unmarked frames, with 15 separate unmarked frames used to set the cutoffs. The held-out test used 36 annotated dent frames and 12 unmarked controls from Ronja vom Schemm's DLR dataset. The split holds out frames, so the same physical plate may appear in more than one split. [Dataset on Zenodo](https://zenodo.org/records/17900121)

| Detector | Dent frames flagged | Control frames flagged | Frame AUROC |
| --- | ---: | ---: | ---: |
| Convolutional autoencoder | 2 / 36 | 2 / 12 | 0.734 |
| Patch Mahalanobis | 0 / 36 | 2 / 12 | 0.407 |

The autoencoder's strongest above-threshold pixel landed inside a labeled dent on 14 of 36 frames. Both dent frames it flagged had their strongest response outside the dent mask. The benefit of reconstructed curvature on real parts remains an open question. [Visual guide with annotated examples](docs/surface-inspection-guide.html?raw=true)

## Methods

| Stage | How it works | Implementation |
| --- | --- | --- |
| 1. Deflectometry | Decode phase-shifted fringes reflected from glossy surfaces. Mask weak fringe modulation and unwrap phase from low to high spatial frequency. | [Deflectometry](src/surface_detection/deflectometry.py) |
| 2. Monitor linearization | Fit the screen's measured response with a gamma model or monotonic interpolation. Use an inverse lookup table to correct fringe intensities. | [Linearization](src/surface_detection/linearization.py) |
| 3. 3D reconstruction | Calibrate camera intrinsics and screen pose. Convert reflected screen coordinates to slopes using the law of reflection, integrate slopes into height, and compute curvature. | [Calibration](src/surface_detection/calibration.py), [geometry](src/surface_detection/geometry.py), [integration](src/surface_detection/integration.py) |
| 4. Detection limit | Remove the bare-glass reference plane, fit a tape-step staircase, and estimate 3σ and 5σ limits from the residual reference noise. | [Detection limit](src/surface_detection/detection_limit.py) |
| 5. Photometric stereo | Flash monitor patches in sequence, subtract a dark frame, and estimate normals and albedo. Account for near-field light falloff and downweight shadows and glints. | [Photometric stereo](src/surface_detection/photometric_stereo.py) |
| 6. Anomaly detection | Train a convolutional autoencoder or a multiscale patch Mahalanobis detector on defect-free examples. Compare intensity, curvature, and combined inputs. | [Anomaly detection](src/surface_detection/anomaly.py) |
| 7. Curved painted parts | Fit and remove the smooth base shape with a robust polynomial. Use residual height and curvature to locate defects and estimate coating waviness. | [Curved surfaces](src/surface_detection/curved_surface.py) |

The simulator models specular reflections and near-field matte illumination with known ground truth. [Simulator](src/surface_detection/simulator.py) · [Optical model and mathematical derivations](docs/physics_and_math.md)

## Quickstart

With `uv` installed, run the simulated pipeline from the checkout. The project defaults to Python 3.12. The demos run without a camera, display, or GPU.

```bash
uv sync --locked
uv run surface-inspect demo all --output-dir outputs/demo_all
```

The demo prints metrics and saves PNG figures and JSON reports under `outputs/demo_all/`. Use `uv run surface-inspect demo --help` to list individual experiments. Run the glossy-panel example on its own with the command below.

```bash
uv run surface-inspect demo deflectometry --output-dir outputs/demo_deflectometry
```

## Capture your own parts

Mount the camera, lock exposure, focus, and white balance, and use stable ambient lighting. Enter your monitor's pixel resolution and physical dimensions on the capture and calibration commands. Match the calibration's camera dimensions to the recorded frames.

<details>
<summary>Monitor and camera workflow</summary>

1. Capture uniform gray patterns and fit the screen response with `capture gamma` and `linearize`.
2. For a measured setup, use `calibrate manual` to supply the geometry. For a checkerboard and flat-mirror calibration, use `calibrate camera`, `capture mirror-cal`, and `calibrate mirrors`.
3. For glossy parts, use `capture deflectometry` followed by `deflectometry`. Add `--curved` to the analysis command for painted parts with substantial base curvature.
4. For matte parts, use `capture photometric` followed by `photometric`. The captured dark frame supplies the ambient correction.

Pass `--gamma-cal` to the fringe or patch capture command and `--system-cal` to the analysis command. For a phone or DSLR, pass `--manual-trigger`, photograph each displayed pattern, and save or rename the files to match the generated `manifest.json`.

```bash
uv run surface-inspect capture --help
uv run surface-inspect calibrate --help
```

</details>

## Development

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```
