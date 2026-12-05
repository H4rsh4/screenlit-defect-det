# Screenlit Physics and Math

This document describes Screenlit's optical geometry, signal processing, and numerical methods. See the [README](../README.md) for the complete pipeline and benchmark results.

---

## 1. Coordinate Frames

The geometry uses millimeters for physical distances and radians for phases and angles. Mean and principal curvature are in inverse millimeters, and Gaussian curvature is in inverse square millimeters.

- **Camera frame $\mathcal{C}$** is centered at $\mathbf{O}_c = (0, 0, 0)^T$, with $+X_c$ right, $+Y_c$ down, and $+Z_c$ forward along the optical axis.
- **Screen frame $\mathcal{S}$** starts at the top-left monitor pixel $(0, 0)$, with $+X_s$ right, $+Y_s$ down, and $+Z_s$ pointing into the monitor. The pixel pitches $(p_x, p_y)$ are in mm/px.
  $$\mathbf{P}_s(x_{px}, y_{px}) = \begin{bmatrix} x_{px} p_x \\ y_{px} p_y \\ 0 \end{bmatrix}, \qquad \hat{\mathbf{n}}_{s,\text{out}} = \begin{bmatrix} 0 \\ 0 \\ -1 \end{bmatrix}$$
  The rigid transformation $(\mathbf{R}_s, \mathbf{t}_s)$ maps screen coordinates into camera coordinates:
  $$\mathbf{P}_c = \mathbf{R}_s \mathbf{P}_s + \mathbf{t}_s$$
- **Local surface frame $\mathcal{O}$** measures height $z(x, y)$ along $+z$ toward the camera. Relative to a flat reference, a concave dent has negative height and positive mean curvature at its center. A convex bump has positive height and negative mean curvature at its center.

---

## 2. Monitor Linearization (Rung 2)

A non-linear display emits radiance $L(u) = a + b \, u^\gamma$ for normalized 8-bit command $u \in [0, 1]$ ($\gamma \approx 2.2$). Displaying a nominal cosine fringe $u(\phi) = \tfrac{1}{2}(1 + \cos\phi)$ produces harmonic distortion:

$$L(\phi) \propto \left(\tfrac{1}{2} + \tfrac{1}{2}\cos\phi\right)^\gamma = c_0 + c_1 \cos\phi + c_2 \cos(2\phi) + c_3 \cos(3\phi) + \cdots$$

In 4-step phase shifting ($\delta_k = k\pi/2$), the $c_2$ harmonic cancels while the $c_3$ harmonic aliases into the fundamental, introducing a periodic $4\phi$ phase ripple:

$$\Delta\phi(\phi) \approx -\frac{c_3}{c_1} \sin(4\phi)$$

We measure $M$ uniform gray levels $u_j \in [0, 1]$ with locked camera exposure and invert the normalized radiometric curve $f(u) = \frac{L(u) - L(0)}{L(1) - L(0)}$ via either:
1. Parametric power law $f(u) = u^\gamma \implies u = L_{\text{target}}^{1/\gamma}$, or
2. Monotonic PCHIP interpolation (`scipy.interpolate.PchipInterpolator`) over the isotonized measurements, yielding a high-accuracy inverse LUT $u = f^{-1}(L_{\text{target}})$.

---

## 3. Phase-Shifting Deflectometry & Temporal Unwrapping (Rung 1)

For $N$-step phase shifting ($N \ge 3$) with shifts $\delta_k = 2\pi k / N$:

$$I_k(u, v) = A(u, v) + B(u, v) \cos\!\left(\phi(u, v) - \delta_k\right)$$

Least-squares (DFT) recovery gives wrapped phase $\phi_w \in (-\pi, \pi]$, background $A$, and fringe modulation $B$:

$$S = \sum_{k=0}^{N-1} I_k \sin\delta_k, \qquad C = \sum_{k=0}^{N-1} I_k \cos\delta_k$$
$$\phi_w = \operatorname{atan2}(S, C), \qquad A = \frac{1}{N}\sum_{k=0}^{N-1} I_k, \qquad B = \frac{2}{N}\sqrt{S^2 + C^2}$$

### Multi-Frequency Hierarchical Unwrapping

Using frequencies $1 = f_0 < f_1 < \cdots < f_{L-1}$ cycles per screen width/height:
1. At $f_0 = 1$, map wrapped phase to $[0, 2\pi)$: $\Phi_0 = \phi_{w,0} \bmod 2\pi$.
2. For each finer level $m \ge 1$ with ratio $r_m = f_m / f_{m-1}$:
   $$k_m = \operatorname{round}\!\left(\frac{r_m \Phi_{m-1} - \phi_{w,m}}{2\pi}\right), \qquad \Phi_m = \phi_{w,m} + 2\pi k_m$$
3. Exact continuous monitor pixel coordinates:
   $$x_s(u, v) = \frac{\Phi_x(u, v)}{2\pi f_{x,\max}} W_{\text{px}}, \qquad y_s(u, v) = \frac{\Phi_y(u, v)}{2\pi f_{y,\max}} H_{\text{px}}$$

---

## 4. Camera-Screen Calibration, Phase-to-Slope, & Integration (Rung 3)

### Multi-Mirror Calibration (Sturm–Bonfort)
A flat mirror with unit normal $\mathbf{n}_j$ and signed distance $d_j$ ($\mathbf{n}_j \cdot \mathbf{X} + d_j = 0$) maps a physical screen point $\mathbf{P}_i = \mathbf{R}_s \mathbf{X}_{s,i} + \mathbf{t}_s$ to its virtual image:

$$\mathbf{Q}_{j,i} = (\mathbf{I} - 2\mathbf{n}_j \mathbf{n}_j^T)\mathbf{P}_i - 2 d_j \mathbf{n}_j$$

With $K \ge 3$ non-parallel mirror poses observing a known monitor checkerboard/target, we recover $(\mathbf{R}_s, \mathbf{t}_s)$ and $\{(\mathbf{n}_j, d_j)\}$ by solving the mirror-reflection constraints followed by Levenberg–Marquardt bundle adjustment minimizing image reprojection error.

### Law of Reflection & Iterative Height-Slope Reconstruction
For camera viewing ray $\hat{\mathbf{v}}$ intersecting the current surface estimate at $\mathbf{M}$, and illuminated screen point $\mathbf{S}(u, v)$:

$$\hat{\mathbf{d}}_c = -\hat{\mathbf{v}}, \qquad \hat{\mathbf{d}}_s = \frac{\mathbf{S} - \mathbf{M}}{\|\mathbf{S} - \mathbf{M}\|}, \qquad \hat{\mathbf{n}} = \frac{\hat{\mathbf{d}}_c + \hat{\mathbf{d}}_s}{\|\hat{\mathbf{d}}_c + \hat{\mathbf{d}}_s\|}$$

In the local surface frame (where $n_z > 0$ toward the camera), the surface slopes are:

$$p = \frac{\partial z}{\partial x} = -\frac{n_x}{n_z}, \qquad q = \frac{\partial z}{\partial y} = -\frac{n_y}{n_z}$$

### Differential Geometry Curvatures
From finite differences $z_{xx} = \partial p/\partial x$, $z_{yy} = \partial q/\partial y$, $z_{xy} = \tfrac{1}{2}(\partial p/\partial y + \partial q/\partial x)$ and $W = \sqrt{1 + p^2 + q^2}$:

$$H = \frac{(1 + q^2) z_{xx} - 2 p q z_{xy} + (1 + p^2) z_{yy}}{2 W^3}, \qquad K = \frac{z_{xx} z_{yy} - z_{xy}^2}{W^4}$$
$$\kappa_{1,2} = H \pm \sqrt{\max(H^2 - K, 0)}$$

### Slope Integration
1. **DCT-Neumann Poisson Integrator**: Solves $\nabla^2 z = \partial p/\partial x + \partial q/\partial y$ with natural Neumann boundary conditions using 2D Type-II DCT (avoiding periodic FFT wrap-around errors on tilted or curved surfaces).
2. **Masked Sparse Southwell Least-Squares Integrator**: Minimizes over valid mask pixels $\Omega$:
   $$\sum_{(i,j),(i,j+1)\in\Omega} \left(\frac{z_{i,j+1} - z_{i,j}}{\Delta x} - \frac{p_{i,j+1} + p_{i,j}}{2}\right)^2 + \sum_{(i,j),(i+1,j)\in\Omega} \left(\frac{z_{i+1,j} - z_{i,j}}{\Delta y} - \frac{q_{i+1,j} + q_{i,j}}{2}\right)^2$$
   handling arbitrary non-rectangular object masks (phone backs, glass slides, motorcycle tanks) cleanly.

---

## 5. Monitor-Based Photometric Stereo (Rung 5)

With $M$ monitor light patches at 3D positions $\mathbf{L}_m$ and dark frame $I_{\text{dark}}$, the near-field Lambertian model at surface point $\mathbf{M}$ with screen outward emission normal $\hat{\mathbf{n}}_{s,\text{out}}$ is:

$$I_m - I_{\text{dark}} = \rho \, E_m(\mathbf{M}) \, \max(\hat{\mathbf{l}}_m(\mathbf{M}) \cdot \hat{\mathbf{n}}, 0)$$
$$\hat{\mathbf{l}}_m(\mathbf{M}) = \frac{\mathbf{L}_m - \mathbf{M}}{\|\mathbf{L}_m - \mathbf{M}\|}, \qquad E_m(\mathbf{M}) = \frac{\max(-\hat{\mathbf{l}}_m(\mathbf{M}) \cdot \hat{\mathbf{n}}_{s,\text{out}}, 0)}{\|\mathbf{L}_m - \mathbf{M}\|^2}$$

The light directions and falloff factors define a linear system for $\mathbf{g} = \rho \hat{\mathbf{n}}$ at each pixel. The solver uses Huber-weighted iteratively reweighted least squares and reduces the influence of shadows and glints.

---

## 6. Curved Painted Metal & Base-Form Removal (Rung 7)

On a curved automotive/motorcycle panel, total height decomposes as $z(x, y) = z_{\text{base}}(x, y) + \Delta z_{\text{defect}}(x, y)$.
The curved-surface inspector fits a degree-$D$ bivariate Chebyshev polynomial to the masked height field to measure overall sag, with $D = 4$ by default. It fits the slopes with degree $\max(2, D-1)$, subtracts the fitted slopes, and integrates the residual slopes with the masked Southwell solver.

- **Short- and long-wave waviness** come from differences between mask-aware Gaussian smooths at three scales. The reported band RMS values limit the influence of isolated defects by clipping absolute values at the 96th percentile.
- **Localized defects** are segmented using residual height and curvature. The sign of the peak residual height distinguishes dents from raised paint nibs. Elongated negative features are classified as scratches.
