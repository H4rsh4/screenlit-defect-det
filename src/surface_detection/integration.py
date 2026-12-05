"""Rung 3c: Surface slope integration (p = dz/dx, q = dz/dy -> height map z).

Provides two complementary integrators:
1. `integrate_dct_neumann`: 2D Type-II DCT Poisson solver with natural Neumann boundary
   conditions — O(N log N) and free of periodic FFT wrap-around artifacts on tilted/curved parts.
2. `integrate_southwell_sparse`: Masked sparse least-squares Southwell staggered-grid
   integrator — handles arbitrary non-rectangular object masks, holes, and specular dropouts
   with machine-precision accuracy on noiseless slopes.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.fft import dctn, idctn
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr, spsolve


def integrate_dct_neumann(
    p: NDArray[np.float64],
    q: NDArray[np.float64],
    dx_mm: float = 1.0,
    dy_mm: float = 1.0,
) -> NDArray[np.float64]:
    """Integrate slope fields (p = dz/dx, q = dz/dy) on a full rectangle via 2D DCT-II Poisson.

    Solves div(grad z) = dp/dx + dq/dy under homogeneous/natural Neumann boundary conditions
    using staggered divergence (Simchony et al. 1990), eliminating periodic FFT boundary wrap.
    Returns a zero-mean height map z(y, x) in mm.
    """
    p_arr = np.asarray(p, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.float64)
    if p_arr.shape != q_arr.shape or p_arr.ndim != 2:
        raise ValueError("p and q must be 2D arrays of identical shape.")

    h, w = p_arr.shape

    # Staggered mid-edge slopes matching the exact discrete Neumann Laplacian
    gx = np.zeros((h, w), dtype=np.float64)
    gy = np.zeros((h, w), dtype=np.float64)

    # Edge averages: px_half[:, j] is slope between col j and j+1
    px_half = 0.5 * (p_arr[:, :-1] + p_arr[:, 1:])
    qy_half = 0.5 * (q_arr[:-1, :] + q_arr[1:, :])

    # Discrete divergence: (div g)[i, j] = (px_half[i, j] - px_half[i, j-1])/dx + ...
    gx[:, 0] = px_half[:, 0] / dx_mm
    gx[:, -1] = -px_half[:, -1] / dx_mm
    if w > 2:
        gx[:, 1:-1] = (px_half[:, 1:] - px_half[:, :-1]) / dx_mm

    gy[0, :] = qy_half[0, :] / dy_mm
    gy[-1, :] = -qy_half[-1, :] / dy_mm
    if h > 2:
        gy[1:-1, :] = (qy_half[1:, :] - qy_half[:-1, :]) / dy_mm

    # Note: discrete Laplacian L z has (L z)[i,j] = (z[i,j+1] - 2 z[i,j] + z[i,j-1])/dx^2 + ...
    # which matches div(grad z) = +gx + gy (with Neumann zero flux outside boundary).
    rhs = gx + gy
    rhs_dct = dctn(rhs, type=2, norm="ortho")

    ky = np.arange(h, dtype=np.float64)[:, None]
    kx = np.arange(w, dtype=np.float64)[None, :]
    denom = (2.0 * np.cos(np.pi * kx / float(w)) - 2.0) / (dx_mm**2) + (
        2.0 * np.cos(np.pi * ky / float(h)) - 2.0
    ) / (dy_mm**2)

    z_dct = np.zeros_like(rhs_dct)
    nonzero = np.abs(denom) > 1e-14
    z_dct[nonzero] = rhs_dct[nonzero] / denom[nonzero]
    z_dct[0, 0] = 0.0

    z = np.asarray(idctn(z_dct, type=2, norm="ortho"), dtype=np.float64)
    z -= float(np.mean(z))
    return z


def integrate_southwell_sparse(
    p: NDArray[np.float64],
    q: NDArray[np.float64],
    dx_mm: float | NDArray[np.float64] = 1.0,
    dy_mm: float | NDArray[np.float64] = 1.0,
    valid_mask: NDArray[np.bool_] | None = None,
    regularization: float = 1e-10,
) -> NDArray[np.float64]:
    """Integrate slope fields (p, q) over an arbitrary boolean mask via Southwell least squares.

    Minimizes over all adjacent valid pixel pairs:
        sum ((z[i, j+1] - z[i, j]) / dx - 0.5 * (p[i, j+1] + p[i, j]))^2
      + sum ((z[i+1, j] - z[i, j]) / dy - 0.5 * (q[i+1, j] + q[i, j]))^2
      + regularization * sum (z[i, j])^2

    Supports either scalar grid spacing (dx_mm, dy_mm) or spatially varying 2D spacing arrays
    (for perspective projection on strongly curved or wide-FOV surfaces).
    """
    p_arr = np.asarray(p, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.float64)
    if p_arr.shape != q_arr.shape or p_arr.ndim != 2:
        raise ValueError("p and q must be 2D arrays of identical shape.")

    h, w = p_arr.shape
    mask = np.ones((h, w), dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    mask = mask & np.isfinite(p_arr) & np.isfinite(q_arr)

    n_valid = int(np.sum(mask))
    if n_valid == 0:
        return np.zeros((h, w), dtype=np.float64)
    if n_valid == 1:
        return np.zeros((h, w), dtype=np.float64)

    # Map each valid pixel to a compact variable index [0, n_valid)
    idx_map = np.full((h, w), -1, dtype=np.int64)
    idx_map[mask] = np.arange(n_valid, dtype=np.int64)

    dx_grid = np.broadcast_to(np.asarray(dx_mm, dtype=np.float64), (h, w))
    dy_grid = np.broadcast_to(np.asarray(dy_mm, dtype=np.float64), (h, w))

    # Horizontal pairs (i, j) -> (i, j+1)
    h_valid = mask[:, :-1] & mask[:, 1:]
    hy, hx = np.nonzero(h_valid)
    n_h = hy.size
    h_left = idx_map[hy, hx]
    h_right = idx_map[hy, hx + 1]
    h_dx = 0.5 * (dx_grid[hy, hx] + dx_grid[hy, hx + 1])
    h_rhs = 0.5 * (p_arr[hy, hx] + p_arr[hy, hx + 1]) * h_dx

    # Vertical pairs (i, j) -> (i+1, j)
    v_valid = mask[:-1, :] & mask[1:, :]
    vy, vx = np.nonzero(v_valid)
    n_v = vy.size
    v_top = idx_map[vy, vx]
    v_bot = idx_map[vy + 1, vx]
    v_dy = 0.5 * (dy_grid[vy, vx] + dy_grid[vy + 1, vx])
    v_rhs = 0.5 * (q_arr[vy, vx] + q_arr[vy + 1, vx]) * v_dy

    if n_h + n_v == 0:
        return np.zeros((h, w), dtype=np.float64)

    # Assemble sparse finite-difference matrix A (n_eq x n_valid)
    row_h = np.arange(n_h, dtype=np.int64)
    row_v = np.arange(n_h, n_h + n_v, dtype=np.int64)

    rows = np.concatenate([row_h, row_h, row_v, row_v])
    cols = np.concatenate([h_left, h_right, v_top, v_bot])
    vals = np.concatenate(
        [
            -np.ones(n_h, dtype=np.float64),
            np.ones(n_h, dtype=np.float64),
            -np.ones(n_v, dtype=np.float64),
            np.ones(n_v, dtype=np.float64),
        ]
    )
    rhs = np.concatenate([h_rhs, v_rhs])

    a_mat = coo_matrix((vals, (rows, cols)), shape=(n_h + n_v, n_valid)).tocsc()

    # Normal equations (A^T A + reg * I) z = A^T b — symmetric positive definite and very fast
    ata = (a_mat.T @ a_mat).tocsc()
    atb = a_mat.T @ rhs

    # Add tiny diagonal anchor so disconnected islands also stay well-conditioned
    diag_indices = np.arange(n_valid, dtype=np.int64)
    reg_mat = coo_matrix(
        (np.full(n_valid, regularization, dtype=np.float64), (diag_indices, diag_indices)),
        shape=(n_valid, n_valid),
    ).tocsc()

    try:
        z_vec = np.asarray(spsolve(ata + reg_mat, atb), dtype=np.float64)
    except Exception:
        z_vec = np.asarray(lsqr(a_mat, rhs, damp=np.sqrt(regularization))[0], dtype=np.float64)

    z_out = np.zeros((h, w), dtype=np.float64)
    z_vec -= float(np.mean(z_vec))
    z_out[mask] = z_vec
    return z_out


def integrate_slopes(
    p: NDArray[np.float64],
    q: NDArray[np.float64],
    dx_mm: float | NDArray[np.float64] = 1.0,
    dy_mm: float | NDArray[np.float64] = 1.0,
    valid_mask: NDArray[np.bool_] | None = None,
    method: Literal["southwell", "dct"] = "southwell",
) -> NDArray[np.float64]:
    """Unified slope integration entrypoint supporting masked Southwell or fast DCT-Neumann."""
    if method == "dct":
        if valid_mask is not None and not bool(np.all(valid_mask)):
            # Fall back cleanly to masked Southwell if mask has holes/borders
            return integrate_southwell_sparse(p, q, dx_mm=dx_mm, dy_mm=dy_mm, valid_mask=valid_mask)
        dx_s = float(np.mean(dx_mm))
        dy_s = float(np.mean(dy_mm))
        return integrate_dct_neumann(p, q, dx_mm=dx_s, dy_mm=dy_s)
    if method == "southwell":
        return integrate_southwell_sparse(p, q, dx_mm=dx_mm, dy_mm=dy_mm, valid_mask=valid_mask)
    raise ValueError(f"Unknown integration method '{method}'; expected 'southwell' or 'dct'.")
