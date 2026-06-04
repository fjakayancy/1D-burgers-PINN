from __future__ import annotations

from typing import Tuple

import numpy as np


def initial_condition(x: np.ndarray) -> np.ndarray:
    return -np.sin(np.pi * x)


def burgers_rhs(u: np.ndarray, dx: float, nu: float) -> np.ndarray:
    """Semi-discrete RHS for u_t = nu*u_xx - u*u_x with zero Dirichlet boundaries.

    The convective derivative uses first-order upwind differencing. This is not
    a training target; it only creates a stable reference solution for error
    reporting and visualization.
    """
    dudt = np.zeros_like(u)
    ui = u[1:-1]

    ux_backward = (u[1:-1] - u[:-2]) / dx
    ux_forward = (u[2:] - u[1:-1]) / dx
    ux = np.where(ui >= 0.0, ux_backward, ux_forward)

    uxx = (u[2:] - 2.0 * u[1:-1] + u[:-2]) / (dx * dx)
    dudt[1:-1] = nu * uxx - ui * ux
    return dudt


def apply_boundary(u: np.ndarray) -> np.ndarray:
    u = u.copy()
    u[0] = 0.0
    u[-1] = 0.0
    return u


def rk4_step(u: np.ndarray, dx: float, nu: float, dt: float) -> np.ndarray:
    k1 = burgers_rhs(u, dx, nu)
    k2 = burgers_rhs(apply_boundary(u + 0.5 * dt * k1), dx, nu)
    k3 = burgers_rhs(apply_boundary(u + 0.5 * dt * k2), dx, nu)
    k4 = burgers_rhs(apply_boundary(u + dt * k3), dx, nu)
    return apply_boundary(u + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0)


def solve_burgers_reference(
    nx_out: int = 256,
    nt_out: int = 201,
    nx_internal: int = 1024,
    t_max: float = 1.0,
    nu: float = 0.01 / np.pi,
    dt_internal: float = 1.0e-4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a fixed-grid reference solution.

    A higher-resolution internal grid is used and then interpolated to the
    requested output grid. This keeps the evaluation grid independent from the
    PINN training points.
    """
    x_internal = np.linspace(-1.0, 1.0, nx_internal)
    x_out = np.linspace(-1.0, 1.0, nx_out)
    t_out = np.linspace(0.0, t_max, nt_out)
    dx = x_internal[1] - x_internal[0]

    u = initial_condition(x_internal).astype(np.float64)
    u = apply_boundary(u)

    solution = np.zeros((nt_out, nx_out), dtype=np.float64)
    solution[0] = np.interp(x_out, x_internal, u)

    current_t = 0.0
    out_index = 1
    while out_index < nt_out:
        target_t = t_out[out_index]
        while current_t < target_t - 1e-12:
            dt = min(dt_internal, target_t - current_t)
            u = rk4_step(u, dx, nu, dt)
            current_t += dt
        solution[out_index] = np.interp(x_out, x_internal, u)
        out_index += 1

    return x_out, t_out, solution

