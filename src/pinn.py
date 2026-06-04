from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
from torch import nn


@dataclass
class TrainingPoints:
    t_u: torch.Tensor
    x_u: torch.Tensor
    u: torch.Tensor
    t_f: torch.Tensor
    x_f: torch.Tensor


def sobol_points(n: int, dim: int, seed: int) -> torch.Tensor:
    if n <= 0:
        return torch.empty(0, dim)
    engine = torch.quasirandom.SobolEngine(dimension=dim, scramble=True, seed=seed)
    return engine.draw(n)


def make_training_points(
    n_initial: int,
    n_boundary: int,
    n_f: int,
    device: torch.device,
    seed: int,
) -> TrainingPoints:
    """Create IC/BC data and collocation points.

    Sobol sampling is used so that different n_f values are less noisy than
    purely random sampling. The evaluation grid is not reused here.
    """
    init_raw = sobol_points(n_initial, 1, seed + 11)
    x0 = -1.0 + 2.0 * init_raw[:, 0:1]
    t0 = torch.zeros_like(x0)
    u0 = -torch.sin(torch.pi * x0)

    tb = sobol_points(n_boundary, 1, seed + 23)[:, 0:1]
    x_left = -torch.ones(n_boundary, 1)
    x_right = torch.ones(n_boundary, 1)
    ub = torch.zeros(2 * n_boundary, 1)

    if n_f > 0:
        f_raw = sobol_points(n_f, 2, seed + 37)
        t_f = f_raw[:, 0:1]
        x_f = -1.0 + 2.0 * f_raw[:, 1:2]
    else:
        t_f = torch.empty(0, 1)
        x_f = torch.empty(0, 1)

    return TrainingPoints(
        t_u=torch.cat([t0, tb, tb], dim=0).to(device),
        x_u=torch.cat([x0, x_left, x_right], dim=0).to(device),
        u=torch.cat([u0, ub], dim=0).to(device),
        t_f=t_f.to(device),
        x_f=x_f.to(device),
    )


def gradients(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(
        y,
        x,
        grad_outputs=torch.ones_like(y),
        create_graph=True,
        retain_graph=True,
    )[0]


def burgers_residual(model: nn.Module, t: torch.Tensor, x: torch.Tensor, nu: float) -> torch.Tensor:
    t_req = t.detach().clone().requires_grad_(True)
    x_req = x.detach().clone().requires_grad_(True)
    u = model(torch.cat([t_req, x_req], dim=1))
    u_t = gradients(u, t_req)
    u_x = gradients(u, x_req)
    u_xx = gradients(u_x, x_req)
    return u_t + u * u_x - nu * u_xx


def pinn_losses(
    model: nn.Module,
    points: TrainingPoints,
    nu: float,
    lambda_f: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pred_u = model(torch.cat([points.t_u, points.x_u], dim=1))
    loss_u = torch.mean((pred_u - points.u) ** 2)

    if points.t_f.numel() == 0 or lambda_f == 0.0:
        loss_f = torch.zeros((), device=points.t_u.device)
    else:
        residual = burgers_residual(model, points.t_f, points.x_f, nu)
        loss_f = torch.mean(residual ** 2)

    return loss_u + lambda_f * loss_f, loss_u, loss_f


@torch.no_grad()
def predict_grid(
    model: nn.Module,
    x: np.ndarray,
    t: np.ndarray,
    device: torch.device,
    batch_size: int = 65536,
) -> np.ndarray:
    model.eval()
    tt, xx = np.meshgrid(t, x, indexing="ij")
    tx = np.stack([tt.ravel(), xx.ravel()], axis=1).astype(np.float32)
    preds = []
    for start in range(0, tx.shape[0], batch_size):
        batch = torch.from_numpy(tx[start : start + batch_size]).to(device)
        preds.append(model(batch).cpu().numpy())
    return np.concatenate(preds, axis=0).reshape(len(t), len(x))


def residual_mse_on_grid(
    model: nn.Module,
    x: np.ndarray,
    t: np.ndarray,
    device: torch.device,
    nu: float,
    max_points: int = 20000,
) -> float:
    """Evaluate PDE residual on a deterministic subset of the evaluation grid."""
    tt, xx = np.meshgrid(t, x, indexing="ij")
    tx = np.stack([tt.ravel(), xx.ravel()], axis=1).astype(np.float32)
    if tx.shape[0] > max_points:
        indices = np.linspace(0, tx.shape[0] - 1, max_points).astype(np.int64)
        tx = tx[indices]

    t_tensor = torch.from_numpy(tx[:, 0:1]).to(device)
    x_tensor = torch.from_numpy(tx[:, 1:2]).to(device)
    residual = burgers_residual(model, t_tensor, x_tensor, nu)
    return float(torch.mean(residual.detach() ** 2).cpu())

