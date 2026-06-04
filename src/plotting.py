from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterable, List

import matplotlib.pyplot as plt
import numpy as np

from src.pinn import TrainingPoints


def save_history_csv(history: List[Dict[str, float]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not history:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def plot_training_points(points: TrainingPoints, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.2, 4.5))
    if points.t_f.numel() > 0:
        ax.scatter(points.x_f.detach().cpu(), points.t_f.detach().cpu(), s=4, alpha=0.22, label="collocation")
    ax.scatter(points.x_u.detach().cpu(), points.t_u.detach().cpu(), s=10, color="tab:red", label="IC/BC")
    ax.set_xlabel("x")
    ax.set_ylabel("t")
    ax.set_title("Training points")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_loss_curve(history: List[Dict[str, float]], path: Path) -> None:
    if not history:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [row["epoch"] for row in history]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for key, label in [("loss_total", "total"), ("loss_u", "IC/BC"), ("loss_f", "PDE")]:
        ax.plot(epochs, [row[key] for row in history], label=label)
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.set_title("Training losses")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_heatmaps(x: np.ndarray, t: np.ndarray, reference: np.ndarray, prediction: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    error = np.abs(prediction - reference)
    vmin = min(float(reference.min()), float(prediction.min()))
    vmax = max(float(reference.max()), float(prediction.max()))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8), sharex=True, sharey=True)
    panels = [
        (reference, "reference", vmin, vmax),
        (prediction, "PINN prediction", vmin, vmax),
        (error, "absolute error", 0.0, float(np.percentile(error, 99))),
    ]
    for ax, (data, title, lo, hi) in zip(axes, panels):
        im = ax.imshow(data, extent=[x.min(), x.max(), t.max(), t.min()], aspect="auto", cmap="turbo", vmin=lo, vmax=hi)
        ax.set_title(title)
        ax.set_xlabel("x")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    axes[0].set_ylabel("t")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_snapshots(x: np.ndarray, t: np.ndarray, reference: np.ndarray, prediction: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    times = [0.25, 0.50, 0.75, 1.00]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.0), sharex=True, sharey=True)
    for ax, target_t in zip(axes.ravel(), times):
        idx = int(np.argmin(np.abs(t - target_t)))
        ax.plot(x, reference[idx], color="black", linewidth=2.0, label="reference")
        ax.plot(x, prediction[idx], color="tab:red", linestyle="--", linewidth=1.8, label="PINN")
        ax.set_title(f"t = {t[idx]:.2f}")
        ax.grid(alpha=0.25)
        ax.set_xlabel("x")
        ax.set_ylabel("u")
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_collocation_ablation(rows: List[Dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    grouped: Dict[int, List[float]] = {}
    residuals: Dict[int, List[float]] = {}
    for row in rows:
        nf = int(row["n_f"])
        grouped.setdefault(nf, []).append(float(row["relative_l2"]))
        residuals.setdefault(nf, []).append(float(row["eval_residual_mse"]))

    nfs = sorted(grouped)
    rel_mean = np.array([np.mean(grouped[nf]) for nf in nfs])
    rel_std = np.array([np.std(grouped[nf]) for nf in nfs])
    res_mean = np.array([np.mean(residuals[nf]) for nf in nfs])

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    axes[0].errorbar(nfs, rel_mean, yerr=rel_std, marker="o", capsize=4, color="tab:blue")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("number of collocation points n_f")
    axes[0].set_ylabel("relative L2")
    axes[0].set_title("Solution error")
    axes[0].grid(alpha=0.25)

    axes[1].plot(nfs, res_mean, marker="o", color="tab:green")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("number of collocation points n_f")
    axes[1].set_ylabel("evaluation residual MSE")
    axes[1].set_title("PDE consistency")
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)

