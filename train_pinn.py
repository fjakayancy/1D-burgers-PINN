from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import trange

from src.model import MLP, count_parameters
from src.pinn import make_training_points, pinn_losses, predict_grid, residual_mse_on_grid
from src.plotting import plot_heatmaps, plot_loss_curve, plot_snapshots, plot_training_points, save_history_csv
from src.reference import solve_burgers_reference
from src.utils import get_device, relative_l2, save_json, serializable_config, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a continuous-time PINN for the 1D Burgers equation.")
    parser.add_argument("--run-name", type=str, default="baseline")
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--n-initial", type=int, default=100)
    parser.add_argument("--n-boundary", type=int, default=100)
    parser.add_argument("--n-f", type=int, default=5000)
    parser.add_argument("--lambda-f", type=float, default=1.0)
    parser.add_argument("--nu", type=float, default=0.01 / np.pi)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-nx", type=int, default=256)
    parser.add_argument("--eval-nt", type=int, default=201)
    parser.add_argument("--ref-nx-internal", type=int, default=1024)
    parser.add_argument("--plot-every", type=int, default=100)
    parser.add_argument("--lbfgs-iters", type=int, default=0, help="Optional full-batch L-BFGS refinement iterations.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = train_once(args, args.output_dir / args.run_name)
    print(f"relative L2: {result['relative_l2']:.6f}")
    print(f"eval residual MSE: {result['eval_residual_mse']:.6e}")
    print(f"outputs saved to: {(args.output_dir / args.run_name).resolve()}")


def train_once(args: argparse.Namespace, run_dir: Path) -> dict:
    set_seed(args.seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()

    model = MLP(in_dim=2, out_dim=1, width=args.width, depth=args.depth).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    points = make_training_points(args.n_initial, args.n_boundary, args.n_f, device, args.seed)

    print(f"device: {device}")
    print(f"parameters: {count_parameters(model):,}")
    print(f"training points: initial={args.n_initial}, boundary={2 * args.n_boundary}, collocation={args.n_f}")

    history = []
    start_time = time.time()
    progress = trange(1, args.epochs + 1, desc=args.run_name, leave=True)
    for epoch in progress:
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_total, loss_u, loss_f = pinn_losses(model, points, args.nu, args.lambda_f)
        loss_total.backward()
        optimizer.step()

        if epoch == 1 or epoch % args.plot_every == 0 or epoch == args.epochs:
            row = {
                "epoch": float(epoch),
                "loss_total": float(loss_total.detach().cpu()),
                "loss_u": float(loss_u.detach().cpu()),
                "loss_f": float(loss_f.detach().cpu()),
            }
            history.append(row)
            progress.set_postfix(total=f"{row['loss_total']:.2e}", pde=f"{row['loss_f']:.2e}")

    if args.lbfgs_iters > 0:
        optimizer_lbfgs = torch.optim.LBFGS(
            model.parameters(),
            lr=1.0,
            max_iter=args.lbfgs_iters,
            max_eval=args.lbfgs_iters,
            history_size=50,
            line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            optimizer_lbfgs.zero_grad(set_to_none=True)
            loss_total, _, _ = pinn_losses(model, points, args.nu, args.lambda_f)
            loss_total.backward()
            return loss_total

        optimizer_lbfgs.step(closure)
        loss_total, loss_u, loss_f = pinn_losses(model, points, args.nu, args.lambda_f)
        history.append(
            {
                "epoch": float(args.epochs + args.lbfgs_iters),
                "loss_total": float(loss_total.detach().cpu()),
                "loss_u": float(loss_u.detach().cpu()),
                "loss_f": float(loss_f.detach().cpu()),
            }
        )

    train_seconds = time.time() - start_time

    x, t, reference = solve_burgers_reference(
        nx_out=args.eval_nx,
        nt_out=args.eval_nt,
        nx_internal=args.ref_nx_internal,
        nu=args.nu,
    )
    prediction = predict_grid(model, x, t, device)
    rel_l2 = relative_l2(prediction, reference)
    eval_residual = residual_mse_on_grid(model, x, t, device, args.nu)
    snapshot_index = int(np.argmin(np.abs(t - 0.75)))
    snapshot_mae = float(np.mean(np.abs(prediction[snapshot_index] - reference[snapshot_index])))

    torch.save(
        {
            "model_state": model.state_dict(),
            "config": serializable_config(args),
            "relative_l2": rel_l2,
            "eval_residual_mse": eval_residual,
        },
        run_dir / "model.pth",
    )

    save_history_csv(history, run_dir / "history.csv")
    plot_training_points(points, run_dir / "training_points.png")
    plot_loss_curve(history, run_dir / "loss_curve.png")
    plot_heatmaps(x, t, reference, prediction, run_dir / "heatmaps.png")
    plot_snapshots(x, t, reference, prediction, run_dir / "snapshots.png")

    metrics = {
        "relative_l2": rel_l2,
        "snapshot_mae_t075": snapshot_mae,
        "eval_residual_mse": eval_residual,
        "parameters": count_parameters(model),
        "epochs": args.epochs,
        "lbfgs_iters": args.lbfgs_iters,
        "n_initial": args.n_initial,
        "n_boundary_total": 2 * args.n_boundary,
        "n_f": args.n_f,
        "lambda_f": args.lambda_f,
        "width": args.width,
        "depth": args.depth,
        "nu": args.nu,
        "train_seconds": train_seconds,
    }
    save_json(metrics, run_dir / "metrics.json")
    save_json(serializable_config(args), run_dir / "config.json")
    return metrics


if __name__ == "__main__":
    main()

