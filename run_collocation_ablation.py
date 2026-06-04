from __future__ import annotations

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.plotting import plot_collocation_ablation
from train_pinn import train_once


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run collocation-count ablation for the Burgers PINN v2 project.")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/collocation_ablation"))
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--n-initial", type=int, default=100)
    parser.add_argument("--n-boundary", type=int, default=100)
    parser.add_argument("--n-f-values", type=int, nargs="+", default=[500, 1000, 2500, 5000, 10000])
    parser.add_argument("--lambda-f", type=float, default=1.0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--eval-nx", type=int, default=256)
    parser.add_argument("--eval-nt", type=int, default=201)
    parser.add_argument("--ref-nx-internal", type=int, default=1024)
    parser.add_argument("--lbfgs-iters", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for seed in args.seeds:
        for n_f in args.n_f_values:
            case_name = f"nf_{n_f}_seed_{seed}"
            run_args = SimpleNamespace(
                run_name=case_name,
                output_dir=args.output_dir,
                epochs=args.epochs,
                lr=args.lr,
                width=args.width,
                depth=args.depth,
                n_initial=args.n_initial,
                n_boundary=args.n_boundary,
                n_f=n_f,
                lambda_f=args.lambda_f,
                nu=0.01 / np.pi,
                seed=seed,
                eval_nx=args.eval_nx,
                eval_nt=args.eval_nt,
                ref_nx_internal=args.ref_nx_internal,
                plot_every=max(100, args.epochs // 25),
                lbfgs_iters=args.lbfgs_iters,
            )
            print(f"\n=== Running {case_name} ===")
            result = train_once(run_args, args.output_dir / case_name)
            rows.append(
                {
                    "case": case_name,
                    "seed": str(seed),
                    "n_f": str(n_f),
                    "epochs": str(args.epochs),
                    "width": str(args.width),
                    "depth": str(args.depth),
                    "lambda_f": f"{args.lambda_f:.6g}",
                    "relative_l2": f"{result['relative_l2']:.8f}",
                    "snapshot_mae_t075": f"{result['snapshot_mae_t075']:.8f}",
                    "eval_residual_mse": f"{result['eval_residual_mse']:.8e}",
                    "train_seconds": f"{result['train_seconds']:.3f}",
                }
            )

    csv_path = args.output_dir / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    plot_collocation_ablation(rows, args.output_dir / "collocation_ablation.png")
    print(f"\nsummary saved to: {csv_path.resolve()}")
    print(f"plot saved to: {(args.output_dir / 'collocation_ablation.png').resolve()}")


if __name__ == "__main__":
    main()

