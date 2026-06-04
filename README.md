## 1. 主实验

```powershell
python train_pinn.py --run-name baseline --epochs 3000 --n-f 5000 --n-initial 100 --n-boundary 100 --width 64 --depth 5 --lambda-f 1.0 --output-dir runs
```

## 2. 配置点数量消融

只改变配置点数量 `n_f`，其余参数保持一致：

```powershell
python run_collocation_ablation.py --epochs 3000 --n-f-values 500 1000 2500 5000 10000 --seeds 42 --output-dir runs/collocation_ablation
```

输出：

```text
runs/collocation_ablation/summary.csv
runs/collocation_ablation/collocation_ablation.png
```
