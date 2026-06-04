from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def relative_l2(prediction: np.ndarray, reference: np.ndarray) -> float:
    numerator = np.linalg.norm((prediction - reference).ravel(), ord=2)
    denominator = np.linalg.norm(reference.ravel(), ord=2)
    return float(numerator / (denominator + 1e-12))


def save_json(data: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def serializable_config(obj: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in vars(obj).items():
        out[key] = str(value) if isinstance(value, Path) else value
    return out

