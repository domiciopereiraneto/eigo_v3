from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any, List, Sequence

import numpy as np
import torch
from PIL import Image


def slugify(text: str, max_len: int = 48) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", text.lower()).strip("_")
    return (s[:max_len].rstrip("_")) or "prompt"


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, torch.Tensor):
        return to_jsonable(obj.detach().cpu().tolist())
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_json(path, data) -> None:
    atomic_write_text(path, json.dumps(to_jsonable(data), indent=2))


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_write_text(path, text: str) -> None:
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def atomic_torch_save(obj, path) -> None:
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def images_to_uint8(images: torch.Tensor) -> np.ndarray:
    """(B, 3, H, W) float [0, 1] -> (B, H, W, 3) uint8 on CPU."""
    x = (images.detach().float().clamp(0, 1) * 255).round().to(torch.uint8)
    return x.permute(0, 2, 3, 1).cpu().numpy()


def save_image(arr: np.ndarray, path) -> None:
    Image.fromarray(arr).save(path)


def hstack_images(arrs: Sequence[np.ndarray], gap: int = 8) -> np.ndarray:
    h = max(a.shape[0] for a in arrs)
    parts: List[np.ndarray] = []
    for i, a in enumerate(arrs):
        if a.shape[0] != h:
            a = np.asarray(Image.fromarray(a).resize((round(a.shape[1] * h / a.shape[0]), h)))
        parts.append(a)
        if i < len(arrs) - 1:
            parts.append(np.full((h, gap, 3), 255, np.uint8))
    return np.concatenate(parts, axis=1)


def cuda_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
