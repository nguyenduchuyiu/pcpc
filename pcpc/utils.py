from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
from PIL import Image


def seed_everything(seed: int) -> np.random.Generator:
    import random
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return np.random.default_rng(seed)


def _parse_color_value(v):
    """Parse a color value from possible HF json formats."""
    if isinstance(v, list) and len(v) >= 3:
        return tuple(int(x) for x in v[:3])
    if isinstance(v, tuple) and len(v) >= 3:
        return tuple(int(x) for x in v[:3])
    if isinstance(v, dict):
        for k in ("color", "rgb", "value"):
            if k in v:
                return _parse_color_value(v[k])
    return None


def load_color_to_id(label2color_json: str | Path) -> Dict[Tuple[int, int, int], int]:
    """Load RGB→class_id mapping from Coralscapes label2color-like json.

    The dataset generally stores label images as id masks, but this keeps the
    loader robust if a local copy stores RGB masks.
    """
    data = json.loads(Path(label2color_json).read_text())
    color_to_id: Dict[Tuple[int, int, int], int] = {}

    # Most convenient case: {"1": [r,g,b], ...}
    for k, v in data.items():
        color = _parse_color_value(v)
        if color is None:
            continue
        try:
            idx = int(k)
        except ValueError:
            # Some jsons are {"label_name": {"id": 1, "color": [...]}}
            if isinstance(v, dict) and "id" in v:
                idx = int(v["id"])
            else:
                continue
        color_to_id[color] = idx

    if not color_to_id:
        raise ValueError(
            f"Could not parse any RGB colors from {label2color_json}. "
            "If your masks are already integer id masks, you do not need this file."
        )
    return color_to_id


def pil_mask_to_ids(mask: Image.Image, color_to_id=None) -> np.ndarray:
    """Convert a PIL label image to an int64 H×W id mask.

    Supports:
      - palettized / grayscale masks: returns pixel values directly.
      - RGB masks: maps RGB colors to integer ids via color_to_id.
    """
    arr = np.asarray(mask)
    if arr.ndim == 2:
        return arr.astype(np.int64)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        return arr[..., 0].astype(np.int64)
    if arr.ndim == 3 and arr.shape[-1] >= 3:
        if color_to_id is None:
            raise ValueError(
                "Label image appears to be RGB. Provide --label2color_json "
                "or use a dataset version with integer id masks."
            )
        rgb = arr[..., :3].astype(np.uint8)
        out = np.full(rgb.shape[:2], fill_value=255, dtype=np.int64)
        flat = rgb.reshape(-1, 3)
        out_flat = out.reshape(-1)
        # Minimal and readable; fine for prototype scale.
        for color, idx in color_to_id.items():
            color_arr = np.array(color, dtype=np.uint8)
            matches = np.all(flat == color_arr, axis=1)
            out_flat[matches] = idx
        return out
    raise ValueError(f"Unsupported mask array shape: {arr.shape}")


def crop_centered_np(arr: np.ndarray, x: int, y: int, size: int, pad_mode: str) -> np.ndarray:
    """Centered crop with padding. Works for H×W or H×W×C arrays."""
    r = size // 2
    if arr.ndim == 2:
        pad_width = ((r, r), (r, r))
    elif arr.ndim == 3:
        pad_width = ((r, r), (r, r), (0, 0))
    else:
        raise ValueError(f"Unsupported array shape {arr.shape}")

    padded = np.pad(arr, pad_width=pad_width, mode=pad_mode)
    xp, yp = int(x) + r, int(y) + r
    crop = padded[yp - r : yp + r, xp - r : xp + r]
    if crop.shape[0] != size or crop.shape[1] != size:
        raise RuntimeError(f"Bad crop shape {crop.shape}; expected {size}×{size}")
    return crop


def resize_rgb_np(arr: np.ndarray, size: int) -> np.ndarray:
    img = Image.fromarray(arr.astype(np.uint8)).convert("RGB")
    img = img.resize((size, size), resample=Image.BILINEAR)
    return np.array(img)


def resize_mask_np(arr: np.ndarray, size: int) -> np.ndarray:
    img = Image.fromarray(arr.astype(np.uint8)).convert("L")
    img = img.resize((size, size), resample=Image.NEAREST)
    return np.array(img)


def make_binary_mask(mask_ids: np.ndarray, positive_ids: Iterable[int]) -> np.ndarray:
    return np.isin(mask_ids, list(positive_ids)).astype(np.uint8)
