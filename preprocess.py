from __future__ import annotations

import json
import random
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
from collections import defaultdict
import multiprocessing as mp

import numpy as np
import torch
from datasets import load_dataset, load_from_disk
from PIL import Image
from tqdm import tqdm

# Coralscapes label grouping
ALIVE_IDS = [6, 17, 22, 25, 27, 28, 31, 34, 36]
BLEACHED_IDS = [4, 16, 19, 33]
DEAD_IDS = [3, 20, 23, 32, 37]
CORAL_TISSUE_IDS = ALIVE_IDS + BLEACHED_IDS
ID_TO_POINT_CLASS = {i: 0 for i in ALIVE_IDS}
ID_TO_POINT_CLASS.update({i: 1 for i in BLEACHED_IDS})

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def _parse_color_value(v):
    if isinstance(v, list) and len(v) >= 3:
        return tuple(int(x) for x in v[:3])
    if isinstance(v, tuple) and len(v) >= 3:
        return tuple(int(x) for x in v[:3])
    if isinstance(v, dict):
        for k in ('color', 'rgb', 'value'):
            if k in v:
                return _parse_color_value(v[k])
    return None

def load_color_to_id(label2color_json: str | Path) -> Dict[Tuple[int, int, int], int]:
    data = json.loads(Path(label2color_json).read_text())
    color_to_id: Dict[Tuple[int, int, int], int] = {}
    for k, v in data.items():
        color = _parse_color_value(v)
        if color is None:
            continue
        try:
            idx = int(k)
        except Exception:
            if isinstance(v, dict) and 'id' in v:
                idx = int(v['id'])
            else:
                continue
        color_to_id[color] = idx
    if not color_to_id:
        raise ValueError(f'Could not parse RGB colors from {label2color_json}')
    return color_to_id

def pil_mask_to_ids(mask: Image.Image, color_to_id=None) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.ndim == 2:
        return arr.astype(np.int64)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        return arr[..., 0].astype(np.int64)
    if arr.ndim == 3 and arr.shape[-1] >= 3:
        if color_to_id is None:
            raise ValueError('RGB label image found. Set LABEL2COLOR_JSON.')
        rgb = arr[..., :3].astype(np.uint8)
        out = np.full(rgb.shape[:2], fill_value=255, dtype=np.int64)
        flat = rgb.reshape(-1, 3)
        out_flat = out.reshape(-1)
        for color, idx in color_to_id.items():
            out_flat[np.all(flat == np.array(color, dtype=np.uint8), axis=1)] = idx
        return out
    return arr.astype(np.int64)

def crop_centered_np(arr: np.ndarray, x: int, y: int, size: int, pad_mode: str) -> np.ndarray:
    r = size // 2
    if arr.ndim == 2:
        pad_width = ((r, r), (r, r))
    elif arr.ndim == 3:
        pad_width = ((r, r), (r, r), (0, 0))
    else:
        raise ValueError(f'Unsupported array shape {arr.shape}')
    padded = np.pad(arr, pad_width=pad_width, mode=pad_mode)
    xp, yp = int(x) + r, int(y) + r
    crop = padded[yp - r:yp + r, xp - r:xp + r]
    return crop

def crop_centered_valid_np(arr: np.ndarray, x: int, y: int, size: int) -> Optional[np.ndarray]:
    r = size // 2
    x0, x1 = int(x) - r, int(x) + r
    y0, y1 = int(y) - r, int(y) + r
    if x0 < 0 or y0 < 0 or x1 > arr.shape[1] or y1 > arr.shape[0]:
        return None
    crop = arr[y0:y1, x0:x1]
    if crop.shape[0] != size or crop.shape[1] != size:
        return None
    return crop

def make_binary_mask(mask_ids: np.ndarray, positive_ids: Iterable[int]) -> np.ndarray:
    return np.isin(mask_ids, list(positive_ids)).astype(np.uint8)

@dataclass(frozen=True)
class PointItem:
    image_idx: int
    x: int
    y: int
    cls: int
    label_id: int

def sample_points_from_mask_notebook(rng, mask_bool: np.ndarray, k: int) -> List[Tuple[int, int]]:
    ys, xs = np.where(mask_bool)
    if len(xs) == 0 or k <= 0:
        return []
    chosen = rng.choice(len(xs), size=k, replace=len(xs) < k)
    return [(int(xs[idx]), int(ys[idx])) for idx in chosen]

def sample_points_from_mask(rng, mask_bool: np.ndarray, k: int, min_distance: int) -> List[Tuple[int, int]]:
    ys, xs = np.where(mask_bool)
    if len(xs) == 0 or k <= 0:
        return []
    order = rng.permutation(len(xs))
    chosen: List[Tuple[int, int]] = []
    min_d2 = float(min_distance * min_distance)
    for idx in order:
        x, y = int(xs[idx]), int(ys[idx])
        if all((x - cx) ** 2 + (y - cy) ** 2 >= min_d2 for cx, cy in chosen):
            chosen.append((x, y))
            if len(chosen) >= k:
                break
    return chosen

def sample_labeled_points(
    rng,
    mask_ids: np.ndarray,
    valid_coords_mask: np.ndarray,
    k: int,
    min_distance: int,
) -> List[Tuple[int, int, int, int]]:
    ys, xs = np.where(valid_coords_mask)
    if len(xs) == 0 or k <= 0:
        return []
    order = rng.permutation(len(xs))
    chosen: List[Tuple[int, int, int, int]] = []
    min_d2 = float(min_distance * min_distance)
    for idx in order:
        x, y = int(xs[idx]), int(ys[idx])
        label_id = int(mask_ids[y, x])
        if label_id not in ID_TO_POINT_CLASS:
            continue
        if all((x - cx) ** 2 + (y - cy) ** 2 >= min_d2 for cx, cy, _, _ in chosen):
            chosen.append((x, y, ID_TO_POINT_CLASS[label_id], label_id))
            if len(chosen) >= k:
                break
    return chosen

def build_point_index(ds, split, mode, rng, color_to_id, samples_per_class_per_image, samples_per_image_eval, balanced_eval, min_distance, context_crop):
    points: List[PointItem] = []
    for i in tqdm(range(len(ds)), desc=f'Indexing {split}/{mode} points'):
        ex = ds[int(i)]
        mask = ex['label']
        if not isinstance(mask, Image.Image):
            mask = Image.fromarray(np.asarray(mask))
        mask_ids = pil_mask_to_ids(mask, color_to_id)
        
        # Filter out coordinates near borders where crops would go out of bounds
        H, W = mask_ids.shape
        r = context_crop // 2
        valid_coords_mask = np.zeros_like(mask_ids, dtype=bool)
        if H >= 2 * r and W >= 2 * r:
            valid_coords_mask[r : H - r + 1, r : W - r + 1] = True

        points_per_image = 2 * samples_per_class_per_image if mode == 'train' else samples_per_image_eval
        sampled = sample_labeled_points(
            rng=rng,
            mask_ids=mask_ids,
            valid_coords_mask=valid_coords_mask,
            k=points_per_image,
            min_distance=min_distance,
        )
        points.extend(
            PointItem(i, x, y, cls, label_id)
            for x, y, cls, label_id in sampled
        )
    return points

# Global variables for worker processes
worker_ds = None

def init_worker(hf_name, split):
    global worker_ds
    # Each worker loads / memory-maps the dataset independently
    hf_path = Path(hf_name)
    if hf_path.exists():
        worker_ds = load_from_disk(str(hf_path))[split]
    else:
        worker_ds = load_dataset(hf_name, split=split)

def process_single_image(args):
    image_idx, pts, color_to_id, local_crop, context_crop = args
    global worker_ds
    
    ex = worker_ds[int(image_idx)]
    
    # Load and decode image
    image_data = ex['image']
    if not isinstance(image_data, Image.Image):
        image = Image.fromarray(np.asarray(image_data))
    else:
        image = image_data
    rgb = np.asarray(image.convert('RGB'))
    
    # Load and decode mask
    label_data = ex['label']
    if not isinstance(label_data, Image.Image):
        mask = Image.fromarray(np.asarray(label_data))
    else:
        mask = label_data
    mask_ids = pil_mask_to_ids(mask, color_to_id)
    
    results = []
    for pt in pts:
        local_rgb = crop_centered_valid_np(rgb, pt.x, pt.y, local_crop)
        ctx_rgb = crop_centered_valid_np(rgb, pt.x, pt.y, context_crop)
        ctx_mask_ids = crop_centered_valid_np(mask_ids, pt.x, pt.y, context_crop)
        if local_rgb is None or ctx_rgb is None or ctx_mask_ids is None:
            continue
        ctx_prompt = make_binary_mask(ctx_mask_ids, CORAL_TISSUE_IDS)
        
        results.append({
            'local_rgb': local_rgb.transpose(2, 0, 1), # [C, H, W]
            'ctx_rgb': ctx_rgb.transpose(2, 0, 1), # [C, H, W]
            'ctx_mask_ids': ctx_mask_ids, # [H, W]
            'ctx_prompt': ctx_prompt, # [H, W]
            'y': pt.cls,
            'label_id': pt.label_id,
        })
    return results

def preprocess_split(
    split: str,
    hf_name: str,
    output_dir: Path,
    mode: str,
    samples_per_class_per_image: int,
    samples_per_image_eval: int,
    balanced_eval: bool,
    min_distance: int,
    seed: int,
    local_crop: int,
    context_crop: int,
    label2color_json: Optional[str]
):
    print(f"\n--- Preprocessing split: {split} (mode={mode}) ---")
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    color_to_id = load_color_to_id(label2color_json) if label2color_json else None
    
    # Load dataset to build point index
    hf_path = Path(hf_name)
    if hf_path.exists():
        ds = load_from_disk(str(hf_path))[split]
    else:
        ds = load_dataset(hf_name, split=split)
    
    # 1. Build points
    points = build_point_index(
        ds=ds, split=split, mode=mode, rng=rng, color_to_id=color_to_id,
        samples_per_class_per_image=samples_per_class_per_image,
        samples_per_image_eval=samples_per_image_eval,
        balanced_eval=balanced_eval,
        min_distance=min_distance,
        context_crop=context_crop
    )
    print(f"Total sampled points for {split}: {len(points)}")
    
    # Group points by image_idx
    points_by_image = defaultdict(list)
    for pt in points:
        points_by_image[pt.image_idx].append(pt)
        
    # Prepare arguments for multiprocessing (only passing lightweight indices/metadata)
    tasks = []
    for img_idx, pts in points_by_image.items():
        tasks.append((
            img_idx, pts, color_to_id,
            local_crop, context_crop
        ))
        
    # 2. Multiprocessing extraction
    num_workers = min(mp.cpu_count(), 16)
    print(f"Extracting patches using {num_workers} parallel workers...")
    
    all_results = []
    # Initialize each worker with the dataset it needs
    with mp.Pool(num_workers, initializer=init_worker, initargs=(hf_name, split)) as pool:
        for res_list in tqdm(pool.imap_unordered(process_single_image, tasks), total=len(tasks), desc="Processing images"):
            all_results.extend(res_list)
            
    # 3. Stack and save
    print(f"Stacking tensors for {split}...")
    local_rgb_list = [torch.from_numpy(r['local_rgb']) for r in all_results]
    ctx_rgb_list = [torch.from_numpy(r['ctx_rgb']) for r in all_results]
    ctx_mask_ids_list = [torch.from_numpy(r['ctx_mask_ids']) for r in all_results]
    ctx_prompt_list = [torch.from_numpy(r['ctx_prompt']) for r in all_results]
    y_list = [r['y'] for r in all_results]
    label_id_list = [r['label_id'] for r in all_results]
    
    data_dict = {
        'local_rgb': torch.stack(local_rgb_list).byte(), # byte tensor [N, 3, H, W]
        'ctx_rgb': torch.stack(ctx_rgb_list).byte(),     # byte tensor [N, 3, H, W]
        'ctx_mask_ids': torch.stack(ctx_mask_ids_list).byte(), # byte tensor [N, H, W]
        'ctx_prompt': torch.stack(ctx_prompt_list).byte(),     # byte tensor [N, H, W]
        'y': torch.tensor(y_list, dtype=torch.long),           # long tensor [N]
        'label_id': torch.tensor(label_id_list, dtype=torch.long), # long tensor [N]
    }
    
    output_file = output_dir / f"{split}.pt"
    print(f"Saving preprocessed dataset to {output_file}...")
    torch.save(data_dict, output_file)
    print(f"Saved split {split}. File size: {output_file.stat().st_size / (1024*1024):.1f} MB.")

def main():
    HF_NAME = 'EPFL-ECEO/coralscapes'
    LABEL2COLOR_JSON = None
    OUTPUT_DIR = Path('data_preprocessed')
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Preprocess train split
    preprocess_split(
        split='train',
        hf_name=HF_NAME,
        output_dir=OUTPUT_DIR,
        mode='train',
        samples_per_class_per_image=5,
        samples_per_image_eval=10,
        balanced_eval=False,
        min_distance=128,
        seed=42,
        local_crop=224,
        context_crop=512,
        label2color_json=LABEL2COLOR_JSON
    )
    
    # Preprocess validation split
    preprocess_split(
        split='validation',
        hf_name=HF_NAME,
        output_dir=OUTPUT_DIR,
        mode='eval',
        samples_per_class_per_image=5,
        samples_per_image_eval=10,
        balanced_eval=True,
        min_distance=128,
        seed=42,
        local_crop=224,
        context_crop=512,
        label2color_json=LABEL2COLOR_JSON
    )
    
    # Preprocess test split
    preprocess_split(
        split='test',
        hf_name=HF_NAME,
        output_dir=OUTPUT_DIR,
        mode='eval',
        samples_per_class_per_image=5,
        samples_per_image_eval=10,
        balanced_eval=True,
        min_distance=128,
        seed=42,
        local_crop=224,
        context_crop=512,
        label2color_json=LABEL2COLOR_JSON
    )

if __name__ == '__main__':
    main()
