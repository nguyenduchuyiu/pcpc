from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple
from collections import defaultdict
import multiprocessing as mp

import numpy as np
import torch
from datasets import load_dataset, load_from_disk
from PIL import Image
from tqdm import tqdm

from pcpc.labels import ALIVE_IDS, BLEACHED_IDS, CORAL_TISSUE_IDS, ID_TO_POINT_CLASS
from pcpc.utils import (
    crop_centered_np,
    load_color_to_id,
    make_binary_mask,
    pil_mask_to_ids,
    resize_mask_np,
    resize_rgb_np,
    seed_everything,
)


@dataclass(frozen=True)
class PointItem:
    image_idx: int
    x: int
    y: int
    cls: int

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

def build_point_index(ds, split, mode, rng, color_to_id, samples_per_class_per_image, samples_per_image_eval, balanced_eval, min_distance):
    points: List[PointItem] = []
    for i in tqdm(range(len(ds)), desc=f'Indexing {split}/{mode} points'):
        ex = ds[int(i)]
        mask = ex['label']
        if not isinstance(mask, Image.Image):
            mask = Image.fromarray(np.asarray(mask))
        mask_ids = pil_mask_to_ids(mask, color_to_id)
        
        if mode == 'train' or balanced_eval:
            points_per_image = 2 * samples_per_class_per_image
            if balanced_eval:
                points_per_image = samples_per_image_eval
            alive_mask = np.isin(mask_ids, ALIVE_IDS)
            bleached_mask = np.isin(mask_ids, BLEACHED_IDS)
            has_alive = bool(alive_mask.any())
            has_bleached = bool(bleached_mask.any())
            if has_alive and has_bleached:
                n_alive = points_per_image // 2
                class_specs = [(alive_mask, 0, n_alive), (bleached_mask, 1, points_per_image - n_alive)]
            elif has_alive:
                class_specs = [(alive_mask, 0, points_per_image)]
            elif has_bleached:
                class_specs = [(bleached_mask, 1, points_per_image)]
            else:
                class_specs = []
            for cls_mask, cls, cls_k in class_specs:
                points.extend(PointItem(i, x, y, cls) for x, y in sample_points_from_mask_notebook(rng, cls_mask, cls_k))
        else:
            coral_mask = np.isin(mask_ids, CORAL_TISSUE_IDS)
            for x, y in sample_points_from_mask(rng, coral_mask, samples_per_image_eval, min_distance):
                center_id = int(mask_ids[y, x])
                if center_id in ID_TO_POINT_CLASS:
                    points.append(PointItem(i, x, y, ID_TO_POINT_CLASS[center_id]))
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
    image_idx, pts, color_to_id, local_crop, context_crop, input_size = args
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
    coral_prompt = make_binary_mask(mask_ids, CORAL_TISSUE_IDS)
    
    results = []
    for pt in pts:
        local_rgb = crop_centered_np(rgb, pt.x, pt.y, local_crop, pad_mode='reflect')
        ctx_rgb = crop_centered_np(rgb, pt.x, pt.y, context_crop, pad_mode='reflect')
        ctx_mask = crop_centered_np(coral_prompt, pt.x, pt.y, context_crop, pad_mode='edge')
        
        local_rgb = resize_rgb_np(local_rgb, input_size)
        ctx_rgb = resize_rgb_np(ctx_rgb, input_size)
        ctx_mask = resize_mask_np(ctx_mask, input_size)
        
        results.append({
            'local_rgb': local_rgb.transpose(2, 0, 1), # [C, H, W]
            'ctx_rgb': ctx_rgb.transpose(2, 0, 1), # [C, H, W]
            'ctx_mask': ctx_mask, # [H, W]
            'y': pt.cls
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
    input_size: int,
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
        min_distance=min_distance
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
            local_crop, context_crop, input_size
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
    ctx_mask_list = [torch.from_numpy(r['ctx_mask']) for r in all_results]
    y_list = [r['y'] for r in all_results]
    
    data_dict = {
        'local_rgb': torch.stack(local_rgb_list).byte(), # byte tensor [N, 3, H, W]
        'ctx_rgb': torch.stack(ctx_rgb_list).byte(),     # byte tensor [N, 3, H, W]
        'ctx_mask': torch.stack(ctx_mask_list).byte(),   # byte tensor [N, H, W]
        'y': torch.tensor(y_list, dtype=torch.long)      # long tensor [N]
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
        min_distance=0,
        seed=42,
        local_crop=224,
        context_crop=512,
        input_size=224,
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
        min_distance=0,
        seed=42,
        local_crop=224,
        context_crop=512,
        input_size=224,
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
        min_distance=0,
        seed=42,
        local_crop=224,
        context_crop=512,
        input_size=224,
        label2color_json=LABEL2COLOR_JSON
    )

if __name__ == '__main__':
    main()
