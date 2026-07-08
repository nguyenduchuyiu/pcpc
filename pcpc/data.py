from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from datasets import load_dataset, load_from_disk
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF
from tqdm import tqdm

from .labels import ALIVE_IDS, BLEACHED_IDS, CORAL_TISSUE_IDS, ID_TO_POINT_CLASS
from .utils import (
    crop_centered_np,
    load_color_to_id,
    make_binary_mask,
    pil_mask_to_ids,
    resize_mask_np,
    resize_rgb_np,
)


@dataclass(frozen=True)
class PointItem:
    image_idx: int
    x: int
    y: int
    cls: int  # 0 non-bleached, 1 bleached


class CoralscapesPointDataset(Dataset):
    """HF Coralscapes → point-level bleaching samples.

    Returns a dict:
        local_rgb:   FloatTensor [3, input_size, input_size]
        ctx_rgb:     FloatTensor [3, input_size, input_size]
        prompt:      FloatTensor [1, input_size, input_size]
                     channel 0 = coral tissue mask prompt
        y:           LongTensor scalar, 0/1

    The dataset only classifies queried points whose GT center pixel is either
    alive coral or bleached coral. Dense masks are used only to generate point
    labels and coral prompt masks.
    """

    def __init__(
        self,
        split: str,
        hf_name: str = "EPFL-ECEO/coralscapes",
        cache_dir: Optional[str] = None,
        label2color_json: Optional[str] = None,
        input_size: int = 224,
        local_crop: int = 224,
        context_crop: int = 512,
        mode: str = "train",
        samples_per_class_per_image: int = 8,
        samples_per_image_eval: int = 50,
        balanced_eval: bool = False,
        min_distance: int = 32,
        seed: int = 42,
        max_images: Optional[int] = None,
    ):
        super().__init__()
        if mode not in {"train", "eval"}:
            raise ValueError("mode must be 'train' or 'eval'")
        self.split = split
        self.mode = mode
        self.input_size = input_size
        self.local_crop = local_crop
        self.context_crop = context_crop
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.color_to_id = load_color_to_id(label2color_json) if label2color_json else None

        hf_path = Path(hf_name)
        if hf_path.exists():
            self.ds = load_from_disk(str(hf_path))[split]
        else:
            self.ds = load_dataset(hf_name, split=split, cache_dir=cache_dir)
        if max_images is not None:
            self.ds = self.ds.select(range(min(max_images, len(self.ds))))

        self.normalize = transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        )
        self.points: List[PointItem] = self._build_point_index(
            samples_per_class_per_image=samples_per_class_per_image,
            samples_per_image_eval=samples_per_image_eval,
            balanced_eval=balanced_eval,
            min_distance=min_distance,
        )

    def _read_mask_ids(self, i: int) -> np.ndarray:
        ex = self.ds[int(i)]
        mask = ex["label"]
        if not isinstance(mask, Image.Image):
            mask = Image.fromarray(np.asarray(mask))
        return pil_mask_to_ids(mask, self.color_to_id)

    def _sample_points_from_mask(
        self,
        mask_bool: np.ndarray,
        k: int,
        min_distance: int,
    ) -> List[Tuple[int, int]]:
        ys, xs = np.where(mask_bool)
        if len(xs) == 0 or k <= 0:
            return []
        order = self.rng.permutation(len(xs))
        chosen: List[Tuple[int, int]] = []
        min_d2 = float(min_distance * min_distance)
        for idx in order:
            x, y = int(xs[idx]), int(ys[idx])
            ok = True
            for cx, cy in chosen:
                if (x - cx) ** 2 + (y - cy) ** 2 < min_d2:
                    ok = False
                    break
            if ok:
                chosen.append((x, y))
                if len(chosen) >= k:
                    break
        return chosen

    def _sample_points_from_mask_notebook(self, mask_bool: np.ndarray, k: int) -> List[Tuple[int, int]]:
        ys, xs = np.where(mask_bool)
        if len(xs) == 0 or k <= 0:
            return []
        chosen = self.rng.choice(len(xs), size=k, replace=len(xs) < k)
        return [(int(xs[idx]), int(ys[idx])) for idx in chosen]

    def _build_point_index(
        self,
        samples_per_class_per_image: int,
        samples_per_image_eval: int,
        balanced_eval: bool,
        min_distance: int,
    ) -> List[PointItem]:
        points: List[PointItem] = []
        for i in tqdm(range(len(self.ds)), desc=f"Indexing {self.split}/{self.mode} points"):
            mask_ids = self._read_mask_ids(i)

            if self.mode == "train" or balanced_eval:
                # Match sparse-point-detection.ipynb point sampling exactly.
                points_per_image = 2 * samples_per_class_per_image
                if balanced_eval:
                    points_per_image = samples_per_image_eval
                alive_mask = np.isin(mask_ids, ALIVE_IDS)
                bleached_mask = np.isin(mask_ids, BLEACHED_IDS)
                has_alive = bool(alive_mask.any())
                has_bleached = bool(bleached_mask.any())
                if has_alive and has_bleached:
                    n_alive = points_per_image // 2
                    class_specs = [
                        (alive_mask, 0, n_alive),
                        (bleached_mask, 1, points_per_image - n_alive),
                    ]
                elif has_alive:
                    class_specs = [(alive_mask, 0, points_per_image)]
                elif has_bleached:
                    class_specs = [(bleached_mask, 1, points_per_image)]
                else:
                    class_specs = []
                for cls_mask, cls, cls_k in class_specs:
                    pts = self._sample_points_from_mask_notebook(cls_mask, cls_k)
                    points.extend(PointItem(i, x, y, cls) for x, y in pts)
            else:
                # Natural point distribution inside alive+bleached coral tissue.
                coral_mask = np.isin(mask_ids, CORAL_TISSUE_IDS)
                pts = self._sample_points_from_mask(
                    coral_mask,
                    k=samples_per_image_eval,
                    min_distance=min_distance,
                )
                for x, y in pts:
                    center_id = int(mask_ids[y, x])
                    if center_id in ID_TO_POINT_CLASS:
                        points.append(PointItem(i, x, y, ID_TO_POINT_CLASS[center_id]))

        n0 = sum(p.cls == 0 for p in points)
        n1 = sum(p.cls == 1 for p in points)
        print(f"Done. Total sampled points: {len(points)} | alive={n0} | bleached={n1}")
        return points

    def __len__(self) -> int:
        return len(self.points)

    def _rgb_tensor(self, image: Image.Image) -> torch.Tensor:
        return self.normalize(TF.to_tensor(image))

    def _apply_train_aug(
        self,
        local_rgb: np.ndarray,
        ctx_rgb: np.ndarray,
        ctx_mask: np.ndarray,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        local_img = Image.fromarray(local_rgb.astype(np.uint8)).convert("RGB")
        ctx_img = Image.fromarray(ctx_rgb.astype(np.uint8)).convert("RGB")
        mask_img = Image.fromarray(ctx_mask.astype(np.uint8)).convert("L")

        if torch.rand(()) < 0.5:
            local_img = TF.hflip(local_img)
            ctx_img = TF.hflip(ctx_img)
            mask_img = TF.hflip(mask_img)
        if torch.rand(()) < 0.5:
            local_img = TF.vflip(local_img)
            ctx_img = TF.vflip(ctx_img)
            mask_img = TF.vflip(mask_img)
        if torch.rand(()) < 0.5:
            angle = int(torch.randint(1, 4, ()).item()) * 90
            local_img = TF.rotate(local_img, angle)
            ctx_img = TF.rotate(ctx_img, angle)
            mask_img = TF.rotate(mask_img, angle)

        if torch.rand(()) < 0.4:
            brightness = float(torch.empty(()).uniform_(0.90, 1.10).item())
            contrast = float(torch.empty(()).uniform_(0.90, 1.10).item())
            local_img = TF.adjust_brightness(local_img, brightness)
            ctx_img = TF.adjust_brightness(ctx_img, brightness)
            local_img = TF.adjust_contrast(local_img, contrast)
            ctx_img = TF.adjust_contrast(ctx_img, contrast)

        prompt = (np.asarray(mask_img) > 0).astype(np.float32)[None, ...]
        return self._rgb_tensor(local_img), self._rgb_tensor(ctx_img), torch.from_numpy(prompt)

    def __getitem__(self, idx: int):
        item = self.points[int(idx)]
        ex = self.ds[item.image_idx]
        image = ex["image"]
        if not isinstance(image, Image.Image):
            image = Image.fromarray(np.asarray(image))
        image = image.convert("RGB")
        rgb = np.asarray(image)

        mask = ex["label"]
        if not isinstance(mask, Image.Image):
            mask = Image.fromarray(np.asarray(mask))
        mask_ids = pil_mask_to_ids(mask, self.color_to_id)
        coral_prompt = make_binary_mask(mask_ids, CORAL_TISSUE_IDS)

        local_rgb = crop_centered_np(rgb, item.x, item.y, self.local_crop, pad_mode="reflect")
        ctx_rgb = crop_centered_np(rgb, item.x, item.y, self.context_crop, pad_mode="reflect")
        ctx_mask = crop_centered_np(coral_prompt, item.x, item.y, self.context_crop, pad_mode="edge")

        local_rgb = resize_rgb_np(local_rgb, self.input_size)
        ctx_rgb = resize_rgb_np(ctx_rgb, self.input_size)
        ctx_mask = resize_mask_np(ctx_mask, self.input_size).astype(np.float32)

        if self.mode == "train":
            local_rgb_t, ctx_rgb_t, prompt = self._apply_train_aug(local_rgb, ctx_rgb, ctx_mask)
            return {
                "local_rgb": local_rgb_t,
                "ctx_rgb": ctx_rgb_t,
                "prompt": prompt,
                "y": torch.tensor(item.cls, dtype=torch.long),
            }

        # prompt channel: coral mask prior
        prompt = ctx_mask[None, ...].astype(np.float32)

        return {
            "local_rgb": self._rgb_tensor(Image.fromarray(local_rgb.astype(np.uint8)).convert("RGB")),
            "ctx_rgb": self._rgb_tensor(Image.fromarray(ctx_rgb.astype(np.uint8)).convert("RGB")),
            "prompt": torch.from_numpy(prompt),
            "y": torch.tensor(item.cls, dtype=torch.long),
        }


class PreprocessedPCPCDataset(Dataset):
    """Point-level PCPC dataset loaded from preprocess.py outputs."""

    def __init__(
        self,
        data_dir: str | Path,
        split: str,
        mode: str = "train",
        max_samples: Optional[int] = None,
    ):
        super().__init__()
        if mode not in {"train", "eval"}:
            raise ValueError("mode must be 'train' or 'eval'")
        self.path = Path(data_dir) / f"{split}.pt"
        if not self.path.exists():
            raise FileNotFoundError(f"Missing {self.path}. Run preprocess.py first.")
        self.mode = mode
        data = torch.load(self.path, map_location="cpu", weights_only=False)
        required = {"local_rgb", "ctx_rgb", "ctx_mask", "y"}
        missing = required - set(data)
        if missing:
            raise KeyError(f"Missing keys in {self.path}: {sorted(missing)}")

        n = len(data["y"])
        if max_samples is not None:
            n = min(int(max_samples), n)
        self.local_rgb = data["local_rgb"][:n]
        self.ctx_rgb = data["ctx_rgb"][:n]
        self.ctx_mask = data["ctx_mask"][:n]
        self.y = data["y"][:n].long()
        self.normalize = transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        )

        n0 = int((self.y == 0).sum().item())
        n1 = int((self.y == 1).sum().item())
        print(f"Loaded {self.path} | N={len(self.y)} | non_bleached={n0} | bleached={n1}")

    def __len__(self) -> int:
        return len(self.y)

    def _rgb_tensor(self, image: Image.Image) -> torch.Tensor:
        return self.normalize(TF.to_tensor(image))

    def _apply_train_aug(
        self,
        local_rgb: np.ndarray,
        ctx_rgb: np.ndarray,
        ctx_mask: np.ndarray,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        local_img = Image.fromarray(local_rgb.astype(np.uint8)).convert("RGB")
        ctx_img = Image.fromarray(ctx_rgb.astype(np.uint8)).convert("RGB")
        mask_img = Image.fromarray(ctx_mask.astype(np.uint8)).convert("L")

        if torch.rand(()) < 0.5:
            local_img = TF.hflip(local_img)
            ctx_img = TF.hflip(ctx_img)
            mask_img = TF.hflip(mask_img)
        if torch.rand(()) < 0.5:
            local_img = TF.vflip(local_img)
            ctx_img = TF.vflip(ctx_img)
            mask_img = TF.vflip(mask_img)
        if torch.rand(()) < 0.5:
            angle = int(torch.randint(1, 4, ()).item()) * 90
            local_img = TF.rotate(local_img, angle)
            ctx_img = TF.rotate(ctx_img, angle)
            mask_img = TF.rotate(mask_img, angle)

        if torch.rand(()) < 0.4:
            brightness = float(torch.empty(()).uniform_(0.90, 1.10).item())
            contrast = float(torch.empty(()).uniform_(0.90, 1.10).item())
            local_img = TF.adjust_brightness(local_img, brightness)
            ctx_img = TF.adjust_brightness(ctx_img, brightness)
            local_img = TF.adjust_contrast(local_img, contrast)
            ctx_img = TF.adjust_contrast(ctx_img, contrast)

        prompt = (np.asarray(mask_img) > 0).astype(np.float32)[None, ...]
        return self._rgb_tensor(local_img), self._rgb_tensor(ctx_img), torch.from_numpy(prompt)

    def __getitem__(self, idx: int):
        idx = int(idx)
        local_rgb = self.local_rgb[idx].permute(1, 2, 0).numpy()
        ctx_rgb = self.ctx_rgb[idx].permute(1, 2, 0).numpy()
        ctx_mask = self.ctx_mask[idx].numpy()

        if self.mode == "train":
            local_rgb_t, ctx_rgb_t, prompt = self._apply_train_aug(local_rgb, ctx_rgb, ctx_mask)
        else:
            local_rgb_t = self._rgb_tensor(Image.fromarray(local_rgb.astype(np.uint8)).convert("RGB"))
            ctx_rgb_t = self._rgb_tensor(Image.fromarray(ctx_rgb.astype(np.uint8)).convert("RGB"))
            prompt = torch.from_numpy((ctx_mask > 0).astype(np.float32)[None, ...])

        return {
            "local_rgb": local_rgb_t,
            "ctx_rgb": ctx_rgb_t,
            "prompt": prompt,
            "y": self.y[idx],
        }
