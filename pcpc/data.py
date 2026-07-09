from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF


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
        required = {"local_rgb", "ctx_rgb", "ctx_prompt", "y"}
        missing = required - set(data)
        if missing:
            raise KeyError(f"Missing keys in {self.path}: {sorted(missing)}")

        n = len(data["y"])
        if max_samples is not None:
            n = min(int(max_samples), n)
        self.local_rgb = data["local_rgb"][:n]
        self.ctx_rgb = data["ctx_rgb"][:n]
        self.ctx_prompt = data["ctx_prompt"][:n]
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
        ctx_prompt: np.ndarray,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        local_img = Image.fromarray(local_rgb.astype(np.uint8)).convert("RGB")
        ctx_img = Image.fromarray(ctx_rgb.astype(np.uint8)).convert("RGB")
        prompt_img = Image.fromarray(ctx_prompt.astype(np.uint8)).convert("L")

        if torch.rand(()) < 0.5:
            local_img = TF.hflip(local_img)
            ctx_img = TF.hflip(ctx_img)
            prompt_img = TF.hflip(prompt_img)
        if torch.rand(()) < 0.5:
            local_img = TF.vflip(local_img)
            ctx_img = TF.vflip(ctx_img)
            prompt_img = TF.vflip(prompt_img)
        if torch.rand(()) < 0.5:
            angle = int(torch.randint(1, 4, ()).item()) * 90
            local_img = TF.rotate(local_img, angle)
            ctx_img = TF.rotate(ctx_img, angle)
            prompt_img = TF.rotate(prompt_img, angle)

        if torch.rand(()) < 0.4:
            brightness = float(torch.empty(()).uniform_(0.90, 1.10).item())
            contrast = float(torch.empty(()).uniform_(0.90, 1.10).item())
            local_img = TF.adjust_brightness(local_img, brightness)
            ctx_img = TF.adjust_brightness(ctx_img, brightness)
            local_img = TF.adjust_contrast(local_img, contrast)
            ctx_img = TF.adjust_contrast(ctx_img, contrast)

        prompt = (np.asarray(prompt_img) > 0).astype(np.float32)[None, ...]
        return self._rgb_tensor(local_img), self._rgb_tensor(ctx_img), torch.from_numpy(prompt)

    def __getitem__(self, idx: int):
        idx = int(idx)
        local_rgb = self.local_rgb[idx].permute(1, 2, 0).numpy()
        ctx_rgb = self.ctx_rgb[idx].permute(1, 2, 0).numpy()
        ctx_prompt = self.ctx_prompt[idx].numpy()

        if self.mode == "train":
            local_rgb_t, ctx_rgb_t, prompt = self._apply_train_aug(local_rgb, ctx_rgb, ctx_prompt)
        else:
            local_rgb_t = self._rgb_tensor(Image.fromarray(local_rgb.astype(np.uint8)).convert("RGB"))
            ctx_rgb_t = self._rgb_tensor(Image.fromarray(ctx_rgb.astype(np.uint8)).convert("RGB"))
            prompt = torch.from_numpy((ctx_prompt > 0).astype(np.float32)[None, ...])

        return {
            "local_rgb": local_rgb_t,
            "ctx_rgb": ctx_rgb_t,
            "prompt": prompt,
            "y": self.y[idx],
        }
