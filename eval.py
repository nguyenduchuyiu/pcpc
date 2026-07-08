from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from pcpc.data import CoralscapesPointDataset
from pcpc.model import PromptedCoralPointClassifier
from train import compute_binary_metrics


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--hf_name", default="EPFL-ECEO/coralscapes")
    ap.add_argument("--cache_dir", default=None)
    ap.add_argument("--label2color_json", default=None)
    ap.add_argument("--max_images", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--samples_per_image_eval", type=int, default=50)
    ap.add_argument("--balanced_eval", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    train_args = ckpt["args"]

    ds = CoralscapesPointDataset(
        split=args.split,
        hf_name=args.hf_name,
        cache_dir=args.cache_dir,
        label2color_json=args.label2color_json,
        input_size=train_args["input_size"],
        local_crop=train_args["local_crop"],
        context_crop=train_args["context_crop"],
        mode="eval",
        samples_per_image_eval=args.samples_per_image_eval,
        balanced_eval=args.balanced_eval,
        min_distance=train_args["min_distance"],
        seed=args.seed,
        max_images=args.max_images,
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = PromptedCoralPointClassifier(
        model_name=train_args["model_name"],
        pretrained=False,
        rgb_ckpt=None,
        num_classes=2,
    )
    model = nn.DataParallel(model).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    logits_all, y_all = [], []
    for batch in loader:
        local_rgb = batch["local_rgb"].to(device, non_blocking=True)
        ctx_rgb = batch["ctx_rgb"].to(device, non_blocking=True)
        prompt = batch["prompt"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        logits = model(local_rgb, ctx_rgb, prompt)
        logits_all.append(logits.cpu())
        y_all.append(y.cpu())

    logits = torch.cat(logits_all)
    y = torch.cat(y_all)
    m = compute_binary_metrics(logits, y)
    print(
        f"Split={args.split} | N={len(ds)} | Acc={m['acc']:.4f} | "
        f"Bleached F1={m['f1']:.4f} Prec={m['precision']:.4f} Rec={m['recall']:.4f} | "
        f"TP={m['tp']} FP={m['fp']} FN={m['fn']} TN={m['tn']}"
    )


if __name__ == "__main__":
    main()
