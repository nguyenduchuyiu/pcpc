from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from pcpc.data import CoralscapesPointDataset
from pcpc.model import PromptedCoralPointClassifier
from pcpc.utils import seed_everything


def compute_binary_metrics(logits: torch.Tensor, y: torch.Tensor):
    pred = logits.argmax(dim=1)
    y = y.view(-1)
    acc = (pred == y).float().mean().item()

    tp = ((pred == 1) & (y == 1)).sum().item()
    fp = ((pred == 1) & (y == 0)).sum().item()
    fn = ((pred == 0) & (y == 1)).sum().item()
    tn = ((pred == 0) & (y == 0)).sum().item()

    prec = tp / (tp + fp + 1e-12)
    rec = tp / (tp + fn + 1e-12)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    return {"acc": acc, "precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train(train)
    total_loss = 0.0
    all_logits = []
    all_y = []

    pbar = tqdm(loader, leave=False, desc="train" if train else "eval")
    for batch in pbar:
        local_rgb = batch["local_rgb"].to(device, non_blocking=True)
        ctx_rgb = batch["ctx_rgb"].to(device, non_blocking=True)
        prompt = batch["prompt"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)

        with torch.set_grad_enabled(train):
            logits = model(local_rgb, ctx_rgb, prompt)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * y.size(0)
        all_logits.append(logits.detach().cpu())
        all_y.append(y.detach().cpu())

    all_logits = torch.cat(all_logits)
    all_y = torch.cat(all_y)
    metrics = compute_binary_metrics(all_logits, all_y)
    metrics["loss"] = total_loss / max(len(loader.dataset), 1)
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="runs/pcpc_lite")
    ap.add_argument("--hf_name", default="EPFL-ECEO/coralscapes")
    ap.add_argument("--cache_dir", default=None)
    ap.add_argument("--label2color_json", default=None)
    ap.add_argument("--train_split", default="train")
    ap.add_argument("--val_split", default="validation")
    ap.add_argument("--max_train_images", type=int, default=None)
    ap.add_argument("--max_val_images", type=int, default=None)

    ap.add_argument("--model_name", default="vit_base_patch16_224.augreg2_in21k_ft_in1k")
    ap.add_argument("--rgb_ckpt", default=None, help="Optional coral-pretrained ViT checkpoint")
    ap.add_argument("--no_timm_pretrained", action="store_true")
    ap.add_argument("--freeze_rgb_encoder", action="store_true")

    ap.add_argument("--input_size", type=int, default=224)
    ap.add_argument("--local_crop", type=int, default=224)
    ap.add_argument("--context_crop", type=int, default=512)
    ap.add_argument("--samples_per_class_per_image", type=int, default=8)
    ap.add_argument("--samples_per_image_eval", type=int, default=50)
    ap.add_argument("--balanced_eval", action="store_true")
    ap.add_argument("--min_distance", type=int, default=32)

    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--weight_decay", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--freeze_vit_epochs", type=int, default=5)
    ap.add_argument("--new_module_lr", type=float, default=1e-4)
    ap.add_argument("--head_lr", type=float, default=1e-4)
    ap.add_argument("--vit_lr", type=float, default=1e-5)
    ap.add_argument("--bleached_loss_weight", type=float, default=1.0)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    seed_everything(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = CoralscapesPointDataset(
        split=args.train_split,
        hf_name=args.hf_name,
        cache_dir=args.cache_dir,
        label2color_json=args.label2color_json,
        input_size=args.input_size,
        local_crop=args.local_crop,
        context_crop=args.context_crop,
        mode="train",
        samples_per_class_per_image=args.samples_per_class_per_image,
        samples_per_image_eval=args.samples_per_image_eval,
        balanced_eval=False,
        min_distance=args.min_distance,
        seed=args.seed,
        max_images=args.max_train_images,
    )
    val_ds = CoralscapesPointDataset(
        split=args.val_split,
        hf_name=args.hf_name,
        cache_dir=args.cache_dir,
        label2color_json=args.label2color_json,
        input_size=args.input_size,
        local_crop=args.local_crop,
        context_crop=args.context_crop,
        mode="eval",
        samples_per_class_per_image=args.samples_per_class_per_image,
        samples_per_image_eval=args.samples_per_image_eval,
        balanced_eval=args.balanced_eval,
        min_distance=args.min_distance,
        seed=args.seed,
        max_images=args.max_val_images,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = PromptedCoralPointClassifier(
        model_name=args.model_name,
        pretrained=not args.no_timm_pretrained,
        rgb_ckpt=args.rgb_ckpt,
        freeze_rgb_encoder=args.freeze_rgb_encoder,
        num_classes=2,
        dropout=args.dropout,
    )
    model = nn.DataParallel(model).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor([1.0, args.bleached_loss_weight], device=device)
    )

    # Separate parameters into ViT, new modules, and classifier head
    raw_model = model.module if isinstance(model, nn.DataParallel) else model
    vit_params = list(raw_model.rgb_encoder.parameters())
    vit_param_ids = set(id(p) for p in vit_params)
    head_params = list(raw_model.classifier.parameters())
    head_param_ids = set(id(p) for p in head_params)
    new_module_params = [p for p in raw_model.parameters() if id(p) not in vit_param_ids and id(p) not in head_param_ids]

    param_groups = [
        {'params': new_module_params, 'lr': args.new_module_lr, 'weight_decay': args.weight_decay},
        {'params': head_params, 'lr': args.head_lr, 'weight_decay': args.weight_decay},
        {'params': vit_params, 'lr': args.vit_lr, 'weight_decay': args.weight_decay}
    ]
    optimizer = torch.optim.AdamW(param_groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_f1 = -1.0
    for epoch in range(1, args.epochs + 1):
        # Dynamic freezing/unfreezing of ViT
        raw_model = model.module if isinstance(model, nn.DataParallel) else model
        if epoch <= args.freeze_vit_epochs:
            raw_model.rgb_encoder.requires_grad_(False)
        else:
            raw_model.rgb_encoder.requires_grad_(True)

        tr = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        scheduler.step()
        va = run_epoch(model, val_loader, criterion, optimizer, device, train=False)

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"Train Loss {tr['loss']:.4f} Acc {tr['acc']:.4f} F1 {tr['f1']:.4f} | "
            f"Val Loss {va['loss']:.4f} Acc {va['acc']:.4f} "
            f"Bleached F1 {va['f1']:.4f} "
            f"Prec {va['precision']:.4f} Rec {va['recall']:.4f} "
            f"TP {va['tp']} FP {va['fp']} FN {va['fn']} TN {va['tn']}"
        )

        ckpt = {
            "model": model.state_dict(),
            "args": vars(args),
            "epoch": epoch,
            "val_metrics": va,
        }
        torch.save(ckpt, out_dir / "last.pt")
        if va["f1"] > best_f1:
            best_f1 = va["f1"]
            torch.save(ckpt, out_dir / "best.pt")
            print(f"Saved best.pt with bleached F1={best_f1:.4f}")


if __name__ == "__main__":
    main()
