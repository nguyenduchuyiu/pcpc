# PCPC-attn: SAM-style Mask-Biased Prompted Coral Point Classifier

Research prototype for point-level coral bleaching classification.

**Task**

Given:
- a reef image context crop,
- a queried point,
- a local RGB crop centered at that point,
- a coral-tissue mask prompt crop,

predict:
- `0 = non_bleached living coral`
- `1 = bleached coral`

This is intentionally **not** a dense bleaching segmentation pipeline. Dense labels from Coralscapes are used only to generate point labels and mask prompts.

---

## Why this design

The design borrows the clean abstraction of SAM:

```text
image/context encoder + prompt encoder + lightweight decoder/head
```

but replaces SAM's mask decoder output with a point classification head. The current version uses token-level ViT features and a mask-biased cross-attention decoder, not simple feature concatenation.

Prototype modules:

```text
local_rgb crop 224
  → shared pretrained ViT → local CLS token

context_rgb crop 512→224
  → shared pretrained ViT → context patch tokens [B, N, D]

coral mask prompt 512→224
  → downsample to ViT patch grid → additive attention bias

query = local CLS + learned point token
key/value = context patch tokens
mask-biased cross-attention decoder
  → classifier → bleached / non_bleached
```

---

## Label mapping

From Coralscapes:

```python
ALIVE = [6, 17, 22, 25, 27, 28, 31, 34, 36]
BLEACHED = [4, 16, 19, 33]
DEAD = [3, 20, 23, 32, 37]
```

The coral-tissue prompt mask is:

```python
CORAL_TISSUE = ALIVE + BLEACHED
```

Dead coral is not included in the positive coral-tissue mask for this bleaching task.

---

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Quick smoke test

Use a small subset first:

```bash
python train.py \
  --out_dir runs/smoke \
  --max_train_images 20 \
  --max_val_images 10 \
  --epochs 2 \
  --batch_size 8 \
  --num_workers 0
```

---

## Full prototype training

Generic timm pretrained ViT:

```bash
python train.py \
  --out_dir runs/pcpc_vit \
  --epochs 20 \
  --batch_size 32 \
  --model_name vit_base_patch16_224.augreg2_in21k_ft_in1k
```

With your coral-pretrained ViT checkpoint:

```bash
python train.py \
  --out_dir runs/pcpc_coral_dino \
  --epochs 20 \
  --batch_size 32 \
  --model_name vit_base_patch16_224.augreg2_in21k_ft_in1k \
  --rgb_ckpt /path/to/your/coral_pretrained_vit.pt
```

If your checkpoint's architecture already has a specific timm name, set `--model_name` accordingly.

---

## Evaluation

```bash
python eval.py \
  --ckpt runs/pcpc_coral_dino/best.pt \
  --split validation \
  --samples_per_image_eval 50
```

If the HF dataset exposes `test` without labels, use `validation` for now. If test labels are available locally, point the dataset loader to that version or use `--split test`.

---

## Notes

- Training samples are class-balanced per image where possible: alive points and bleached points.
- Validation/eval samples are natural uniform samples from `ALIVE + BLEACHED` coral tissue.
- Crops are padded with reflect/edge padding, so the queried point always stays at the center.
- If labels are RGB color masks, pass `--label2color_json /path/to/label2color.json`.
- If labels are integer id masks, no label2color file is needed.
