# PCPC Coral Bleaching

Research prototype for point-level coral bleaching classification on Coralscapes.

Given a queried coral point, the model uses:
- local RGB crop around the point,
- larger context RGB crop,
- coral-tissue mask prompt,

and predicts:
- `0`: non-bleached living coral
- `1`: bleached coral

This is not dense segmentation. Dense labels are only used to sample points and build the coral mask prompt.

## Setup

Use the conda environment named `venv`.

```bash
conda run -n venv pip install -r requirements.txt
```

## Train

Smoke test:

```bash
conda run -n venv python train.py \
  --out_dir runs/smoke \
  --max_train_images 20 \
  --max_val_images 10 \
  --epochs 2 \
  --batch_size 8 \
  --num_workers 0
```

Normal run:

```bash
conda run -n venv python train.py \
  --out_dir runs/pcpc_vit \
  --epochs 20 \
  --batch_size 32
```

With a coral-pretrained RGB checkpoint:

```bash
conda run -n venv python train.py \
  --out_dir runs/pcpc_coral \
  --rgb_ckpt /path/to/checkpoint.pt \
  --epochs 20 \
  --batch_size 32
```

## Evaluate

```bash
conda run -n venv python eval.py \
  --ckpt runs/pcpc_vit/best.pt \
  --split validation
```

## Notes

- Training augmentation is online in `pcpc/data.py`.
- `preprocess.py` is deterministic crop/resize/export only.
- If labels are RGB masks, pass `--label2color_json /path/to/label2color.json`.
- If labels are integer id masks, no label color file is needed.
