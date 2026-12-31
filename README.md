# DINOv2 + Simple Feature Pyramid + YOLO Head on COCO

Source code, unit tests, and full measurement protocols for the paper:

> **Object detector based on the self-supervised vision transformer DINOv2 with a simple feature pyramid: a comparison with YOLO26 on COCO**  
> I.V. Spektor, E.Yu. Minaev — Samara University

## Architecture

- **Backbone:** `vit_small_patch14_dinov2.lvd142m` (`timm`, 12 ViT blocks, 384-dim tokens). First 8 blocks frozen (`analog/trunk.py`), last 4 blocks + final LayerNorm fine-tuned at `lr / 10` (`analog/thawed.py`).
- **Simple Feature Pyramid (ViTDet-style):** `analog/ladder.py` + `analog/rung.py` — `ConvTranspose2d` (stride 7), `Identity` (stride 14), and `MaxPool2d` (stride 28), each projected via `1×1` and `3×3` conv + BN + SiLU to width 128.
- **Detection Head & Loss:** Ultralytics `Detect(80, 16, False, (128, 128, 128))` wrapped via `analog/rig.py` with `v8DetectionLoss` (TAL assignment, CIoU + DFL + BCE; $\lambda_{\mathrm{box}}=7.5, \lambda_{\mathrm{dfl}}=1.5, \lambda_{\mathrm{cls}}=0.5$).
- **Training & Augmentations:** `analog/drill.py` (`AdamW`, `lr=1e-3` head/pyramid, `1e-4` unfrozen blocks, `weight_decay=5e-4`, `OneCycleLR` with 10% warmup, `batch=16`, grad clip 10.0), `analog/varied.py` (scale `[0.5, 1.5]` + horizontal flip), `analog/mosaic.py` (4-image mosaic, `p=0.5`).
- **Unified Evaluation & Latency:** `analog/evaluation.py` (`pycocotools`, `conf=0.001`, `max_det=300`, `iscrowd=0`), `analog/latency.py` (median over 60 images after 10 warmup passes, `batch=1`, `torch.cuda.synchronize()`).

## Main Results (NVIDIA GeForce RTX 4090, PyTorch 2.5.1, CUDA 12.1)

### 10% COCO `train2017` (11,728 train / 4,952 val)

| Model | Input | Epochs | mAP50 | mAP50-95 | AP_S | AP_M | AP_L | Trainable | Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pyramid + YOLO head (DINOv2 frozen) | 896 | 12 | 39.6 | 18.5 | 9.3 | 20.2 | 26.3 | 1.7M | 7.7 ms |
| + augmentations | 896 | 36 | 43.8 | 22.1 | 11.4 | 24.4 | 30.4 | 1.7M | 9.2 ms |
| + mosaic | 896 | 36 | 44.4 | 22.5 | 12.1 | 25.3 | 30.5 | 1.7M | 7.7 ms |
| + unfreeze 4 blocks (`seed=1`) | 896 | 36 | 56.0 | 36.0 | 18.5 | 38.0 | 51.6 | 8.8M | 8.6 ms |
| **Same, 3 seeds (mean ± SD)** | **896** | **36** | **55.7 ± 0.3** | **35.7 ± 0.3** | **17.7** | **37.6** | **51.7** | **8.8M** | **8.3 ms** |
| **+ unfreeze 4 blocks (matched input)** | **672** | **36** | **54.7** | **35.2** | **16.0** | **37.6** | **51.8** | **8.8M** | **5.1 ms** |
| YOLO26s from scratch | 640 | 100 | 36.5 | 24.2 | 10.4 | 25.4 | 33.3 | 10.0M | 4.2 ms |
| YOLO26s ImageNet backbone | 640 | 36 | 34.9 | 20.9 | 7.8 | 21.7 | 31.1 | 10.0M | 4.1 ms |
| YOLO26s ImageNet backbone | 896 | 36 | 36.7 | 22.0 | 9.2 | 23.9 | 29.8 | 10.0M | 4.7 ms |

### Full COCO `train2017` (117,266 train / 4,952 val) & Engineering Metrics (`batch=1`)

| Model | Input | mAP50 | mAP50-95 | AP_S | AP_M | AP_L | Params (Trainable) | GFLOPs | Peak VRAM | Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **DINOv2 + Pyramid + YOLO (36 ep)** | **896** | **66.8** | **47.2** | **27.3** | **51.4** | **64.5** | **24.8M (8.8M)** | **505.4** | **212.5 MB** | **8.1 ms** |
| YOLO26s (official weights) | 640 | 63.2 | 47.0 | 28.8 | 51.2 | 63.4 | 10.0M (10.0M) | 22.8 | 115.5 MB | 4.2 ms |
| YOLO26s (official, eval at 896) | 896 | 64.6 | 46.0 | 33.5 | 52.3 | 56.3 | 10.0M (10.0M) | 45.1 | 151.1 MB | 5.4 ms |
| YOLO26n (official weights) | 640 | 55.0 | 39.5 | 19.3 | 43.2 | 57.2 | 2.6M (2.6M) | 6.1 | 65.1 MB | 4.3 ms |

## Reproduction

### Environment
Tested with Python 3.11, PyTorch 2.5.1 (CUDA 12.1), `timm`, `ultralytics 8.4.175`, `pycocotools`, `pyarrow`, and `Pillow`.

### Run Unit Tests
```bash
pytest
```

### Prepare COCO Subsets
Unpack COCO parquet shards into YOLO layout + `val.json` (`iscrowd=0`):
```bash
python unpack_coco.py data/coco train <train_shards.parquet...>
python unpack_coco.py data/coco val <val_shards.parquet...>
```

### Train & Evaluate Main Variants (`coco.py`)
```bash
# Incremental ablation on 10% COCO (seed=1)
python coco.py data/coco ladder 12 128 1
python coco.py data/coco ladder-varied 36 128 1
python coco.py data/coco ladder-mosaic 36 128 1
python coco.py data/coco ladder-thawed 36 128 1

# Full COCO train2017 (36 epochs)
python coco.py data/coco-full ladder-thawed 36 128 1

# Evaluate official or trained YOLO26 weights in the same protocol
python coco.py data/coco yolo data/weights/yolo26s.pt
```

### Reproduce Additional Analysis (`rebuttal.py`)
Resumable runner (logs to `runs/rebuttal_results.jsonl`) covering:
- `block1`: full `AP_S/AP_M/AP_L` evaluation of YOLO26 weights, GFLOPs, and peak inference VRAM profiling
- `block2`: matched-resolution comparison (`DINOv2 @ 672×672` and `YOLO26s-ImageNet @ 896×896` on 10% COCO)
- `block3`: Leave-One-Out ablation on 10% COCO and unfrozen block depth sweep (`2, 6, 8, 12` blocks) on `coco-small`
- `block4`: multi-seed runs (`seed=2, 3`) with convergence curves every 6 epochs on 10% COCO + 3rd seed for `coco-small`

```bash
python rebuttal.py all   # or block1 / block2 / block3 / block4
```

## Saved Measurement Protocols (`protocols/`)

All raw logs and CSV/JSONL protocols backing the paper's tables and figures are stored in [`protocols/`](protocols/):
- `rebuttal_results.jsonl` — structured metrics, curves, GFLOPs, VRAM, and latencies for all rebuttal blocks
- `ladder*.log`, `small-*.log`, `coco.md` — training & evaluation outputs for 10% COCO, full COCO, and `coco-small`
- `yolo-*-results.csv`, `yolo-imagenet-args.yaml` — Ultralytics per-epoch training/validation curves and configuration
