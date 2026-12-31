"""Rebuttal experiment suite (Blocks 1-4) for the DINOv2 + ViTDet Ladder + YOLO paper.

Resumable: completed runs are appended to runs/rebuttal_results.jsonl and skipped on re-run.
Usage:
    .venv/bin/python rebuttal.py block1
    .venv/bin/python rebuttal.py block2
    .venv/bin/python rebuttal.py block3
    .venv/bin/python rebuttal.py block4
    .venv/bin/python rebuttal.py all
"""

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import timm
import torch
from torch.utils.flop_counter import FlopCounterMode
from ultralytics import YOLO
from ultralytics.nn.modules.head import Detect
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.nms import non_max_suppression

from analog.evaluation import Evaluation
from analog.foundation import Foundation
from analog.ladder import Ladder
from analog.latency import Latency
from analog.mosaic import Mosaic
from analog.rig import Rig
from analog.rooted import Rooted
from analog.scenes import Scenes
from analog.sight import Sight
from analog.stem import Stem
from analog.thawed import Thawed
from analog.trunk import Trunk
from analog.varied import Varied

RESULTS_PATH = Path("runs/rebuttal_results.jsonl")
MODELS_DIR = Path("runs/models")


def load_done() -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if RESULTS_PATH.exists():
        for line in RESULTS_PATH.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["name"]] = row
    return done


def save_result(record: dict[str, Any]) -> None:
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("a") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"[RESULT] {json.dumps(record, ensure_ascii=False)}", flush=True)


def cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


class SizedUltralytics:
    """Adapter for Ultralytics YOLO supporting explicit imgsz for evaluation and latency."""

    def __init__(self, model: Any, confidence: float, limit: int, imgsz: int):
        self.model = model
        self.confidence = confidence
        self.limit = limit
        self.imgsz = imgsz

    def detections(self, images: torch.Tensor) -> list[torch.Tensor]:
        return [
            result.boxes.data
            for result in self.model.predict(
                images.float() / 255,
                imgsz=self.imgsz,
                conf=self.confidence,
                max_det=self.limit,
                verbose=False,
            )
        ]


class CheckpointedBlocks(torch.nn.Module):
    """Wraps a sequence of transformer blocks with activation checkpointing during training."""

    def __init__(self, blocks: torch.nn.Sequential):
        super().__init__()
        self.blocks = blocks

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = tokens
        for block in self.blocks:
            if self.training and x.requires_grad:
                x = torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        return x


class ConfSight:
    """Sight wrapper allowing configurable NMS confidence threshold for latency comparison."""

    def __init__(self, sight: Sight, conf: float):
        self.sight = sight
        self.conf = conf

    def detections(self, images: torch.Tensor) -> list[torch.Tensor]:
        self.sight.ladder.to(self.sight.device).eval()
        self.sight.head.to(self.sight.device).eval()
        pictures = images.to(self.sight.device).float() / 255
        with torch.no_grad():
            with torch.autocast("cuda", torch.bfloat16, self.sight.device.startswith("cuda")):
                grid = self.sight.representation.grid(pictures)
            return non_max_suppression(
                self.sight.head(self.sight.ladder(grid.float(), pictures))[0],
                self.conf,
                0.7,
                max_det=300,
            )


def sample_images(root: Path, side: int) -> torch.Tensor:
    scenes = Scenes(root, "val", side)
    return scenes.collated([scenes[index] for index in range(min(60, len(scenes)))])[0]


def format_precision(stats: list[float]) -> dict[str, float]:
    return {
        "mAP50": round(stats[1] * 100, 2),
        "mAP50_95": round(stats[0] * 100, 2),
        "AP_S": round(stats[3] * 100, 2),
        "AP_M": round(stats[4] * 100, 2),
        "AP_L": round(stats[5] * 100, 2),
    }


def eval_yolo(name: str, root: Path, weights: Path, side: int, done: dict[str, Any]) -> None:
    if name in done:
        print(f"[SKIP] {name}", flush=True)
        return
    cleanup_cuda()
    print(f"[RUN] {name} ({weights}, side={side})", flush=True)
    model = YOLO(str(weights))
    params = sum(p.numel() for p in model.model.parameters())
    stats = Evaluation(
        SizedUltralytics(model, 0.001, 300, side),
        Scenes(root, "val", side),
        root / "val.json",
        16,
    ).precision()
    samples = sample_images(root, side)
    lat_025 = Latency(SizedUltralytics(model, 0.25, 300, side), samples, 10).milliseconds()
    lat_001 = Latency(SizedUltralytics(model, 0.001, 300, side), samples, 10).milliseconds()
    save_result(
        {
            "name": name,
            "kind": "yolo_eval",
            "weights": str(weights),
            "side": side,
            "frozen_params": 0,
            "trained_params": params,
            **format_precision(stats),
            "latency_conf025_ms": round(lat_025, 2),
            "latency_conf001_ms": round(lat_001, 2),
        }
    )
    del model
    cleanup_cuda()


def profile_dinov2(name: str, side: int, done: dict[str, Any]) -> None:
    if name in done:
        print(f"[SKIP] {name}", flush=True)
        return
    cleanup_cuda()
    print(f"[RUN] {name} (side={side})", flush=True)
    backbone = (
        timm.create_model(
            "vit_small_patch14_dinov2.lvd142m",
            pretrained=True,
            img_size=side,
            dynamic_img_size=True,
        )
        .eval()
        .cuda()
    )
    trunk = Trunk(backbone, 8)
    tower = Thawed(backbone.blocks[8:], backbone.norm, Ladder(384, 128), 14).eval().cuda()
    head = Detect(80, 16, False, (128, 128, 128)).eval().cuda()
    head.stride = torch.tensor([7.0, 14.0, 28.0])
    head.bias_init()
    sight = Sight(trunk, tower, head, "cuda")

    torch.cuda.synchronize()
    weights_mb = torch.cuda.memory_allocated() / (1024**2)

    dummy = torch.randint(0, 256, (1, 3, side, side), dtype=torch.uint8)
    for _ in range(5):
        sight.detections(dummy)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(10):
        sight.detections(dummy)
    torch.cuda.synchronize()
    peak_alloc_mb = torch.cuda.max_memory_allocated() / (1024**2)
    peak_res_mb = torch.cuda.max_memory_reserved() / (1024**2)

    # Exact forward GFLOPs (batch=1) via PyTorch FlopCounterMode
    pictures = dummy.cuda().float() / 255
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        with torch.autocast("cuda", torch.bfloat16, True):
            grid = trunk.grid(pictures)
        _ = head(tower(grid.float(), pictures))
    gflops = fc.get_total_flops() / 1e9

    save_result(
        {
            "name": name,
            "kind": "profile",
            "arch": "dinov2_ladder_thawed",
            "side": side,
            "frozen_params": trunk.size(),
            "trained_params": sight.size(),
            "total_params": trunk.size() + sight.size(),
            "gflops": round(gflops, 2),
            "weights_gpu_mb": round(weights_mb, 1),
            "peak_vram_alloc_mb": round(peak_alloc_mb, 1),
            "peak_vram_reserved_mb": round(peak_res_mb, 1),
        }
    )
    del sight, head, tower, trunk, backbone
    cleanup_cuda()


def profile_yolo(name: str, weights: Path, side: int, done: dict[str, Any]) -> None:
    if name in done:
        print(f"[SKIP] {name}", flush=True)
        return
    cleanup_cuda()
    print(f"[RUN] {name} ({weights}, side={side})", flush=True)
    model = YOLO(str(weights))
    # Trigger predictor initialization & move to GPU
    dummy = torch.randint(0, 256, (1, 3, side, side), dtype=torch.uint8)
    adapter = SizedUltralytics(model, 0.25, 300, side)
    for _ in range(5):
        adapter.detections(dummy)
    torch.cuda.synchronize()
    weights_mb = torch.cuda.memory_allocated() / (1024**2)
    torch.cuda.reset_peak_memory_stats()
    for _ in range(10):
        adapter.detections(dummy)
    torch.cuda.synchronize()
    peak_alloc_mb = torch.cuda.max_memory_allocated() / (1024**2)
    peak_res_mb = torch.cuda.max_memory_reserved() / (1024**2)

    # Exact forward GFLOPs (batch=1) via PyTorch FlopCounterMode
    nn_model = model.model.eval().cuda()
    x = dummy.cuda().float() / 255
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        _ = nn_model(x)
    gflops = fc.get_total_flops() / 1e9
    params = sum(p.numel() for p in nn_model.parameters())

    save_result(
        {
            "name": name,
            "kind": "profile",
            "arch": weights.stem,
            "side": side,
            "total_params": params,
            "gflops": round(gflops, 2),
            "weights_gpu_mb": round(weights_mb, 1),
            "peak_vram_alloc_mb": round(peak_alloc_mb, 1),
            "peak_vram_reserved_mb": round(peak_res_mb, 1),
        }
    )
    del model, nn_model
    cleanup_cuda()


def train_ladder_variant(
    name: str,
    root: Path,
    side: int,
    epochs: int,
    seed: int,
    aug: str,  # "none" | "varied" | "mosaic"
    unfreeze_blocks: int,  # 0, 2, 4, 6, 8, 12
    rooted: bool = False,
    width: int = 128,
    eval_every: int | None = None,
    save_checkpoint: bool = False,
    done: dict[str, Any] | None = None,
) -> None:
    if done is not None and name in done:
        print(f"[SKIP] {name}", flush=True)
        return
    cleanup_cuda()
    print(
        f"[RUN] {name}: root={root} side={side} epochs={epochs} seed={seed} "
        f"aug={aug} unfreeze={unfreeze_blocks} rooted={rooted}",
        flush=True,
    )
    torch.manual_seed(seed)
    backbone = (
        timm.create_model(
            "vit_small_patch14_dinov2.lvd142m",
            pretrained=True,
            img_size=side,
            dynamic_img_size=True,
        )
        .eval()
        .cuda()
    )
    foundation = Foundation(backbone, 384, 14)
    head = Detect(80, 16, False, (width, width, width))
    head.stride = torch.tensor([7.0, 14.0, 28.0])
    head.bias_init()

    base_ladder: Ladder | Rooted = (
        Rooted(Ladder(384, width), Stem(64), 64, width) if rooted else Ladder(384, width)
    )
    if unfreeze_blocks == 0:
        representation: Foundation | Trunk = foundation
        tower: Ladder | Rooted | Thawed = base_ladder
    else:
        frozen_blocks = 12 - unfreeze_blocks
        representation = Trunk(backbone, frozen_blocks)
        blocks_module: torch.nn.Module = backbone.blocks[frozen_blocks:]
        if unfreeze_blocks >= 8:
            blocks_module = CheckpointedBlocks(blocks_module)
        tower = Thawed(blocks_module, backbone.norm, base_ladder, 14)

    base_scenes = Scenes(root, "train", side)
    if aug == "none":
        train_scenes: Scenes | Varied | Mosaic = base_scenes
    elif aug == "varied":
        train_scenes = Varied(base_scenes, 0.5, 1.5)
    elif aug == "mosaic":
        train_scenes = Mosaic(Varied(base_scenes, 0.5, 1.5), 0.5)
    else:
        raise ValueError(f"Unknown aug={aug}")

    device = "cuda"
    tower.to(device).train()
    head.to(device).train()
    criterion = v8DetectionLoss(Rig(head))
    loader = torch.utils.data.DataLoader(
        train_scenes, 16, shuffle=True, num_workers=16, collate_fn=train_scenes.collated
    )
    groups = [*tower.groups(1e-3), {"params": list(head.parameters()), "lr": 1e-3}]
    parameters = [parameter for group in groups for parameter in group["params"]]
    optimizer = torch.optim.AdamW(groups, weight_decay=5e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        [group["lr"] for group in groups],
        total_steps=epochs * len(loader),
        pct_start=0.1,
    )

    val_scenes = Scenes(root, "val", side)
    curve: list[dict[str, Any]] = []
    start = time.time()

    for epoch in range(1, epochs + 1):
        tower.train()
        head.train()
        loss_sum = 0.0
        steps = 0
        for images, boxes, _, _ in loader:
            pictures = images.to(device).float() / 255
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, True):
                grid = representation.grid(pictures)
            optimizer.zero_grad()
            loss = criterion(
                head(tower(grid.float(), pictures)),
                {
                    "batch_idx": torch.cat(
                        [torch.full((len(box),), index) for index, box in enumerate(boxes)]
                    ),
                    "cls": torch.cat([box[:, 0] for box in boxes]),
                    "bboxes": torch.cat(
                        [
                            torch.cat(
                                [(box[:, 1:3] + box[:, 3:5]) / 2, box[:, 3:5] - box[:, 1:3]], 1
                            )
                            for box in boxes
                        ]
                    )
                    / images.shape[-1],
                },
            )[0].sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 10.0)
            optimizer.step()
            schedule.step()
            loss_sum += float(loss.detach())
            steps += 1

        if eval_every is not None and (epoch % eval_every == 0) and epoch < epochs:
            sight_mid = Sight(representation, tower, head, device)
            mid_stats = Evaluation(sight_mid, val_scenes, root / "val.json", 16).precision()
            point = {
                "epoch": epoch,
                "train_loss": round(loss_sum / max(1, steps), 4),
                "lr": round(optimizer.param_groups[-1]["lr"], 7),
                **format_precision(mid_stats),
            }
            curve.append(point)
            print(f"  [CURVE {name}] {point}", flush=True)

    train_seconds = round(time.time() - start, 1)
    sight = Sight(representation, tower, head, device)
    if save_checkpoint:
        sight.save(MODELS_DIR / f"{name}.pt")

    stats = Evaluation(sight, val_scenes, root / "val.json", 16).precision()
    if eval_every is not None:
        curve.append(
            {
                "epoch": epochs,
                "train_loss": round(loss_sum / max(1, steps), 4),
                "lr": round(optimizer.param_groups[-1]["lr"], 7),
                **format_precision(stats),
            }
        )

    samples = sample_images(root, side)
    lat_001 = Latency(sight, samples, 10).milliseconds()
    lat_025 = Latency(ConfSight(sight, 0.25), samples, 10).milliseconds()

    save_result(
        {
            "name": name,
            "kind": "ladder_train",
            "root": str(root),
            "side": side,
            "epochs": epochs,
            "seed": seed,
            "aug": aug,
            "unfreeze_blocks": unfreeze_blocks,
            "rooted": rooted,
            "frozen_params": representation.size(),
            "trained_params": sight.size(),
            "train_seconds": train_seconds,
            **format_precision(stats),
            "latency_conf001_ms": round(lat_001, 2),
            "latency_conf025_ms": round(lat_025, 2),
            "curve": curve,
        }
    )
    del sight, head, tower, representation, backbone, optimizer, schedule, loader
    cleanup_cuda()


def train_yolo_imagenet_896(done: dict[str, Any]) -> None:
    name = "yolo26s_imagenet_896_10pct"
    if name in done:
        print(f"[SKIP] {name}", flush=True)
        return
    cleanup_cuda()
    print(f"[RUN] {name}", flush=True)
    start = time.time()
    model = YOLO("yolo26s.yaml").load("data/weights/yolo26s-cls.pt")
    model.train(
        data="/home/pc/yolo_killer/data/coco/subset.yaml",
        epochs=36,
        imgsz=896,
        batch=32,
        nbs=64,
        seed=1,
        workers=8,
        project="/home/pc/yolo_killer/runs/yolo",
        name="imagenet896",
        exist_ok=True,
        plots=False,
    )
    train_seconds = round(time.time() - start, 1)
    best_pt = Path("runs/yolo/imagenet896/weights/best.pt")
    cleanup_cuda()

    eval_model = YOLO(str(best_pt))
    params = sum(p.numel() for p in eval_model.model.parameters())
    root = Path("data/coco")
    stats = Evaluation(
        SizedUltralytics(eval_model, 0.001, 300, 896),
        Scenes(root, "val", 896),
        root / "val.json",
        16,
    ).precision()
    samples = sample_images(root, 896)
    lat_025 = Latency(SizedUltralytics(eval_model, 0.25, 300, 896), samples, 10).milliseconds()
    lat_001 = Latency(SizedUltralytics(eval_model, 0.001, 300, 896), samples, 10).milliseconds()
    save_result(
        {
            "name": name,
            "kind": "yolo_train",
            "weights": str(best_pt),
            "side": 896,
            "epochs": 36,
            "seed": 1,
            "frozen_params": 0,
            "trained_params": params,
            "train_seconds": train_seconds,
            **format_precision(stats),
            "latency_conf025_ms": round(lat_025, 2),
            "latency_conf001_ms": round(lat_001, 2),
        }
    )
    del model, eval_model
    cleanup_cuda()


def run_block1(done: dict[str, Any]) -> None:
    print("=== BLOCK 1: Fast evaluations & profiling ===", flush=True)
    coco = Path("data/coco")
    eval_yolo("eval_yolo26s_official_640", coco, Path("data/weights/yolo26s.pt"), 640, done)
    eval_yolo("eval_yolo26n_official_640", coco, Path("data/weights/yolo26n.pt"), 640, done)
    eval_yolo(
        "eval_yolo26s_scratch_640",
        coco,
        Path("runs/yolo/scratch/weights/yolo26s-scratch.pt"),
        640,
        done,
    )
    eval_yolo("eval_yolo26s_official_896", coco, Path("data/weights/yolo26s.pt"), 896, done)
    profile_dinov2("profile_dinov2_896", 896, done)
    profile_dinov2("profile_dinov2_672", 672, done)
    profile_yolo("profile_yolo26s_640", Path("data/weights/yolo26s.pt"), 640, done)
    profile_yolo("profile_yolo26s_896", Path("data/weights/yolo26s.pt"), 896, done)
    profile_yolo("profile_yolo26n_640", Path("data/weights/yolo26n.pt"), 640, done)


def run_block2(done: dict[str, Any]) -> None:
    print("=== BLOCK 2: Matched-resolution comparison (10% COCO, 36 ep) ===", flush=True)
    train_ladder_variant(
        name="ladder_thawed_672_10pct_s1",
        root=Path("data/coco"),
        side=672,
        epochs=36,
        seed=1,
        aug="mosaic",
        unfreeze_blocks=4,
        eval_every=6,
        save_checkpoint=True,
        done=done,
    )
    train_yolo_imagenet_896(done)


def run_block3(done: dict[str, Any]) -> None:
    print("=== BLOCK 3: LOO ablation (10% COCO) + Unfreeze depth sweep (coco-small) ===", flush=True)
    coco = Path("data/coco")
    small = Path("data/coco-small")
    train_ladder_variant(
        name="loo_no_mosaic_10pct_s1",
        root=coco,
        side=896,
        epochs=36,
        seed=1,
        aug="varied",
        unfreeze_blocks=4,
        done=done,
    )
    train_ladder_variant(
        name="loo_no_aug_10pct_s1",
        root=coco,
        side=896,
        epochs=36,
        seed=1,
        aug="none",
        unfreeze_blocks=4,
        done=done,
    )
    for k in (2, 6, 8, 12):
        train_ladder_variant(
            name=f"small_unfreeze_{k}_s1",
            root=small,
            side=896,
            epochs=12,
            seed=1,
            aug="mosaic",
            unfreeze_blocks=k,
            done=done,
        )


def run_block4(done: dict[str, Any]) -> None:
    print("=== BLOCK 4: Multi-seed SD (n=3) + Convergence curves ===", flush=True)
    coco = Path("data/coco")
    small = Path("data/coco-small")
    for seed in (2, 3):
        train_ladder_variant(
            name=f"ladder_thawed_896_10pct_s{seed}",
            root=coco,
            side=896,
            epochs=36,
            seed=seed,
            aug="mosaic",
            unfreeze_blocks=4,
            eval_every=6,
            save_checkpoint=(seed == 2),
            done=done,
        )
    # Seed 3 for all 5 rows of Table 2 (coco-small, 12 ep)
    train_ladder_variant(
        name="small_ladder_s3",
        root=small,
        side=896,
        epochs=12,
        seed=3,
        aug="none",
        unfreeze_blocks=0,
        done=done,
    )
    train_ladder_variant(
        name="small_ladder_varied_s3",
        root=small,
        side=896,
        epochs=12,
        seed=3,
        aug="varied",
        unfreeze_blocks=0,
        done=done,
    )
    train_ladder_variant(
        name="small_ladder_rooted_s3",
        root=small,
        side=896,
        epochs=12,
        seed=3,
        aug="varied",
        unfreeze_blocks=0,
        rooted=True,
        done=done,
    )
    train_ladder_variant(
        name="small_ladder_mosaic_s3",
        root=small,
        side=896,
        epochs=12,
        seed=3,
        aug="mosaic",
        unfreeze_blocks=0,
        done=done,
    )
    train_ladder_variant(
        name="small_ladder_thawed_s3",
        root=small,
        side=896,
        epochs=12,
        seed=3,
        aug="mosaic",
        unfreeze_blocks=4,
        done=done,
    )


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    done = load_done()
    if mode in ("block1", "all"):
        run_block1(done)
        done = load_done()
    if mode in ("block2", "all"):
        run_block2(done)
        done = load_done()
    if mode in ("block3", "all"):
        run_block3(done)
        done = load_done()
    if mode in ("block4", "all"):
        run_block4(done)
    print(f"=== FINISHED mode={mode} ===", flush=True)


if __name__ == "__main__":
    main()
