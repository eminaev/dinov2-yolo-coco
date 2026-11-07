import sys
import time
from pathlib import Path

import timm
import torch
from ultralytics import YOLO
from ultralytics.nn.modules.head import Detect

from analog.coordinator import Coordinator
from analog.core import Core
from analog.decoded import Decoded
from analog.detection import Detection
from analog.drill import Drill
from analog.evaluation import Evaluation
from analog.foundation import Foundation
from analog.fractal import Fractal
from analog.heads import Heads
from analog.ladder import Ladder
from analog.latency import Latency
from analog.mosaic import Mosaic
from analog.oracle import Oracle
from analog.prototypes import Prototypes
from analog.pyramid import Pyramid
from analog.relations import Relations
from analog.representation import Representation
from analog.scales import Scales
from analog.rooted import Rooted
from analog.scenes import Scenes
from analog.sight import Sight
from analog.thawed import Thawed
from analog.snapshot import Snapshot
from analog.stem import Stem
from analog.trunk import Trunk
from analog.stage import Stage
from analog.strata import Strata
from analog.tuition import Tuition
from analog.ultralytics import Ultralytics
from analog.varied import Varied


def analog(root: Path, kind: str, epochs: int, width: int, count: int) -> None:
    torch.manual_seed(1)
    side, pyramid, levels, apart = pyramids(kind)
    start = time.time()
    detector = Detection(
        epochs,
        torch.nn.ModuleList(
            [Heads(pyramid.depth(), width) for _ in range(levels)]
            if apart
            else [Heads(pyramid.depth(), width)] * levels
        ),
        Prototypes(count, 20, 1),
        "cuda",
    ).detector(pyramid, Scenes(root, "train", side), 16)
    print(f"Trained {kind} analog in {time.time() - start:.0f} seconds", flush=True)
    detector.save(Path("runs/models") / f"{kind}-{epochs}-{width}-{count}.pt")
    measure(
        root,
        f"analog-{kind} ({epochs} epochs, width {width}, {count} prototypes)",
        side,
        pyramid,
        detector,
    )


def cascade(root: Path, kind: str, epochs: int, width: int, count: int) -> None:
    torch.manual_seed(1)
    side, pyramid, levels, _ = pyramids({"v3": "pair-apart", "v3-fractal": "fractal-pair"}[kind])
    start = time.time()
    core = Tuition(
        epochs,
        torch.nn.ModuleList([Stage(pyramid.depth(), width, 2) for _ in range(levels)]),
        Prototypes(count, 20, 1),
        "cuda",
    ).detector(pyramid, Scenes(root, "train", side), 16)
    print(f"Trained {kind} analog in {time.time() - start:.0f} seconds", flush=True)
    core.save(Path("runs/models") / f"{kind}-{epochs}-{width}-{count}.pt")
    oracle = Oracle(core, Scenes(root, "val", side), 16).accuracy()
    print(f"Oracle classification accuracy {oracle * 100:.1f}%", flush=True)
    measure(
        root,
        f"analog-{kind} ({epochs} epochs, width {width}, {count} prototypes)",
        side,
        pyramid,
        core,
    )


def ladder(root: Path, kind: str, epochs: int, width: int, seed: int) -> None:
    torch.manual_seed(seed)
    backbone = (
        timm.create_model(
            "vit_small_patch14_dinov2.lvd142m", pretrained=True, img_size=896, dynamic_img_size=True
        )
        .eval()
        .cuda()
    )
    foundation = Foundation(backbone, 384, 14)
    head = Detect(80, 16, False, (width, width, width))
    head.stride = torch.tensor([7.0, 14.0, 28.0])
    head.bias_init()
    start = time.time()
    representation, tower, scenes = {
        "ladder": (foundation, Ladder(foundation.depth(), width), Scenes(root, "train", 896)),
        "ladder-varied": (
            foundation,
            Ladder(foundation.depth(), width),
            Varied(Scenes(root, "train", 896), 0.5, 1.5),
        ),
        "ladder-mosaic": (
            foundation,
            Ladder(foundation.depth(), width),
            Mosaic(Varied(Scenes(root, "train", 896), 0.5, 1.5), 0.5),
        ),
        "ladder-rooted": (
            foundation,
            Rooted(Ladder(foundation.depth(), width), Stem(64), 64, width),
            Varied(Scenes(root, "train", 896), 0.5, 1.5),
        ),
        "ladder-thawed": (
            Trunk(backbone, 8),
            Thawed(backbone.blocks[8:], backbone.norm, Ladder(foundation.depth(), width), 14),
            Mosaic(Varied(Scenes(root, "train", 896), 0.5, 1.5), 0.5),
        ),
    }[kind]
    sight = Drill(epochs, tower, head, "cuda").detector(representation, scenes, 16)
    print(f"Trained {kind} in {time.time() - start:.0f} seconds", flush=True)
    sight.save(Path("runs/models") / f"{kind}-{epochs}-{width}-{seed}.pt")
    measure(
        root, f"{kind} ({epochs} epochs, width {width}, seed {seed})", 896, representation, sight
    )


def restored(root: Path, kind: str, snapshot: Path) -> None:
    side, pyramid, _, _ = pyramids(kind)
    measure(
        root,
        f"analog-{kind} ({snapshot.stem})",
        side,
        pyramid,
        Snapshot(snapshot, "cuda").coordinator(pyramid),
    )


def pyramids(kind: str) -> tuple[int, Pyramid, int, bool]:
    foundation = Foundation(
        timm.create_model(
            "vit_small_patch14_dinov2.lvd142m", pretrained=True, img_size=896, dynamic_img_size=True
        )
        .eval()
        .cuda(),
        384,
        14,
    )
    return {
        "dinov2": (896, Strata(foundation, (1,)), 1, False),
        "strata": (896, Strata(foundation, (1, 2, 4)), 3, False),
        "strata-apart": (896, Strata(foundation, (1, 2, 4)), 3, True),
        "scales": (896, Scales(foundation, (448, 896, 1344)), 3, False),
        "scales-apart": (896, Scales(foundation, (448, 896, 1344)), 3, True),
        "pair-apart": (896, Scales(foundation, (448, 896)), 2, True),
        "fractal-pair": (
            896,
            Decoded(Scales(foundation, (448, 896)), Fractal(8, 4, 16, 6 * 10**7)),
            2,
            True,
        ),
        "relations": (640, Strata(Relations(8, (1.0, 2.0, 4.0), 4), (1,)), 1, False),
    }[kind]


def measure(
    root: Path,
    title: str,
    side: int,
    pyramid: Pyramid | Representation | Trunk,
    detector: Coordinator | Core | Sight,
) -> None:
    report(
        title,
        pyramid.size(),
        detector.size(),
        Evaluation(detector, Scenes(root, "val", side), root / "val.json", 16).precision(),
        Latency(detector, sample(root, side), 10).milliseconds(),
    )


def yolo(root: Path, weights: Path) -> None:
    model = YOLO(str(weights))
    detector = Ultralytics(model, 0.001, 300)
    report(
        weights.stem,
        0,
        sum(parameter.numel() for parameter in model.model.parameters()),
        Evaluation(detector, Scenes(root, "val", 640), root / "val.json", 16).precision(),
        Latency(Ultralytics(model, 0.25, 300), sample(root, 640), 10).milliseconds(),
    )


def sample(root: Path, side: int) -> torch.Tensor:
    scenes = Scenes(root, "val", side)
    return scenes.collated([scenes[index] for index in range(min(60, len(scenes)))])[0]


def report(title: str, frozen: int, trained: int, precision: list[float], latency: float) -> None:
    print(
        f"| {title} | {frozen:,} | {trained:,} | {precision[1] * 100:.1f} "
        f"| {precision[0] * 100:.1f} | {precision[3] * 100:.1f} | {precision[4] * 100:.1f} "
        f"| {precision[5] * 100:.1f} | {latency:.1f} |",
        flush=True,
    )


if __name__ == "__main__":
    if sys.argv[2].startswith("v3"):
        cascade(Path(sys.argv[1]), sys.argv[2], *[int(value) for value in sys.argv[3:6]])
    elif sys.argv[2].startswith("ladder"):
        ladder(Path(sys.argv[1]), sys.argv[2], *[int(value) for value in sys.argv[3:6]])
    elif sys.argv[2] == "yolo":
        yolo(Path(sys.argv[1]), Path(sys.argv[3]))
    elif len(sys.argv) == 4:
        restored(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
    else:
        analog(Path(sys.argv[1]), sys.argv[2], *[int(value) for value in sys.argv[3:6]])
