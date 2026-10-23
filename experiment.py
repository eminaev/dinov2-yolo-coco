import sys
import time
from pathlib import Path

import timm

from analog.accuracy import Accuracy
from analog.features import Features
from analog.foundation import Foundation
from analog.imagenette import Imagenette
from analog.network import Network
from analog.pixels import Pixels
from analog.prototypes import Prototypes
from analog.relations import Relations


def main(root: Path, fraction: float, seed: int) -> None:
    train = Imagenette(root, "train", fraction, seed, 224)
    validation = Imagenette(root, "val", 1.0, 1, 224)
    pictures = train.images()
    checks = validation.images()
    print(
        f"Loaded {pictures.shape[0]} training and {checks.shape[0]} validation images", flush=True
    )
    print(
        "| representation | frozen params | classifier | trained params | val accuracy | seconds |"
    )
    print("|---|---|---|---|---|---|")
    for title, representation in (
        ("pixels", Pixels()),
        ("relations", Relations(8, (1.0, 2.0, 4.0), 4)),
        (
            "dinov2-s",
            Foundation(
                timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, img_size=224)
                .eval()
                .cuda(),
                384,
                14,
            ),
        ),
    ):
        features = Features(representation, pictures, "cuda", 64).tensor()
        queries = Features(representation, checks, "cuda", 64).tensor()
        for name, training in (
            ("cnn-3", Network(25, 75, seed, 64)),
            ("prototypes", Prototypes(8, 20, seed)),
        ):
            start = time.time()
            classifier = training.classifier(features, train.labels().cuda())
            print(
                f"| {title} | {representation.size():,} | {name} | {classifier.size():,} "
                f"| {Accuracy(classifier, queries, validation.labels()).value():.3f} "
                f"| {time.time() - start:.0f} |",
                flush=True,
            )


if __name__ == "__main__":
    main(Path(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]))
