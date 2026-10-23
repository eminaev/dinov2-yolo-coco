import contextlib
import io
from pathlib import Path
from typing import final

import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from analog.detector import Detector
from analog.scenes import Scenes


@final
class Evaluation:
    """
    Evaluation is the COCO box average precision of a detector over a dataset part,
    measured by pycocotools against one ground truth file, identically for the
    analog and for YOLO.
    """

    def __init__(self, detector: Detector, scenes: Scenes, truth: Path, batch: int):
        self.detector = detector
        self.scenes = scenes
        self.truth = truth
        self.batch = batch

    def precision(self) -> list[float]:
        results = [
            {
                "image_id": int(identifier),
                "category_id": int(kind),
                "bbox": [left, top, right - left, bottom - top],
                "score": score,
            }
            for images, _, scales, identifiers in torch.utils.data.DataLoader(
                self.scenes, self.batch, num_workers=8, collate_fn=self.scenes.collated
            )
            for rows, scale, identifier in zip(
                self.detector.detections(images), scales.tolist(), identifiers, strict=True
            )
            for left, top, right, bottom, score, kind in (
                rows.float().cpu() / torch.tensor([scale, scale, scale, scale, 1.0, 1.0])
            ).tolist()
        ]
        if not results:
            raise ValueError(f"Detector found nothing in {len(self.scenes)} scenes of {self.truth}")
        with contextlib.redirect_stdout(io.StringIO()):
            truth = COCO(str(self.truth))
            evaluation = COCOeval(truth, truth.loadRes(results), "bbox")
            evaluation.evaluate()
            evaluation.accumulate()
            evaluation.summarize()
        return [float(evaluation.stats[0]), float(evaluation.stats[1])]
