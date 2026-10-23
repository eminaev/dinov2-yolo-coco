from typing import Any, final

import torch


@final
class Ultralytics:
    """
    Ultralytics adapts a YOLO model to the detector protocol so that it receives
    the same letterboxed images and is measured exactly like the analog.
    """

    def __init__(self, model: Any, confidence: float, limit: int):
        self.model = model
        self.confidence = confidence
        self.limit = limit

    def detections(self, images: torch.Tensor) -> list[torch.Tensor]:
        return [
            result.boxes.data
            for result in self.model.predict(
                images.float() / 255, conf=self.confidence, max_det=self.limit, verbose=False
            )
        ]
