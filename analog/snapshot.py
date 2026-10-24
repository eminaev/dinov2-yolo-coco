from pathlib import Path
from typing import final

import torch

from analog.coordinator import Coordinator
from analog.pyramid import Pyramid


@final
class Snapshot:
    """
    Snapshot is a trained coordinator kept in a file without its frozen pyramid,
    which is too big to store beside the small trained heads and prototypes and is
    attached again on restoration.
    """

    def __init__(self, path: Path, device: str):
        self.path = path
        self.device = device

    def coordinator(self, pyramid: Pyramid) -> Coordinator:
        saved = torch.load(self.path, map_location=self.device, weights_only=False)
        return Coordinator(pyramid, saved["heads"], saved["centroids"], self.device)
