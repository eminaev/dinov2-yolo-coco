from typing import final

import torch

from analog.core import Core
from analog.scenes import Scenes


@final
class Oracle:
    """
    Oracle is the share of perfect boxes whose class a detector names correctly,
    which TAPe+ML reports to judge its embeddings and prototypes apart from the
    errors of localization.
    """

    def __init__(self, core: Core, scenes: Scenes, batch: int):
        self.core = core
        self.scenes = scenes
        self.batch = batch

    def accuracy(self) -> float:
        pairs = [
            self.core.classified(images, boxes)
            for images, boxes, _, _ in torch.utils.data.DataLoader(
                self.scenes, self.batch, num_workers=8, collate_fn=self.scenes.collated
            )
        ]
        return float(
            (torch.cat([pair[0] for pair in pairs]) == torch.cat([pair[1] for pair in pairs]))
            .float()
            .mean()
        )
