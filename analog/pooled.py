from typing import final

import torch


@final
class Pooled:
    """
    Pooled is a grid of encoded features collapsed into one vector per image by
    averaging over every spatial position.
    """

    def __init__(self, features: torch.Tensor):
        self.features = features

    def tensor(self) -> torch.Tensor:
        return self.features.float().mean((2, 3))
