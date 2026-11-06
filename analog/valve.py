from typing import final

import torch


@final
class Valve(torch.nn.Conv2d):
    """
    Valve is a pointwise projection that starts closed, with zero weights and
    bias, so whatever flows through it is added to a model only as training
    opens it.
    """

    def __init__(self, depth: int, width: int):
        super().__init__(depth, width, 1)
        torch.nn.init.zeros_(self.weight)
        torch.nn.init.zeros_(self.bias)
