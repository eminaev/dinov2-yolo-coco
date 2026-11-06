from types import SimpleNamespace
from typing import final

import torch


@final
class Rig(torch.nn.Module):
    """
    Rig presents a lone detection head in the shape the Ultralytics detection
    loss expects from a whole YOLO model, with the default gains of its box,
    class and distribution terms.
    """

    def __init__(self, head: torch.nn.Module):
        super().__init__()
        self.model = torch.nn.ModuleList([head])
        self.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
