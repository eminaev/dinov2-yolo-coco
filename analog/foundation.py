from typing import final

import torch


@final
class Foundation:
    """
    Foundation is a frozen pretrained vision transformer whose patch tokens serve
    as the representation, so that heavy learned perception sits outside the small
    recognition core, which is one plausible reading of how TAPe+ML counts its
    parameters.
    """

    def __init__(self, backbone: torch.nn.Module, width: int, patch: int):
        self.backbone = backbone
        self.width = width
        self.patch = patch

    def grid(self, images: torch.Tensor) -> torch.Tensor:
        mean = torch.tensor([0.485, 0.456, 0.406], device=images.device).view(1, 3, 1, 1)
        deviation = torch.tensor([0.229, 0.224, 0.225], device=images.device).view(1, 3, 1, 1)
        rows = images.shape[2] // self.patch
        columns = images.shape[3] // self.patch
        with torch.no_grad():
            tokens = self.backbone.forward_features((images - mean) / deviation)
        return (
            tokens[:, -rows * columns :]
            .transpose(1, 2)
            .reshape(images.shape[0], self.width, rows, columns)
        )

    def depth(self) -> int:
        return self.width

    def size(self) -> int:
        return sum(parameter.numel() for parameter in self.backbone.parameters())
