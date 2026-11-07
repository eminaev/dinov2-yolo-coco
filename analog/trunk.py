from typing import final

import torch


@final
class Trunk:
    """
    Trunk is the frozen lower part of a pretrained vision transformer. It runs the
    patch embedding and the leading blocks only and hands over the whole token
    sequence, class token included, so that the remaining blocks can be tuned for
    detection on top of it.
    """

    def __init__(self, backbone: torch.nn.Module, blocks: int):
        self.backbone = backbone
        self.blocks = blocks

    def grid(self, images: torch.Tensor) -> torch.Tensor:
        mean = torch.tensor([0.485, 0.456, 0.406], device=images.device).view(1, 3, 1, 1)
        deviation = torch.tensor([0.229, 0.224, 0.225], device=images.device).view(1, 3, 1, 1)
        with torch.no_grad():
            return self.backbone.blocks[: self.blocks](
                self.backbone.norm_pre(
                    self.backbone._pos_embed(self.backbone.patch_embed((images - mean) / deviation))
                )
            )

    def depth(self) -> int:
        return self.backbone.embed_dim

    def size(self) -> int:
        return sum(parameter.numel() for parameter in self.backbone.parameters()) - sum(
            parameter.numel()
            for parameter in [
                *self.backbone.blocks[self.blocks :].parameters(),
                *self.backbone.norm.parameters(),
            ]
        )
