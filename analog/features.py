from typing import final

import torch

from analog.representation import Representation


@final
class Features:
    """
    Features are images encoded by a representation in batches on a chosen device
    and kept in half precision to fit whole datasets into memory.
    """

    def __init__(
        self, representation: Representation, images: torch.Tensor, device: str, batch: int
    ):
        self.representation = representation
        self.images = images
        self.device = device
        self.batch = batch

    def tensor(self) -> torch.Tensor:
        with torch.inference_mode():
            return torch.cat(
                [
                    self.representation.grid(chunk.to(self.device).float() / 255).half()
                    for chunk in self.images.split(self.batch)
                ]
            ).clone()
