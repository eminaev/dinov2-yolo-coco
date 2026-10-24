from typing import final

import torch
import torch.nn.functional as fn


@final
class Fractal:
    """
    Fractal is lossy fractal compression of an image on coarse grids: every range
    block is described by the domain block of a twice coarser grid, one of eight
    square isometries, a contrast and a brightness that map the shrunk domain onto
    it best, and the image is then rebuilt from a gray canvas by applying this code
    over and over until it settles on its attractor; the search for the best domain
    goes through the range blocks in portions that fit the given number of numbers.
    """

    def __init__(self, ranges: int, domains: int, rounds: int, budget: int):
        self.ranges = ranges
        self.domains = domains
        self.rounds = rounds
        self.budget = budget

    def image(self, images: torch.Tensor) -> torch.Tensor:
        if images.shape[-1] % self.ranges or images.shape[-1] % self.domains:
            raise ValueError(
                f"Fractal grids of {self.ranges} ranges and {self.domains} domains "
                f"cannot split an image of side {images.shape[-1]}"
            )
        with torch.autocast(images.device.type, enabled=False):
            picture = images.float()
            choice, contrast, brightness = self.__code(picture)
            canvas = torch.full_like(picture, 0.5)
            for _ in range(self.rounds):
                canvas = self.__applied(canvas, choice, contrast, brightness)
            return canvas

    def __code(self, picture: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        blocks = self.__blocks(picture).flatten(3)
        candidates = self.__candidates(picture).flatten(3)
        span = max(1, self.budget // (blocks.shape[0] * blocks.shape[1] * candidates.shape[2]))
        parts = [
            self.__fit(blocks[:, :, start : start + span], candidates)
            for start in range(0, blocks.shape[2], span)
        ]
        return tuple(torch.cat(part, 2) for part in zip(*parts, strict=True))

    def __fit(
        self, blocks: torch.Tensor, candidates: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        count = blocks.shape[-1]
        ranges = blocks.sum(-1)[..., None]
        domains = candidates.sum(-1)[..., None, :]
        squares = (candidates**2).sum(-1)[..., None, :]
        products = blocks @ candidates.transpose(-1, -2)
        spread = count * squares - domains**2
        contrast = torch.where(
            spread > 1e-6, (count * products - ranges * domains) / spread.clamp(min=1e-6), 0.0
        ).clamp(-0.9, 0.9)
        brightness = (ranges - contrast * domains) / count
        error = (
            contrast**2 * squares
            + count * brightness**2
            - 2 * contrast * products
            - 2 * brightness * ranges
            + 2 * contrast * brightness * domains
        )
        choice = error.argmin(-1, keepdim=True)
        return choice, contrast.gather(-1, choice), brightness.gather(-1, choice)

    def __applied(
        self,
        canvas: torch.Tensor,
        choice: torch.Tensor,
        contrast: torch.Tensor,
        brightness: torch.Tensor,
    ) -> torch.Tensor:
        candidates = self.__candidates(canvas)
        side = candidates.shape[-1]
        return (
            (
                contrast[..., None]
                * candidates.gather(2, choice[..., None].expand(-1, -1, -1, side, side))
                + brightness[..., None]
            )
            .view(canvas.shape[0], canvas.shape[1], self.ranges, self.ranges, side, side)
            .permute(0, 1, 2, 4, 3, 5)
            .reshape(canvas.shape)
        )

    def __blocks(self, picture: torch.Tensor) -> torch.Tensor:
        side = picture.shape[-1] // self.ranges
        return picture.unfold(2, side, side).unfold(3, side, side).flatten(2, 3)

    def __candidates(self, picture: torch.Tensor) -> torch.Tensor:
        side = picture.shape[-1] // self.ranges
        shrunk = fn.interpolate(picture, size=(self.domains * side,) * 2, mode="area")
        domains = shrunk.unfold(2, side, side).unfold(3, side, side).flatten(2, 3)
        return torch.stack(
            [
                isometry
                for turned in (domains, domains.flip(-1))
                for isometry in (torch.rot90(turned, quarter, (-2, -1)) for quarter in range(4))
            ],
            3,
        ).flatten(2, 3)
