import sys
from pathlib import Path

import torch
import torch.nn.functional as fn
from PIL import Image

from analog.fractal import Fractal
from analog.letterbox import Letterbox


class Pictures(torch.utils.data.Dataset):
    """Pictures are the files of one dataset part letterboxed for fractal coding"""

    def __init__(self, folder: Path, side: int):
        self.paths = sorted(path for path in folder.iterdir() if path.is_file())
        self.side = side

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int, str]:
        with Image.open(self.paths[index]) as picture:
            return (
                Letterbox(self.side).image(picture),
                picture.width,
                picture.height,
                self.paths[index].stem,
            )


def main(source: Path, target: Path, part: str, side: int) -> None:
    folder = target / "images" / part
    folder.mkdir(parents=True, exist_ok=True)
    fractal = Fractal(side // 8, side // 16, 16, 6 * 10**7)
    for images, widths, heights, stems in torch.utils.data.DataLoader(
        Pictures(source / "images" / part, side), 16, num_workers=8
    ):
        decoded = fractal.image(images.cuda().float() / 255).clamp(0, 1)
        for picture, width, height, stem in zip(
            decoded, widths.tolist(), heights.tolist(), stems, strict=True
        ):
            scale = side / max(width, height)
            Image.fromarray(
                fn.interpolate(
                    picture[
                        None, :, : max(1, round(height * scale)), : max(1, round(width * scale))
                    ],
                    size=(height, width),
                    mode="bilinear",
                    antialias=True,
                )[0]
                .permute(1, 2, 0)
                .mul(255)
                .round()
                .byte()
                .cpu()
                .numpy()
            ).save(folder / f"{stem}.png")
        print(f"Coded {stem} of {part}", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
