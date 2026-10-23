import io
import sys
from pathlib import Path

import numpy
import pyarrow.parquet
from PIL import Image


def thumbnail(data: bytes) -> numpy.ndarray:
    with Image.open(io.BytesIO(data)) as image:
        return numpy.asarray(
            image.convert("L").resize((24, 24), Image.BILINEAR), dtype=numpy.float32
        ).ravel()


def main(mirror: Path, official: Path, target: Path) -> None:
    rows = pyarrow.parquet.read_table(mirror, columns=["image", "label"]).to_pylist()
    checks = pyarrow.parquet.read_table(official, columns=["image", "label"]).to_pylist()
    pool = numpy.stack([thumbnail(row["image"]["bytes"]) for row in rows])
    matches = []
    for check in checks:
        distances = numpy.abs(pool - thumbnail(check["image"]["bytes"])).mean(1)
        matches.append(int(distances.argmin()))
        if distances.min() > 6 or rows[matches[-1]]["label"] != check["label"]:
            raise ValueError(f"Validation image {len(matches)} has no faithful twin in {mirror}")
    if len(set(matches)) != len(checks):
        raise ValueError(
            f"Validation images matched {len(set(matches))} distinct twins instead of {len(checks)}"
        )
    chosen = set(matches)
    for index, row in enumerate(rows):
        path = (
            target
            / ("val" if index in chosen else "train")
            / f"{row['label']:02d}"
            / f"{index:05d}.jpg"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(row["image"]["bytes"])
    print(f"Unpacked {len(rows) - len(chosen)} training and {len(chosen)} validation images")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
