import sys
from pathlib import Path

import pyarrow.parquet


def main(parquet: Path, listing: Path, target: Path) -> None:
    validation = {Path(line).name for line in listing.read_text().split()}
    rows = pyarrow.parquet.read_table(parquet).to_pylist()
    if not all(row["image"].get("path") for row in rows):
        raise ValueError(
            f"Mirror {parquet} lost original file names, so the official split is unknown"
        )
    for row in rows:
        name = Path(row["image"]["path"]).name
        path = target / ("val" if name in validation else "train") / name.split("_")[0] / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(row["image"]["bytes"])
    print(f"Unpacked {len(rows)} images into {target}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
