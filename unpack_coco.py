import json
import sys
from pathlib import Path

import pyarrow.parquet


def main(target: Path, part: str, shards: list[Path]) -> None:
    images = []
    annotations = []
    for shard in shards:
        table = pyarrow.parquet.read_table(shard)
        for row in table.to_pylist():
            stem = f"{row['image_id']:012d}"
            picture = target / "images" / part / f"{stem}.jpg"
            picture.parent.mkdir(parents=True, exist_ok=True)
            picture.write_bytes(row["image"]["bytes"])
            width = row["width"]
            height = row["height"]
            objects = row["objects"]
            lines = []
            for identifier, category, (left, top, right, bottom), area in zip(
                objects["bbox_id"],
                objects["category"],
                objects["bbox"],
                objects["area"],
                strict=True,
            ):
                lines.append(
                    f"{category} "
                    f"{(left + right) / 2 / width:.6f} {(top + bottom) / 2 / height:.6f} "
                    f"{(right - left) / width:.6f} {(bottom - top) / height:.6f}"
                )
                annotations.append(
                    {
                        "id": identifier,
                        "image_id": row["image_id"],
                        "category_id": category,
                        "bbox": [left, top, right - left, bottom - top],
                        "area": area,
                        "iscrowd": 0,
                    }
                )
            label = target / "labels" / part / f"{stem}.txt"
            label.parent.mkdir(parents=True, exist_ok=True)
            label.write_text("\n".join(lines))
            images.append({"id": row["image_id"], "width": width, "height": height})
    (target / f"{part}.json").write_text(
        json.dumps(
            {
                "images": images,
                "annotations": annotations,
                "categories": [{"id": index, "name": str(index)} for index in range(80)],
            }
        )
    )
    print(f"Unpacked {len(images)} images with {len(annotations)} boxes into {part}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], [Path(path) for path in sys.argv[3:]])
