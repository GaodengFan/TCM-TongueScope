"""Pair TonguExpert raw images with manual labels and build reproducible splits."""

import argparse
import csv
import hashlib
import io
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile, ZipInfo

from PIL import Image

from .paths import ARCHIVE, DATA_DIR, IMAGE_DIR, MANIFEST_DIR
from .schema import LABELS, from_manual_labels

MANUAL_LABELS = "L1_Labels_Manual.txt"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def index_raw_images(archive: ZipFile) -> dict[str, ZipInfo]:
    images = {}
    for member in archive.infolist():
        path = PurePosixPath(member.filename)
        if path.parent.parts[-2:] != ("TongueImage", "Raw") or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        sid = path.stem
        if not re.fullmatch(r"[A-Za-z0-9_-]+", sid) or sid in images:
            raise ValueError(f"Invalid or duplicate raw image ID: {member.filename}")
        images[sid] = member
    if not images:
        raise ValueError("The archive contains no TongueImage/Raw images.")
    return images


def prepare_records(archive: ZipFile) -> tuple[dict[str, list[dict]], Counter]:
    images = index_raw_images(archive)
    tables = [name for name in archive.namelist() if PurePosixPath(name).name == MANUAL_LABELS]
    if len(tables) != 1:
        raise ValueError(f"Expected one {MANUAL_LABELS} table, found {len(tables)}.")

    table = archive.read(tables[0]).decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(table), delimiter="\t")
    required = {"SID", *LABELS}
    if not required.issubset(reader.fieldnames or []):
        raise ValueError(f"Unexpected label columns: {reader.fieldnames}")

    groups = defaultdict(list)
    counts: Counter = Counter(raw_images=len(images))
    seen_ids = set()
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    for row in reader:
        sid = row["SID"].strip()
        if not sid or sid in seen_ids:
            raise ValueError(f"Empty or duplicate sample ID on line {reader.line_num}")
        seen_ids.add(sid)
        counts["manual_rows"] += 1
        features = from_manual_labels(row)
        if not features:
            counts["unlabeled_rows"] += 1
            continue
        if sid not in images:
            counts["missing_raw_images"] += 1
            continue

        member = images[sid]
        content = archive.read(member)
        try:
            with Image.open(io.BytesIO(content)) as image:
                image.load()
        except (OSError, ValueError) as exc:
            raise ValueError(f"Cannot decode image {member.filename}") from exc

        path = IMAGE_DIR / f"{sid}{PurePosixPath(member.filename).suffix.lower()}"
        write_atomic(path, content)
        digest = hashlib.sha256(content).hexdigest()
        groups[digest].append({
            "id": sid,
            "image": path.relative_to(DATA_DIR).as_posix(),
            "features": features,
        })
    return groups, counts


def split_records(groups: dict[str, list[dict]], seed: int) -> dict[str, list[dict]]:
    digests = sorted(groups)
    random.Random(seed).shuffle(digests)
    if len(digests) < 3:
        raise ValueError("At least three unique images are required to prepare the splits.")
    holdout = max(1, len(digests) // 10)
    groups_by_split = {
        "test": digests[:holdout],
        "val": digests[holdout : 2 * holdout],
        "train": digests[2 * holdout :],
    }
    return {
        split: [row for digest in keys for row in groups[digest]]
        for split, keys in groups_by_split.items()
    }


def write_atomic(path: Path, data: bytes) -> None:
    partial = path.with_suffix(path.suffix + ".part")
    partial.write_bytes(data)
    partial.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not ARCHIVE.is_file():
        parser.error(f"Missing {ARCHIVE}. Run python -m tonguescope.download data first.")

    with ZipFile(ARCHIVE) as archive:
        groups, counts = prepare_records(archive)
    splits = split_records(groups, args.seed)
    report = {
        "seed": args.seed,
        **counts,
        "unique_images": len(groups),
        "splits": {},
    }
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        write_atomic(MANIFEST_DIR / f"{split}.jsonl", text.encode("utf-8"))
        report["splits"][split] = {
            "rows": len(rows),
            "supervised_items": sum(len(row["features"]) for row in rows),
            "labels": {
                field: dict(Counter(row["features"][field] for row in rows if field in row["features"]))
                for field, _ in LABELS.values()
            },
        }
    write_atomic(
        MANIFEST_DIR / "summary.json",
        (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
    )
    print(", ".join(f"{split}={len(rows)}" for split, rows in splits.items()))
    print(f"Prepared manifests and label counts in {MANIFEST_DIR}")


if __name__ == "__main__":
    main()
