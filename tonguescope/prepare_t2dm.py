"""Download the CC BY 4.0 T2DM release and prepare labeled diagnosis manifests."""

import argparse
import hashlib
import io
import json
import re
from collections import Counter
from pathlib import PurePosixPath
from zipfile import ZipFile

from PIL import Image

from .download import fetch, matches
from .paths import ROOT
from .schema import DIAGNOSIS_FIELD

DATA_DIR = ROOT / "data" / "t2dm"
ARCHIVE = DATA_DIR / "raw" / "tongue.zip"
SHA256 = "7c558ecacc969df7ba2d7414eef668af80070d543c1ff3a920cf1f66593298c8"
SOURCE = "https://data.mendeley.com/datasets/hyb44jf936/2"


def download() -> None:
    if matches(ARCHIVE, SHA256, 63_247_950):
        return
    # Mendeley's download-all API returns a signed redirect to the public release.
    # The per-file URL can be blocked by its web gateway.
    release = DATA_DIR / "raw" / "release.zip"
    fetch(
        "https://data.mendeley.com/public-api/zip/hyb44jf936/download/2",
        release,
        sha256="7110928ea409e78fed857eb7dabb35c71dc971facae117d318bd7503a59be0a4",
        size=60_453_929,
    )
    with ZipFile(release) as outer:
        files = [name for name in outer.namelist() if name.endswith(".zip")]
        if len(files) != 1:
            raise ValueError("Expected one source archive in the Mendeley release.")
        partial = ARCHIVE.with_suffix(".zip.part")
        partial.write_bytes(outer.read(files[0]))
    if not matches(partial, SHA256, 63_247_950):
        raise ValueError("The T2DM archive does not match the publisher's SHA-256.")
    partial.replace(ARCHIVE)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    download()
    splits = {"train": [], "val": [], "test": []}
    owners = {}
    image_owners = {}
    labels = {"diabetes": "2型糖尿病", "nondiabetes": "非糖尿病"}
    with ZipFile(ARCHIVE) as archive:
        for name in sorted(archive.namelist()):
            path = PurePosixPath(name)
            if len(path.parts) != 4:
                raise ValueError(f"Unexpected archive member: {name}")
            _, original_split, category, filename = path.parts
            # Retain one resized image per source photograph in train/val.
            # Test contains the unaugmented photographs. Discard rotations/flips.
            match = re.fullmatch(r"(r_(?:d|nd)_\(\d+\)[a-z]?)(?:_resized)?\.jpg", filename)
            if match is None:
                continue
            split = "val" if original_split == "valid" else original_split
            if split not in splits or category not in labels:
                raise ValueError(f"Unknown split/category: {name}")
            key = (category, match[1])
            if key in image_owners:
                raise ValueError(f"Repeated source photo {key} in {split} and {image_owners[key]}")
            image_owners[key] = split
            content = archive.read(name)
            with Image.open(io.BytesIO(content)) as image:
                image.load()
                # Compare decoded pixels to catch identical images with different JPEG metadata.
                digest = hashlib.sha256(str(image.size).encode() + image.convert("RGB").tobytes()).hexdigest()
            if digest in owners:
                raise ValueError(f"Duplicate image in {split} and {owners[digest]}")
            owners[digest] = split
            target = DATA_DIR / "images" / split / category / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            splits[split].append({
                "id": f"{category}_{match[1]}",
                "image": str(target.resolve()),
                "features": {DIAGNOSIS_FIELD: labels[category]},
            })
    prepared = DATA_DIR / "prepared"
    prepared.mkdir(parents=True, exist_ok=True)
    summary = {
        "source": SOURCE,
        "doi": "10.17632/hyb44jf936.2",
        "license": "CC BY 4.0",
        "archive_sha256": SHA256,
        "split_policy": "Publisher splits, one image per source photo; augmentation variants removed.",
        "patient_split_status": "Unverified: release provides photograph IDs but no patient-ID mapping; five photographs per participant reported.",
        "splits": {},
    }
    for split, rows in splits.items():
        if not rows:
            raise ValueError(f"No samples for {split}")
        (prepared / f"{split}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
        )
        summary["splits"][split] = dict(Counter(row["features"][DIAGNOSIS_FIELD] for row in rows))
    (prepared / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
