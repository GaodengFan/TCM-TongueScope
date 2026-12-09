"""Download and verify the local base model and TonguExpert release."""

import argparse
import hashlib
import shutil
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen

from .paths import ARCHIVE, MODEL_DIR, MODEL_ID

MODEL_SOURCE = f"https://modelscope.cn/models/{MODEL_ID}/resolve/master"
DATA_SOURCE = "https://www.biosino.org/TonguExpert/download/TonguExpertDatabase.zip?download=1"
DATA_SIZE = 316_962_578
# SHA-256 of the public v1.1 archive retrieved from the publisher.
DATA_SHA256 = "827abc83000f42a6670a0cd1b5c516d9da88deca201f06d448b4805fb3ead129"

# SHA-256 values published in the Qwen ModelScope repository's file metadata.
MODEL_HASHES = {
    "LICENSE": "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e",
    "chat_template.json": "ad60d90252ed0b0705ba14e2d0ad0fec0beac1ea955642b54059b36052d8bc96",
    "config.json": "422adefa19e62dd175961cec85bc0400344fe5bf9b22bd1182e05aaae78556e0",
    "generation_config.json": "d2864bf1edea5863d331edfff48106b586a366f5a2c41aa77731fadc53aa25d2",
    "merges.txt": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
    "model-00001-of-00002.safetensors": "994ac2b03f97de8bc647d0fe5eba2e4b632b3e28dc03574c29bdfc36cf47e1b9",
    "model-00002-of-00002.safetensors": "92540d8353c8d226a589a3b179bdb33851c970ee2cc2ac7ba035f79425e7b833",
    "model.safetensors.index.json": "260ab9fa1418d6d6ab79daa1d9da2c47264f3b72edb4630fc799077ac67d27c6",
    "preprocessor_config.json": "b5eaad0c2815f07631535dcc58f3c462b0d73693638ad21d19f3c50820eae1cc",
    "tokenizer.json": "cb63a0a23eef3d5b01063a9880a1925a65aaf4d1591d519910ee3527852950a0",
    "tokenizer_config.json": "ff5c4fd898fe8c39591eb70e5d39d2782802d4204d6ae9ba1223252f354842a0",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
}


def matches(path: Path, sha256: str, size: int | None) -> bool:
    if not path.is_file() or (size is not None and path.stat().st_size != size):
        return False
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest() == sha256


def fetch(url: str, target: Path, *, sha256: str, size: int | None = None) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if matches(target, sha256, size):
        print(f"Verified {target}", flush=True)
        return

    partial = target.with_suffix(target.suffix + ".part")
    for attempt in range(3):
        if attempt == 0 and matches(partial, sha256, size):
            partial.replace(target)
            print(f"Verified {target}", flush=True)
            return
        offset = partial.stat().st_size if partial.is_file() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            with urlopen(Request(url, headers=headers), timeout=45) as response:
                append = response.status == 206 and offset > 0
                if append and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise OSError(f"Unexpected Content-Range for {target.name}")
                print(f"Downloading {target.name}", flush=True)
                with partial.open("ab" if append else "wb") as destination:
                    shutil.copyfileobj(response, destination, length=1024 * 1024)
        except (OSError, HTTPException) as exc:
            if getattr(exc, "code", None) == 416:
                partial.unlink(missing_ok=True)
            if attempt == 2:
                raise RuntimeError(f"Download failed for {target.name}: {exc}") from exc
            continue

        if matches(partial, sha256, size):
            partial.replace(target)
            print(f"Verified {target}", flush=True)
            return
        if size is None or partial.stat().st_size >= size:
            partial.unlink(missing_ok=True)

    raise RuntimeError(f"Integrity check failed for {target.name}")


def download_model() -> None:
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = [
            pool.submit(fetch, f"{MODEL_SOURCE}/{name}", MODEL_DIR / name, sha256=digest)
            for name, digest in MODEL_HASHES.items()
        ]
        for task in tasks:
            task.result()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=("all", "model", "data"), nargs="?", default="all")
    args = parser.parse_args()
    if args.target in ("all", "model"):
        download_model()
    if args.target in ("all", "data"):
        fetch(DATA_SOURCE, ARCHIVE, sha256=DATA_SHA256, size=DATA_SIZE)


if __name__ == "__main__":
    main()
