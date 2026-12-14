"""
fetch_splits.py
---------------
Pull SatlasPretrain's low-res (Sentinel-2) tile split lists out of the 7.7 GB
metadata tar without saving the rest. Each list is JSON of [col, row] zoom-13
tiles; a tile in train_lowres.json was used for pretraining, one in
test_lowres.json was held out. Streams until every wanted file is found.

    python evaluation/analysis/satlas_colocation/fetch_splits.py --out data/results/satlas_colocation
"""

import argparse
import tarfile
import urllib.request
from pathlib import Path

URL = "https://ai2-public-datasets.s3.amazonaws.com/satlas/satlas-dataset-v1-metadata.tar"
WANTED = ("train_lowres.json", "test_lowres.json")


def run(out: Path, wanted=WANTED, url: str = URL):
    out.mkdir(parents=True, exist_ok=True)
    todo = {w for w in wanted if not (out / w).exists()}
    if not todo:
        print("all split files already present")
        return
    tf = tarfile.open(fileobj=urllib.request.urlopen(url, timeout=120), mode="r|")
    for m in tf:
        base = m.name.rsplit("/", 1)[-1]
        if base in todo:
            (out / base).write_bytes(tf.extractfile(m).read())
            todo.discard(base)
            print(f"saved {base} ({m.size:,} bytes)", flush=True)
            if not todo:
                return
    raise SystemExit(f"not found in the metadata tar: {sorted(todo)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--files", nargs="*", default=list(WANTED))
    a = ap.parse_args()
    run(a.out, tuple(a.files))
