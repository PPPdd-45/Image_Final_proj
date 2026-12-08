"""Index every image in the FER2025 tars (one pass, no extraction, one process per tar).

Usage: python scripts/build_index.py data/raw data/index.csv
Columns: key, tar, offset, size, label, fmt, width, height, mode, sha1, phash, phash_flip
  fmt          real format sniffed from the bytes (members are all named .jpg)
  sha1         exact-byte duplicates
  phash        64-bit DCT perceptual hash (hex) of the image ...
  phash_flip   ... and of its horizontal mirror, so flipped copies can be matched
"""
import csv
import hashlib
import io
import os
import sys
import tarfile
from multiprocessing import Pool

import cv2
import numpy as np
from PIL import Image

CLASSES = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
HEADER = ["key", "tar", "offset", "size", "label", "fmt", "width", "height", "mode", "sha1",
          "phash", "phash_flip"]


def phash(gray):
    """Classic pHash: 32x32 area resize -> DCT -> top-left 8x8 (minus DC) vs median."""
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(small)[:8, :8].flatten()
    bits = d > np.median(d[1:])
    return "%016x" % int("".join("1" if b else "0" for b in bits), 2)


def index_tar(args):
    raw_dir, cls_idx = args
    tar_name = CLASSES[cls_idx] + ".tar"
    images, labels = {}, {}
    with tarfile.open(os.path.join(raw_dir, tar_name), "r:") as tf:
        for m in tf:
            if not m.isfile():
                continue
            key, ext = os.path.splitext(m.name)
            data = tf.extractfile(m).read()
            if ext == ".cls":
                labels[key] = int(data.decode().strip())
                continue
            im = Image.open(io.BytesIO(data))
            fmt, w, h, mode = im.format, im.width, im.height, im.mode
            g = np.asarray(im.convert("L"))
            images[key] = (m.offset_data, m.size, fmt, w, h, mode, hashlib.sha1(data).hexdigest(),
                           phash(g), phash(np.ascontiguousarray(g[:, ::-1])))
    rows = [[k, tar_name, *images[k][:2], labels[k], *images[k][2:]] for k in sorted(images) if k in labels]
    unpaired = len(set(images) ^ set(labels))
    bad = sum(r[4] != cls_idx for r in rows)
    return tar_name, rows, unpaired, bad


def main(raw_dir, out_csv):
    tmp = out_csv + ".tmp"
    total = 0
    with open(tmp, "w", newline="") as f, Pool(len(CLASSES)) as pool:
        w = csv.writer(f)
        w.writerow(HEADER)
        for tar_name, rows, unpaired, bad in pool.imap(index_tar, [(raw_dir, i) for i in range(len(CLASSES))]):
            w.writerows(rows)
            total += len(rows)
            print(f"{tar_name}: {len(rows)} images, unpaired={unpaired}, label!=tar class={bad}", flush=True)
    os.replace(tmp, out_csv)
    print("total images:", total)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
