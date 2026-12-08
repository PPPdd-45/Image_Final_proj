"""Random-access PyTorch Dataset over the FER2025 tars, without extracting them.

scripts/build_index.py writes data/index.csv with one row per image:
    key, tar, offset, size, label, fmt, width, height, mode, sha1
Each worker opens the tars itself and reads `size` bytes at `offset`.
Images are decoded by content (PIL), not by the .jpg member name, since
most members are really PNG, and are converted to RGB (some are grayscale).
"""
import io
import os

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from .constants import IMAGENET_MEAN, IMAGENET_STD, INPUT_SIZE


def load_index(path):
    return pd.read_csv(path, dtype={"key": str, "tar": str, "fmt": str, "mode": str, "sha1": str, "phash": str, "phash_flip": str})


class TarImageDataset(Dataset):
    def __init__(self, index_df, raw_dir, transform=None):
        self.df = index_df.reset_index(drop=True)
        self.raw_dir = raw_dir
        self.transform = transform
        self._tars = self.df["tar"].to_numpy()
        self._offsets = self.df["offset"].to_numpy()
        self._sizes = self.df["size"].to_numpy()
        self._labels = self.df["label"].to_numpy()
        self._fh = {}  # opened lazily, per worker process

    def __len__(self):
        return len(self.df)

    def _read(self, i):
        tar = self._tars[i]
        fh = self._fh.get(tar)
        if fh is None:
            fh = self._fh[tar] = open(os.path.join(self.raw_dir, tar), "rb")
        fh.seek(int(self._offsets[i]))
        return fh.read(int(self._sizes[i]))

    def __getitem__(self, i):
        img = Image.open(io.BytesIO(self._read(i))).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self._labels[i])

    def __getstate__(self):  # don't pickle open file handles into workers
        state = self.__dict__.copy()
        state["_fh"] = {}
        return state


def eval_transform():
    return T.Compose([
        T.Resize((INPUT_SIZE, INPUT_SIZE), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def train_transform():
    # Baseline augmentation; tune as needed.
    return T.Compose([
        T.Resize((INPUT_SIZE, INPUT_SIZE), interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(),
        T.RandomApply([T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05))], p=0.5),
        T.ColorJitter(0.2, 0.2, 0.2),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
