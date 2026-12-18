"""MUSDB18-HQ read straight from the wav files: random remixed excerpts for training, whole tracks otherwise.

The mixture is always the sum of the stems. Training items depend only on (seed, epoch, index), as in
lrf-research-mss, so a resumed run sees the same data as an uninterrupted one, with any number of workers.
"""
import os
import re

import numpy as np
import soundfile as sf
import torch
import yaml
from torch.utils.data import Dataset

from mbda.config import project_path

DEV_FOLDERS = ("train", "valid", "val", "validation")


def safe_name(name):
    """'Johnny Lokke - Promises & Lies' and 'Johnny_Lokke-Promises_and_Lies' -> the same key."""
    return re.sub(r"[^a-z0-9]+", "", name.lower().replace("&", "and"))


def _tracks(folder, sources):
    if not os.path.isdir(folder):
        return []
    return [os.path.join(folder, n) for n in sorted(os.listdir(folder))
            if all(os.path.isfile(os.path.join(folder, n, s + ".wav")) for s in sources)]


def find_root(cfg):
    """data.root, else $MUSDB_ROOT, else the first folder under /kaggle/input holding train/ with tracks in it."""
    sources = cfg["data"]["sources"]
    root = cfg["data"]["root"] or os.environ.get("MUSDB_ROOT")
    if root:
        root = project_path(root)
        if not _tracks(os.path.join(root, "train"), sources):
            raise FileNotFoundError(f"no MUSDB18-HQ tracks in {root}/train")
        return root
    for d, dirs, _ in os.walk("/kaggle/input"):
        if "train" in dirs and _tracks(os.path.join(d, "train"), sources):
            return d
        if d.count(os.sep) > 7:
            dirs.clear()
    raise FileNotFoundError("MUSDB18-HQ not found: set data.root or MUSDB_ROOT, or add the dataset on Kaggle")


def split_tracks(cfg, root=None):
    """{train, valid, test: [track folder]} following data.splits, wherever the copy keeps the validation tracks."""
    root, sources = root or find_root(cfg), cfg["data"]["sources"]
    with open(project_path(cfg["data"]["splits"]), encoding="utf-8") as f:
        want = {safe_name(n): n for n in yaml.safe_load(f)["valid"]}
    dev = {safe_name(os.path.basename(p)): p for d in DEV_FOLDERS for p in _tracks(os.path.join(root, d), sources)}
    missing = [n for k, n in want.items() if k not in dev]
    if missing:
        raise RuntimeError(f"validation tracks missing under {root}: {missing}")
    return {"train": [p for k, p in sorted(dev.items()) if k not in want],
            "valid": [dev[k] for k in sorted(want)],
            "test": _tracks(os.path.join(root, "test"), sources)}


def _read(path, start, n, sr, channels):
    """Samples [start, start + n) as (channels, n) float32, zero-padded past the end."""
    x, rate = sf.read(path, start=start, frames=n, dtype="float32", always_2d=True)
    if rate != sr:
        raise ValueError(f"{path} is {rate} Hz but audio.sample_rate is {sr}")
    x = x.T
    if channels == 1:
        x = x.mean(0, keepdims=True)
    elif x.shape[0] == 1:
        x = np.repeat(x, 2, 0)
    if 0 <= x.shape[1] < n:
        x = np.pad(x, ((0, 0), (0, n - x.shape[1])))
    return x


class _Stems:
    def __init__(self, cfg, tracks):
        self.tracks, self.sources = tracks, cfg["data"]["sources"]
        self.sr, self.channels = int(cfg["audio"]["sample_rate"]), int(cfg["audio"]["channels"])
        self.lengths = [min(sf.info(os.path.join(t, s + ".wav")).frames for s in self.sources) for t in tracks]

    def read(self, t, source, start, n):
        return _read(os.path.join(self.tracks[t], source + ".wav"), start, n, self.sr, self.channels)


class RemixDataset(Dataset):
    """Items (S, C, L) with L = (frames - 1) * hop, i.e. exactly `frames` centred STFT frames."""

    def __init__(self, cfg, tracks, items):
        self.stems = _Stems(cfg, tracks)
        d = cfg["data"]
        self.L = (int(d["frames"]) - 1) * int(cfg["audio"]["hop"])
        self.remix, self.gain, self.seed, self.items = bool(d["remix"]), d["gain"], int(cfg["run"]["seed"]), items
        self.epoch = torch.zeros(1, dtype=torch.int64).share_memory_()     # reaches persistent workers

    def __len__(self):
        return self.items

    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, int(self.epoch), i])
        st, out, pos = self.stems, [], None
        for s in st.sources:
            if self.remix or pos is None:
                t = int(rng.integers(len(st.tracks)))
                pos = t, int(rng.integers(max(1, st.lengths[t] - self.L + 1)))
            x = st.read(pos[0], s, pos[1], self.L)
            if self.gain:
                x = x * np.float32(rng.uniform(*self.gain))
            out.append(x)
        return torch.from_numpy(np.stack(out))


class TrackSet:
    """Whole tracks, or their middle `seconds`: [i] -> (S, C, T) float32, name."""

    def __init__(self, cfg, tracks, seconds=None, cache=False):
        self.stems, self.seconds, self.cache = _Stems(cfg, tracks), seconds, {} if cache else None

    def __len__(self):
        return len(self.stems.tracks)

    def __getitem__(self, i):
        if self.cache and i in self.cache:
            return self.cache[i]
        st = self.stems
        n = st.lengths[i] if self.seconds is None else min(st.lengths[i], int(self.seconds * st.sr))
        start = (st.lengths[i] - n) // 2
        x = torch.from_numpy(np.stack([st.read(i, s, start, n) for s in st.sources]))
        item = x, os.path.basename(st.tracks[i])
        if self.cache is not None:
            self.cache[i] = item
        return item
