import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def build_index(tex_root, uni_root, lst_root, split, n_views=24):
    tex_root, uni_root, lst_root = Path(tex_root), Path(uni_root), Path(lst_root)
    entries = []
    for cat_dir in sorted(lst_root.iterdir()):
        lst = cat_dir / f"{split}.lst"
        if not lst.is_file():
            continue
        cat = cat_dir.name
        for model in lst.read_text(encoding="utf-8").split():
            tex_meta = tex_root / cat / model / "meta.json"
            if not tex_meta.is_file() or not (uni_root / cat / model / "meta.json").is_file():
                continue
            views = json.loads(tex_meta.read_text(encoding="utf-8"))["view_list"][:n_views]
            if len(views) < n_views:
                continue
            entries.append({
                "cat": cat,
                "model": model,
                "files": [v["file"] for v in views],
                "az": [float(v["azimuth_deg"]) for v in views],
                "el": [float(v["elevation_deg"]) for v in views],
            })
    return entries


def load_png(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGBA"), dtype=np.uint8)


def camera_features(az_deg, el_deg):
    az = np.radians(np.asarray(az_deg, dtype=np.float32))
    el = np.radians(np.asarray(el_deg, dtype=np.float32))
    return np.stack([np.sin(az), np.cos(az), np.sin(el), np.cos(el)], axis=-1).astype(np.float32)


def load_sample(entry, tex_root, uni_root, rng, n_targets):
    n_views = len(entry["files"])
    a, b = rng.sample(range(n_views), 2)
    targets = rng.sample(range(n_views), n_targets)
    tdir = Path(tex_root) / entry["cat"] / entry["model"]
    udir = Path(uni_root) / entry["cat"] / entry["model"]

    inp = np.stack([load_png(tdir / entry["files"][i]) for i in (a, b)])
    tgt = np.stack([load_png(udir / entry["files"][j]) for j in targets])
    az, el = np.asarray(entry["az"]), np.asarray(entry["el"])
    cam = camera_features(az[targets], el[targets])
    return inp, tgt, cam


class ImageVAEDataset(torch.utils.data.Dataset):
    def __init__(self, entries, tex_root, uni_root, n_targets=4, train=True, seed=0):
        self.entries = entries
        self.tex_root, self.uni_root = str(tex_root), str(uni_root)
        self.n_targets, self.train, self.seed = n_targets, train, seed

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        e = self.entries[idx]
        rng = random.Random() if self.train else random.Random(f"{self.seed}:{e['cat']}:{e['model']}")
        inp, tgt, cam = load_sample(e, self.tex_root, self.uni_root, rng, self.n_targets)
        return torch.from_numpy(inp), torch.from_numpy(tgt), torch.from_numpy(cam)


def prepare_batch(inp, tgt, cam, device):
    B, T = tgt.shape[0], tgt.shape[1]
    x = inp.to(device, non_blocking=True).float().div_(255.0)
    rgb, a = x[..., :3], x[..., 3:4]
    x = (rgb * a + (1.0 - a)).mul_(2.0).sub_(1.0)
    x = x.reshape(B * 2, *x.shape[2:]).permute(0, 3, 1, 2).contiguous()

    y = tgt.to(device, non_blocking=True).float().div_(255.0)
    y = y.reshape(B * T, *y.shape[2:]).permute(0, 3, 1, 2).contiguous()
    tgt_rgb, tgt_a = y[:, :3], y[:, 3]

    cam = cam.to(device, non_blocking=True).reshape(B * T, 4)
    return x, tgt_rgb, tgt_a, cam
