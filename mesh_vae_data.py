# Adapted from 3DShape2VecSet (https://github.com/1zb/3DShape2VecSet)
# Copyright 2023 Biao Zhang. Released under the MIT License (see LICENSE_3DShape2VecSet).
from pathlib import Path

import numpy as np
import torch


def read_split(root, split):
    items = []
    for cat_dir in sorted((Path(root) / "ShapeNetV2_point").iterdir()):
        lst = cat_dir / f"{split}.lst"
        if lst.is_file():
            items += [(cat_dir.name, name.replace(".npz", "")) for name in lst.read_text().split()]
    return items


def pick(rng, n, *arrays):
    idx = rng.choice(len(arrays[0]), n, replace=False)
    return [a[idx] for a in arrays]


def axis_scaling(surface, points):
    s = torch.rand(1, 3) * 0.5 + 0.75
    surface, points = surface * s, points * s
    k = 0.999999 / surface.abs().max()
    surface, points = surface * k, points * k
    surface = (surface + 0.005 * torch.randn_like(surface)).clamp(-1, 1)
    return surface, points


class ShapeNetOcc(torch.utils.data.Dataset):
    def __init__(self, root, split, n_surface=2048, n_vol=1024, n_near=1024, augment=False):
        self.root = Path(root)
        self.items = read_split(root, split)
        self.train = split == "train"
        self.n_surface, self.n_vol, self.n_near, self.augment = n_surface, n_vol, n_near, augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        cat, name = self.items[i]
        rng = np.random.default_rng() if self.train else np.random.default_rng(i)
        point_dir = self.root / "ShapeNetV2_point" / cat
        scale = np.load(point_dir / f"{name}.npy").item()

        with np.load(self.root / "ShapeNetV2_watertight" / cat / "4_pointcloud" / f"{name}.npz") as d:
            (surface,) = pick(rng, self.n_surface, d["points"])
        with np.load(point_dir / f"{name}.npz") as d:
            pts, lbl = pick(rng, self.n_vol, d["vol_points"], d["vol_label"])
            if self.n_near:
                near_pts, near_lbl = pick(rng, self.n_near, d["near_points"], d["near_label"])
                pts, lbl = np.concatenate([pts, near_pts]), np.concatenate([lbl, near_lbl])

        surface = torch.from_numpy(surface.astype(np.float32) * scale)
        pts = torch.from_numpy(pts.astype(np.float32))
        lbl = torch.from_numpy(lbl.astype(np.float32))
        if self.augment:
            surface, pts = axis_scaling(surface, pts)
        return surface, pts, lbl
