import argparse
import json
from pathlib import Path

import numpy as np
import torch
from numpy.lib.format import open_memmap
from torch.utils.data import DataLoader, Dataset

from image_vae_data import build_index, load_png
from stage2_model import encode_mesh_mu, load_image_vae, load_mesh_vae


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--tex_root", default="data/render256")
    p.add_argument("--uni_root", default="data/render256_uniform")
    p.add_argument("--lst_root", default="data/ShapeNetV2_point")
    p.add_argument("--point_root", default="data/ShapeNetV2_point")
    p.add_argument("--surface_root", default="data/ShapeNetV2_watertight")
    p.add_argument("--image_ckpt", default="runs/image_vae/checkpoint-best.pth")
    p.add_argument("--mesh_ckpt", required=True)
    p.add_argument("--out", default="data/stage2")
    p.add_argument("--img_views", type=int, default=8)
    p.add_argument("--mesh_variants", type=int, default=4)
    p.add_argument("--pc_size", type=int, default=2048)
    p.add_argument("--n_vol", type=int, default=8192)
    p.add_argument("--n_near", type=int, default=8192)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def mesh_files(e, args):
    point = Path(args.point_root) / e["cat"] / f"{e['model']}.npz"
    surface = Path(args.surface_root) / e["cat"] / "4_pointcloud" / f"{e['model']}.npz"
    return point, surface


class ShapeData(Dataset):
    def __init__(self, entries, args):
        self.entries, self.args = entries, args

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, i):
        e, a = self.entries[i], self.args
        tex_dir = Path(a.tex_root) / e["cat"] / e["model"]
        imgs = np.stack([load_png(tex_dir / f) for f in e["files"]])

        rng = np.random.default_rng([a.seed, i])
        point, surface = mesh_files(e, a)
        with np.load(surface) as d:
            surf = d["points"]
        scale_file = point.with_suffix(".npy")
        scale = float(np.load(scale_file)) if scale_file.is_file() else 1.0
        pcs = np.stack([surf[rng.choice(len(surf), a.pc_size, replace=False)] for _ in range(a.mesh_variants)])

        with np.load(point) as d:
            vi = rng.choice(len(d["vol_points"]), a.n_vol, replace=False)
            ni = rng.choice(len(d["near_points"]), a.n_near, replace=False)
            pts = np.concatenate([d["vol_points"][vi], d["near_points"][ni]])
            lbl = np.concatenate([d["vol_label"][vi], d["near_label"][ni]])

        return (i, torch.from_numpy(imgs), torch.from_numpy((pcs * scale).astype(np.float32)),
                torch.from_numpy(pts.astype(np.float16)), torch.from_numpy(lbl.astype(np.uint8)))


def variance(a):
    return np.maximum(np.asarray(a, dtype=np.float64).var(axis=0, ddof=1), 1e-6).astype(np.float32)


@torch.no_grad()
def export_split(split, img_vae, mesh_vae, args, device):
    entries = [e for e in build_index(args.tex_root, args.uni_root, args.lst_root, split)
               if all(f.is_file() for f in mesh_files(e, args))]
    out = Path(args.out) / split
    out.mkdir(parents=True, exist_ok=True)
    N, V, K, Q = len(entries), args.img_views, args.mesh_variants, args.n_vol + args.n_near
    arrays = {
        "img_mu": open_memmap(out / "img_mu.npy", "w+", np.float16, (N, V, 4096)),
        "img_mu_mean": open_memmap(out / "img_mu_mean.npy", "w+", np.float32, (N, 4096)),
        "mesh_mu": open_memmap(out / "mesh_mu.npy", "w+", np.float16, (N, K, 512, 8)),
        "occ_pts": open_memmap(out / "occ_pts.npy", "w+", np.float16, (N, Q, 3)),
        "occ_lbl": open_memmap(out / "occ_lbl.npy", "w+", np.uint8, (N, Q)),
    }

    loader = DataLoader(ShapeData(entries, args), batch_size=args.batch, num_workers=args.workers)
    for b, (idx, imgs, pcs, pts, lbl) in enumerate(loader):
        ii, B = idx.numpy(), len(idx)
        x = imgs.to(device).float().div_(255.0)
        x = (x[..., :3] * x[..., 3:4] + (1.0 - x[..., 3:4])) * 2.0 - 1.0
        x = x.flatten(0, 1).permute(0, 3, 1, 2).contiguous()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            mu, _ = img_vae.encode(x)
        mu = mu.float().view(B, -1, mu.shape[-1])
        arrays["img_mu"][ii] = mu[:, :V].half().cpu().numpy()
        arrays["img_mu_mean"][ii] = mu.mean(dim=1).cpu().numpy()

        mesh_mu = encode_mesh_mu(mesh_vae, pcs.to(device).flatten(0, 1))
        arrays["mesh_mu"][ii] = mesh_mu.view(B, K, 512, 8).half().cpu().numpy()
        arrays["occ_pts"][ii] = pts.numpy()
        arrays["occ_lbl"][ii] = lbl.numpy()
        if b % 100 == 0:
            print(f"{split}: {min((b + 1) * args.batch, N)}/{N}", flush=True)

    for a in arrays.values():
        a.flush()
    meta = {"items": [{"cat": e["cat"], "model": e["model"]} for e in entries], "valid": [True] * N,
            "img_views": V, "mesh_variants": K, "n_vol": args.n_vol, "n_near": args.n_near}
    (out / "index.json").write_text(json.dumps(meta))
    if split == "train":
        np.save(out / "img_var.npy", variance(arrays["img_mu_mean"]))
        np.save(out / "mesh_var.npy", variance(arrays["mesh_mu"][:, 0]))


def main():
    args = parse_args()
    device = torch.device("cuda")
    img_vae = load_image_vae(args.image_ckpt, device)
    mesh_vae = load_mesh_vae(args.mesh_ckpt, device)
    for split in ("train", "val"):
        export_split(split, img_vae, mesh_vae, args, device)


if __name__ == "__main__":
    main()
