import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter

from stage2_model import (Stage2, decode_mesh, latent_loss, load_mesh_vae, occ_bce, occ_iou, pair_dist,
                          retrieval, triplet_loss)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/stage2")
    p.add_argument("--mesh_ckpt", required=True)
    p.add_argument("--out", default="runs/stage2")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--dec_batch", type=int, default=16)
    p.add_argument("--n_vol", type=int, default=1024)
    p.add_argument("--n_near", type=int, default=1024)
    p.add_argument("--margin", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--min_lr", type=float, default=1e-6)
    p.add_argument("--warmup_steps", type=int, default=500)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--iou_every", type=int, default=5)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", default="")
    return p.parse_args()


class Latents(Dataset):
    def __init__(self, root, train, n_vol, n_near):
        self.root = Path(root)
        meta = json.loads((self.root / "index.json").read_text())
        self.idx = np.where(np.array(meta["valid"], dtype=bool))[0]
        self.V, self.K = meta["img_views"], meta["mesh_variants"]
        self.sv, self.sn = meta["n_vol"], meta["n_near"]
        self.train, self.n_vol, self.n_near = train, n_vol, n_near
        self.mm = None

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, j):
        if self.mm is None:
            self.mm = {k: np.load(self.root / f"{k}.npy", mmap_mode="r")
                       for k in ("img_mu", "img_mu_mean", "mesh_mu", "occ_pts", "occ_lbl")}
        m, i = self.mm, int(self.idx[j])
        rng = np.random.default_rng() if self.train else np.random.default_rng(i)
        v = int(rng.integers(self.V)) if self.train else 0
        k = int(rng.integers(self.K)) if self.train else 0
        sel = np.concatenate([rng.choice(self.sv, self.n_vol, replace=False),
                              self.sv + rng.choice(self.sn, self.n_near, replace=False)])
        return (torch.from_numpy(m["img_mu"][i, v].astype(np.float32)),
                torch.from_numpy(m["img_mu_mean"][i].astype(np.float32)),
                torch.from_numpy(m["mesh_mu"][i, k].astype(np.float32)),
                torch.from_numpy(m["occ_pts"][i][sel].astype(np.float32)),
                torch.from_numpy(m["occ_lbl"][i][sel].astype(np.float32)))


def lr_at(step, total, args):
    if step < args.warmup_steps:
        return args.lr * (step + 1) / args.warmup_steps
    t = min((step - args.warmup_steps) / max(1, total - args.warmup_steps), 1.0)
    return args.min_lr + (args.lr - args.min_lr) * 0.5 * (1.0 + math.cos(math.pi * t))


def compute_losses(net, mesh_vae, batch, img_var, mesh_var, args):
    img, img_mean, mesh, pts, lbl = batch
    s_i, s_m = net.f_i(img), net.f_m(mesh)
    z_mm, z_im = net.g_m(s_m), net.g_m(s_i)

    n = args.dec_batch
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = decode_mesh(mesh_vae, torch.cat([z_mm[:n], z_im[:n]]), torch.cat([pts[:n], pts[:n]]))

    losses = {
        "trip": triplet_loss(s_m, s_i, args.margin),
        "mlat_self": latent_loss(z_mm, mesh, mesh_var),
        "mlat_cross": latent_loss(z_im, mesh, mesh_var),
        "occ_self": occ_bce(logits[:n], lbl[:n], args.n_vol),
        "occ_cross": occ_bce(logits[n:], lbl[:n], args.n_vol),
        "img_self": latent_loss(net.g_i(s_i), img_mean, img_var),
        "img_cross": latent_loss(net.g_i(s_m), img_mean, img_var),
    }
    return sum(losses.values()), losses


@torch.no_grad()
def validate(net, mesh_vae, loader, img_var, mesh_var, args, device, do_iou, n_vol):
    net.eval()
    S_i, S_m, sums, ious, n = [], [], defaultdict(float), defaultdict(list), 0
    for batch in loader:
        img, img_mean, mesh, pts, lbl = [t.to(device, non_blocking=True) for t in batch]
        s_i, s_m = net.f_i(img), net.f_m(mesh)
        z_mm, z_im = net.g_m(s_m), net.g_m(s_i)
        S_i.append(s_i)
        S_m.append(s_m)
        B = img.shape[0]
        sums["mlat_self"] += latent_loss(z_mm, mesh, mesh_var).item() * B
        sums["mlat_cross"] += latent_loss(z_im, mesh, mesh_var).item() * B
        sums["img_self"] += latent_loss(net.g_i(s_i), img_mean, img_var).item() * B
        sums["img_cross"] += latent_loss(net.g_i(s_m), img_mean, img_var).item() * B
        n += B

        if do_iou:
            for c in range(0, B, args.dec_batch):
                sl = slice(c, c + args.dec_batch)
                m = mesh[sl].shape[0]
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    lg = decode_mesh(mesh_vae, torch.cat([mesh[sl], z_mm[sl], z_im[sl]]),
                                     pts[sl, :n_vol].repeat(3, 1, 1)).float()
                for name, part in zip(("native", "self", "cross"), lg.split(m)):
                    ious[name].append(occ_iou(part, lbl[sl, :n_vol]))

    res = {k: v / n for k, v in sums.items()}
    res.update(retrieval(pair_dist(torch.cat(S_m), torch.cat(S_i))))
    res.update({f"iou_{k}": torch.cat(v).mean().item() for k, v in ious.items()})
    net.train()
    return res


def main():
    args = parse_args()
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    root = Path(args.data)
    val_vol = 4096
    train_ds = Latents(root / "train", True, args.n_vol, args.n_near)
    val_ds = Latents(root / "val", False, val_vol, args.n_near)
    img_var = torch.from_numpy(np.load(root / "train" / "img_var.npy")).to(device)
    mesh_var = torch.from_numpy(np.load(root / "train" / "mesh_var.npy")).to(device)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, drop_last=True,
                              num_workers=args.workers, pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                            num_workers=args.workers, pin_memory=True, persistent_workers=True)
    print(f"train {len(train_ds)} / val {len(val_ds)} shapes")

    mesh_vae = load_mesh_vae(args.mesh_ckpt, device)
    net = Stage2().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total = args.epochs * len(train_loader)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(json.dumps(vars(args), indent=1))
    writer = SummaryWriter(str(out_dir / "tb"))

    start_epoch, step, best = 0, 0, -1.0
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start_epoch, step, best = ck["epoch"] + 1, ck["step"], ck["best"]

    for epoch in range(start_epoch, args.epochs):
        win, n = defaultdict(float), 0
        for batch in train_loader:
            batch = [t.to(device, non_blocking=True) for t in batch]
            lr = lr_at(step, total, args)
            for g in opt.param_groups:
                g["lr"] = lr

            loss, losses = compute_losses(net, mesh_vae, batch, img_var, mesh_var, args)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), args.clip)
            opt.step()
            step += 1

            for k, v in losses.items():
                win[k] += v.item()
            n += 1
            if step % 20 == 0:
                for k, v in win.items():
                    writer.add_scalar(f"train/{k}", v / n, step)
                writer.add_scalar("train/lr", lr, step)
                print(f"[ep {epoch} | {step}/{total}] " + "  ".join(f"{k} {v / n:.4f}" for k, v in win.items()))
                win, n = defaultdict(float), 0

        do_iou = (epoch + 1) % args.iou_every == 0 or epoch == args.epochs - 1
        res = validate(net, mesh_vae, val_loader, img_var, mesh_var, args, device, do_iou, val_vol)
        for k, v in res.items():
            writer.add_scalar(f"val/{k}", v, epoch)
        print(f"[val ep {epoch}] " + "  ".join(f"{k} {v:.4f}" for k, v in res.items()))

        ckpt = {"model": net.state_dict(), "args": vars(args), "epoch": epoch, "val": res}
        if do_iou and res["iou_cross"] > best:
            best = res["iou_cross"]
            torch.save(ckpt, out_dir / "checkpoint-best.pth")
        torch.save({**ckpt, "optimizer": opt.state_dict(), "step": step, "best": best},
                   out_dir / "checkpoint-last.pth")

    writer.close()


if __name__ == "__main__":
    main()
