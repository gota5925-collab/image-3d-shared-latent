# Adapted from 3DShape2VecSet (https://github.com/1zb/3DShape2VecSet)
# Copyright 2023 Biao Zhang. Released under the MIT License (see LICENSE_3DShape2VecSet).
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from mesh_vae_data import ShapeNetOcc
from mesh_vae_model import MeshVAE


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default="data")
    p.add_argument("--out", default="runs/mesh_vae")
    p.add_argument("--init", default="")
    p.add_argument("--resume", default="")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--n_points", type=int, default=1024)
    p.add_argument("--val_points", type=int, default=4096)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--min_lr", type=float, default=1e-6)
    p.add_argument("--warmup_epochs", type=int, default=5)
    p.add_argument("--near_weight", type=float, default=0.1)
    p.add_argument("--beta", type=float, default=1e-3)
    p.add_argument("--val_every", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def lr_at(step, total, warmup, args):
    if step < warmup:
        return args.lr * (step + 1) / warmup
    t = min((step - warmup) / max(1, total - warmup), 1.0)
    return args.min_lr + (args.lr - args.min_lr) * 0.5 * (1.0 + math.cos(math.pi * t))


def occ_iou(logits, labels):
    pred, gt = logits >= 0, labels > 0.5
    return (pred & gt).sum(1).float() / (pred | gt).sum(1).clamp(min=1).float()


def forward_batch(model, batch, args, device):
    surface, pts, lbl = (t.to(device, non_blocking=True) for t in batch)
    logits, kl = model(surface, pts)
    n = args.n_points
    vol = F.binary_cross_entropy_with_logits(logits[:, :n], lbl[:, :n])
    near = F.binary_cross_entropy_with_logits(logits[:, n:], lbl[:, n:])
    kl = kl.mean()
    loss = vol + args.near_weight * near + args.beta * kl
    logs = {"loss": loss.item(), "vol": vol.item(), "near": near.item(), "kl": kl.item(),
            "iou": occ_iou(logits[:, :n], lbl[:, :n]).mean().item()}
    return loss, logs


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    ious, bces = [], []
    for batch in loader:
        surface, pts, lbl = (t.to(device, non_blocking=True) for t in batch)
        logits, _ = model(surface, pts)
        ious.append(occ_iou(logits, lbl).cpu())
        bces.append(F.binary_cross_entropy_with_logits(logits, lbl, reduction="none").mean(1).cpu())
    model.train()
    return {"iou": torch.cat(ious).mean().item(), "bce": torch.cat(bces).mean().item()}


def main():
    args = parse_args()
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    train_ds = ShapeNetOcc(args.data_root, "train", n_vol=args.n_points, n_near=args.n_points, augment=True)
    val_ds = ShapeNetOcc(args.data_root, "val", n_vol=args.val_points, n_near=0)
    print(f"train {len(train_ds)} / val {len(val_ds)} shapes")
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, drop_last=True,
                              num_workers=args.workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                            num_workers=args.workers, pin_memory=True)

    model = MeshVAE()
    if args.init:
        ck = torch.load(args.init, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(ck["model"], strict=False)
        print(f"init from {args.init}  missing {missing}  unexpected {unexpected}")
        if "latent_queries" in missing:
            model.init_queries_from_grid()
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = args.epochs * len(train_loader)
    warmup = args.warmup_epochs * len(train_loader)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(json.dumps(vars(args), indent=1))
    writer = SummaryWriter(str(out_dir / "tb"))

    start_epoch, step, best = 0, 0, -1.0
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start_epoch, step, best = ck["epoch"] + 1, ck["step"], ck["best"]

    for epoch in range(start_epoch, args.epochs):
        model.train()
        win, n = defaultdict(float), 0
        for batch in train_loader:
            lr = lr_at(step, total, warmup, args)
            for g in opt.param_groups:
                g["lr"] = lr

            loss, logs = forward_batch(model, batch, args, device)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1

            for k, v in logs.items():
                win[k] += v
            n += 1
            if step % 50 == 0:
                for k, v in win.items():
                    writer.add_scalar(f"train/{k}", v / n, step)
                writer.add_scalar("train/lr", lr, step)
                print(f"[ep {epoch} | {step}/{total}] " + "  ".join(f"{k} {v / n:.4f}" for k, v in win.items()))
                win, n = defaultdict(float), 0

        ckpt = {"model": model.state_dict(), "args": vars(args), "epoch": epoch}
        if (epoch + 1) % args.val_every == 0 or epoch + 1 == args.epochs:
            res = validate(model, val_loader, device)
            for k, v in res.items():
                writer.add_scalar(f"val/{k}", v, epoch)
            print(f"[val ep {epoch}] " + "  ".join(f"{k} {v:.4f}" for k, v in res.items()))
            ckpt["val"] = res
            if res["iou"] > best:
                best = res["iou"]
                torch.save(ckpt, out_dir / "checkpoint-best.pth")
        torch.save({**ckpt, "optimizer": opt.state_dict(), "step": step, "best": best},
                   out_dir / "checkpoint-last.pth")

    writer.close()


if __name__ == "__main__":
    main()
