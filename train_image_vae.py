import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from image_vae_data import ImageVAEDataset, build_index, prepare_batch
from image_vae_model import ImageVAE, eval_metrics, kl_loss, recon_losses, view_invariance_loss


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--tex_root", default="data/render256")
    p.add_argument("--uni_root", default="data/render256_uniform")
    p.add_argument("--lst_root", default="data/ShapeNetV2_point")
    p.add_argument("--out", default="runs/image_vae")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--latent_dim", type=int, default=4096)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--n_targets", type=int, default=4)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--min_lr", type=float, default=1e-6)
    p.add_argument("--warmup_steps", type=int, default=2000)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--lambda_rgb", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=1e-3)
    p.add_argument("--lambda_inv", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", default="")
    return p.parse_args()


def lr_at(step, total, args):
    if step < args.warmup_steps:
        return args.lr * (step + 1) / args.warmup_steps
    t = min((step - args.warmup_steps) / max(1, total - args.warmup_steps), 1.0)
    return args.min_lr + (args.lr - args.min_lr) * 0.5 * (1.0 + math.cos(math.pi * t))


def source_index(B, T, device):
    k = torch.arange(B, device=device).repeat_interleave(T)
    from_b = (torch.arange(T, device=device) >= T // 2).long().repeat(B)
    return k * 2 + from_b


def forward_batch(model, batch, args, device, sample=True):
    inp, tgt, cam = batch
    B, T = tgt.shape[0], tgt.shape[1]
    x, tgt_rgb, tgt_a, cam = prepare_batch(inp, tgt, cam, device)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        mu, logvar = model.encode(x)
        z = model.reparameterize(mu, logvar) if sample else mu
        out = model.decode(z[source_index(B, T, device)], cam)

    bce, l1 = recon_losses(out, tgt_rgb, tgt_a)
    kl = kl_loss(mu, logvar)
    mu2 = mu.float().view(B, 2, -1)
    linv = view_invariance_loss(mu2[:, 0], mu2[:, 1])
    loss = bce + args.lambda_rgb * l1 + args.beta * kl + args.lambda_inv * linv
    logs = {"loss": loss.item(), "bce": bce.item(), "l1": l1.item(), "kl": kl.item(), "linv": linv.item()}
    return loss, logs, out, tgt_rgb, tgt_a, mu2


@torch.no_grad()
def validate(model, loader, args, device):
    model.eval()
    sums, n = defaultdict(float), 0
    mus_a, mus_b = [], []
    for batch in loader:
        _, logs, out, tgt_rgb, tgt_a, mu2 = forward_batch(model, batch, args, device, sample=False)
        B = mu2.shape[0]
        iou, psnr = eval_metrics(out, tgt_rgb, tgt_a)
        for k in ("bce", "l1", "kl"):
            sums[k] += logs[k] * B
        sums["iou"] += iou.item() * B
        sums["psnr"] += psnr.item() * B
        n += B
        mus_a.append(mu2[:, 0].cpu())
        mus_b.append(mu2[:, 1].cpu())

    res = {k: v / n for k, v in sums.items()}
    res["linv"] = view_invariance_loss(torch.cat(mus_a), torch.cat(mus_b)).item()
    res["recon"] = res["bce"] + args.lambda_rgb * res["l1"]
    model.train()
    return res


def main():
    args = parse_args()
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    train_entries = build_index(args.tex_root, args.uni_root, args.lst_root, "train")
    val_entries = build_index(args.tex_root, args.uni_root, args.lst_root, "val")
    print(f"train {len(train_entries)} / val {len(val_entries)} shapes")

    train_ds = ImageVAEDataset(train_entries, args.tex_root, args.uni_root, args.n_targets, train=True)
    val_ds = ImageVAEDataset(val_entries, args.tex_root, args.uni_root, args.n_targets, train=False,
                             seed=args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, drop_last=True,
                              num_workers=args.workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                            num_workers=args.workers, pin_memory=True)

    model = ImageVAE(latent_dim=args.latent_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    total = args.epochs * len(train_loader)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(json.dumps(vars(args), indent=1))
    writer = SummaryWriter(str(out_dir / "tb"))

    start_epoch, step, best = 0, 0, float("inf")
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start_epoch, step, best = ck["epoch"] + 1, ck["step"], ck["best"]

    for epoch in range(start_epoch, args.epochs):
        model.train()
        win, n = defaultdict(float), 0
        for batch in train_loader:
            lr = lr_at(step, total, args)
            for g in opt.param_groups:
                g["lr"] = lr

            loss, logs, *_ = forward_batch(model, batch, args, device)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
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

        res = validate(model, val_loader, args, device)
        for k, v in res.items():
            writer.add_scalar(f"val/{k}", v, epoch)
        print(f"[val ep {epoch}] " + "  ".join(f"{k} {v:.4f}" for k, v in res.items()))

        ckpt = {"model": model.state_dict(), "args": vars(args), "epoch": epoch, "val": res}
        if res["recon"] < best:
            best = res["recon"]
            torch.save(ckpt, out_dir / "checkpoint-best.pth")
        torch.save({**ckpt, "optimizer": opt.state_dict(), "step": step, "best": best},
                   out_dir / "checkpoint-last.pth")

    writer.close()


if __name__ == "__main__":
    main()
