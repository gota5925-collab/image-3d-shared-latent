import torch
import torch.nn as nn
import torch.nn.functional as F


def Norm(c):
    return nn.GroupNorm(32, c, eps=1e-6)


class ResBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.norm1 = Norm(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.norm2 = Norm(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return self.skip(x) + h


class Downsample(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


class Encoder(nn.Module):
    def __init__(self, in_ch=3, ch=(64, 128, 256, 512), n_res=2, n_extra_down=2,
                 latent_dim=4096, flat_ch=512, img_size=256):
        super().__init__()
        self.conv_in = nn.Conv2d(in_ch, ch[0], 3, padding=1)
        blocks, c = [], ch[0]
        for co in ch:
            for _ in range(n_res):
                blocks.append(ResBlock(c, co))
                c = co
            blocks.append(Downsample(c))
        self.down = nn.ModuleList(blocks)
        self.mid = nn.ModuleList([ResBlock(c, c), ResBlock(c, c)])
        self.extra = nn.ModuleList([Downsample(c) for _ in range(n_extra_down)])
        self.norm_out = Norm(c)
        self.conv_out = nn.Conv2d(c, flat_ch, 3, padding=1)

        self.final_hw = img_size // (2 ** (len(ch) + n_extra_down))
        self.fc = nn.Linear(flat_ch * self.final_hw * self.final_hw, 2 * latent_dim)

    def forward(self, x):
        h = self.conv_in(x)
        for blk in self.down:
            h = blk(h)
        for blk in self.mid:
            h = blk(h)
        for i, d in enumerate(self.extra):
            h = d(h if i == 0 else F.silu(h))
        h = self.conv_out(F.silu(self.norm_out(h)))
        mu, logvar = self.fc(h.flatten(1)).chunk(2, dim=-1)
        return mu, logvar.clamp(-30.0, 20.0)


class CameraEmbed(nn.Module):
    def __init__(self, cam_dim=64, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, hidden), nn.SiLU(), nn.Linear(hidden, cam_dim))

    def forward(self, c):
        return self.net(c)


class Decoder(nn.Module):
    def __init__(self, latent_dim=4096, cam_dim=64, ch=(64, 128, 256, 512), n_res=2,
                 n_extra_up=2, out_ch=4, start_hw=4):
        super().__init__()
        c = ch[-1]
        self.start_hw, self.c0 = start_hw, c
        self.cam = CameraEmbed(cam_dim)
        self.fc = nn.Linear(latent_dim + cam_dim, c * start_hw * start_hw)
        self.extra = nn.ModuleList([Upsample(c) for _ in range(n_extra_up)])
        self.mid = nn.ModuleList([ResBlock(c, c), ResBlock(c, c)])

        blocks = []
        for co in list(reversed(ch[:-1])) + [ch[0]]:
            blocks.append(Upsample(c))
            for _ in range(n_res):
                blocks.append(ResBlock(c, co))
                c = co
        self.up = nn.ModuleList(blocks)
        self.norm_out = Norm(c)
        self.conv_out = nn.Conv2d(c, out_ch, 3, padding=1)

    def forward(self, z, cam):
        h = self.fc(torch.cat([z, self.cam(cam)], dim=-1))
        h = h.view(-1, self.c0, self.start_hw, self.start_hw)
        for i, u in enumerate(self.extra):
            h = u(h if i == 0 else F.silu(h))
        for blk in self.mid:
            h = blk(h)
        for blk in self.up:
            h = blk(h)
        return self.conv_out(F.silu(self.norm_out(h)))


class ImageVAE(nn.Module):
    def __init__(self, latent_dim=4096, cam_dim=64, ch=(64, 128, 256, 512), n_res=2,
                 flat_ch=512, img_size=256):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = Encoder(3, ch, n_res, 2, latent_dim, flat_ch, img_size)
        self.decoder = Decoder(latent_dim, cam_dim, ch, n_res, 2, 4, self.encoder.final_hw)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z, cam):
        return self.decoder(z, cam)

    @staticmethod
    def reparameterize(mu, logvar):
        return mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)


def recon_losses(out, tgt_rgb, tgt_a):
    out = out.float()
    rgb, logit = out[:, :3], out[:, 3]
    bce = F.binary_cross_entropy_with_logits(logit, tgt_a)
    w = tgt_a.unsqueeze(1)
    num = ((rgb - tgt_rgb).abs() * w).sum(dim=(1, 2, 3))
    den = (w.sum(dim=(1, 2, 3)) * 3.0).clamp_min(1.0)
    l1 = (num / den).mean()
    return bce, l1


def kl_loss(mu, logvar):
    mu, logvar = mu.float(), logvar.float()
    return 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar).mean()


def view_invariance_loss(mu_a, mu_b, eps=1e-8):
    mu_a, mu_b = mu_a.float(), mu_b.float()
    num = (mu_a - mu_b).pow(2).sum(dim=-1).mean()
    V = torch.cat([mu_a, mu_b], dim=0).var(dim=0, unbiased=True).sum()
    return num / (2.0 * V + eps)


@torch.no_grad()
def eval_metrics(out, tgt_rgb, tgt_a):
    out = out.float()
    rgb, prob = out[:, :3].clamp(0.0, 1.0), torch.sigmoid(out[:, 3])
    pred_m, gt_m = prob > 0.5, tgt_a > 0.5
    inter = (pred_m & gt_m).sum(dim=(1, 2)).float()
    union = (pred_m | gt_m).sum(dim=(1, 2)).float().clamp_min(1.0)
    iou = (inter / union).mean()

    w = tgt_a.unsqueeze(1)
    mse = ((rgb - tgt_rgb).pow(2) * w).sum(dim=(1, 2, 3)) / (w.sum(dim=(1, 2, 3)) * 3.0).clamp_min(1.0)
    psnr = (10.0 * torch.log10(1.0 / mse.clamp_min(1e-10))).mean()
    return iou, psnr


def composite_on_white(out):
    out = out.float()
    a = torch.sigmoid(out[:, 3:4])
    return out[:, :3].clamp(0.0, 1.0) * a + (1.0 - a)
