import torch
import torch.nn as nn
import torch.nn.functional as F

from image_vae_model import ImageVAE
from mesh_vae_model import MeshVAE


def freeze(model, device):
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_image_vae(ckpt_path, device="cuda"):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = ImageVAE(latent_dim=ck["args"].get("latent_dim", 4096))
    model.load_state_dict(ck["model"])
    return freeze(model, device)


def load_mesh_vae(ckpt_path, device="cuda"):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = MeshVAE()
    model.load_state_dict(ck["model"])
    return freeze(model, device)


@torch.no_grad()
def encode_mesh_mu(model, pc):
    return model.encode(pc)[0]


def decode_mesh(model, z, queries):
    return model.decode(z, queries)


def unit_scale(x):
    return F.layer_norm(x, (x.shape[-1],))


class ImageProj(nn.Module):
    def __init__(self, in_dim=4096, hidden=4096, d_s=4096):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU(), nn.Linear(hidden, d_s))

    def forward(self, mu):
        return unit_scale(self.net(mu))


class ImageBack(nn.Module):
    def __init__(self, d_s=4096, hidden=4096, out_dim=4096):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_s, hidden), nn.SiLU(), nn.Linear(hidden, out_dim))

    def forward(self, s):
        return self.net(s)


class Attention(nn.Module):
    def __init__(self, dim, heads=8):
        super().__init__()
        self.heads = heads
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_kv = nn.Linear(dim, 2 * dim, bias=False)
        self.to_out = nn.Linear(dim, dim)

    def forward(self, x, ctx=None):
        ctx = x if ctx is None else ctx
        B, N, D = x.shape
        M, h = ctx.shape[1], self.heads
        q = self.to_q(x).view(B, N, h, D // h).transpose(1, 2)
        k, v = self.to_kv(ctx).chunk(2, dim=-1)
        k = k.reshape(B, M, h, D // h).transpose(1, 2)
        v = v.reshape(B, M, h, D // h).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v)
        return self.to_out(o.transpose(1, 2).reshape(B, N, D))


class FeedForward(nn.Module):
    def __init__(self, dim, mult=4):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, dim * mult), nn.GELU(), nn.Linear(dim * mult, dim))

    def forward(self, x):
        return self.net(x)


class SelfBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.n1, self.attn = nn.LayerNorm(dim), Attention(dim, heads)
        self.n2, self.ff = nn.LayerNorm(dim), FeedForward(dim)

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.ff(self.n2(x))


class PoolBlock(nn.Module):
    def __init__(self, dim, heads, n_queries):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(n_queries, dim) * 0.02)
        self.nq, self.nc, self.attn = nn.LayerNorm(dim), nn.LayerNorm(dim), Attention(dim, heads)
        self.n2, self.ff = nn.LayerNorm(dim), FeedForward(dim)

    def forward(self, tokens):
        q = self.queries.unsqueeze(0).expand(tokens.shape[0], -1, -1)
        x = q + self.attn(self.nq(q), self.nc(tokens))
        return x + self.ff(self.n2(x))


class MeshProj(nn.Module):
    def __init__(self, d_s=4096, n_tok=512, tok_dim=8, dim=256, depth=4, heads=8, n_queries=16):
        super().__init__()
        self.embed = nn.Linear(tok_dim, dim)
        self.pos = nn.Parameter(torch.randn(n_tok, dim) * 0.02)
        self.blocks = nn.ModuleList([SelfBlock(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.pooler = PoolBlock(dim, heads, n_queries)
        self.out = nn.Linear(n_queries * dim, d_s)

    def forward(self, z):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            x = self.embed(z.float()) + self.pos
            for blk in self.blocks:
                x = blk(x)
            x = self.pooler(self.norm(x))
        return unit_scale(self.out(x.float().flatten(1)))


class MeshBack(nn.Module):
    def __init__(self, d_s=4096, hidden=4096, n_tok=512, tok_dim=8):
        super().__init__()
        self.n_tok, self.tok_dim = n_tok, tok_dim
        self.net = nn.Sequential(nn.Linear(d_s, hidden), nn.SiLU(), nn.Linear(hidden, n_tok * tok_dim))

    def forward(self, s):
        return self.net(s).view(-1, self.n_tok, self.tok_dim)


class Stage2(nn.Module):
    def __init__(self, d_s=4096, hidden=4096, attn_dim=256, attn_depth=4, attn_heads=8, attn_queries=16):
        super().__init__()
        self.f_i = ImageProj(4096, hidden, d_s)
        self.f_m = MeshProj(d_s, dim=attn_dim, depth=attn_depth, heads=attn_heads, n_queries=attn_queries)
        self.g_i = ImageBack(d_s, hidden, 4096)
        self.g_m = MeshBack(d_s, hidden)


def pair_dist(a, b):
    a, b = a.float(), b.float()
    d2 = a.pow(2).sum(-1, keepdim=True) + b.pow(2).sum(-1).unsqueeze(0) - 2.0 * a @ b.t()
    return d2.clamp_min(0.0) / a.shape[-1]


def triplet_loss(s_m, s_i, margin):
    D = pair_dist(s_m, s_i)
    pos = D.diag()
    off = ~torch.eye(D.shape[0], dtype=torch.bool, device=D.device)
    terms = torch.cat([(pos.unsqueeze(1) - D + margin).clamp_min(0.0)[off],
                       (pos.unsqueeze(0) - D + margin).clamp_min(0.0)[off]])
    return terms.sum() / (terms > 0).sum().clamp_min(1)


def latent_loss(pred, target, var):
    return ((pred.float() - target.float()).pow(2) / var).mean()


def occ_bce(logits, labels, n_vol, near_w=0.1):
    bce = F.binary_cross_entropy_with_logits(logits.float(), labels.float(), reduction="none")
    return bce[:, :n_vol].mean() + near_w * bce[:, n_vol:].mean()


@torch.no_grad()
def occ_iou(logits, labels):
    pred, gt = logits > 0, labels > 0.5
    return (pred & gt).sum(-1).float() / (pred | gt).sum(-1).float().clamp_min(1.0)


@torch.no_grad()
def retrieval(D, ks=(1, 5)):
    pos = D.diag()
    rank_m2i = (D < pos.unsqueeze(1)).sum(1)
    rank_i2m = (D < pos.unsqueeze(0)).sum(0)
    out = {}
    for k in ks:
        out[f"i2m_R@{k}"] = (rank_i2m < k).float().mean().item()
        out[f"m2i_R@{k}"] = (rank_m2i < k).float().mean().item()
    return out
