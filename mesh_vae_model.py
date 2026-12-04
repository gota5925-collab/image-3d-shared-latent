# Modified from 3DShape2VecSet (https://github.com/1zb/3DShape2VecSet)
# Copyright 2023 Biao Zhang. Released under the MIT License (see LICENSE_3DShape2VecSet).
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class DropPath(nn.Module):
    def __init__(self, p=0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0.0:
            return x
        keep = x.new_empty(x.shape[0], *([1] * (x.dim() - 1))).bernoulli_(1 - self.p)
        return x * keep / (1 - self.p)


class PreNorm(nn.Module):
    def __init__(self, dim, fn, context_dim=None):
        super().__init__()
        self.fn = fn
        self.norm = nn.LayerNorm(dim)
        self.norm_context = nn.LayerNorm(context_dim) if context_dim else None

    def forward(self, x, **kwargs):
        if self.norm_context is not None:
            kwargs["context"] = self.norm_context(kwargs["context"])
        return self.fn(self.norm(x), **kwargs)


class GEGLU(nn.Module):
    def forward(self, x):
        x, gate = x.chunk(2, dim=-1)
        return x * F.gelu(gate)


class FeedForward(nn.Module):
    def __init__(self, dim, mult=4, drop_path=0.0):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, dim * mult * 2), GEGLU(), nn.Linear(dim * mult, dim))
        self.drop_path = DropPath(drop_path)

    def forward(self, x):
        return self.drop_path(self.net(x))


class Attention(nn.Module):
    def __init__(self, query_dim, context_dim=None, heads=8, dim_head=64, drop_path=0.0):
        super().__init__()
        self.heads = heads
        self.to_q = nn.Linear(query_dim, heads * dim_head, bias=False)
        self.to_kv = nn.Linear(context_dim or query_dim, heads * dim_head * 2, bias=False)
        self.to_out = nn.Linear(heads * dim_head, query_dim)
        self.drop_path = DropPath(drop_path)

    def forward(self, x, context=None):
        context = x if context is None else context
        q = self.to_q(x)
        k, v = self.to_kv(context).chunk(2, dim=-1)
        q, k, v = (t.unflatten(-1, (self.heads, -1)).transpose(1, 2) for t in (q, k, v))
        out = F.scaled_dot_product_attention(q, k, v)
        return self.drop_path(self.to_out(out.transpose(1, 2).flatten(2)))


class PointEmbed(nn.Module):
    def __init__(self, hidden_dim=48, dim=512):
        super().__init__()
        e = 2.0 ** torch.arange(hidden_dim // 6) * math.pi
        self.register_buffer("basis", torch.block_diag(e, e, e))
        self.mlp = nn.Linear(hidden_dim + 3, dim)

    def forward(self, x):
        proj = x @ self.basis
        return self.mlp(torch.cat([proj.sin(), proj.cos(), x], dim=-1))


class MeshVAE(nn.Module):
    def __init__(self, dim=512, num_latents=512, latent_dim=8, depth=24, heads=8, dim_head=64):
        super().__init__()
        self.latent_queries = nn.Parameter(torch.randn(num_latents, dim) * 0.02)
        self.point_embed = PointEmbed(dim=dim)
        self.cross_attend_blocks = nn.ModuleList([
            PreNorm(dim, Attention(dim, dim, heads=1, dim_head=dim), context_dim=dim),
            PreNorm(dim, FeedForward(dim)),
        ])
        self.mean_fc = nn.Linear(dim, latent_dim)
        self.logvar_fc = nn.Linear(dim, latent_dim)

        self.proj = nn.Linear(latent_dim, dim)
        self.layers = nn.ModuleList([
            nn.ModuleList([
                PreNorm(dim, Attention(dim, heads=heads, dim_head=dim_head, drop_path=0.1)),
                PreNorm(dim, FeedForward(dim, drop_path=0.1)),
            ])
            for _ in range(depth)
        ])
        self.decoder_cross_attn = PreNorm(dim, Attention(dim, dim, heads=1, dim_head=dim), context_dim=dim)
        self.to_outputs = nn.Linear(dim, 1)

    def encode(self, pc):
        q = self.latent_queries.expand(pc.shape[0], -1, -1)
        cross_attn, cross_ff = self.cross_attend_blocks
        x = cross_attn(q, context=self.point_embed(pc)) + q
        x = cross_ff(x) + x
        return self.mean_fc(x), self.logvar_fc(x).clamp(-30.0, 20.0)

    def decode(self, z, queries):
        x = self.proj(z)
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        out = self.decoder_cross_attn(self.point_embed(queries), context=x)
        return self.to_outputs(out).squeeze(-1)

    def forward(self, pc, queries):
        mean, logvar = self.encode(pc)
        z = mean + torch.randn_like(mean) * (0.5 * logvar).exp() if self.training else mean
        kl = 0.5 * (mean.pow(2) + logvar.exp() - 1.0 - logvar).mean(dim=(1, 2))
        return self.decode(z, queries), kl

    @torch.no_grad()
    def init_queries_from_grid(self):
        n = round(self.latent_queries.shape[0] ** (1 / 3))
        c = (torch.arange(n) + 0.5) / n * 2 - 1
        grid = torch.stack(torch.meshgrid(c, c, c, indexing="ij"), dim=-1).reshape(1, -1, 3)
        self.latent_queries.copy_(self.point_embed(grid.to(self.latent_queries.device))[0])
