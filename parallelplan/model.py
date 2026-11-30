"""Llama-style decoder (RMSNorm, causal attention, SwiGLU MLP, no RoPE). Plain PyTorch.
Submodule names are kept stable so the reference and parallel models have identical parameter names.
Head counts are written as -1 in reshapes so tensor-parallel local shards reshape correctly."""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import DTensor, Replicate, Shard


def seq_scatter(h, tp_mesh):
    """Replicated (B,T,D) -> DTensor sharded on the sequence dim. Differentiable."""
    return DTensor.from_local(h, tp_mesh, [Replicate()]).redistribute(tp_mesh, [Shard(1)])


def seq_gather(h, tp_mesh):
    """Sequence-sharded DTensor -> plain full (B,T,D) on every rank. Differentiable."""
    return h.full_tensor()


@dataclass
class Cfg:
    vocab: int = 128
    dim: int = 64
    heads: int = 4
    layers: int = 4
    hidden: int = 128
    seq: int = 16


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.hd = cfg.dim // cfg.heads
        self.wq = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.wk = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.wv = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.wo = nn.Linear(cfg.dim, cfg.dim, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, -1, self.hd).transpose(1, 2)
        k = self.wk(x).view(B, T, -1, self.hd).transpose(1, 2)
        v = self.wv(x).view(B, T, -1, self.hd).transpose(1, 2)
        s = q @ k.transpose(-2, -1) / self.hd ** 0.5
        causal = torch.ones_like(s).tril()          # explicit mask: CPU SDPA has no DTensor sharding rule
        s = s.masked_fill(causal == 0, float("-inf"))
        o = s.softmax(-1) @ v
        return self.wo(o.transpose(1, 2).reshape(B, T, -1))


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.w1 = nn.Linear(cfg.dim, cfg.hidden, bias=False)
        self.w3 = nn.Linear(cfg.dim, cfg.hidden, bias=False)
        self.w2 = nn.Linear(cfg.hidden, cfg.dim, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.dim)
        self.attn = Attention(cfg)
        self.mlp_norm = RMSNorm(cfg.dim)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.attn_norm(x))
        return x + self.mlp(self.mlp_norm(x))


class Model(nn.Module):
    def __init__(self, cfg=Cfg()):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab, cfg.dim)
        self.layers = nn.ModuleDict({str(i): Block(cfg) for i in range(cfg.layers)})
        self.norm = RMSNorm(cfg.dim)
        self.head = nn.Linear(cfg.dim, cfg.vocab, bias=False)

    def forward(self, tokens, sp_mesh=None):
        h = self.tok_emb(tokens)
        if sp_mesh is not None:
            h = seq_scatter(h, sp_mesh)
        for blk in self.layers.values():
            h = blk(h)
        h = self.norm(h)
        if sp_mesh is not None:
            h = seq_gather(h, sp_mesh)
        return self.head(h)


class Stage(nn.Module):
    """A contiguous pipeline slice. Keeps the full model's submodule names (e.g. layers.2.attn.wq)."""

    def __init__(self, full: Model, layer_keys, first: bool, last: bool):
        super().__init__()
        self.first, self.last = first, last
        if first:
            self.tok_emb = full.tok_emb
        self.layers = nn.ModuleDict({k: full.layers[k] for k in layer_keys})
        if last:
            self.norm = full.norm
            self.head = full.head

    def forward(self, x):
        h = self.tok_emb(x) if self.first else x
        for blk in self.layers.values():
            h = blk(h)
        return self.head(self.norm(h)) if self.last else h
