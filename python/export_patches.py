"""
Export-friendly, numerically equivalent replacements for parts of the Beat This! model.

The original modules export fine, but some of their ops are not taken by the XNNPACK
partitioner and then run on ExecuTorch's single-threaded portable kernels between the
delegated segments. These replacements compute the same function with ops XNNPACK takes.
No weights are changed; apply with patch_model(model) after loading.

- Attend: F.scaled_dot_product_attention decomposes into _safe_softmax, whose
  eq/any/logical_not/where checks for fully masked rows (there are no masks here) run on
  (batch * heads, T, T) score tensors. Replaced with softmax(q k^T * scale) v.
- RMSNorm: F.normalize(x) = x / max(||x||, 1e-12) computes the norm with pow + sum.
  Replaced with a matmul of x*x against a ones vector, then rsqrt.
- RotaryEmbedding: cos/sin are recomputed on every call, and rotate_half on interleaved
  pairs uses unbind/stack/cat. Replaced with precomputed cos/sin tables (sliced to the
  sequence length) and rotate_half as a matmul with a fixed +-1 permutation matrix.
"""

import torch
import torch.nn.functional as F
from torch import nn

from beat_this.model import roformer


class ExportAttend(nn.Module):
    def forward(self, q, k, v):
        scale = q.shape[-1] ** -0.5
        attn = torch.matmul(q, k.transpose(-1, -2)) * scale
        return torch.matmul(attn.softmax(dim=-1), v)


class ExportRMSNorm(nn.Module):
    """Same as roformer.RMSNorm (dim=-1): F.normalize(x, dim=-1) * sqrt(size) * gamma."""

    def __init__(self, orig: roformer.RMSNorm):
        super().__init__()
        assert orig.dim == -1
        size = orig.gamma.shape[0]
        self.gamma = orig.gamma
        self.scale = orig.scale
        self.register_buffer("ones", torch.ones(size, 1), persistent=False)

    def forward(self, x):
        sumsq = torch.matmul(x * x, self.ones)  # (..., 1)
        # F.normalize clamps the norm at eps=1e-12, i.e. the squared norm at 1e-24
        inv_norm = torch.rsqrt(torch.clamp(sumsq, min=1e-24))
        return x * inv_norm * (self.scale * self.gamma)


class ExportRotary(nn.Module):
    """Replaces RotaryEmbedding.rotate_queries_or_keys for the default settings Beat This! uses
    (freqs_for="lang", interleaved pairs, rotating the whole head dim, sequence dim -2)."""

    def __init__(self, orig, max_len: int):
        super().__init__()
        inv_freq = orig.freqs.detach().float()  # (d/2,)
        d = inv_freq.shape[0] * 2
        pos = torch.arange(max_len, dtype=torch.float32)
        freqs = torch.einsum("n,f->nf", pos, inv_freq).repeat_interleave(2, dim=-1)  # (max_len, d)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)
        # rotate_half: (x0, x1, x2, x3, ...) -> (-x1, x0, -x3, x2, ...) as x @ R
        r = torch.zeros(d, d)
        for i in range(0, d, 2):
            r[i + 1, i] = -1.0
            r[i, i + 1] = 1.0
        self.register_buffer("rot", r, persistent=False)
        self.max_len = max_len

    def rotate_queries_or_keys(self, t):
        n = t.shape[-2]
        torch._check(n <= self.max_len)
        cos = self.cos[:n]
        sin = self.sin[:n]
        return t * cos + torch.matmul(t, self.rot) * sin


def patch_model(model: nn.Module, max_len: int = 1500) -> nn.Module:
    rotary = None
    for m in list(model.modules()):
        if isinstance(m, roformer.Attention):
            m.attend = ExportAttend()
            if m.rotary_embed is not None:
                if rotary is None:
                    orig = m.rotary_embed
                    assert not orig.use_xpos and not orig.learned_freq and orig.freqs_for == "lang"
                    rotary = ExportRotary(orig, max_len)
                m.rotary_embed = rotary
    for name, m in list(model.named_modules()):
        for child_name, child in list(m.named_children()):
            if isinstance(child, roformer.RMSNorm):
                setattr(m, child_name, ExportRMSNorm(child))
    return model
