"""The flow-matching denoiser (taken from train_discflow.py, branch components): a U-Net v(t, x_t) for 32 x 32 images,
and the linear path's noising, x_t = t eps + (1 - t) x0. The network predicts x0 - eps."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoid(x, dim):
    """x [B] -> [B, dim] sines and cosines at frequencies 1 down to 1e-4."""
    half = dim // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, device=x.device, dtype=torch.float32) / half)
    a = x.float()[:, None] * f[None]
    return torch.cat([a.sin(), a.cos()], 1)


def zero_init(m):
    """A layer's weight and bias set to zero (it starts as the identity's residual, or says 0)."""
    nn.init.zeros_(m.weight)
    if m.bias is not None:
        nn.init.zeros_(m.bias)


class ResBlock(nn.Module):
    """GN, SiLU, conv; a scale and shift from t's embedding; GN, SiLU, dropout, conv (zero at first); plus a skip."""

    def __init__(self, cin, cout, e, dropout):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(32, cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.t = nn.Linear(e, 2 * cout)
        self.n2, self.drop, self.c2 = nn.GroupNorm(32, cout), nn.Dropout(dropout), nn.Conv2d(cout, cout, 3, padding=1)
        zero_init(self.c2)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        s, b = self.t(e)[:, :, None, None].chunk(2, 1)
        return self.skip(x) + self.c2(self.drop(F.silu(self.n2(h) * (1 + s) + b)))


class Attn(nn.Module):
    """Self-attention over positions, residual, output projection zero at first."""

    def __init__(self, c, heads=4):
        super().__init__()
        self.h = heads
        self.n, self.qkv, self.o = nn.GroupNorm(32, c), nn.Conv2d(c, 3 * c, 1), nn.Conv2d(c, c, 1)
        zero_init(self.o)

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.n(x)).view(B, 3, self.h, C // self.h, H * W).transpose(-1, -2).unbind(1)
        a = F.scaled_dot_product_attention(q, k, v)  # [B, heads, HW, C / heads]
        return x + self.o(a.transpose(-1, -2).reshape(B, C, H, W))


class Level(nn.Module):
    """A residual block, then attention if asked: one step of the U-Net's way down or up."""

    def __init__(self, cin, cout, e, dropout, attn):
        super().__init__()
        self.res = ResBlock(cin, cout, e, dropout)
        self.attn = Attn(cout) if attn else nn.Identity()

    def forward(self, x, e):
        return self.attn(self.res(x, e))


class Resample(nn.Module):
    """Halve (a strided convolution) or double (nearest, then a convolution) the resolution."""

    def __init__(self, c, down):
        super().__init__()
        self.down = down
        self.conv = nn.Conv2d(c, c, 3, stride=2 if down else 1, padding=1)

    def forward(self, x, e):
        return self.conv(x if self.down else F.interpolate(x, scale_factor=2.0, mode="nearest"))


class UNet(nn.Module):
    """v(t, x_t) for 32 x 32 images: DDPM's CIFAR U-Net shape at widths ch, 2ch, 2ch (resolutions 32, 16, 8), nres
    residual blocks a level, attention at 16 x 16 and in the middle; output zero at first (an untrained sampler
    returns its noise)."""

    def __init__(self, ch=96, mults=(1, 2, 2), nres=2, attn_res=(16,), dropout=0.1, two_times=False):
        super().__init__()
        e = 4 * ch
        self.ch = ch
        self.temb = nn.Sequential(nn.Linear(ch, e), nn.SiLU(), nn.Linear(e, e))
        # (two_times: a second embedding, of the interval t - r for an average velocity u(z, r, t), added to t's; its last
        # layer starts at zero, so a flow-matching network's weights give u = v at every interval)
        self.remb = nn.Sequential(nn.Linear(ch, e), nn.SiLU(), nn.Linear(e, e)) if two_times else None
        if self.remb is not None:
            zero_init(self.remb[2])
        self.inp = nn.Conv2d(3, ch, 3, padding=1)
        self.down = nn.ModuleList()
        chans, c, res = [ch], ch, 32
        for i, m in enumerate(mults):
            for _ in range(nres):
                self.down.append(Level(c, ch * m, e, dropout, res in attn_res))
                c = ch * m
                chans.append(c)
            if i < len(mults) - 1:
                self.down.append(Resample(c, True))
                chans.append(c)
                res //= 2
        self.mid1, self.mida, self.mid2 = ResBlock(c, c, e, dropout), Attn(c), ResBlock(c, c, e, dropout)
        self.up = nn.ModuleList()
        for i, m in reversed(list(enumerate(mults))):
            for _ in range(nres + 1):
                self.up.append(Level(c + chans.pop(), ch * m, e, dropout, res in attn_res))
                c = ch * m
            if i > 0:
                self.up.append(Resample(c, False))
                res *= 2
        self.out_norm, self.out_conv = nn.GroupNorm(32, c), nn.Conv2d(c, 3, 3, padding=1)
        zero_init(self.out_conv)

    def forward(self, t, x, interval=None):
        e = self.temb(sinusoid(t * 1000, self.ch))
        if self.remb is not None and interval is not None:
            e = e + self.remb(sinusoid(interval * 1000, self.ch))
        h = self.inp(x)
        hs = [h]
        for blk in self.down:
            h = blk(h, e)
            hs.append(h)
        h = self.mid2(self.mida(self.mid1(h, e)), e)
        for blk in self.up:
            h = blk(torch.cat([h, hs.pop()], 1), e) if isinstance(blk, Level) else blk(h, e)
        return self.out_conv(F.silu(self.out_norm(h)))


def noised(x, tau, eps):
    return tau[:, None, None, None] * eps + (1 - tau)[:, None, None, None] * x
