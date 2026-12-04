# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""三つの顔 — 一つの値を k・n・f（と g = log f）の三通りに持つ。

    k ∈ (−∞, ∞)   足し算の顔。一歩 = k + 1。
    n ∈ (0, ∞)    掛け算の顔。n = b^k（既定 b = 2）。関係を正確に繋げるのは n の掛け算（k の足し算）だけ。
    f ∈ (1, e)    読む顔。f(n) = (1 + 1/n)^n。n → 0 で 1、n = 1 で 2、n → ∞ で e。
    g = log f ∈ (0, 1)。g(n) = n · log(1 + 1/n)。基準（n = 1）は log 2。

    f の値どうしの積は関係の合成ではない（f(2)·f(1/2) = 3.90 ≠ 4）。繋ぐのは n / k、読むのは f。

すべての関数は numpy と torch のどちらの配列でも動く（同じ型で返す）。
"""
import math

LOG2 = math.log(2.0)
E = math.e


def _xp(x):
    """配列の名前空間（numpy か torch）。"""
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return torch
    except ImportError:
        pass
    import numpy
    return numpy


def _where(xp, c, a, b):
    return xp.where(c, a, b)


def _clip(xp, x, lo=None, hi=None):
    if xp.__name__ == 'torch':
        return x.clamp(min=lo, max=hi)
    import numpy as np
    return np.clip(x, -np.inf if lo is None else lo, np.inf if hi is None else hi)


def g_of_logn(x):
    """g = log f(n) を log n = x から（桁あふれなく）。x → −∞ で 0、x = 0 で log 2、x → ∞ で 1。"""
    xp = _xp(x)
    xpos, xneg = _clip(xp, x, lo=0.0), _clip(xp, x, hi=0.0)
    big = _clip(xp, x, lo=30.0); u = xp.exp(-big)                              # n ≫ 1: 1 − 1/(2n) + 1/(3n²) − …
    pos = _where(xp, x > 30.0, 1.0 - u / 2 + u * u / 3,
                 xp.exp(_clip(xp, xpos, hi=30.0)) * xp.log1p(xp.exp(-_clip(xp, xpos, hi=30.0))))   # n log(1 + 1/n), n ≥ 1
    neg = xp.exp(xneg) * (xp.log1p(xp.exp(xneg)) - xneg)                       # n (log(1 + n) − log n), n < 1
    return _where(xp, x > 0, pos, neg)


def dg_dlogn(x):
    """dg / d(log n)。"""
    xp = _xp(x)
    n = xp.exp(_clip(xp, x, -700.0, 700.0))
    return n * (xp.log1p(1.0 / n) - 1.0 / (n + 1.0))


def logn_of_g(g, iters=80):
    """g → log n（二分法。g ∈ (0, 1) の外は端に止める）。"""
    xp = _xp(g)
    gd = _clip(xp, g, 1e-300, 1 - 1e-16)
    lo = xp.full_like(gd, -745.0)
    hi = xp.full_like(gd, 745.0)
    for _ in range(iters):
        mid = (lo + hi) / 2
        up = g_of_logn(mid) < gd
        lo = _where(xp, up, mid, lo)
        hi = _where(xp, up, hi, mid)
    return (lo + hi) / 2


# ---- 顔のあいだの写像 -------------------------------------------------------------
def n_of_k(k, base=2.0):
    xp = _xp(k)
    return xp.exp(k * math.log(base))


def k_of_n(n, base=2.0):
    xp = _xp(n)
    return xp.log(n) / math.log(base)


def g_of_n(n):
    """g = n·log(1 + 1/n)。端も値で返す（全域）: n = 0 → 0（1/0 = 0 の規約で log 1 = 0）、n = ∞ → 1。
    小さな値は足さない。torch でも端で微分が NaN にならない（端の勾配は 0）。"""
    xp = _xp(n)
    ok = (n > 0) & (n < float('inf'))
    ns = _where(xp, ok, n, xp.ones_like(n))
    return _where(xp, ok, g_of_logn(xp.log(ns)), _where(xp, n > 0, xp.ones_like(n), xp.zeros_like(n)))


def f_of_n(n):
    xp = _xp(n)
    return xp.exp(g_of_n(n))


def g_of_k(k, base=2.0):
    return g_of_logn(k * math.log(base))


def f_of_k(k, base=2.0):
    xp = _xp(k)
    return xp.exp(g_of_k(k, base))


def n_of_f(f):
    xp = _xp(f)
    return xp.exp(logn_of_g(xp.log(f)))


def k_of_f(f, base=2.0):
    xp = _xp(f)
    return logn_of_g(xp.log(f)) / math.log(base)
