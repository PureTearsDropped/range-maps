# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""numpy と torch のどちらの配列でも同じ式で動かすための小さな道具（内部用）。"""
import math
import numpy as np


def _xp(x):
    """配列の名前空間（numpy か torch）。"""
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return torch
    except ImportError:
        pass
    return np


def _where(xp, c, a, b):
    return xp.where(c, a, b)


def _clip(xp, x, lo=None, hi=None):
    if xp.__name__ == 'torch':
        return x.clamp(min=lo, max=hi)
    return np.clip(x, -np.inf if lo is None else lo, np.inf if hi is None else hi)


def _cat(xp, parts):
    return xp.cat(parts, -1) if xp.__name__ == 'torch' else xp.concatenate(parts, -1)


def _norm(xp, v):
    """|v|（最後の軸）。v = 0 では 0 で、torch でもそこの勾配は 0（√ の傾き ∞ × 0 の NaN を出さない）。"""
    s = (v * v).sum(-1)
    nz = s > 0
    return _where(xp, nz, xp.sqrt(_where(xp, nz, s, xp.ones_like(s))), xp.zeros_like(s))


def _safe_div(xp, a, b):
    """a / b、ただし b = 0 では 0（a/0 = 0 の規約）。torch でも勾配が NaN にならない。"""
    nz = b != 0
    return _where(xp, nz, a / _where(xp, nz, b, xp.ones_like(b)), xp.zeros_like(a))


def _np(data):
    """fit に渡されたデータを numpy の float64 に。"""
    try:
        import torch
        if isinstance(data, torch.Tensor):
            return data.detach().cpu().double().numpy()
    except ImportError:
        pass
    return np.asarray(data, dtype=np.float64)


def _like(v, x):
    """numpy の値 v を x と同じ型（torch なら同じ dtype・device）で返す。"""
    xp = _xp(x)
    if xp.__name__ == 'torch':
        return xp.as_tensor(v, dtype=x.dtype, device=x.device)
    return v


def _below(y, hi=1.0):
    """届かない終わり hi の一つ手前（その型で hi より小さい最大の数）で止める。丸めでも終わりには届かせない（[−1, 1) の「)」を守る）。"""
    xp = _xp(y)
    if xp.__name__ == 'torch':
        import torch
        h = torch.as_tensor(hi, dtype=y.dtype, device=y.device)
        return torch.minimum(y, torch.nextafter(h, torch.as_tensor(-math.inf, dtype=y.dtype, device=y.device)))
    y = np.asarray(y); dt = y.dtype if np.issubdtype(y.dtype, np.floating) else np.float64
    return np.minimum(y, np.nextafter(dt.type(hi), dt.type(-np.inf)))


def _floor_tiny(a):
    """補助座標の対の a = 1 − t を 0 にしない（その型の 0 より大きい最小の数 = 非正規数の最小で止める = 終わりの一つ手前）。"""
    xp = _xp(a)
    if xp.__name__ == 'torch':
        import torch
        z = torch.zeros((), dtype=a.dtype, device=a.device)
        return torch.maximum(a, torch.nextafter(z, torch.ones_like(z)))
    a = np.asarray(a); dt = a.dtype if np.issubdtype(a.dtype, np.floating) else np.dtype(np.float64)
    return np.maximum(a, np.nextafter(dt.type(0), dt.type(1)))


def _const(x):
    """値はそのまま・勾配は流さない（torch の detach）。対を縮める共通の数のように、結果（比）に効かない数に使う:
    それで割る項の勾配が打ち消し合って ∞ − ∞ = NaN になるのを避ける（数学的にも勾配は 0）。"""
    return x.detach() if _xp(x).__name__ == 'torch' else x
