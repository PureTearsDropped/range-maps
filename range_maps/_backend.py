# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""numpy と torch のどちらの配列でも同じ式で動かすための小さな道具（内部用）。"""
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
