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
        # 勾配は境目ちょうどでも流す（torch 2.15 で clamp の勾配が境目で 0 に変わった; 2.13 までは 1。
        # g_of_logn の x = 0 のように、なめらかな関数を境目で二つの枝に分けている所の勾配が消えていた）
        y = x.clamp(min=lo, max=hi); inside = xp.ones_like(x, dtype=xp.bool)
        if lo is not None: inside = inside & (x >= lo)
        if hi is not None: inside = inside & (x <= hi)
        return xp.where(inside, x, y)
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


def _finfo(x):
    """(仮数のビット数 p, 指数の上限 maxexp, 最小の正規数) を numpy・torch の型から。"""
    if _xp(x).__name__ == 'torch':
        import torch
        fi = torch.finfo(x.dtype); p = {torch.float16: 11, torch.bfloat16: 8, torch.float32: 24, torch.float64: 53}[x.dtype]
        return p, int(math.log2(fi.max)) + 1, fi.tiny
    fi = np.finfo(np.asarray(x).dtype); return fi.nmant + 1, fi.maxexp, float(fi.tiny)


def _split(a):
    """Veltkamp の分割 a = hi + lo（掛け算と足し算だけ）。分割定数 2^⌈p/2⌉ + 1 は型から（float16 で float64 用の定数を使うとあふれて NaN）。"""
    p, maxexp, _ = _finfo(a); xp = _xp(a); sh = (p + 1) // 2
    big = xp.abs(a) > 2.0 ** (maxexp - sh - 2)                                          # 分割定数を掛けるとあふれる大きな数は、先に 2 のべきで縮めてから（ちょうど）
    down, up = 2.0 ** -(sh + 2), 2.0 ** (sh + 2)
    a_s = xp.where(big, a * down, a)
    c = float(2 ** sh + 1) * a_s
    hi = c - (c - a_s); lo = a_s - hi
    z = 0 * a
    return xp.where(big, xp.where(big, hi, z) * up, hi), xp.where(big, xp.where(big, lo, z) * up, lo)   # 戻す掛け算は縮めた要素だけに


def _two_prod(a, b):
    """a·b = p + err をちょうど（Dekker; 割り算なし）。"""
    p = a * b; ah, al = _split(a); bh, bl = _split(b)
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def _two_sum(a, b):
    """a + b = s + err をちょうど（Knuth）。"""
    s = a + b; bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def _sum_c(terms):
    """項の和を、丸めの誤差を拾いながら（Sum3 相当: 誤差を集める足し算 c + e の丸めももう一段 TwoSum で拾う）。
    Sum2（c = c + e）だと、c が大きくなった後の小さな e が消える — 分子の項が 10⁹ で結果が 0.07 のような強い打ち消しで
    相対誤差 10⁻⁴ が残った（レビュー指摘・再現済み）。加減算だけで、割り算はいらない。"""
    s, c, d = terms[0], 0 * terms[0], 0 * terms[0]
    for x in terms[1:]:
        s, e = _two_sum(s, x); c, h = _two_sum(c, e); d = d + h
    return (s + c) + d


def _dot2(a, b, c, d):
    """a·b + c·d を、積を誤差なしに分けてから補正つきで足す。"""
    p, ep = _two_prod(a, b); q, eq = _two_prod(c, d)
    return _sum_c([p, q, ep, eq])


def _ldexp(x, e):
    """x · 2^e を、倍率 2^e を一度に数として作らずに（作ると e が大きいとき倍率そのものがあふれる: 外部の独立測定の指摘）。
    numpy は ldexp が指数を直接ずらす。torch の ldexp は中で 2^e を作るので、半分ずつ 2 回に分ける（|e| が 2,000 程度まで）。
    torch では x に 2 のべきの定数を掛ける形にする（torch 2.11 の ldexp は x への勾配が 0 になる; 2 のべきを掛けるのは ldexp と同じくちょうど）。"""
    xp = _xp(x)
    if xp.__name__ == 'torch':
        e1 = e // 2; one = xp.ones_like(x)
        return x * _const(xp.ldexp(one, e1)) * _const(xp.ldexp(one, e - e1))
    return np.ldexp(x, e)
