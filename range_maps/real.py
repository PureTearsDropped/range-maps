# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""実数 = 符号 + |x| の射影の 3 領域の形（docs/types_and_operations.md §0・§2）。

  型は −∞（開）・0（届く）・+∞（開）。区切り (−∞, −1]・(−1, 0]・[0, 1)・[1, ∞) は「符号」と「|x| の t が 0 より小さいか」の組で、その中を
  射影の 3 領域の形 (u, v, r)（t(|x|) = r + u/v, range_maps.triproj）がさらに分けるので、0・±1・±∞ のどのそばでも相対精度（±1 は |x| の基準 t = 0 で、
  真ん中の領域の中心）。0 は両側から届く 1 点（大きさが始まりの 0, 符号は +1 にそろえる）。割り算は読み出し（re_value）だけ。

      re_of(x) / re_value(R)        float ↔ (符号, (u, v, r))
      re_neg / re_abs               符号を反転 / 捨てる
      re_recip                      (u, v, r) → (−u, v, −r)（正確; 0 の逆数は 0 = 擬似逆）
      re_mul / re_div               符号の積と tp_mul / tp_div
      re_add / re_sub               同じ符号なら tp_add、違う符号なら tp_diff（打ち消しを 4 つの積の整数係数の和で誤差なしに; 割り算なし）
      re_compare                    x − y の符号（−1・0・1; tp_diff で, ほとんど等しくても正しい）
  形は組 (s, (u, v, r))（s は int8 の ±1）。numpy と torch のどちらでも動く。
"""
import numpy as np
from ._backend import _xp
from . import triproj as _tp


def _i8(xp, x):
    return x.to(xp.int8) if xp.__name__ == 'torch' else x.astype(np.int8)


def _sel(xp, c, P, Q):
    return tuple(xp.where(c, p, q) for p, q in zip(P, Q))


def _norm0(xp, s, P):
    """大きさが 0 なら符号を +1 に（0 は 1 点）。"""
    z = _tp._is_zero(P)
    return xp.where(z, xp.ones_like(s), s), P


def re_of(x):
    """float → (符号, |x| の射影の 3 領域の形)。"""
    xp = _xp(x); s = _i8(xp, 1 - 2 * (x < 0))
    return _norm0(xp, s, _tp.tp_of_n(xp.abs(x)))


def re_value(R):
    """(符号, (u, v, r)) → float（割り算はここだけ）: |x| = b/a（対 (a, b) から）。"""
    s, P = R; xp = _xp(P[0]); a, b = _tp._pair(P)
    n = b / xp.where(a > 0, a, xp.ones_like(a))
    n = xp.where(a > 0, n, xp.full_like(n, float('inf')))
    sf = s.to(n.dtype) if xp.__name__ == 'torch' else s.astype(n.dtype)
    return sf * n


def re_neg(R):
    s, P = R; xp = _xp(P[0]); return _norm0(xp, -s, P)


def re_abs(R):
    s, P = R; return (s * 0 + 1, P)


def re_recip(R):
    s, P = R; return (s, _tp.tp_recip(P))


def re_mul(X, Y):
    (s1, P1), (s2, P2) = X, Y; xp = _xp(P1[0])
    return _norm0(xp, s1 * s2, _tp.tp_mul(P1, P2))


def re_div(X, Y):
    (s1, P1), (s2, P2) = X, Y; xp = _xp(P1[0])
    return _norm0(xp, s1 * s2, _tp.tp_div(P1, P2))


def re_add(X, Y):
    """x + y: 同じ符号なら大きさの和（tp_add）、違う符号なら大きさの差（tp_diff; 符号は差の符号 × x の符号）。"""
    (s1, P1), (s2, P2) = X, Y; xp = _xp(P1[0])
    same = s1 == s2
    Ps = _tp.tp_add(P1, P2)
    sd, Pd = _tp.tp_diff(P1, P2)
    P = _sel(xp, same, Ps, Pd)
    s = xp.where(same, s1, s1 * sd)
    return _norm0(xp, xp.where(s == 0, xp.ones_like(s), s), P)


def re_sub(X, Y):
    return re_add(X, re_neg(Y))


def re_compare(X, Y):
    """x と y の大小 → x − y の符号（−1・0・1）。"""
    s, P = re_sub(X, Y); xp = _xp(P[0])
    return xp.where(_tp._is_zero(P), xp.zeros_like(s), s)
