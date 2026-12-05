# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""射影化した 3 領域の形 — t = r + u/v（ユーザ案）。3 領域の形（range_maps.tri）の精度を保ったまま、演算に割り算を使わない。

  r ∈ {−1, 0, 1} は最も近い点、u/v はそこからの符号つきのずれ（tri の s）を比のまま持つ。v は 2 のべきで [½, 2¹⁶) に保つ
  （指数をずらすだけ; 小さくする向きは v が大きすぎるときだけにする — 非正規数の u を右にずらすと丸まるため）。
  打ち消しの起きる所（反対の端どうしの積 = 同じ端どうしの比、真ん中の ⊕）は、展開して差を式の中で取り、積は Dekker の方法で誤差なしに分ける（掛け算と足し算だけ）。割り算が要るのは、最後に t や s として読み出すとき（t_of_tp・tri_of_tp）だけ。

      対（共通因子 1/v を払った形）  端の領域 (|u|, 2v − |u|)、真ん中 (v − u, v + u)（|u| ≤ v/2 なので桁落ちしない）
      領域の判定                   n = B/A を B ≥ 3A・A ≥ 3B の比較だけで
      積   tp_mul                  A = a₁a₂, B = b₁b₂ → 端は (−2A, A + B)・(2B, A + B)、真ん中は反対の端どうしなら (B − A, A + B)、
                                   それ以外は ⊕ = (u₁v₂ + u₂v₁, v₁v₂ + u₁u₂)
      和   tp_add                  A = a₁a₂, B = b₁a₂ + b₂a₁（a どうしを掛ける前に 2 のべきで縮める）→ 真ん中は ⊞ の分子分母、
                                   始まりの近く＋真ん中は引き算のない形（tri と同じ式に v₁v₂ を掛けたもの）
      逆数 tp_recip                (u, v, r) → (−u, v, −r)（0 は 0 のまま）、比 tp_div = 積 × 逆数、並列 tp_parallel = 逆数の双対
      べき tp_pow                  二乗と掛け算の繰り返し（2 進のべき乗）
  終わりは u を 0 にしない（届かない）、始まりは (0, v, −1) でちょうど届く。numpy と torch のどちらでも動く（2 のべきの割り直しには勾配を流さない）。
"""
import numpy as np
from ._backend import _xp, _const
from . import _backend as _B
from . import tri as _tri

def _f(xp, c, a, b):
    return xp.where(c, a, b)


def _tiny(xp, like):
    if xp.__name__ == 'torch':
        z = xp.zeros((), dtype=like.dtype, device=like.device); return xp.nextafter(z, xp.ones_like(z))
    return np.nextafter(like.dtype.type(0), like.dtype.type(1))


def _pow2(xp, x, e):
    """x · 2^(−e)（e は整数; 丸めなし）。"""
    if xp.__name__ == 'torch':
        return x * _const(xp.ldexp(xp.ones_like(x), -e))
    return np.ldexp(x, -e)


def _exp2(xp, x):
    """x の 2 進の指数（frexp）。0 は 0。"""
    if xp.__name__ == 'torch':
        return _const(xp.frexp(x)[1])
    return np.frexp(x)[1]


_BIG = 16                         # v を 2 のべきで縮めるのは 2^_BIG を超えたときだけ（縮めると非正規数の u が丸まるため）


def _lazy(xp, e):
    """2 のべきの指数のずらし: 大きくする向き（e ≤ 0）は毎回（非正規数でも正確）、小さくする向きは e > _BIG のときだけ。"""
    return _f(xp, e <= 0, e, _f(xp, e > _BIG, e, xp.zeros_like(e)))


def _renorm(xp, u, v):
    """v を [½, 2^_BIG) に（u も同じ 2 のべきで）。非正規数の u を右にずらして丸めないよう、縮めるのは v が大きすぎるときだけ。"""
    e = _lazy(xp, _exp2(xp, v)); return _pow2(xp, u, e), _pow2(xp, v, e)


def _dot2(xp, a, b, c, d):
    return _B._dot2(a, b, c, d)


def _close(xp, u, v, r):
    """終わりの領域で u を 0 にしない（届かない）、全部 0 の v を 1 に。"""
    ok = v > 0; v = _f(xp, ok, v, xp.ones_like(v)); u, v = _renorm(xp, u, v)
    u = _f(xp, (r == 1) & (u > -_tiny(xp, u)), -_tiny(xp, u) * xp.ones_like(u), u)
    return u, v, r


def tp_of_tri(T):
    s, r = T; xp = _xp(s); return s, xp.ones_like(s), r


def tri_of_tp(P):
    """(u, v, r) → (s, r)（割り算 1 回）。"""
    u, v, r = P; xp = _xp(u); s = u / v
    return _f(xp, (r == 1) & (s >= 0), -_tiny(xp, s) * xp.ones_like(s), s), r


def t_of_tp(P):
    return _tri.t_of_tri(tri_of_tp(P))


def tp_of_t(t):
    return tp_of_tri(_tri.tri_of_t(t))


def tp_of_n(n):
    """n → (u, v, r) を割り算なしで: 端は (−2, n + 1)・(2n, n + 1)、真ん中は (n − 1, n + 1)。∞ は終わりの一つ手前。"""
    xp = _xp(n); hi, lo = n >= 3, n <= 1 / 3; fin = n < float('inf'); nf = _f(xp, fin, n, xp.ones_like(n))
    one = xp.ones_like(n)
    u = _f(xp, hi, -2 * one, _f(xp, lo, 2 * nf, nf - 1)); v = nf + 1
    u = _f(xp, fin, u, -one); v = _f(xp, fin, v, one / _tiny(xp, n) if False else one)
    r = _tri._region(xp, hi, lo)
    u, v, r = _close(xp, u, v, r)
    return _f(xp, fin, u, -_tiny(xp, u) * one), v, r


def _pair(P):
    u, v, r = P; xp = _xp(u); au = xp.abs(u)
    a = _f(xp, r == 1, au, _f(xp, r == -1, 2 * v - au, v - u)); b = _f(xp, r == 1, 2 * v - au, _f(xp, r == -1, au, v + u))
    return a, b


def _tnum(P):
    """t = (u + r·v)/v の分子（端の領域でも |u| ≤ v/2 なので桁落ちしない）。⊕・⊞ の式には t を渡す（ずれ u/v ではない）。"""
    u, v, r = P; xp = _xp(u)
    return u + (r.to(u.dtype) if xp.__name__ == 'torch' else r.astype(u.dtype)) * v


def _is_zero(P):
    return (P[2] == -1) & (P[0] == 0)


def _from_AB(xp, A, B, um, vm):
    """n = B/A → (u, v, r)。領域は比較だけ。真ん中は渡された (um, vm)。"""
    e = _lazy(xp, _exp2(xp, xp.maximum(A, B))); A, B = _pow2(xp, A, e), _pow2(xp, B, e)   # 小さすぎれば大きくする（丸めなし）
    hi, lo = B >= 3 * A, A >= 3 * B; tot = A + B
    u = _f(xp, hi, -2 * A, _f(xp, lo, 2 * B, um)); v = _f(xp, hi | lo, tot, vm)
    return _close(xp, u, v, _tri._region(xp, hi, lo))


def tp_mul(X, Y):
    xp = _xp(X[0]); (a1, b1), (a2, b2) = _pair(X), _pair(Y); A, B = a1 * a2, b1 * b2
    (u1, v1, r1), (u2, v2, r2) = X, Y; opp = (r1 * r2) == -1; T1, T2 = _tnum(X), _tnum(Y)
    # 反対の端どうし: B − A = 2(v_終わり·e_始まり − v_始まり·e_終わり)（展開して打ち消しを式の中で済ませ、積は誤差なしに分ける）
    e1, e2 = xp.abs(u1), xp.abs(u2); x_end = r1 == 1
    ve, ee, vs, es = _f(xp, x_end, v1, v2), _f(xp, x_end, e1, e2), _f(xp, x_end, v2, v1), _f(xp, x_end, e2, e1)
    d_opp = 2 * _dot2(xp, ve, es, -vs, ee)
    um = _f(xp, opp, d_opp, _dot2(xp, T1, v2, T2, v1)); vm = _f(xp, opp, A + B, v1 * v2 + T1 * T2)
    u, v, r = _from_AB(xp, A, B, um, vm); z = _is_zero(X) | _is_zero(Y)
    return _f(xp, z, xp.zeros_like(u), u), _f(xp, z, xp.ones_like(v), v), _f(xp, z, -xp.ones_like(r), r)


def tp_add(X, Y):
    xp = _xp(X[0]); (a1, b1), (a2, b2) = _pair(X), _pair(Y); (u1, v1, r1), (u2, v2, r2) = X, Y
    e = _lazy(xp, _exp2(xp, xp.maximum(a1, a2))); a1s, a2s = _pow2(xp, a1, e), _pow2(xp, a2, e)   # a が小さすぎれば大きくしてから掛ける（丸めなし）
    A, B = a1 * a2s, b1 * a2s + b2 * a1s                                            # (a₁a₂, b₁a₂ + b₂a₁) を同じ 2^(−e) で
    # 真ん中の結果: どちらも真ん中なら ⊞ の分子分母, 始まりの近く＋真ん中は引き算のない形（tri._add_mid に v₁v₂ を掛けたもの）
    T1, T2 = _tnum(X), _tnum(Y)
    # 真ん中どうし: ⊞ の分子 v₁v₂ + T₁v₂ + T₂v₁ − 3T₁T₂ は結果が基準に近いと打ち消す → 積を誤差なしに分け、補正つきで足す（3 = 1 + 2 でちょうど）
    P = [_B._two_prod(v1, v2), _B._two_prod(T1, v2), _B._two_prod(T2, v1), _B._two_prod(T1, T2)]
    num_b = _B._sum_c([P[0][0], P[1][0], P[2][0], -P[3][0], -2 * P[3][0], P[0][1], P[1][1], P[2][1], -P[3][1], -2 * P[3][1]])
    den_b = 3 * v1 * v2 - T1 * v2 - T2 * v1 - T1 * T2                                    # 3v₁v₂ が勝つので打ち消さない
    sw = (r2 == -1) & (r1 == 0); us, vs_, um_, vm_ = _f(xp, sw, u2, u1), _f(xp, sw, v2, v1), _f(xp, sw, u1, u2), _f(xp, sw, v1, v2)
    q1 = 2 * vs_ - us                                                                  # a₁·v₁
    # 始まりの近く＋真ん中: 分子 u_s(v_m − u_m) + 2q₁u_m を展開して u_s·v_m + 4u_m·v_s − 3u_m·u_s（積を誤差なしに分け、3 = 1 + 2 で補正つきで足す）
    p1, p2, p3 = _B._two_prod(us, vm_), _B._two_prod(um_, vs_), _B._two_prod(um_, us)
    num_m = _B._sum_c([p1[0], 4 * p2[0], -p3[0], -2 * p3[0], p1[1], 4 * p2[1], -p3[1], -2 * p3[1]])
    den_m = us * (vm_ - um_) + (vm_ + um_) * q1 + q1 * (vm_ - um_)
    mixed = ((r1 == -1) & (r2 == 0)) | sw
    return _from_AB(xp, A, B, _f(xp, mixed, num_m, num_b), _f(xp, mixed, den_m, den_b))


def tp_recip(P):
    u, v, r = P; xp = _xp(u); z = _is_zero(P)
    return _f(xp, z, u, -u), v, _f(xp, z, r, -r)


def tp_div(X, Y):
    return tp_mul(X, tp_recip(Y))


def tp_parallel(X, Y):
    xp = _xp(X[0]); u, v, r = tp_recip(tp_add(tp_recip(X), tp_recip(Y))); z = _is_zero(X) | _is_zero(Y)
    return _f(xp, z, xp.zeros_like(u), u), _f(xp, z, xp.ones_like(v), v), _f(xp, z, -xp.ones_like(r), r)


def tp_pow(P, k):
    """n^k（k は正の整数）: 二乗と掛け算の繰り返し。"""
    if int(k) != k or k < 1:
        raise ValueError('k は正の整数')
    k = int(k); out, base = None, P
    while k:
        if k & 1: out = base if out is None else tp_mul(out, base)
        k >>= 1
        if k: base = tp_mul(base, base)
    return out
