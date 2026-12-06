# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""円の上の向き — 象限の番号と、象限の中の 0 以上の対（docs/types_and_operations.md §5）。

  向き θ = qπ/2 + α を (q, (c, s)) で持つ: q ∈ {0, 1, 2, 3} は象限の番号、(c : s) = (cos α : sin α) は 0 以上の対の射影の形（α ∈ [0, π/2)）。
  各象限は半開区間: α = 0（その象限の始まりの軸）に届き、α → π/2（次の軸）には届かない = 次の象限の始まり。4 本が重なりもすき間もなく輪になる。
  対は両方の成分を持つので、4 つの軸のどれの近くでもずれを相対精度で持つ（3 領域の形の円版）。長さ 1 にするのは読み出すときだけ。
  0 以上の射影の形の数は 2^(符号の数): 実数・符号は 2 本、円は 4 本（cos と sin の符号）。

      回転 qd_mul   象限の番号の足し算（4 を法）と、対どうしの複素数の積 (c₁c₂ − s₁s₂, c₁s₂ + s₁c₂)。実部 ≤ 0 なら α₁ + α₂ ≥ π/2 なので
                    繰り上がり（番号 + 1, 対を 90° 戻す）。実部は誤差なしの積と補正つきの和で（軸のすぐそばの小さな成分も相対精度のまま）。
                    繰り上がりの候補は α が π/4 より小さいかで決まり、3 領域の積の「出力の領域の候補」と同じ形（両方 < π/4 なら無し・両方 ≥ π/4 なら有り）。
      逆向き qd_inv −θ: α = 0 なら番号だけ −q、それ以外は番号 3 − q で対を入れ替える (s : c)。
      読み出し      qd_angle（ラジアン [0, 2π)）・qd_xy（cos, sin）・qd_t（象限の中の t = tan(α − π/4) = (s − c)/(s + c), 真ん中の対角線からのずれ）。
      作る          qd_of_angle（ラジアンから; π/2 を法に縮める: Cody–Waite と、大きな |θ| は Payne–Hanek でちょうど; 余り r の符号で領域を選び、軸からの距離を r から直接）・qd_of_xy（ベクトル・複素数の (x, y) から; 割り算なし）。0 の向きは arg 0 = 0 の約束で (0, (1, 0))。
  複素数の exp と log は大きさと向きに分かれる（qd_cexp・qd_clog）: 大きさは 3 領域の形（|z| ≈ 1 のそばも両端も相対精度）、向きは象限の形。

  円の回転（v′ = v₁v₂ − u₁u₂）と 3 領域の ⊕（v′ = v₁v₂ + u₁u₂）は、同じ 4 つの積で u₁u₂ の符号だけが違う。
  numpy と torch のどちらでも動く（繰り上がりの判定は分岐なので、そこでは勾配は対の値だけを通る）。
"""
import math
import numpy as np
from ._backend import _xp, _cat, _floor_tiny
from . import _backend as _B

HALF_PI = math.pi / 2


def _i8(xp, x):
    return x.to(xp.int8) if xp.__name__ == 'torch' else x.astype(np.int8)


def _renorm(xp, c, s):
    """対を 2 のべきで割り直す（丸めなし）: 大きいほうを [½, 1) に。"""
    m = xp.maximum(c, s)
    e = xp.frexp(m)[1] if xp.__name__ == 'torch' else np.frexp(m)[1]
    e = xp.where(m > 0, e, xp.zeros_like(e))
    return _B._ldexp(c, -e), _B._ldexp(s, -e)                                          # 指数を直接ずらす（倍率 2^(−e) を作ると最小の非正規数で 2^1074 があふれて NaN になった）


def qd_of_xy(x, y):
    """(x, y)（ベクトルや複素数の実部・虚部）→ (q, (c, s))。割り算なし。半開区間: 正の x 軸は象限 0、正の y 軸は象限 1 …。0 は (0, (1, 0))。"""
    xp = _xp(x)
    q1 = (x <= 0) & (y > 0); q2 = (x < 0) & (y <= 0); q3 = (x >= 0) & (y < 0)
    q = _i8(xp, q1) * 1 + _i8(xp, q2) * 2 + _i8(xp, q3) * 3
    c = xp.where(q1, y, xp.where(q2, -x, xp.where(q3, -y, x)))
    s = xp.where(q1, -x, xp.where(q2, -y, xp.where(q3, x, y)))
    zero = (x == 0) & (y == 0)
    c = xp.where(zero, xp.ones_like(c), c)
    c, s = _renorm(xp, c, s); s = s + 0.0                                                # −0.0 を +0.0 に
    return q, _cat(xp, [c[..., None], s[..., None]])


# π/2 を 3 つに分けた定数（fdlibm の __ieee754_rem_pio2 と同じ）: 上の 3 つは下位のビットが 0 なので |k| < 2²⁰ なら k·p がちょうど
_P1, _P2, _P3 = 1.57079632673412561417e+00, 6.07710050630396597660e-11, 2.02226624871116645580e-21
_P3T = 8.47842766036889956997e-32
_INV_PIO2 = 6.36619772367581382433e-01
_CW_LIMIT = (1 << 19) * HALF_PI                                                       # これより大きい |θ| は Payne–Hanek


def _pi_int(bits):
    """π·2^bits を整数で（Machin の式, Python の整数だけ）。"""
    g = bits + 32; one = 1 << g
    def atan_inv(k):
        tot, term, n, k2 = 0, one // k, 0, k * k
        while term:
            tot += term // (2 * n + 1) if n % 2 == 0 else -(term // (2 * n + 1))
            term //= k2; n += 1
        return tot
    return (16 * atan_inv(5) - 4 * atan_inv(239)) >> 32


_PH_N = 1400
_PI_BIG = _pi_int(_PH_N + 64)
_TWO_OVER_PI = (1 << (2 * _PH_N + 64 + 1)) // _PI_BIG                                 # ⌊2^N · 2/π⌋, N = 1400
_PIO2_192 = (_PI_BIG >> (_PH_N + 64 - 192)) >> 1                                     # ⌊2^192 · π/2⌋


def _reduce_big(x):
    """Payne–Hanek（Python の整数でちょうど）: x → (k mod 4, r_hi, r_lo), x = kπ/2 + r, |r| ≤ π/4。"""
    from fractions import Fraction
    neg = x < 0; ax = -x if neg else x
    m, e = math.frexp(ax); M = int(m * (1 << 53)); E = e - 53                          # ax = M·2^E
    P = M * _TWO_OVER_PI; sh = _PH_N - E                                               # ax·2/π = P / 2^sh
    K = P >> sh; F = P - (K << sh)
    if F >= (1 << (sh - 1)): K += 1; F -= 1 << sh                                     # いちばん近い k（余りは負にもなる）
    fi = F >> (sh - 192) if F >= 0 else -((-F) >> (sh - 192))
    R = Fraction(fi * _PIO2_192, 1 << 384); hi = float(R); lo = float(R - Fraction(hi))
    if neg: K, hi, lo = -K, -hi, -lo
    return K % 4, hi, lo


def qd_of_angle(theta):
    """ラジアン → (q, (c, s))。π/2 を法に縮めて余り r ∈ [−π/4, π/4] を「本体 + 誤差」で（|θ| < 2¹⁹·π/2 は Cody–Waite, それより大きいと
    Payne–Hanek: 2/π を 1,400 ビットの整数で持ち Python の整数でちょうど縮める）。領域ごとの式: r ≥ 0 なら α = r で (cos r : sin r)、r < 0 なら
    次の軸の側で α = π/2 + r なので (sin|r| : cos r)。どちらの軸のそばでも軸からの距離を r から直接作るので、π/2 − α の引き算が出ない。"""
    xp = _xp(theta)
    tonp = (lambda a: a.detach().cpu().numpy()) if xp.__name__ == 'torch' else np.asarray
    th = tonp(theta).astype(np.float64); shp = th.shape; th = th.reshape(-1)
    n = np.rint(th * _INV_PIO2)
    t = th - n * _P1                                                                   # ちょうど
    r, e1 = _B._two_sum(t, -n * _P2)
    r, e2 = _B._two_sum(r, -n * _P3)
    lo = e1 + e2 - n * _P3T
    hi = r + lo; lo = lo - (hi - r)
    k = np.mod(n, 4).astype(np.int64)
    big = np.abs(th) >= _CW_LIMIT
    for i in np.nonzero(big & np.isfinite(th))[0]:
        k[i], hi[i], lo[i] = _reduce_big(float(th[i]))
    pos = hi >= 0
    sh_, ch_ = np.sin(np.abs(hi)), np.cos(hi)
    sabs = sh_ + np.where(pos, lo, -lo) * ch_                                          # sin|r|
    cr = ch_ - lo * np.where(pos, sh_, -sh_)                                           # cos r
    c = np.where(pos, cr, sabs); sv = np.where(pos, sabs, cr)
    q = np.where(pos, k, (k - 1) % 4).astype(np.int8)
    sv = np.where((hi == 0) & (lo == 0), 0.0, sv) + 0.0
    P = np.stack([c, sv], -1).reshape(shp + (2,))
    q = q.reshape(shp)
    if xp.__name__ == 'torch':                                                         # 値は上で作ったもの、勾配は余り r = θ − kπ/2 の傾き 1 で流す
        import torch
        dt = theta.dtype; dev = theta.device
        h = torch.as_tensor(hi.reshape(shp), dtype=dt, device=dev) + (theta - theta.detach())
        l = torch.as_tensor(lo.reshape(shp), dtype=dt, device=dev); pp = torch.as_tensor(pos.reshape(shp), device=dev)
        sh_t, ch_t = torch.sin(h.abs()), torch.cos(h)
        sabs_t = sh_t + torch.where(pp, l, -l) * ch_t; cr_t = ch_t - l * torch.where(pp, sh_t, -sh_t)
        c_t = torch.where(pp, cr_t, sabs_t); s_t = torch.where(pp, sabs_t, cr_t)
        s_t = torch.where(torch.as_tensor(((hi == 0) & (lo == 0)).reshape(shp), device=dev), torch.zeros_like(s_t), s_t)
        return torch.as_tensor(q, device=dev), torch.stack([c_t, s_t], -1)
    dt = np.asarray(theta).dtype if np.issubdtype(np.asarray(theta).dtype, np.floating) else np.float64
    return q, P.astype(dt)


def qd_angle(Q):
    """(q, (c, s)) → ラジアン [0, 2π)。"""
    q, P = Q; xp = _xp(P)
    a = xp.arctan2(P[..., 1], P[..., 0])
    qf = q.to(P.dtype) if xp.__name__ == 'torch' else q.astype(P.dtype)
    return qf * HALF_PI + a


def qd_xy(Q):
    """(q, (c, s)) → (cos θ, sin θ)（長さ 1 に）。"""
    q, P = Q; xp = _xp(P); c, s = P[..., 0], P[..., 1]
    r = xp.sqrt(c * c + s * s); c, s = c / r, s / r
    x = xp.where(q == 0, c, xp.where(q == 1, -s, xp.where(q == 2, -c, s)))
    y = xp.where(q == 0, s, xp.where(q == 1, c, xp.where(q == 2, -s, -c)))
    return x, y


def qd_t(Q):
    """象限の中の t = tan(α − π/4) = (s − c)/(s + c): 象限の真ん中の対角線（α = π/4）からのずれ。§1 の 4 つの区切りがそのまま使える。"""
    q, P = Q; c, s = P[..., 0], P[..., 1]
    return (s - c) / (s + c)


def qd_mul(Q1, Q2):
    """回転（角度の足し算）: 番号の足し算と対の複素数の積, 実部 ≤ 0 で繰り上がり（ちょうど 0 は次の象限の始まり）。
    実部 c₁c₂ − s₁s₂ は誤差なしの積と補正つきの和（Dekker; triproj と同じ）で、軸のすぐそばでも符号と小さな成分を相対精度で。"""
    (q1, P1), (q2, P2) = Q1, Q2; xp = _xp(P1)
    c1, s1, c2, s2 = P1[..., 0], P1[..., 1], P2[..., 0], P2[..., 1]
    re = _B._dot2(c1, c2, -s1, s2)
    im = c1 * s2 + s1 * c2                                                              # 負でない項の和（打ち消さない）
    carry = re <= 0
    c = xp.where(carry, im, re); s = xp.where(carry, -re, im)
    q = q1 + q2 + _i8(xp, carry); q = q - 4 * (q // 4)
    c, s = _renorm(xp, c, s)
    return q, _cat(xp, [c[..., None], s[..., None]])


def qd_inv(Q):
    """逆向き −θ: α = 0 なら (−q, (c, 0))、それ以外は (3 − q, (s, c))。"""
    q, P = Q; xp = _xp(P); c, s = P[..., 0], P[..., 1]
    axis = s == 0
    qa = (4 - q) % 4; qb = (3 - q) % 4
    qn = xp.where(axis, qa, qb)
    return qn, _cat(xp, [xp.where(axis, c, s)[..., None], xp.where(axis, s, c)[..., None]])


def qd_cexp(x, y):
    """exp(x + iy) を大きさと向きに分けて: 大きさ e^x は 3 領域の形（tri_of_logn: |z| ≈ 1 のそばは tanh(x/2), 端は 2σ(∓x) で、どこでも相対精度;
    t では 1 に丸まる x でも端までの距離を保つ）、向きは qd_of_angle(y)。"""
    from .tri import tri_of_logn
    return tri_of_logn(x), qd_of_angle(y)


def qd_clog(T, Q):
    """log z を大きさ（3 領域の形）と向きから: 実部 log|z| = logn_of_tri（真ん中は log1p の差, 端は log e − log(2 − e) で相対精度;
    |z| = 0 は log 0 = 0 の予約語）、虚部 arg = qd_angle(Q)。"""
    from .tri import logn_of_tri, _is_zero
    xp = _xp(T[0]); z = _is_zero(T)
    with np.errstate(divide='ignore') if xp is np else _Null():
        re = logn_of_tri(T)
    return xp.where(z, xp.zeros_like(re), re), qd_angle(Q)


class _Null:
    def __enter__(self): return self
    def __exit__(self, *a): return False
