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
      作る          qd_of_angle（ラジアンから; π/2 を法に縮める）・qd_of_xy（ベクトル・複素数の (x, y) から; 割り算なし）。0 の向きは arg 0 = 0 の約束で (0, (1, 0))。
  複素数の exp と log は大きさと向きに分かれる（qd_cexp・qd_clog）: 大きさは対 (a, b)（n = b/a）、向きは象限の形。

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
    one = xp.ones_like(c)
    k = xp.ldexp(one, -e) if xp.__name__ == 'torch' else np.ldexp(one, -e)
    k = xp.where(m > 0, k, one)
    return c * k, s * k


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


def qd_of_angle(theta):
    """ラジアン → (q, (c, s))。π/2 を法に縮めてから (cos α, sin α)（|θ| が大きいと縮小の丸めが効く: Payne–Hanek はしない）。"""
    xp = _xp(theta)
    k = xp.floor(theta / HALF_PI); a = theta - k * HALF_PI
    over = a >= HALF_PI; k = xp.where(over, k + 1, k); a = xp.where(over, a - HALF_PI, a)
    neg = a < 0; k = xp.where(neg, k - 1, k); a = xp.where(neg, a + HALF_PI, a)
    q = k - 4 * xp.floor(k / 4)
    q = q.to(xp.int8) if xp.__name__ == 'torch' else q.astype(np.int8)
    return q, _cat(xp, [xp.cos(a)[..., None], xp.sin(a)[..., None]])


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
    """exp(x + iy) を大きさと向きに分けて: 大きさ e^x は対 (2σ(−x), 2σ(x))（n = b/a = e^x; t では 1 に丸まる x でも端までの距離を保つ）、向きは qd_of_angle(y)。"""
    from .signed import _sigmoid
    xp = _xp(x)
    P = _cat(xp, [_floor_tiny((2 * _sigmoid(xp, -x))[..., None]), (2 * _sigmoid(xp, x))[..., None]])
    return P, qd_of_angle(y)


def qd_clog(P, Q):
    """log z を大きさと向きから: 実部 log|z| = log(b/a)（対の差を直接使い 1 の近くでも相対精度; |z| = 0 は log 0 = 0 の予約語）、虚部 arg = qd_angle(Q)。"""
    from .signed import _log_ratio
    xp = _xp(P); a, b = P[..., 0], P[..., 1]
    zero = b == 0
    h = (a + b) / 2; d = (b - a) / 2                                                   # b/a = (h + d)/(h − d)
    re = _log_ratio(xp, xp.where(zero, xp.zeros_like(d), d), h)
    return xp.where(zero, xp.zeros_like(re), re), qd_angle(Q)
