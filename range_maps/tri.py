# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""3 領域の形 — 三つの点（始まり −1・基準 0・終わり 1）のうち最も近い点 r からの符号つきのずれ s = t − r を持つ。

      領域 r    範囲（t）          範囲（n）         持つ値 s = t − r
      +1       t ≥ ½             n ≥ 3            t − 1 ∈ [−½, 0)
       0       |t| < ½           ⅓ < n < 3        t ∈ (−½, ½)
      −1       t ≤ −½            n ≤ ⅓            t + 1 ∈ [0, ½]
  戻すのはどの領域でも t = r + s、逆数はどの領域でも (s, r) → (−s, −r)（0 は 0 のまま）、s を増やすと t も増える（dt/ds = 1, 境目で勾配の向きが反転しない）。

  s の絶対値はいつも ½ 以下で、浮動小数点が 0 の近くで持つ細かさを三つの点すべてで使える: t のままだと端の近くは絶対精度だけ、
  補助座標の対 (1 − t, 1 + t) だと基準の近くで 1 ± t が 1 に丸まり失う（t = 10⁻²⁰ が 0 になる）。3 領域なら三つとも相対精度。
  境界 ±½ は、t ∈ [½, 1] で 1 − t がちょうど計算できる（Sterbenz）いちばん内側の所: 領域を行き来しても丸めが入らない。n では 3 と ⅓（逆数どうし）。

  境界の比べ（60〜1000 桁の計算と比べて）: 演算（積・和・比・並列・べき）は ±0.3・±0.5・±0.7 のどれでも、避けられない誤差（入力の s の
  1 ulp ＋ 結果の 1 ulp）の 1.5 倍以内で差がない。差が出るのは変換: ±0.3 は t → 3 領域 → t がちょうど戻らない（float32 で 1 割）、
  ±0.7 は真ん中が広がって端に近い値を t で持つため、最も近い点からの距離の精度が少し落ちる（float32 で 0.48 → 0.80 eps）。±½ が両方を満たす。

  形は組 (s, r)（s は浮動小数点, r は int8 で −1・0・1）。始まり（0）は (0, −1) でちょうど表せて届く、終わり（∞）は s を
  0 より小さい最大の数（−最小の正の数）で止めて届かない。演算:
      tri_mul / tri_div / tri_add / tri_parallel / tri_pow / tri_recip
  逆数は (s, r) → (−s, −r) だけで正確（0 の逆数は 0 のまま = 擬似逆）。並列の和は逆数の双対。
  積・和・べきは、各数を大きいほうが 1 の対 (a′, b′)（小さいほうを相対精度のまま）にして正の数の積と和だけで計算し、結果の領域を
  決めてから: 端の領域は対から（相対精度）、真ん中は t の式（ops の ⊕・⊞, 入力の t が正確に戻る場合）か反対の端どうしの比 (B − A)/(A + B)。
  変換: tri_of_t / t_of_tri / tri_of_n / n_of_tri / tri_of_logn / logn_of_tri / tri_of_pair / pair_of_tri, 行は row.tri(x)。
  numpy と torch のどちらでも動く（勾配は s を通る; r は整数）。対や (A, B) を縮める共通の数は結果（比）に効かないので勾配を流さない
  （ごく小さな数で割る項の勾配が打ち消し合って ∞ − ∞ になるのを避ける）。勾配が ∞ になるのは、本当の傾きが float の範囲を超えるとき
  （例: 両方が最小の非正規数の、反対の端どうしの積 — 傾き ≈ 10³²³）だけ。
"""
import math
import numpy as np
from ._backend import _xp, _below, _floor_tiny, _const
from . import _backend as _B
from .ops import oplus, boxplus

EDGE = 0.5                       # 領域の境界（t）。n では K = (1 + EDGE)/(1 − EDGE) = 3 と 1/K = ⅓（比べるために変えられる）


def _K():
    return (1 + EDGE) / (1 - EDGE)


def _i8(xp, m):
    return m.to(xp.int8) if xp.__name__ == 'torch' else m.astype(np.int8)


def _region(xp, hi, lo):
    return _i8(xp, hi) - _i8(xp, lo)


def _f(xp, c, a, b):
    return xp.where(c, a, b)


def tri_of_t(t):
    """t → (s, r)。1 − t・1 + t は |t| ≥ ½ で正確。入力の 1 は精度の上限として。"""
    xp = _xp(t); t = _below(t); e = EDGE; hi, lo = t >= e, t <= -e
    s = _f(xp, hi, -_floor_tiny(1 - t), _f(xp, lo, 1 + t, t))                       # 終わりの側は t − 1（0 にしない = 終わりに届かない）
    return s, _region(xp, hi, lo)


def t_of_tri(T):
    """t = r + s（どの領域でも同じ式）。"""
    s, r = T; xp = _xp(s)
    return _below(r.to(s.dtype) + s if xp.__name__ == 'torch' else r.astype(s.dtype) + s)


def pair_of_tri(T):
    """(s, r) → 補助座標の対 (1 − t, 1 + t)（真ん中は 1 ± s で基準の近くの精度を失う）。"""
    s, r = T; xp = _xp(s)
    a = _f(xp, r == 1, -s, _f(xp, r == -1, 2 - s, 1 - s)); b = _f(xp, r == 1, 2 + s, _f(xp, r == -1, s, 1 + s))
    return xp.stack([a, b], -1)


def tri_of_pair(P):
    xp = _xp(P); a, b = P[..., 0], P[..., 1]; tot = a + b; ok = tot > 0; tot = _f(xp, ok, tot, xp.ones_like(tot))
    K = _K(); hi, lo = b >= K * a, a >= K * b
    s = _f(xp, hi, -_floor_tiny(2 * a / tot), _f(xp, lo, 2 * b / tot, (b - a) / tot))
    return s, _region(xp, hi, lo)


def tri_of_n(n):
    """n ∈ [0, ∞] → (s, r)。端の領域は 2/(n + 1)・2n/(n + 1)（相対精度; ∞ は終わりの一つ手前）、真ん中は (n − 1)/(n + 1)。"""
    xp = _xp(n); K = _K(); hi, lo = n >= K, n <= 1 / K; one = xp.ones_like(n)
    nh, nl, nm = _f(xp, hi, n, K * one), _f(xp, lo, n, xp.zeros_like(n)), _f(xp, hi | lo, one, n)     # 使わない側に ∞ を入れない
    s = _f(xp, hi, -_floor_tiny(2 / (nh + 1)), _f(xp, lo, 2 * nl / (nl + 1), (nm - 1) / (nm + 1)))
    return s, _region(xp, hi, lo)


def n_of_tri(T):
    """(s, r) → n（有界でない; 終わりの領域では大きな数。float の範囲を超える n は ∞ として読み出す）。"""
    s, r = T; xp = _xp(s); P = pair_of_tri(T)
    if xp is np:
        with np.errstate(over='ignore', divide='ignore'):
            return P[..., 1] / P[..., 0]
    return P[..., 1] / P[..., 0]


def tri_of_logn(L):
    """log n → (s, r)。真ん中は tanh(L/2)、端は 2·sigmoid(∓L)（どれも相対精度; ±∞ も可）。"""
    xp = _xp(L); lk = math.log(_K()); hi, lo = L >= lk, L <= -lk
    Lh, Ll, Lm = _f(xp, hi, L, lk * xp.ones_like(L)), _f(xp, lo, L, -lk * xp.ones_like(L)), _f(xp, hi | lo, xp.zeros_like(L), L)
    eh, el = xp.exp(-Lh), xp.exp(Ll)
    s = _f(xp, hi, -_floor_tiny(2 * eh / (1 + eh)), _f(xp, lo, 2 * el / (1 + el), xp.tanh(Lm / 2)))
    return s, _region(xp, hi, lo)


def logn_of_tri(T):
    """(s, r) → log n（真ん中は log1p(s) − log1p(−s), 端は e = |s| で ±(log e − log(2 − e)); 始まりは −∞）。"""
    s, r = T; xp = _xp(s); hi, lo = r == 1, r == -1; one = xp.ones_like(s)
    se = _f(xp, hi | lo, xp.abs(s), one); sm = _f(xp, hi | lo, xp.zeros_like(s), s); pos = se > 0
    le = xp.log(_f(xp, pos, se, one)) - xp.log(2 - se)
    le = _f(xp, pos, le, -math.inf * one)
    return _f(xp, hi, -le, _f(xp, lo, le, xp.log1p(sm) - xp.log1p(-sm)))


def _pair_exact(T):
    """対 (a, b)（a + b = 2）。端の領域の小さいほうは |s| そのもの（割らないので最小の非正規数も残る）、真ん中は (1 − s, 1 + s)。"""
    s, r = T; xp = _xp(s); e = xp.abs(s)
    a = _f(xp, r == 1, e, _f(xp, r == -1, 2 - e, 1 - s)); b = _f(xp, r == 1, 2 - e, _f(xp, r == -1, e, 1 + s))
    return a, b


def _scaled(T):
    """大きいほうが 1 の対 (a′, b′) = (a, b)/max(a, b)（べき用: k 乗であふれない）。小さいほうは |s|/(2 − |s|) で、最小の非正規数は 0 に丸まる。"""
    s, r = T; xp = _xp(s); one = xp.ones_like(s)
    e = xp.abs(s); q = _f(xp, (r == 0) & (s >= 0), (1 - s) / (1 + s), _f(xp, r == 0, (1 + s) / (1 - s), e / (2 - e)))
    a = _f(xp, r == -1, one, _f(xp, (r == 0) & (s < 0), one, q))
    b = _f(xp, r == 1, one, _f(xp, (r == 0) & (s >= 0), one, q))
    return a, b


def _unit(xp, A, B):
    """(A, B) を大きいほうが 1 になるよう割る（結果は比 B/A だけで決まる; 割る数には勾配を流さない。
    両方がごく小さいと A + B で割る所の勾配があふれて NaN になるのを避ける）。"""
    m = _const(xp.maximum(A, B)); ok = m > 0; m = _f(xp, ok, m, xp.ones_like(m))
    return A / m, B / m


def _from_AB(xp, A, B, mid):
    """n = B/A を (s, r) に。真ん中は渡された mid（打ち消しの起きない式で計算したもの）。"""
    tot = A + B; ok = tot > 0; tot = _f(xp, ok, tot, xp.ones_like(tot)); K = _K(); hi, lo = B >= K * A, A >= K * B
    s = _f(xp, hi, -_floor_tiny(2 * A / tot), _f(xp, lo, 2 * B / tot, mid))
    return s, _region(xp, hi, lo)


def tri_mul(X, Y):
    """n₁n₂。A = a₁a₂, B = b₁b₂（対は a + b = 2 のままで割らない: 積は 4 以下であふれず、最小の非正規数も残る）;
    真ん中の結果は、反対の端どうしなら (B − A)/(A + B)、それ以外は t の ⊕。ちょうどの 0 は入口で吸い込む（0 × 終わりの近く = 0）。"""
    from .triproj import _lift_k, _pow2
    xp = _xp(X[0]); (a1, b1), (a2, b2) = _pair_exact(X), _pair_exact(Y)
    k1, k2 = _lift_k(xp, a1, b1), _lift_k(xp, a2, b2)                                   # 非正規数の成分は 2 のべきで大きくしてから掛ける
    a1, b1, a2, b2 = _pow2(xp, a1, -k1), _pow2(xp, b1, -k1), _pow2(xp, a2, -k2), _pow2(xp, b2, -k2); A0, B0 = a1 * a2, b1 * b2
    m = _const(xp.maximum(A0, B0)); m = _f(xp, m > 0, m, xp.ones_like(m)); A, B = A0 / m, B0 / m
    opp = (X[1] * Y[1]) == -1; tot = A + B; tot1 = _f(xp, tot > 0, tot, xp.ones_like(tot))
    # 反対の端どうし: B − A = 2(e_始まり − e_終わり)（展開すると積の差が距離の差になる; 近ければ引き算は正確）
    e1, e2 = xp.abs(X[0]), xp.abs(Y[0]); x_end = X[1] == 1
    d_opp = _pow2(xp, 2 * (_f(xp, x_end, e2, e1) - _f(xp, x_end, e1, e2)), -(k1 + k2)) / m          # 対と同じ倍率 2^(k₁+k₂)
    mid = _f(xp, opp, d_opp / tot1, oplus(t_of_tri(X), t_of_tri(Y)))
    s, r = _from_AB(xp, A, B, mid); z = _is_zero(X) | _is_zero(Y)
    return _f(xp, z, xp.zeros_like(s), s), _f(xp, z, -xp.ones_like(r), r)


def tri_add(X, Y):
    """n₁ + n₂ = (b₁a₂ + b₂a₁)/(a₁a₂)。a′ どうしの積を作る前に max(a₁′, a₂′) で割る; 真ん中の結果は t の ⊞（入力はどちらも端でない）。"""
    from .triproj import _lift_k, _pow2
    xp = _xp(X[0]); (a1, b1), (a2, b2) = _pair_exact(X), _pair_exact(Y)
    k1, k2 = _lift_k(xp, a1, b1), _lift_k(xp, a2, b2)                                   # 非正規数の成分は 2 のべきで大きくしてから（各数の対は共通の数を掛けても同じ）
    a1, b1, a2, b2 = _pow2(xp, a1, -k1), _pow2(xp, b1, -k1), _pow2(xp, a2, -k2), _pow2(xp, b2, -k2)
    m = _const(xp.maximum(a1, a2)); ok = m > 0; m = _f(xp, ok, m, xp.ones_like(m)); r1, r2 = a1 / m, a2 / m   # 縮める数は比に効かない（勾配を流さない）
    A, B = _unit(xp, a1 * r2, b1 * r2 + b2 * r1)
    return _from_AB(xp, A, B, _add_mid(X, Y))


def _add_mid(X, Y):
    """和の結果が真ん中のとき。どちらも真ん中なら t の ⊞（t が正確）。片方が始まりの領域（s₁ = 1 + t₁）なら、t₁ = s₁ − 1 に戻すと
    小さな s₁ が丸めで消えるので、t = (b₁a₂ + 2a₁t₂)/(b₁a₂ + b₂a₁ + a₁a₂)（b₁ = s₁, a₁ = 2 − s₁, t₂ = s₂, a₂ = 1 − s₂, b₂ = 1 + s₂; 引き算なし）。
    （端の領域が入ると和は 3 以上で真ん中にならない; 始まりどうしは結果が −0.2 以下で丸めが効かない）"""
    xp = _xp(X[0]); (s1, r1), (s2, r2) = X, Y
    sw = (r2 == -1) & (r1 == 0)                                                       # 始まりの側を 1 番目に
    st, sm = _f(xp, sw, s2, s1), _f(xp, sw, s1, s2)
    b1, a1, a2, b2 = st, 2 - st, 1 - sm, 1 + sm
    mixed = ((r1 == -1) & (r2 == 0)) | sw
    # 始まりの近く＋真ん中: 分子 b₁a₂ + 2a₁t₂ を展開して s₁ + 4s₂ − 3s₁s₂（結果が基準に近いと打ち消す → 積 s₁s₂ を誤差なしに分け、
    # 4 倍・2 倍はちょうどなので 3 = 1 + 2 として補正つきで足す; 4 − 3s₁ を先に作るとその丸めが残る）
    pm, em = _B._two_prod(st, sm)
    t_mixed = _B._sum_c([st, 4 * sm, -pm, -2 * pm, -em, -2 * em]) / (b1 * a2 + b2 * a1 + a1 * a2)
    # 真ん中どうし: ⊞ の分子 1 + t₁ + t₂ − 3t₁t₂ を同じく（3 = 1 + 2 でちょうど）、分母は打ち消さない
    t1, t2 = t_of_tri(X), t_of_tri(Y); p, e = _B._two_prod(t1, t2); one = xp.ones_like(t1)
    num = _B._sum_c([one, t1, t2, -p, -2 * p, -e, -2 * e]); den = 3 - t1 - t2 - t1 * t2
    both_mid = (r1 == 0) & (r2 == 0)
    return _f(xp, mixed, t_mixed, _f(xp, both_mid, num / den, boxplus(t1, t2)))


class _NullCtx:
    def __enter__(self): return self
    def __exit__(self, *a): return False


def tri_scale(T, e):
    """n^e（e は任意の実数）を 3 領域の形で。端は対のべき (a′^e, b′^e)（大きいほうが 1 の対なのであふれず、log を経由しないので大きな n でも
    相対精度: log n から e^(e·log n) を作ると log n の絶対誤差が |e·log n| 倍に増える）、真ん中は tanh(e·atanh s)。e < 0 は逆数のべき、
    e = 0 は 1（0⁰ = 1）。始まり 0 は e ≠ 0 で始まりのまま（e < 0 は擬似逆）。n = 0 で滑らかなのは e = 1 だけ。
    真ん中の出力は tanh(e·log n/2)（log n は logn_of_tri で相対精度; e·log n が小さいので log を経由しても誤差は増えない）。"""
    s, r = T; xp = _xp(s)
    if e == 0:
        return xp.zeros_like(s), (xp.zeros_like(r) if xp.__name__ == 'torch' else np.zeros_like(r))
    if e < 0:
        T, e = tri_recip(T), -e
        s, r = T
    if e == 1:
        return T
    a, b = _scaled(T); A, B = _unit(xp, a ** e, b ** e)
    z0 = _is_zero(T)
    with np.errstate(divide='ignore', invalid='ignore') if xp is np else _NullCtx():
        L = logn_of_tri((_f(xp, z0, xp.ones_like(s) * 0.0, s), _f(xp, z0, xp.zeros_like(r), r)))
    S, R = _from_AB(xp, A, B, xp.tanh(e * L / 2))                                     # 真ん中の出力はどの入力からでも tanh(e·log n/2)（端の入力でも e < 1 なら真ん中に来る）
    z = _is_zero(T)
    return _f(xp, z, xp.zeros_like(S), S), _f(xp, z, -xp.ones_like(R), R)


# 対の成分を領域ごとの (1, x) の一次式で: x は真ん中なら s、端なら e = |s|（回路 tri64 の係数の表と同じ考え方）
#                始まり r = −1      真ん中 r = 0       終わり r = 1
#   a（1 − t）     2 − e            1 − s              e
#   b（1 + t）     e                1 + s              2 − e
def _lin(xp, T):
    """(s, r) → x と、a・b の係数 (a₀, a₁, b₀, b₁)（a = a₀ + a₁x, b = b₀ + b₁x; 係数は 0・±1・2 なので掛けても丸めない）。"""
    s, r = T; x = _f(xp, r == 0, s, xp.abs(s)); one = xp.ones_like(s); z = xp.zeros_like(s)
    a0 = _f(xp, r == -1, 2 * one, _f(xp, r == 0, one, z)); a1 = _f(xp, r == 1, one, -one)
    b0 = _f(xp, r == -1, z, _f(xp, r == 0, one, 2 * one)); b1 = _f(xp, r == 1, -one, one)
    return x, a0, a1, b0, b1


def _bil_terms(xp, p, q, x1, x2, x1x2, k1, k2):
    """(p₀ + p₁x₁)(q₀ + q₁x₂)·2^(k₁+k₂) を、丸めのない項の並びで（x は 2^k 倍してあるもの, x₁x₂ はその誤差なしの積の (本体, 誤差)）:
    p₀q₀·2^(k₁+k₂) + p₀q₁x₂·2^k₁ + p₁q₀x₁·2^k₂ + p₁q₁x₁x₂。どの項にも同じ 2^(k₁+k₂) が掛かるので、比も大小も変わらない。"""
    (p0, p1), (q0, q1) = p, q; (h, e) = x1x2
    L = lambda v, k: _ldexp(xp, v, k)
    return [L(p0 * q0, k1 + k2), L(p0 * q1 * x2, k1), L(p1 * q0 * x1, k2), p1 * q1 * h, p1 * q1 * e]


def _ldexp(xp, v, k):
    return _B._ldexp(v, k)


def _frexp_e(xp, v):
    return xp.frexp(v)[1] if xp.__name__ == 'torch' else np.frexp(v)[1]


def tri_diff(X, Y):
    """n₁ − n₂ → (符号 −1・0・1, |n₁ − n₂| の 3 領域の形)。打ち消しを領域ごとの式で: n₁ − n₂ = D/A, D = b₁a₂ − b₂a₁, A = a₁a₂ を
    (1, x) の一次式の積として展開し、x₁x₂ を誤差なしに分け（Dekker）、項を補正つきで足す（引き算は式の中だけ）。真ん中どうしで s が小さくても、
    端どうしでも、領域の境目をまたぐ組でも、差を相対精度で持つ。結果の領域も |D| と 3A を同じ式で比べて決め、真ん中は (|D| − A)/(|D| + A) を同じ項で。"""
    xp = _xp(X[0]); x1, a10, a11, b10, b11 = _lin(xp, X); x2, a20, a21, b20, b21 = _lin(xp, Y)
    # 終わりの領域の小さな x（a = e）は 2^k 倍してから: 終わりどうしで A = e₁e₂ がアンダーフローしないように。終わりの領域は a の定数が 0 なので、
    # 2^(k₁+k₂) が掛かる定数の項は b·b（どちらも 2 − e）の組だけで、それは A にも D にも出ない（D の定数は b₀a₀ = 0）。
    # 始まりの領域は小さな成分 b = e が D の側に出るだけ（A ≈ 4）なので、倍率は要らない。
    def kof(x, r):
        k = -_frexp_e(xp, x); z = xp.zeros_like(k)
        return _f(xp, (r == 1) & (x > 0), xp.minimum(xp.maximum(k, z), 1000 + z), z)
    k1, k2 = kof(x1, X[1]), kof(x2, Y[1])
    x1, x2 = _ldexp(xp, x1, k1), _ldexp(xp, x2, k2)
    pr = _B._two_prod(x1, x2)
    Dp = _bil_terms(xp, (b10, b11), (a20, a21), x1, x2, pr, k1, k2); Dm = _bil_terms(xp, (a10, a11), (b20, b21), x1, x2, pr, k1, k2)
    Dt = Dp + [-u for u in Dm]
    At = _bil_terms(xp, (a10, a11), (a20, a21), x1, x2, pr, k1, k2)
    D = _B._sum_c(Dt); A = _B._sum_c(At)
    sg = xp.sign(D); aD = xp.abs(D)
    Dabs = [sg * u for u in Dt]
    hi = _B._sum_c(Dabs + [-3 * u for u in At]) >= 0                                  # |D| ≥ 3A: 終わり
    lo = _B._sum_c(At + [-3 * u for u in Dabs]) >= 0                                  # A ≥ 3|D|: 始まり
    tot = aD + A; tot = _f(xp, tot > 0, tot, xp.ones_like(tot))
    mid = _B._sum_c(Dabs + [-u for u in At]) / tot
    s = _f(xp, hi, -_floor_tiny(2 * A / tot), _f(xp, lo, 2 * aD / tot, mid))
    zero = aD == 0; s = _f(xp, zero, xp.zeros_like(s), s); r = _region(xp, hi & ~zero, lo | zero)
    sgn = sg.to(xp.int8) if xp.__name__ == 'torch' else sg.astype(np.int8)
    return sgn, (s, r)


def _is_zero(T):
    return (T[1] == -1) & (T[0] == 0)


def tri_recip(T):
    """1/n: どの領域でも (s, r) → (−s, −r)（正確）。0 の逆数は 0（擬似逆; 始まりのまま）。"""
    s, r = T; xp = _xp(s); z = _is_zero(T)
    return _f(xp, z, s, -s), (_f(xp, z, r, -r).to(r.dtype) if xp.__name__ == 'torch' else np.where(z, r, -r).astype(np.int8))


def tri_div(X, Y):
    """n₁/n₂（0 で割ると 0）。"""
    return tri_mul(X, tri_recip(Y))


def tri_parallel(X, Y):
    """n₁n₂/(n₁ + n₂) = 1/(1/n₁ + 1/n₂)（逆数は正確なので双対で）。0 は吸い込む。"""
    xp = _xp(X[0]); s, r = tri_recip(tri_add(tri_recip(X), tri_recip(Y))); z = _is_zero(X) | _is_zero(Y)
    return _f(xp, z, xp.zeros_like(s), s), (_f(xp, z, -xp.ones_like(r), r) if xp.__name__ == 'torch' else np.where(z, -1, r).astype(np.int8))


def tri_pow(T, k):
    """n^k（k は正の整数）。端は対のべき（大きいほうが 1 なのであふれない）、真ん中は tanh(k·atanh s)。"""
    if int(k) != k or k < 1:
        raise ValueError('k は正の整数')
    if int(k) == 1:
        return T
    s, r = T; xp = _xp(s); k = int(k); a, b = _scaled(T); A, B = _unit(xp, a ** k, b ** k)
    sm = _f(xp, r == 0, s, xp.zeros_like(s))
    return _from_AB(xp, A, B, xp.tanh(k * xp.arctanh(sm)))
