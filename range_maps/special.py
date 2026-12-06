# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""特殊関数を、値域の領域ごとに精度の出る式で（docs/types_and_operations.md §6）。出力は 3 領域の形 (s, r)（range_maps.tri）。

  erf      tri_erf(x)      実数 → 両端の開いた座標 (−1, 0, 1)。真ん中 |x| < 0.4769（erf = ±½ の所）は erf(x) そのもの（0 のそばで相対精度）、
                           端は erfc(|x|) = 端までの距離を直接（float の erf が 1 に丸まる所でも残る）。両端には届かない（s は 0 より大きい最小の数で止める）。
  log Γ    lgamma(x)       根（x = 1, 2; log Γ = 0）のそばは級数（A&S 6.1.33）: x ∈ [0.5, 1.5) は log Γ(1 + ε) = −log1p ε + (1 − γ)ε + S(ε),
                           x ∈ [1.5, 2.5) は log Γ(2 + ε) = (1 − γ)ε + S(ε)（[2.5, 3.5) はそれに log(2 + ε) を足す）, S(ε) = Σ_{n≥2} (−1)ⁿ (ζ(n) − 1) εⁿ/n（|ε| ≤ ½ で 40 項）。
                           標準の lgamma はこの帯で相対精度を失う（根のそばで桁違い・x = 2.00075 で 2,449 eps）。それ以外は標準の lgamma。
  Γ        tri_gamma(n)    0 以上の量 → 0 以上の量。log Γ から 3 領域の形に（Γ ≈ 1 のそばも、Γ が大きい所も相対精度; float の範囲を超える Γ も
                           終わりの一つ手前で止まる）。Γ(0) = 0（擬似逆: 1/Γ(0) = 0 の逆数・漸化式 Γ(0) = Γ(1)/0 を a/0 = 0 で, どちらも同じ）。
  1/Γ      tri_rgamma(n)   3 領域の形の逆数（(s, r) → (−s, −r), 正確）。1/Γ(0) = 0。
  log Γ    sv_lgamma(n)    実数型（大きさと符号の組; sv_log と同じ分けた形）。
  numpy と torch のどちらでも動く（numpy は標準の math の関数を要素ごとに; torch は torch.erf・erfc・lgamma）。
"""
import math
import numpy as np
from ._backend import _xp, _floor_tiny

_ZM1 = (0.6449340668482264, 0.2020569031595943, 0.08232323371113819, 0.03692775514336993, 0.01734306198444914, 0.008349277381922827,
        0.00407735619794434, 0.0020083928260822143, 0.0009945751278180853, 0.0004941886041194645, 0.0002460865533080483,
        0.00012271334757848915, 6.124813505870483e-05, 3.058823630702049e-05, 1.528225940865187e-05, 7.637197637899763e-06,
        3.81729326499984e-06, 1.908212716553939e-06, 9.539620338727962e-07, 4.769329867878064e-07, 2.38450502727733e-07,
        1.1921992596531106e-07, 5.960818905125948e-08, 2.980350351465228e-08, 1.4901554828365043e-08, 7.45071178983543e-09,
        3.725334024788457e-09, 1.862659723513049e-09, 9.313274324196682e-10, 4.656629065033784e-10, 2.3283118336765053e-10,
        1.164155017270052e-10, 5.820772087902701e-11, 2.9103850444971e-11, 1.4551921891041985e-11, 7.275959835057482e-12,
        3.637979547378651e-12, 1.818989650307066e-12, 9.094947840263888e-13)      # ζ(n) − 1, n = 2 … 40
_EULER = 0.5772156649015329
_XHALF = 0.4769362762044699                                                            # erf(x) = ½


def _vec(xp, fn, tfn, x):
    """要素ごとの標準の関数（numpy は math を float64 で, torch は torch の関数）。"""
    if xp.__name__ == 'torch':
        return tfn(x)
    x = np.asarray(x); dt = x.dtype if np.issubdtype(x.dtype, np.floating) else np.float64
    return np.frompyfunc(fn, 1, 1)(x.astype(np.float64)).astype(np.float64).astype(dt)


def _series(xp, e):
    """S(ε) = Σ_{n≥2} (−1)ⁿ (ζ(n) − 1) εⁿ/n（ホーナー）。"""
    acc = 0 * e
    for n in range(40, 1, -1):
        acc = ((-1) ** n) * _ZM1[n - 2] / n + e * acc
    return e * e * acc


def lgamma(x):
    """log Γ(x), x ≥ 0（x = 0 は Γ(0) = 0 なので log 0 = 0 の予約語）。根 x = 1, 2 のそばは級数で相対精度。"""
    xp = _xp(x); one = xp.ones_like(x); zero = xp.zeros_like(x)
    r1 = (x >= 0.5) & (x < 1.5); r2 = (x >= 1.5) & (x < 2.5); r3 = (x >= 2.5) & (x < 3.5)
    e1 = xp.where(r1, x - 1, zero); e2 = xp.where(r2, x - 2, xp.where(r3, x - 3, zero))   # 引き算はどれもちょうど（Sterbenz）
    L1 = -xp.log1p(e1) + (1 - _EULER) * e1 + _series(xp, e1)
    L2 = (1 - _EULER) * e2 + _series(xp, e2)                                          # log Γ(2 + ε)
    L3 = xp.log1p(1 + e2) + L2                                                         # log Γ(3 + ε) = log(2 + ε) + log Γ(2 + ε)（打ち消さない）
    xs = xp.where(r1 | r2 | r3 | (x <= 0), one, x)
    L0 = _vec(xp, math.lgamma, lambda v: v.lgamma(), xs)
    return xp.where(x == 0, zero, xp.where(r1, L1, xp.where(r2, L2, xp.where(r3, L3, L0))))


def tri_gamma(n):
    """Γ(n)（n ≥ 0）→ 3 領域の形。Γ(0) = 0（擬似逆）。
    真ん中（⅓ < Γ < 3）は tanh(log Γ/2)。終わり（Γ ≥ 3）は s = −2/(1 + Γ) を 1/Γ から直接: log Γ から e^(−log Γ) を作ると log Γ の絶対誤差が
    相対誤差として log Γ 倍に増える（Γ(10⁻⁶⁰) で 60 倍・n = 150 で 600 倍）ので、n < 1 は 1/Γ(n) = n·e^(−log Γ(1 + n))（log Γ(1 + n) は根の級数）、
    1 ≤ n ≤ 171 は Γ を直接（numpy は標準の gamma; torch は exp(log Γ)）、それより大きい n は 1/Γ が非正規数の範囲なので e^(−log Γ)。
    Γ の最小は 0.8856 なので始まりの領域には入らない。"""
    from .tri import tri_of_logn, _region
    xp = _xp(n); L = lgamma(n); s, r = tri_of_logn(L); one = xp.ones_like(n); zero = xp.zeros_like(n)
    end = r == 1
    small = n < 1; mid = (n >= 1) & (n <= 171)
    ns = xp.where(end & small, n, zero)
    rg_small = ns * xp.exp(-lgamma(1 + ns))
    nm = xp.where(end & mid, n, 2 * one)
    G = _vec(xp, math.gamma, lambda v: v.lgamma().exp(), nm)
    rg_mid = 1 / G
    rg_big = xp.exp(-xp.where(end & ~small & ~mid, L, zero))
    rg = xp.where(small, rg_small, xp.where(mid, rg_mid, rg_big))
    s_end = -_floor_tiny(2 * rg / (1 + rg))
    s = xp.where(end, s_end, s); z = n == 0
    return xp.where(z, xp.zeros_like(s), s), (xp.where(z, -xp.ones_like(r), r).to(r.dtype) if xp.__name__ == 'torch' else np.where(z, -1, r).astype(np.int8))


def tri_rgamma(n):
    """1/Γ(n)（n ≥ 0）→ 3 領域の形（逆数は正確; 1/Γ(0) = 0）。"""
    from .tri import tri_recip
    return tri_recip(tri_gamma(n))


def sv_lgamma(n, beta=None, log=False):
    """log Γ(n) を実数型（大きさと符号の組, sv_log と同じ分けた形）で。n = 0 は 0（予約語）。"""
    from .signed import _log_factored
    xp = _xp(n)
    return _log_factored(xp, lgamma(n), n == 0, beta, log)


def tri_erf(x):
    """erf(x) → 3 領域の形（t = erf x）。真ん中 |x| < 0.4769 は erf(x)、端は erfc(|x|) = 端までの距離（相対精度）。両端に届かない。"""
    from .tri import _region
    xp = _xp(x); zero = xp.zeros_like(x)
    hi, lo = x >= _XHALF, x <= -_XHALF
    xm = xp.where(hi | lo, zero, x); xa = xp.where(hi | lo, xp.abs(x), _XHALF + zero)
    em = _vec(xp, math.erf, lambda v: v.erf(), xm)
    ec = _floor_tiny(_vec(xp, math.erfc, lambda v: v.erfc(), xa))
    s = xp.where(hi, -ec, xp.where(lo, ec, em))
    return s, _region(xp, hi, lo)
