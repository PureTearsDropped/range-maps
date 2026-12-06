# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""実数 = 符号 + 入れ替えの印 + 0 以上の対（docs/types_and_operations.md §2.5）。

  型は −∞（開）・0（届く）・+∞（開）。区切り (−∞, −1]・(−1, 0]・[0, 1)・[1, ∞) を、符号 s と印 k（0 = 内側 |x| < 1・1 = 外側 |x| ≥ 1）で表し、
  どの区切りも 0 以上の対 (p : q)（p ≤ q）の射影の形で持つ: 内側は |x| = p/q、外側は u と v を入れ替えて |x| = q/p。比 p/q はいつも [0, 1] に入り、
  大きい方 q を 2 のべきで [½, 1) にそろえる（丸めなし）。0 のそばは p そのもの、±∞ のそばは入れ替えた p で、どこでも x 自身を相対精度で持つ。
  （x − 1 の相対精度は持たない: それは 1 が基準の量（比・オッズ・t・log の大きさ）の性質で、そちらは射影の 3 領域の形 triproj。）

  演算規則は一つ: |x| = N/D と読み（内側 (N, D) = (p, q)・外側 (q, p)）、出力の (N, D) を積と和で作り、N ≥ D なら外側・それ以外は内側として
  (小さい方 : 大きい方) を持ち、2 のべきで割り直す。内側と外側で式が同じ（並びを入れ替えるだけ）なので、境目 |x| ≈ 1 の判定を誤っても値も精度も変わらない
  （正確な判定はいらない）。
      積 (N₁N₂, D₁D₂)・比 (N₁D₂, D₁N₂)・同じ符号の和 (N₁D₂ + N₂D₁, D₁D₂)・違う符号の和 (|N₁D₂ − N₂D₁|, D₁D₂)（差は誤差なしの積と補正つきの和）
      符号反転 = s の反転・逆数 = k の反転（0 の逆数は 0 = 擬似逆, |x| = 1 は外側のまま）・0 で割ると 0
  0 は 1 点（内側の p = 0, 符号 +1）。∞ には届かない（外側の p は 0 より大きい最小の数で止める）。範囲は float の範囲まで（それより先は p が非正規数になり桁が減る）。

      re_of(x) / re_value(R) / re_neg / re_abs / re_recip / re_mul / re_div / re_add / re_sub / re_compare
  形は組 (s, k, p, q)（s・k は int8）。numpy と torch のどちらでも動く。
"""
import numpy as np
from ._backend import _xp, _floor_tiny
from . import _backend as _B


def _i8(xp, x):
    return x.to(xp.int8) if xp.__name__ == 'torch' else x.astype(np.int8)


def _renorm(xp, p, q):
    """大きい方 q を [½, 1) に（2 のべきで; 丸めなし）。"""
    m = xp.maximum(p, q)
    if xp.__name__ == 'torch':
        e = xp.frexp(m)[1]; k = xp.ldexp(xp.ones_like(m), -e)
    else:
        e = np.frexp(m)[1]; k = np.ldexp(np.ones_like(m), -e)
    k = xp.where(m > 0, k, xp.ones_like(m))
    if xp.__name__ == 'torch':
        k = k.detach()                                                                 # 共通の倍率は値に効かないので勾配を流さない
    return p * k, q * k


def _make(xp, s, N, D):
    """(符号, N, D)（|x| = N/D）→ (s, k, p, q)。N ≥ D は外側（|x| = 1 も外側）。D = 0（∞）は外側で p を最小の数に（届かない）。N = 0 は 0。"""
    out = N >= D
    p = xp.where(out, D, N); q = xp.where(out, N, D)
    p, q = _renorm(xp, p, q)
    p = xp.where(out, _floor_tiny(p), p)
    zero = (~out) & (p == 0)
    s = xp.where(zero | (s == 0), xp.ones_like(s), s)
    return s, _i8(xp, out), p, q


def _ND(R):
    s, k, p, q = R; xp = _xp(p); out = k == 1
    return xp.where(out, q, p), xp.where(out, p, q)


def re_of(x):
    """float → (s, k, p, q)。内側 (|x|, 1)・外側 (1, |x|) を 2 のべきで割り直すだけ（割り算なし）。"""
    xp = _xp(x); a = xp.abs(x); one = xp.ones_like(a)
    s = _i8(xp, 1 - 2 * (x < 0))
    return _make(xp, s, a, one)


def re_value(R):
    """(s, k, p, q) → float（割り算はここだけ）。"""
    s, k, p, q = R; xp = _xp(p); N, D = _ND(R)
    sf = s.to(p.dtype) if xp.__name__ == 'torch' else s.astype(p.dtype)
    return sf * N / D


def re_neg(R):
    s, k, p, q = R; xp = _xp(p); zero = (k == 0) & (p == 0)
    return xp.where(zero, s, -s), k, p, q


def re_abs(R):
    s, k, p, q = R; return s * 0 + 1, k, p, q


def re_recip(R):
    """1/x = 印の反転（0 は 0 のまま = 擬似逆, |x| = 1（p = q）は外側のまま）。"""
    s, k, p, q = R; xp = _xp(p)
    keep = ((k == 0) & (p == 0)) | (p == q)
    return s, xp.where(keep, k, 1 - k), p, q


def re_mul(X, Y):
    N1, D1 = _ND(X); N2, D2 = _ND(Y); xp = _xp(N1)
    return _make(xp, X[0] * Y[0], N1 * N2, D1 * D2)


def re_div(X, Y):
    """x/y = (N₁D₂, D₁N₂)。0 で割ると 0（擬似逆）。"""
    N1, D1 = _ND(X); N2, D2 = _ND(Y); xp = _xp(N1)
    z = N2 == 0
    N = xp.where(z, xp.zeros_like(N1), N1 * D2); D = xp.where(z, xp.ones_like(D1), D1 * N2)
    return _make(xp, X[0] * Y[0], N, D)


def re_add(X, Y):
    """x + y: 同じ符号は (N₁D₂ + N₂D₁, D₁D₂)、違う符号は (|N₁D₂ − N₂D₁|, D₁D₂)（差は誤差なしの積と補正つきの和; 符号は差の符号 × x の符号）。"""
    N1, D1 = _ND(X); N2, D2 = _ND(Y); xp = _xp(N1); s1, s2 = X[0], Y[0]
    a, ea = _B._two_prod(N1, D2); b, eb = _B._two_prod(N2, D1)
    same = s1 == s2
    Ns = a + b
    d = _B._sum_c([a, -b, ea, -eb]); sd = xp.sign(d)
    sdi = sd.to(xp.int8) if xp.__name__ == 'torch' else sd.astype(np.int8)
    N = xp.where(same, Ns, xp.abs(d)); s = xp.where(same, s1, s1 * sdi)
    return _make(xp, s, N, D1 * D2)


def re_sub(X, Y):
    return re_add(X, re_neg(Y))


def re_compare(X, Y):
    """x と y の大小 → x − y の符号（−1・0・1）。差は誤差なしの積で取るので、ほとんど等しくても正しい。"""
    s, k, p, q = re_sub(X, Y); xp = _xp(p)
    return xp.where((k == 0) & (p == 0), xp.zeros_like(s), s)
