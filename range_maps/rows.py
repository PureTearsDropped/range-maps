# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""行（row）— 量の値域ごとに、値 x を n ∈ [0, ∞)（0 = 始まり・1 = 基準・∞ = 終わり）へ写す。基準合わせはここだけでする。

    行               値域          n                               基準（n = 1, t = 0）   始まり（n = 0, t = −1）
    RealLine         (−∞, ∞)      2^{s(x − c)}                    c（既定 中央値）       なし（−∞ の先）
    NonNegative      [0, ∞)       x / c                           c（既定 中央値）       x = 0（届く）
    Probability      [0, 1]       p / (1 − p)（オッズ）             p = ½                p = 0（届く）, p = 1 が終わり
    Interval         [a, b)       (x − a)/(b − x) を中央値で割る    中央値                x = a（届く）
    EmpiricalCDF     データ        F / (1 − F)                     中央値                見た最小より下
    TailCDF          データ        真ん中は F, 裾は一般化パレート    中央値                推定した下の端

  どの行も logn(x)・n(x)・t(x)（既定の座標 Tanh: t = (n − 1)/(n + 1) ∈ [−1, 1)）と逆写像 x_of_logn・inverse_t、
  ほかの座標へは to(chart, x)・from_(chart, y)、値域の外れ outside(x)（0 なら内側, はみ出しの旗の材料）を持つ。
  numpy と torch のどちらでも動く（fit に渡したデータの型は問わない; 写す配列の型で返す）。
"""
import math
import numpy as np
from ._backend import _xp, _clip, _where, _np, _like
from .charts import Tanh, LOG2
from .ops import t_of_n, pair_of_n
from ._backend import _below, _floor_tiny

_T = Tanh()


class RangeMap:
    """共通の形。子クラスは logn(x) と x_of_logn(ln) と outside(x) を書く。"""
    def fit(self, data):
        return self

    def n(self, x):
        return _xp(x).exp(self.logn(x))

    def t(self, x):
        """既定の座標: t = (n − 1)/(n + 1) ∈ [−1, 1)。"""
        return _T.forward(self.logn(x))

    def pair(self, x):
        """補助座標の対 (1 − t, 1 + t) を t を通さずに量から直接（終わりの近くも始まりの近くも相対精度のまま; 端の形）。
        a = 2/(1 + n), b = 2n/(1 + n) を log n から両側で安定に。a は 0 にしない（終わりには届かない）。"""
        xp = _xp(x); ln = self.logn(x); e = xp.exp(-xp.abs(ln))                    # e = exp(−|log n|) ≤ 1
        lo, hi = 2 * e / (1 + e), 2 / (1 + e)                                      # 小さいほう・大きいほう
        a = _where(xp, ln >= 0, lo, hi); b = _where(xp, ln >= 0, hi, lo)
        return xp.stack([_floor_tiny(a), b], -1)

    def tri(self, x):
        """3 領域の形 (s, r)（range_maps.tri）を log n から直接（t を通さない）。"""
        from .tri import tri_of_logn
        return tri_of_logn(self.logn(x))

    def inverse_t(self, t):
        return self.x_of_logn(_T.inverse(t))

    def outside(self, x):
        return x * 0.0

    def to(self, chart, x):
        """値 x を座標 chart（range_maps.charts）へ。"""
        return chart.forward(self.logn(x))

    def from_(self, chart, y):
        return self.x_of_logn(chart.inverse(y))


class RealLine(RangeMap):
    """(−∞, ∞) の量（時刻・位置・log の大きさ）。n = 2^{s(x − c)}。fit: c = 中央値, 四分位が k = ±1 に来る s。"""
    def __init__(self, c=None, s=None):
        self.c, self.s = c, s

    def fit(self, data):
        d = _np(data); q1, q2, q3 = np.quantile(d, [0.25, 0.5, 0.75])
        if self.c is None: self.c = float(q2)
        if self.s is None: self.s = 2.0 / max(float(q3 - q1), 1e-300)
        return self

    def logn(self, x): return (x - self.c) * self.s * LOG2
    def x_of_logn(self, ln): return ln / (self.s * LOG2) + self.c


class NonNegative(RangeMap):
    """[0, ∞) の量（大きさ・速さ・倍率・個数）。n = x / c, c = 中央値。0 が始まり（届く, t = −1）、c が基準（t = 0）。
       重い裾でも裾をつぶしすぎない（t → 1 へ 1/x の速さで近づく）。"""
    def __init__(self, c=None):
        self.c = c

    def fit(self, data):
        if self.c is None: self.c = float(np.median(_np(data)))
        return self

    def n(self, x):
        xp = _xp(x); return _clip(xp, x, lo=0.0) / self.c
    def t(self, x): return t_of_n(self.n(x))                              # 0 で正確に −1（log を通さない）
    def pair(self, x): return pair_of_n(self.n(x))                        # 0 でちょうど (2, 0)
    def tri(self, x):                                                      # n から直接（0 でちょうど始まり (0, −1)）
        from .tri import tri_of_n
        return tri_of_n(self.n(x))
    def logn(self, x):
        xp = _xp(x); return xp.log(_clip(xp, x, lo=1e-300) / self.c)
    def x_of_logn(self, ln): return self.c * _xp(ln).exp(ln)
    def outside(self, x):
        xp = _xp(x); return _clip(xp, -x, lo=0.0)                          # x < 0 は値域の外


class Probability(RangeMap):
    """[0, 1] の量（確率・真偽の確からしさ）。n = p / (1 − p)（オッズ）。偽 = 始まり（t = −1）, どちらとも言えない = 基準（t = 0）, 真 = 終わり（t → 1）。"""
    def t(self, p): return _below(2 * p - 1)                              # t = 2p − 1（閉じた式; p = 1 も 1 の一つ手前）
    def pair(self, p):                                                     # (1 − t, 1 + t) = (2(1 − p), 2p) はちょうど; p = 1 は a を最小の正の数に
        xp = _xp(p); q = _clip(xp, p, 0.0, 1.0); return xp.stack([_floor_tiny(2 * (1 - q)), 2 * q], -1)
    def tri(self, p):                                                      # t − 1 = −2(1 − p)・t + 1 = 2p・t = 2p − 1 を p から直接
        from . import tri as T
        xp = _xp(p); q = _clip(xp, p, 0.0, 1.0); e = T.EDGE; hi, lo = 2 * q - 1 >= e, 2 * q - 1 <= -e
        s = xp.where(hi, -_floor_tiny(2 * (1 - q)), xp.where(lo, 2 * q, 2 * q - 1))        # 終わりの側は t − 1 = −2(1 − p)
        return s, T._region(xp, hi, lo)
    def logn(self, p):
        xp = _xp(p); q = _clip(xp, p, 1e-300, 1 - 1e-16); return xp.log(q) - xp.log1p(-q)
    def x_of_logn(self, ln):
        xp = _xp(ln); return 1.0 / (1.0 + xp.exp(-ln))
    def outside(self, p):
        xp = _xp(p); return _clip(xp, -p, lo=0.0) + _clip(xp, p - 1, lo=0.0)


class Interval(RangeMap):
    """[a, b) の量。n = ((x − a)/(b − x)) を中央値で割る（中央値が基準 t = 0, a が始まり）。"""
    def __init__(self, a, b, m=None):
        self.a, self.b, self.m = float(a), float(b), m

    def fit(self, data):
        if self.m is None: self.m = float(np.median(_np(data)))
        return self

    def _l(self, x):
        xp = _xp(x); e = 1e-15 * (self.b - self.a)
        x = _clip(xp, x, self.a + e, self.b - e); return xp.log(x - self.a) - xp.log(self.b - x)

    def logn(self, x): return self._l(x) - self._l(_like(np.float64(self.m), x))
    def x_of_logn(self, ln):
        xp = _xp(ln); t = ln + float(self._l(np.float64(self.m))); return self.a + (self.b - self.a) / (1.0 + xp.exp(-t))
    def outside(self, x):
        xp = _xp(x); return _clip(xp, self.a - x, lo=0.0) + _clip(xp, x - self.b, lo=0.0)


class EmpiricalCDF(RangeMap):
    """データの累積分布で写す: n = F / (1 − F)。どんな形の分布も一山になり（t = 2F − 1 は一様）、中央値が基準 t = 0 に来る。
       順位は (i + ½)/N に置く（見た端は ±1 のすぐ内側）。見た範囲の外: beyond='end' なら端（±1）に重ねる、
       'edge' なら見た端の値で止める。outside は見た範囲からの外れ（見た幅を単位に）。"""
    def __init__(self, beyond='end'):
        self.beyond = beyond

    def fit(self, data):
        d = np.sort(_np(data).ravel()); self.s = d; self.N = len(d)
        self.p = (np.arange(self.N) + 0.5) / self.N; self.w = max(float(d[-1] - d[0]), 1e-300)
        return self

    def F(self, x):
        xp = _xp(x); xn = _np(x)
        Fv = np.interp(xn, self.s, self.p)
        if self.beyond == 'end':
            Fv = np.where(xn < self.s[0], 1e-300, np.where(xn > self.s[-1], 1 - 1e-16, Fv))
        return _like(Fv, x) if xp.__name__ == 'torch' else Fv

    def logn(self, x):
        xp = _xp(x); Fv = self.F(x); return xp.log(Fv) - xp.log1p(-Fv)
    def x_of_logn(self, ln):
        xp = _xp(ln); Fv = _np(1.0 / (1.0 + xp.exp(-ln))); v = np.interp(Fv, self.p, self.s)
        return _like(v, ln) if xp.__name__ == 'torch' else v
    def outside(self, x):
        xp = _xp(x); return (_clip(xp, self.s[0] - x, lo=0.0) + _clip(xp, x - self.s[-1], lo=0.0)) / self.w


def gpd_pwm(y):
    """一般化パレート分布（閾値を超えた量 y ≥ 0）の確率加重モーメント推定（Hosking & Wallis 1987）。返り値 (ξ, σ)。
       ξ < 0 なら有限の端 σ/(−ξ)、ξ ≥ 0 なら端は ∞。scipy に頼らない。"""
    y = np.sort(np.asarray(y, dtype=np.float64)); n = len(y)
    a0 = y.mean(); p = (np.arange(1, n + 1) - 0.35) / n; a1 = np.mean((1 - p) * y)
    k = a0 / (a0 - 2 * a1) - 2.0; sigma = 2 * a0 * a1 / (a0 - 2 * a1)
    return -k, sigma


class TailCDF(EmpiricalCDF):
    """端を分布から推定する累積分布: 真ん中は経験的、上下の裾（既定 10%）に一般化パレート分布。
       形の母数 ξ < 0 なら有限の端 u − σ/ξ を推定し、そこで F = 0 / 1（t = −1 / 1）。ξ ≥ 0 なら端は ∞（裾の形で 1 に近づく）。
       outside は推定した端からの外れ。"""
    def __init__(self, tail=0.1):
        self.tail = tail

    def fit(self, data):
        super().fit(data); d = self.s; Z = self.tail; self.Z = Z
        self.u_hi, self.u_lo = float(np.quantile(d, 1 - Z)), float(np.quantile(d, Z))
        self.xi_hi, self.sg_hi = gpd_pwm(d[d > self.u_hi] - self.u_hi)
        self.xi_lo, self.sg_lo = gpd_pwm(self.u_lo - d[d < self.u_lo])
        self.end_hi = self.u_hi - self.sg_hi / self.xi_hi if self.xi_hi < 0 else math.inf
        self.end_lo = self.u_lo + self.sg_lo / self.xi_lo if self.xi_lo < 0 else -math.inf
        body = (d >= self.u_lo) & (d <= self.u_hi); self.bs = d[body]; self.bp = Z + (1 - 2 * Z) * (np.arange(body.sum()) + 0.5) / body.sum()
        return self

    @staticmethod
    def _sf(t, xi, sg):                                                 # 裾の残りの割合 (1 + ξ t/σ)^{−1/ξ}
        if abs(xi) < 1e-9: return np.exp(-t / sg)
        return np.clip(1 + xi * t / sg, 0, None) ** (-1 / xi)

    def F(self, x):
        xp = _xp(x); xn = _np(x); Z = self.Z
        Fb = np.interp(xn, self.bs, self.bp)
        Fh = 1 - Z * self._sf(np.clip(xn - self.u_hi, 0, None), self.xi_hi, self.sg_hi)
        Fl = Z * self._sf(np.clip(self.u_lo - xn, 0, None), self.xi_lo, self.sg_lo)
        Fv = np.where(xn > self.u_hi, Fh, np.where(xn < self.u_lo, Fl, Fb))
        Fv = np.clip(Fv, 1e-300, 1 - 1e-16)
        return _like(Fv, x) if xp.__name__ == 'torch' else Fv

    def x_of_logn(self, ln):
        xp = _xp(ln); Fv = _np(1.0 / (1.0 + xp.exp(-ln))); Z = self.Z
        def inv_tail(q, xi, sg):                                         # 残りの割合 q → 閾値からの距離
            q = np.clip(q, 1e-300, 1)
            return -sg * np.log(q) if abs(xi) < 1e-9 else sg / xi * (q ** (-xi) - 1)
        v = np.where(Fv > 1 - Z, self.u_hi + inv_tail((1 - Fv) / Z, self.xi_hi, self.sg_hi),
                     np.where(Fv < Z, self.u_lo - inv_tail(Fv / Z, self.xi_lo, self.sg_lo), np.interp(Fv, self.bp, self.bs)))
        return _like(v, ln) if xp.__name__ == 'torch' else v

    def outside(self, x):
        xp = _xp(x); hi = self.end_hi if math.isfinite(self.end_hi) else float('inf'); lo = self.end_lo if math.isfinite(self.end_lo) else -float('inf')
        out = np.clip(_np(x) - hi, 0, None) + np.clip(lo - _np(x), 0, None)
        out = np.nan_to_num(out, nan=0.0, posinf=0.0)
        return _like(out, x) if xp.__name__ == 'torch' else out

    @property
    def ends(self):
        return (self.end_lo, self.end_hi)
