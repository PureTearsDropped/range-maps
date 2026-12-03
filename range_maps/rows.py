# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""値域ごとの写し方（行）。どの行も「値 x → log n → g = log f ∈ (0, 1)（f ∈ (1, e)）」と、その逆を持つ。

値域で写し方を決めると、値の端（見えない所）が n = 0 / ∞（f = 1 / e）に、基準が n = 1（f = 2）に来る。

    行               値域          n の作り方                    基準（f = 2）      f の区間
    RealLine         (−∞, ∞)      2^{s(x − c)}                   c（既定 中央値）   (1, e)
    Positive         (0, ∞)       x / c                          c（既定 中央値）   (1, e)
    NonNegative      [0, ∞)       1 + x / c                      x = 0             [2, e)
    Probability      (0, 1)       p / (1 − p)                    p = ½             (1, e)
    Interval         (a, b)       ((x − a)/(b − x)) / 中央値の比   中央値            (1, e)
    EmpiricalCDF     データ        F / (1 − F)                    中央値            (1, e)
    TailCDF          データ        真ん中は F, 裾は一般化パレート   中央値            (1, e)

outside(x) は、その量の値域（行が宣言した区間）からどれだけ外か（0 なら内側）を返す — はみ出しの旗の材料。
numpy と torch のどちらでも動く（fit に渡したデータの型は問わない; 写す配列の型で返す）。
"""
import math
import numpy as np
from .faces import _xp, _clip, _where, g_of_logn, logn_of_g, LOG2


class RangeMap:
    """共通の形。子クラスは logn(x) と x_of_logn(ln) と outside(x) を書く。"""
    sub = (1.0, math.e)                                                  # この量が使う f の区間

    def fit(self, data):
        return self

    def g(self, x):
        return g_of_logn(self.logn(x))

    def f(self, x):
        return _xp(x).exp(self.g(x))

    def inverse_g(self, g):
        return self.x_of_logn(logn_of_g(g))

    def inverse_f(self, f):
        return self.inverse_g(_xp(f).log(f))

    def outside(self, x):
        return x * 0.0

    def to(self, target, x):
        """値 x を写し先 target（range_maps.targets）へ。既定の f / g は Napier / NapierG と同じ。"""
        return target.forward(self.logn(x))

    def from_(self, target, y):
        return self.x_of_logn(target.inverse(y))


def _np(data):
    try:
        import torch
        if isinstance(data, torch.Tensor):
            return data.detach().cpu().double().numpy()
    except ImportError:
        pass
    return np.asarray(data, dtype=np.float64)


def _like(v, x):
    xp = _xp(x)
    if xp.__name__ == 'torch':
        return xp.as_tensor(v, dtype=x.dtype, device=x.device)
    return v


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


class Positive(RangeMap):
    """(0, ∞) の量（大きさ・速さ・倍率）。n = x / c, c = 中央値。重い裾でも裾をつぶしすぎない（e へ 1/x の速さで近づく）。"""
    def __init__(self, c=None):
        self.c = c

    def fit(self, data):
        if self.c is None: self.c = float(np.median(_np(data)))
        return self

    def logn(self, x):
        xp = _xp(x); return xp.log(_clip(xp, x, lo=1e-300) / self.c)
    def x_of_logn(self, ln): return self.c * _xp(ln).exp(ln)
    def outside(self, x):
        xp = _xp(x); return _clip(xp, -x, lo=0.0)                          # x ≤ 0 は値域の外


class NonNegative(RangeMap):
    """[0, ∞) の量。n = 1 + x / c → f ∈ [2, e)。0 が 2（同じ・基準）。2 を下回る値は「負の大きさ」= 値域の外。"""
    sub = (2.0, math.e)

    def __init__(self, c=None):
        self.c = c

    def fit(self, data):
        if self.c is None:
            d = _np(data); self.c = float(max(np.quantile(d, 0.75) - np.quantile(d, 0.25), 1e-300))   # 広がりで尺度
        return self

    def logn(self, x):
        xp = _xp(x); return xp.log1p(_clip(xp, x / self.c, lo=-1 + 1e-15))
    def x_of_logn(self, ln): return self.c * _xp(ln).expm1(ln)
    def outside(self, x):
        xp = _xp(x); return _clip(xp, -x, lo=0.0)


class Probability(RangeMap):
    """(0, 1) の量（確率・真偽の確からしさ）。n = p / (1 − p)（オッズ）。偽 = 1, どちらとも言えない = 2, 真 = e。"""
    def logn(self, p):
        xp = _xp(p); q = _clip(xp, p, 1e-300, 1 - 1e-16); return xp.log(q) - xp.log1p(-q)
    def x_of_logn(self, ln):
        xp = _xp(ln); return 1.0 / (1.0 + xp.exp(-ln))
    def outside(self, p):
        xp = _xp(p); return _clip(xp, -p, lo=0.0) + _clip(xp, p - 1, lo=0.0)


class Interval(RangeMap):
    """(a, b) の量。n = ((x − a)/(b − x)) を中央値で割る（中央値 = 2）。"""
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
    """データの累積分布で写す: n = F / (1 − F)。どんな形の分布も一山になり、中央値が 2 に来る。
       順位は (i + ½)/N に置く（見た端は 1 / e のすぐ内側）。見た範囲の外: beyond='end' なら端（1 / e）に重ねる、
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
       形の母数 ξ < 0 なら有限の端 u − σ/ξ を推定し、そこで F = 0 / 1（f = 1 / e）。ξ ≥ 0 なら端は ∞（裾の形で e に近づく）。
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
