# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""複素数の行 — 大きさだけを値域の行と座標で写し、位相はそのまま持つ。

    z = r·e^{iθ}  →  w = T(row.logn(r))·e^{iθ}

  直交形 a + ib は足し算で閉じる（k の顔を二本）、極形式 r·e^{iθ} は掛け算で閉じる（n の顔）、log z = log r + iθ は
  複素数の k の顔。大きさ r ∈ (0, ∞) は区間へ写せるが、位相 θ は円の量で端がないので写さない。
  座標を Probability（[0, 1)）にすると複素平面が単位円板に（0 → 中心, ∞ → 縁）、Napier（(1, e)）にすると円環 1 < |w| < e に。
  多元数（四元数・八元数）を有界に持つなら range_maps.hyper.lift（向きと大きさを一緒に滑らかに）。
  0 には向きがない: z = 0 の位相は 0 と読む（予約語 arg 0 = 0）。円板なら 0 は中心の一点に潰れて整合する。
  位相は (−π, π] で読む。
"""
import math
import numpy as np
from ._backend import _xp, _np
from .rows import NonNegative
from .charts import Probability as ProbabilityChart, Tanh


def _abs_angle(z):
    xp = _xp(z)
    return xp.abs(z), xp.angle(z)


def _from_polar(r, th):
    xp = _xp(r)
    if xp.__name__ == 'torch':
        return xp.polar(r, th)
    return r * np.exp(1j * th)


class PolarMap:
    """row: 大きさの行（既定 NonNegative = 中央値で尺度）, target: 大きさの座標（端が 0 以上の実数の座標のみ）。"""
    def __init__(self, row=None, target=None):
        self.row = row if row is not None else NonNegative()
        self.target = target if target is not None else ProbabilityChart()
        lo = self.target.ends[0]
        if isinstance(lo, complex) or lo is None or lo < 0:
            raise ValueError(f'{self.target.name}: 半径にできるのは端が 0 以上の実数の座標（Probability・NapierG・Napier・HalfAngle）')

    def fit(self, z):
        r = z.abs().detach().cpu().double().numpy() if hasattr(z, 'detach') else np.abs(np.asarray(z))   # 先に絶対値（実数化で虚部を捨てない）
        self.row.fit(r[r > 0])
        return self

    def forward(self, z):
        xp = _xp(z); r, th = _abs_angle(z)
        zero = r == 0
        th = xp.where(zero, xp.zeros_like(th), th)                           # arg 0 = 0
        rr = xp.where(zero, xp.ones_like(r), r)                               # log の前に 0 を避け、あとで中心（下の端）へ
        rad = self.target.forward(self.row.logn(rr))
        rad = xp.where(zero, xp.full_like(rad, float(self.target.ends[0])), rad)
        return _from_polar(rad, th)

    def inverse(self, w):
        xp = _xp(w); rad, th = _abs_angle(w)
        lo = float(self.target.ends[0])
        at_lo = rad <= lo
        r = self.row.x_of_logn(self.target.inverse(xp.where(at_lo, xp.full_like(rad, lo + 1e-12), rad)))
        r = xp.where(at_lo, xp.zeros_like(r), r)
        return _from_polar(r, th)

    def mul(self, w1, w2):
        """写した先での掛け算（z1·z2 に対応: 大きさは掛け、位相は足す）。"""
        return self.forward(self.inverse(w1) * self.inverse(w2))

    def outside(self, z):
        r, _ = _abs_angle(z)
        return self.row.outside(r)


# ---------------------------------------------------------------- 分解型複素数（j² = +1）
def split_mul(ab1, ab2):
    """(a1 + j b1)(a2 + j b2) = (a1 a2 + b1 b2) + j (a1 b2 + a2 b1)。最後の軸が (a, b)。"""
    a1, b1 = ab1[..., 0], ab1[..., 1]; a2, b2 = ab2[..., 0], ab2[..., 1]
    xp = _xp(a1)
    return xp.stack([a1 * a2 + b1 * b2, a1 * b2 + a2 * b1], -1)


class SplitPolarMap:
    """分解型複素数 z = a + jb（最後の軸 (a, b)）を、扇形・大きさ・ラピディティに分けて写す。

         光円錐の座標 u = a + b, w = a − b（掛け算は成分ごと）。扇形 = (sign u, sign w)。
         大きさ ρ = √|u w|、ラピディティ φ = ½ log(|u| / |w|)（未来の円錐の内側では φ = artanh(b/a)）。
         ρ は行と座標で、φ は x = 2φ = log(|u|/|w|)（ドップラー因子の 2 乗の log）として実数の座標で写す。
         既定の φ の座標は Tanh → v = tanh φ（速度, 端 ±1 = 光速）。複素数の位相（円）と違い、φ は直線なので区間へ写せる。
         光円錐の上（u = 0 か w = 0）は零因子: ρ は下の端、φ は ±∞（速度 ±1）、outside = 1。
       forward(ab) → (su, sw, R, V)、inverse(su, sw, R, V) → ab、mul（写した先の掛け算: 扇形の符号は掛け・ρ は掛け・φ は足す）。"""
    def __init__(self, row=None, target=None, phi_target=None):
        self.row = row if row is not None else NonNegative()
        self.target = target if target is not None else ProbabilityChart()
        self.phi_target = phi_target if phi_target is not None else Tanh()
        lo = self.target.ends[0]
        if isinstance(lo, complex) or lo is None or lo < 0:
            raise ValueError(f'{self.target.name}: 大きさにできるのは端が 0 以上の実数の座標')

    @staticmethod
    def lightcone(ab):
        return ab[..., 0] + ab[..., 1], ab[..., 0] - ab[..., 1]

    def fit(self, ab):
        u, w = self.lightcone(np.asarray(ab, dtype=np.float64)); rho = np.sqrt(np.abs(u * w))
        self.row.fit(rho[rho > 0])
        return self

    def forward(self, ab):
        u, w = self.lightcone(ab); xp = _xp(u)
        su, sw = xp.sign(u), xp.sign(w)
        null = (u == 0) | (w == 0)
        au, aw = xp.where(null, xp.ones_like(u), xp.abs(u)), xp.where(null, xp.ones_like(w), xp.abs(w))
        R = self.target.forward(self.row.logn(xp.sqrt(au * aw)))
        R = xp.where(null, xp.full_like(R, float(self.target.ends[0])), R)
        x = xp.log(au) - xp.log(aw)                                          # 2φ
        V = self.phi_target.forward(x)
        lo, hi = self.phi_target.ends
        V = xp.where(u == 0, xp.where(w == 0, xp.full_like(V, float(self.phi_target.self_value)), xp.full_like(V, float(lo))),
                     xp.where(w == 0, xp.full_like(V, float(hi)), V))       # 光円錐: φ → ∓∞
        su = xp.where(u == 0, xp.ones_like(su), su); sw = xp.where(w == 0, xp.ones_like(sw), sw)
        return su, sw, R, V

    def inverse(self, su, sw, R, V):
        xp = _xp(R); lo = float(self.target.ends[0])
        at_lo = R <= lo
        rho = self.row.x_of_logn(self.target.inverse(xp.where(at_lo, xp.full_like(R, lo + 1e-12), R)))
        rho = xp.where(at_lo, xp.zeros_like(rho), rho)
        x = self.phi_target.inverse(V)
        u = su * rho * xp.exp(x / 2); w = sw * rho * xp.exp(-x / 2)
        return xp.stack([(u + w) / 2, (u - w) / 2], -1)

    def mul(self, m1, m2):
        return self.forward(split_mul(self.inverse(*m1), self.inverse(*m2)))

    def outside(self, ab):
        u, w = self.lightcone(ab); xp = _xp(u)
        return xp.where((u == 0) | (w == 0), xp.ones_like(u), xp.zeros_like(u))   # 零因子（光円錐の上）
