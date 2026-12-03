# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""複素数の行 — 大きさだけを値域の行と写し先で写し、位相はそのまま持つ。

    z = r·e^{iθ}  →  w = T(row.logn(r))·e^{iθ}

  直交形 a + ib は足し算で閉じる（k の顔を二本）、極形式 r·e^{iθ} は掛け算で閉じる（n の顔）、log z = log r + iθ は
  複素数の k の顔。大きさ r ∈ (0, ∞) は区間へ写せるが、位相 θ は円の量で端がないので写さない。
  写し先を ProbabilityTarget（(0, 1)）にすると複素平面が単位円板に（0 → 中心, ∞ → 縁）、Napier（(1, e)）にすると円環 1 < |w| < e に。
  0 には向きがない: z = 0 の位相は 0 と読む（予約語 arg 0 = 0）。円板なら 0 は中心の一点に潰れて整合する。
  位相は (−π, π] で読む。
"""
import math
import numpy as np
from .faces import _xp
from .rows import Positive, _np
from .targets import Probability as ProbabilityTarget


def _abs_angle(z):
    xp = _xp(z)
    return xp.abs(z), xp.angle(z)


def _from_polar(r, th):
    xp = _xp(r)
    if xp.__name__ == 'torch':
        return xp.polar(r, th)
    return r * np.exp(1j * th)


class PolarMap:
    """row: 大きさの行（既定 Positive = 中央値で尺度）, target: 大きさの写し先（端が 0 以上の実数の写し先のみ）。"""
    def __init__(self, row=None, target=None):
        self.row = row if row is not None else Positive()
        self.target = target if target is not None else ProbabilityTarget()
        lo = self.target.ends[0]
        if isinstance(lo, complex) or lo is None or lo < 0:
            raise ValueError(f'{self.target.name}: 半径にできるのは端が 0 以上の実数の写し先（Probability・NapierG・Napier・HalfAngle）')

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
