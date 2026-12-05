# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""座標（chart）— n ∈ [0, ∞) を読む座標。どの座標も x = log n の別の書き方で、行（量 → n）と独立に選べる。

  n の三つの点: 0 = 始まり（届く）・1 = 基準・∞ = 終わり（届かない）。既定の座標は Tanh:

      t = (n − 1)/(n + 1) = tanh(x/2) ∈ [−1, 1)      n = 0 → −1（届く）・n = 1 → 0・n → ∞ → 1（届かない）

    座標          写像（n = e^x）                      端               基準（n = 1）   座標の中で閉じた合成（n の掛け算）
    Tanh         (n − 1)/(n + 1)                      −1, 1            0              a ⊕ b = (a + b)/(1 + ab)
    Probability  n / (1 + n)                          0, 1             ½              p ⊕ q = pq / (pq + (1−p)(1−q))（オッズの積）
    HalfAngle    2·arctan(n)                          0, π             π/2            θ ⊕ φ = 2·arctan(tan(θ/2)·tan(φ/2))
    Cayley       (n − i)/(n + i) = tanh x − i sech x  −1, 1（円の上）   −i             n = i(1+z)/(1−z) を掛けて戻す
    Arctan       arctan(x / ln 2)                     −π/2, π/2        0              なし（端へ 1/k でゆっくり近づく）
    Napier       (1 + 1/n)^n                          1, e             2              なし（f の積は合成ではない）
    NapierG      log((1 + 1/n)^n) = n log(1 + 1/n)    0, 1             log 2          なし

  どれも forward(x), inverse(y), compose(y1, y2), conjugate(T), ends, self_value を持つ。
  座標どうしは convert(y, src, dst) で写せる（どれも x の座標なので合成を保つ同型: 基準 → 基準、端 → 端）。
  Tanh の上の n の足し算 ⊞ やべきは range_maps.ops。numpy と torch のどちらでも動く。
"""
import math
from ._backend import _xp, _clip, _where, _below

LOG2 = math.log(2.0)


class Chart:
    name = ''
    ends = (None, None)
    self_value = None
    closed = False                                                     # compose が x の足し算を経ない閉じた式か

    def forward(self, x): raise NotImplementedError
    def inverse(self, y): raise NotImplementedError

    def compose(self, y1, y2):
        """n の掛け算（x の足し算 = 関係を繋ぐ）を座標の中で。既定は戻して足して写す。"""
        return self.forward(self.inverse(y1) + self.inverse(y2))

    def conjugate(self, T_on_x):
        """x の上の写像 T を座標へ移す（共役）: y ↦ forward(T(inverse(y)))。平行移動では端は動かない。"""
        return lambda y: self.forward(T_on_x(self.inverse(y)))


class Tanh(Chart):
    name, ends, self_value, closed = 'Tanh [−1, 1)', (-1.0, 1.0), 0.0, True
    def forward(self, x): return _below(_xp(x).tanh(x / 2), 1.0)
    def inverse(self, y):
        xp = _xp(y); return 2 * xp.arctanh(_clip(xp, y, -1 + 1e-16, 1 - 1e-16))
    def compose(self, a, b): return (a + b) / (1 + a * b)


class Probability(Chart):
    name, ends, self_value, closed = 'Probability [0, 1)', (0.0, 1.0), 0.5, True
    def forward(self, x): return _below(1.0 / (1.0 + _xp(x).exp(-x)), 1.0)
    def inverse(self, y):
        xp = _xp(y); q = _clip(xp, y, 1e-300, 1 - 1e-16); return xp.log(q) - xp.log1p(-q)
    def compose(self, p, q): return p * q / (p * q + (1 - p) * (1 - q))


class HalfAngle(Chart):
    name, ends, self_value, closed = 'HalfAngle [0, π)', (0.0, math.pi), math.pi / 2, True
    def forward(self, x): return _below(math.pi / 2 + 2 * _xp(x).arctan(_xp(x).tanh(x / 2)), math.pi)   # = 2·arctan(eˣ), exp をあふれさせない
    def inverse(self, y):
        xp = _xp(y); return xp.log(xp.tan(_clip(xp, y, 1e-300, math.pi - 1e-15) / 2))
    def compose(self, a, b):
        xp = _xp(a); return 2 * xp.arctan(xp.tan(a / 2) * xp.tan(b / 2))


class Cayley(Chart):
    """正の数を単位円の下半分へ: z = (n − i)/(n + i) = tanh x − i·sech x。値が複素数の位相になる（C 型の関係子へ）。"""
    name, ends, self_value, closed = 'Cayley (unit circle)', (-1.0, 1.0), -1j, True

    @staticmethod
    def _cplx(xp, re, im):
        return xp.complex(re, im) if xp.__name__ == 'torch' else re + 1j * im

    def forward(self, x):
        xp = _xp(x); return self._cplx(xp, xp.tanh(x), -1.0 / xp.cosh(_clip(xp, x, -700.0, 700.0)))

    def inverse(self, z):
        xp = _xp(z); return xp.arctanh(_clip(xp, z.real, -1 + 1e-16, 1 - 1e-16))

    def compose(self, z, w):
        xp = _xp(z)
        N = (1j * (1 + z) / (1 - z)).real * (1j * (1 + w) / (1 - w)).real   # n = i(1+z)/(1−z) は正の実数
        if xp.__name__ == 'torch':
            Nc = xp.complex(N, xp.zeros_like(N)); return (Nc - 1j) / (Nc + 1j)
        return (N - 1j) / (N + 1j)


class Arctan(Chart):
    name, ends, self_value = 'Arctan (−π/2, π/2)', (-math.pi / 2, math.pi / 2), 0.0
    def forward(self, x): return _below(_xp(x).arctan(x / LOG2), math.pi / 2)
    def inverse(self, y): return _xp(y).tan(y) * LOG2


# ---------------------------------------------------------------- ネイピアの座標 f = (1 + 1/n)^n ∈ (1, e)
def g_of_logn(x):
    """g = log f(n) = n·log(1 + 1/n) を log n = x から（桁あふれなく）。x → −∞ で 0、x = 0 で log 2、x → ∞ で 1。"""
    xp = _xp(x)
    xpos, xneg = _clip(xp, x, lo=0.0), _clip(xp, x, hi=0.0)
    big = _clip(xp, x, lo=30.0); u = xp.exp(-big)                              # n ≫ 1: 1 − 1/(2n) + 1/(3n²) − …
    pos = _where(xp, x > 30.0, 1.0 - u / 2 + u * u / 3,
                 xp.exp(_clip(xp, xpos, hi=30.0)) * xp.log1p(xp.exp(-_clip(xp, xpos, hi=30.0))))
    neg = xp.exp(xneg) * (xp.log1p(xp.exp(xneg)) - xneg)
    return _where(xp, x > 0, pos, neg)


def dg_dlogn(x):
    xp = _xp(x)
    n = xp.exp(_clip(xp, x, -700.0, 700.0))
    return n * (xp.log1p(1.0 / n) - 1.0 / (n + 1.0))


def logn_of_g(g, iters=80):
    """g → log n（二分法。g の逆は閉じた式にならない）。"""
    xp = _xp(g)
    gd = _clip(xp, g, 1e-300, 1 - 1e-16)
    lo, hi = xp.full_like(gd, -745.0), xp.full_like(gd, 745.0)
    for _ in range(iters):
        mid = (lo + hi) / 2; up = g_of_logn(mid) < gd
        lo = _where(xp, up, mid, lo); hi = _where(xp, up, hi, mid)
    return (lo + hi) / 2


class Napier(Chart):
    name, ends, self_value = 'Napier (1, e)', (1.0, math.e), 2.0
    def forward(self, x): return _below(_xp(x).exp(g_of_logn(x)), math.e)
    def inverse(self, y): return logn_of_g(_xp(y).log(y))


class NapierG(Chart):
    name, ends, self_value = 'NapierG (0, 1)', (0.0, 1.0), LOG2
    def forward(self, x): return _below(g_of_logn(x), 1.0)
    def inverse(self, y): return logn_of_g(y)


ALL = [Tanh(), Probability(), HalfAngle(), Cayley(), Arctan(), Napier(), NapierG()]


# ---------------------------------------------------------------- 座標どうしの写像
def _p_to_tanh(p): return 2 * p - 1
def _tanh_to_p(y): return (y + 1) / 2
def _tanh_to_half(y): return 2 * _xp(y).arctan(y) + math.pi / 2          # y = tan(θ/2 − π/4)
def _half_to_tanh(t): return _xp(t).tan(t / 2 - math.pi / 4)
def _half_to_cayley(t):
    xp = _xp(t); return -Cayley._cplx(xp, xp.cos(t), xp.sin(t))         # z = −e^{iθ}
def _cayley_to_half(z):
    xp = _xp(z); return xp.arctan2(-z.imag, -z.real) % (2 * math.pi)    # θ = arg(−z) ∈ (0, π)

_CLOSED = {('Probability', 'Tanh'): _p_to_tanh, ('Tanh', 'Probability'): _tanh_to_p,
           ('Tanh', 'HalfAngle'): _tanh_to_half, ('HalfAngle', 'Tanh'): _half_to_tanh,
           ('HalfAngle', 'Cayley'): _half_to_cayley, ('Cayley', 'HalfAngle'): _cayley_to_half}


def convert(y, src, dst, closed=True):
    """座標 src の値 y を座標 dst へ。閉じた式がある組はそれを、無ければ x（= log n）を経由する。"""
    key = (type(src).__name__, type(dst).__name__)
    if closed and key in _CLOSED: return _CLOSED[key](y)
    return dst.forward(src.inverse(y))
