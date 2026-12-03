# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""写し先（target）— log n = x ∈ (−∞, ∞) を、決まった区間（や円）へ写す部品。行（値 → log n）と独立に選べる。

    写し先         写像（n = e^x）                      端                 自己関係（x = 0）   区間の中で閉じた合成（x の足し算）
    Napier        (1 + 1/n)^n                          1, e              2                  なし（f の積は合成ではない）
    NapierG       log((1 + 1/n)^n) = n log(1 + 1/n)    0, 1              log 2              なし
    Probability   n / (1 + n)                          0, 1              ½                  p ⊕ q = pq / (pq + (1−p)(1−q))（オッズの積）
    Tanh          (n − 1)/(n + 1) = tanh(x/2)          −1, 1             0                  a ⊕ b = (a + b)/(1 + ab)（速度の足し算の形）
    Arctan        arctan(x / ln 2) = arctan(k)         −π/2, π/2         0                  なし（端へ 1/k でゆっくり近づく）
    HalfAngle     2·arctan(n)                          0, π              π/2                θ ⊕ φ = 2·arctan(tan(θ/2)·tan(φ/2))
    Cayley        (n − i)/(n + i) = tanh x − i sech x  −1, 1（円の上）     −i                 z ⊕ w: n = i(1+z)/(1−z) を掛けて戻す

どれも forward(x), inverse(y), compose(y1, y2)（閉じた式があればそれ、無ければ forward(inverse + inverse)）, ends, self_value を持つ。
自己関係の値は写し先ごとに違うが、どれも「基準 = n = 1 = x = 0」の像で意味は同じ。numpy と torch のどちらでも動く。
"""
import math
from .faces import _xp, _clip, _where, g_of_logn, logn_of_g, LOG2


class Target:
    name = ''
    ends = (None, None)
    self_value = None
    closed = False                                                     # compose が x の足し算を経ない閉じた式か

    def forward(self, x): raise NotImplementedError
    def inverse(self, y): raise NotImplementedError

    def compose(self, y1, y2):
        """x の足し算（n の掛け算 = 関係を繋ぐ）を写し先の中で。既定は戻して足して写す。"""
        return self.forward(self.inverse(y1) + self.inverse(y2))

    def conjugate(self, T_on_x):
        """x の顔の写像 T を写し先へ移す（共役）: y ↦ forward(T(inverse(y)))。"""
        return lambda y: self.forward(T_on_x(self.inverse(y)))


class Napier(Target):
    name, ends, self_value = 'Napier (1, e)', (1.0, math.e), 2.0
    def forward(self, x): return _xp(x).exp(g_of_logn(x))
    def inverse(self, y): return logn_of_g(_xp(y).log(y))


class NapierG(Target):
    name, ends, self_value = 'NapierG (0, 1)', (0.0, 1.0), LOG2
    def forward(self, x): return g_of_logn(x)
    def inverse(self, y): return logn_of_g(y)


class Probability(Target):
    name, ends, self_value, closed = 'Probability (0, 1)', (0.0, 1.0), 0.5, True
    def forward(self, x): return 1.0 / (1.0 + _xp(x).exp(-x))
    def inverse(self, y):
        xp = _xp(y); q = _clip(xp, y, 1e-300, 1 - 1e-16); return xp.log(q) - xp.log1p(-q)
    def compose(self, p, q): return p * q / (p * q + (1 - p) * (1 - q))


class Tanh(Target):
    name, ends, self_value, closed = 'Tanh (−1, 1)', (-1.0, 1.0), 0.0, True
    def forward(self, x): return _xp(x).tanh(x / 2)
    def inverse(self, y):
        xp = _xp(y); return 2 * xp.arctanh(_clip(xp, y, -1 + 1e-16, 1 - 1e-16))
    def compose(self, a, b): return (a + b) / (1 + a * b)


class Arctan(Target):
    name, ends, self_value = 'Arctan (−π/2, π/2)', (-math.pi / 2, math.pi / 2), 0.0
    def forward(self, x): return _xp(x).arctan(x / LOG2)
    def inverse(self, y): return _xp(y).tan(y) * LOG2


class HalfAngle(Target):
    name, ends, self_value, closed = 'HalfAngle (0, π)', (0.0, math.pi), math.pi / 2, True
    def forward(self, x): return 2 * _xp(x).arctan(_xp(x).exp(x))
    def inverse(self, y):
        xp = _xp(y); return xp.log(xp.tan(_clip(xp, y, 1e-300, math.pi - 1e-15) / 2))
    def compose(self, a, b):
        xp = _xp(a); return 2 * xp.arctan(xp.tan(a / 2) * xp.tan(b / 2))


class Cayley(Target):
    """正の数を単位円の下半分へ: z = (n − i)/(n + i) = tanh x − i·sech x。値が複素数の位相になる（C 型の関係子へ）。"""
    name, ends, self_value, closed = 'Cayley (unit circle)', (-1.0, 1.0), -1j, True

    @staticmethod
    def _cplx(xp, re, im):
        return xp.complex(re, im) if xp.__name__ == 'torch' else re + 1j * im

    def forward(self, x):
        xp = _xp(x); return self._cplx(xp, xp.tanh(x), -1.0 / xp.cosh(_clip(xp, x, -700.0, 700.0)))

    def inverse(self, z):
        xp = _xp(z); re = z.real
        return xp.arctanh(_clip(xp, re, -1 + 1e-16, 1 - 1e-16))

    def compose(self, z, w):
        xp = _xp(z)
        nz = (1j * (1 + z) / (1 - z)).real; nw = (1j * (1 + w) / (1 - w)).real   # n = i(1+z)/(1−z) は正の実数
        N = nz * nw
        return (N - 1j) / (N + 1j) if xp.__name__ != 'torch' else xp.complex(N, xp.zeros_like(N)).sub(1j).div(xp.complex(N, xp.zeros_like(N)).add(1j))


ALL = [Napier(), NapierG(), Probability(), Tanh(), Arctan(), HalfAngle(), Cayley()]


# ---------------------------------------------------------------- 写し先どうしの写像
# どの写し先も x = log n ∈ (−∞, ∞)（足し算の群）の別の座標。だから写し先どうしの写像は「x に戻して写す」で必ず決まり、
# 合成（関係を繋ぐ）を保つ同型になる: 自己関係 → 自己関係、端 → 端。閉じた式がある組は x を経由しない。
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
    """写し先 src の値 y を写し先 dst へ。閉じた式がある組はそれを、無ければ x（= log n）を経由する。"""
    key = (type(src).__name__, type(dst).__name__)
    if closed and key in _CLOSED: return _CLOSED[key](y)
    return dst.forward(src.inverse(y))
