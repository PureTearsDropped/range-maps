# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""一枚と貼り合わせ: 値域を「0 から開いた端までの、符号が一つの一枚」に分け、型を二枚の 0 での貼り合わせとして書く。

  Step     一枚の刻みの関数と逆関数。量 Δ ∈ [0, ∞) → 進み具合 p ∈ [0, 1)。0 には届き、1 には届かない。
           Recip（Δ/(1+Δ)）・Tanh・Exp・Atan・Root・Power(k)。step_of('recip') のように名前でも選べる。
  Sheet    一枚 [0, end)（end < 0 なら下向きの一枚）と Step。value = end × p, amount で量に戻る。
  Glued    同じ Step の二枚を 0 で貼り合わせたもの [0, end) と [0, −end)。符号つきの量 z を二つの側に分け（split）、
           値に（value）、量に戻す（amount）。halves は二つの側の進み具合（どちらも [0, 1), 片方は必ず 0）。
  Truth    Glued(1): 確証 [0, 1) と反証 [0, −1)。どちらの端にも届かない（typed の Refutable / Verifiable は
           端に届く型 [−1, 0) / (0, 1] で、別のもの。そちらは変えていない）。
  Angle    [0, π) と [0, −π)。量は tan(θ/2)。向きの x, y と回転の合成は四則だけ。π は量が値を持たない開いた端で、
           どちらの一枚からも届かない。θ そのもの（value）は表示用で atan を使う。
  Real     [0, ∞) と [0, −∞)（刻みは量そのもの）。
  Count    開始点を書いた一枚 [1, ∞)、つぎ = いま + 1。
  pi_walk  π を両側から挟む四則だけの歩み（(a, b, c) = (0, 1, 4); a ← a + c/b, b ← b + 2, c ← −c。
           マーダヴァ＝ライプニッツの級数）。
  stepmap  開始と刻みから作る型の間の写像（k 番目の値を k 番目の値へ; 逆は二つの型の入れ替え）。
  p_add / p_mul / p_recip / p_div
           Recip の一枚 [0, 1) の上でそのまま行う足し算・掛け算・逆数・割り算（量に戻さない）。a = x/(1+x), b = y/(1+y) として
               x + y ↦ (a + b − 2ab)/(1 − ab)        x × y ↦ ab/(1 − a − b + 2ab)        1/x ↦ 1 − a
           ops の ⊞・⊕・recip・ominus（値域 [−1, 1), t = (x−1)/(x+1)）と同じもので、a = (1 + t)/2 の書き換え。
           0 で割ると 0（ops と同じ決まり a/0 = 0）。

数（float・Fraction）, numpy の配列, torch の tensor のどれでも同じ式で動く。Recip・Angle の xy / turn・Count・stepmap は
四則だけなので Fraction のまま正確に計算できる。
float では端に届くことがある（tanh・exp は Δ ≈ 20〜40 で 1.0 に丸まる。Recip・Atan は Δ ≈ 1e16 まで届かない）。

近い先行のもの: softsign（x/(1+|x|)）, 正接の半角による円の有理的な書き方, 正と負の部分に分ける活性化（CReLU）。
"""
import math
from fractions import Fraction

from ._backend import _xp


def _fn(x, name):
    """x に合う関数: tensor・配列ならその名前空間のもの, 数なら math のもの。"""
    if hasattr(x, 'shape'):
        xp = _xp(x)
        return getattr(xp, {'atan': 'arctan', 'atanh': 'arctanh'}.get(name, name)) if xp.__name__ == 'numpy' else getattr(xp, name)
    return getattr(math, name)


def relu(z):
    """正の部分 (z + |z|)/2。数・Fraction・配列・tensor で同じ式。"""
    return (z + abs(z)) / 2


class Step:
    """量 Δ ≥ 0 → 進み具合 p ∈ [0, 1) と、その逆。"""
    name = 'step'

    def fwd(self, d):
        raise NotImplementedError

    def inv(self, p):
        raise NotImplementedError

    def __repr__(self):
        return self.name


class Recip(Step):
    """p = Δ/(1+Δ), Δ = p/(1−p)。足し算と割り算だけ。1 までの残りは 1/(1+Δ)。"""
    name = 'recip'

    def fwd(self, d):
        return d / (1 + d)

    def inv(self, p):
        return p / (1 - p)


class Tanh(Step):
    """p = tanh Δ, Δ = atanh p。1 までの残りは e^(−2Δ) の速さで減る。"""
    name = 'tanh'

    def fwd(self, d):
        return _fn(d, 'tanh')(d)

    def inv(self, p):
        return _fn(p, 'atanh')(p)


class Exp(Step):
    """p = 1 − e^(−Δ), Δ = −log(1 − p)。"""
    name = 'exp'

    def fwd(self, d):
        return -_fn(d, 'expm1')(-d)

    def inv(self, p):
        return -_fn(p, 'log1p')(-p)


class Atan(Step):
    """p = (2/π) atan Δ, Δ = tan(π p/2)。半角を自分の幅で測ったもの。"""
    name = 'atan'

    def fwd(self, d):
        return _fn(d, 'atan')(d) * (2 / math.pi)

    def inv(self, p):
        return _fn(p, 'tan')(p * (math.pi / 2))


class Root(Step):
    """p = Δ/√(1+Δ²), Δ = p/√(1−p²)。"""
    name = 'root'

    def fwd(self, d):
        return d / (1 + d * d) ** 0.5

    def inv(self, p):
        return p / (1 - p * p) ** 0.5


class Power(Step):
    """p = Δ^k/(1+Δ^k), Δ = (p/(1−p))^(1/k)。k = 1 は Recip。"""

    def __init__(self, k=2.0):
        self.k = k
        self.name = f'power{k:g}'

    def fwd(self, d):
        n = d ** self.k
        return n / (1 + n)

    def inv(self, p):
        return (p / (1 - p)) ** (1 / self.k)


class _Amount(Step):
    name = 'amount'

    def fwd(self, d):
        return d

    def inv(self, p):
        return p


STEPS = {c.name: c for c in (Recip, Tanh, Exp, Atan, Root)}


def step_of(name):
    """'recip' | 'tanh' | 'exp' | 'atan' | 'root' | 'power<k>'"""
    return Power(float(name[5:])) if name.startswith('power') else STEPS[name]()


class Sheet:
    """一枚: [0, end)（end < 0 なら下向き）。end は値ではない。"""

    def __init__(self, end=1, step=None):
        self.end, self.step = end, step or Recip()

    def value(self, amount):
        return self.end * self.step.fwd(amount)

    def amount(self, value):
        return self.step.inv(value / self.end)

    def progress(self, value):
        """自分の幅で測った位置 [0, 1)。開いた端が 1。"""
        return value / self.end

    def other(self):
        """0 で貼り合わさるもう一枚。"""
        return Sheet(-self.end, self.step)

    def __repr__(self):
        return f'[0, {self.end}) step {self.step}'


class Glued:
    """同じ Step の二枚を 0 で貼り合わせたもの。符号つきの量 z は、z ≥ 0 なら上の一枚、z ≤ 0 なら下の一枚の上にある。"""

    def __init__(self, end=1, step=None):
        self.up = Sheet(end, step)
        self.down = self.up.other()
        self.end, self.step = end, self.up.step

    def split(self, z):
        """（上の一枚の値, 下の一枚の値）。片方は 0。"""
        return self.up.value(relu(z)), self.down.value(relu(-z))

    def join(self, up, down):
        return up + down

    def value(self, z):
        """z ∈ (−∞, ∞) → (−end, end)。"""
        return self.join(*self.split(z))

    def amount(self, v):
        return self.up.amount(relu(v)) - self.up.amount(relu(-v))

    def halves(self, z):
        """二つの側の進み具合（どちらも [0, 1)）。"""
        return self.step.fwd(relu(z)), self.step.fwd(relu(-z))

    def __repr__(self):
        return f'[0, {self.end}) & [0, {-self.end}) step {self.step}'


def Truth(step=None):
    """確証 [0, 1) と反証 [0, −1) の貼り合わせ。"""
    return Glued(1, step)


def Real():
    """[0, ∞) と [0, −∞) の貼り合わせ（量そのもの）。"""
    return Glued(1, _Amount())


def pi_walk(steps):
    """π を両側から: (lower, upper)（Fraction）。lower < π < upper, upper − lower = 4/(4·steps + 1)。"""
    a, b, c = Fraction(0), Fraction(1), Fraction(4)
    for _ in range(2 * steps):
        a, b, c = a + c / b, b + 2, -c
    return a, a + c / b


class Angle(Glued):
    """[0, π) と [0, −π)。量は Δ = tan(θ/2)（符号つき）。
        x = (1 − Δ²)/(1 + Δ²)    y = 2Δ/(1 + Δ²)
    半回転 (−1, 0) は量を持たない（開いた端）。"""

    def __init__(self):
        super().__init__(math.pi, Atan())

    def xy(self, z):
        d2 = z * z
        return (1 - d2) / (1 + d2), 2 * z / (1 + d2)

    def of_xy(self, x, y):
        return y / (1 + x)

    def turn(self, z1, z2):
        """二つの向きの合成（回転の足し算）を量の上で。1 − z1·z2 = 0 が半回転 = 開いた端。"""
        return (z1 + z2) / (1 - z1 * z2)

    def between(self, z1, z2):
        """z2 から z1 への回転の量。|z1|, |z2| < 1 なら分母は 0 より上で、回転は (−π, π) の中に留まる。"""
        return (z1 - z2) / (1 + z1 * z2)


class Count:
    """開始点を書いた一枚 [1, ∞)、つぎ = いま + 1。"""
    start = 1

    def next(self, now):
        return now + 1

    def before(self, now):
        return now - 1

    def progress(self, n):
        return (n - 1) / n


def _zero_where(cond, v):
    """cond のところを 0 に（数・Fraction・配列・tensor）。"""
    if hasattr(v, 'shape') or hasattr(cond, 'shape'):
        xp = _xp(v if hasattr(v, 'shape') else cond)
        return xp.where(cond, v * 0, v)
    return v * 0 if cond else v


def p_add(a, b):
    """x + y を [0, 1) の上で: (a + b − 2ab)/(1 − ab)。分母は 0 より上。0 が単位元。"""
    return (a + b - 2 * a * b) / (1 - a * b)


def p_mul(a, b):
    """x × y を [0, 1) の上で: ab/(1 − a − b + 2ab)。分母 = (1−a)(1−b) + ab > 0。1/2 が単位元, 0 が吸収元。"""
    return a * b / (1 - a - b + 2 * a * b)


def p_recip(a):
    """1/x を [0, 1) の上で: 1 − a。ただし 0 は 0 のまま（a/0 = 0; 端の 1 を作らない）。"""
    return _zero_where(a == 0, 1 - a)


def p_div(a, b):
    """x / y を [0, 1) の上で: a(1 − b)/(a + b − 2ab)。y = 0（b = 0）なら 0。"""
    z = b == 0
    den = a + b - 2 * a * b
    return _zero_where(z, a * (1 - b) / (den + z * 1))


def stepmap(a, c, a2, c2, x):
    """開始 a・刻み c の並びの k 番目の値 → 開始 a2・刻み c2 の並びの k 番目の値。"""
    return a2 + (x - a) / c * c2
