# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""型つきの値 — 値と一緒に型（下限・基準・上限と、どれが開いているか; docs/types_and_operations.md §0）を持ち、型の組が定義されていない演算は型の誤りにする。

      型        区間・届く点                        中身
      Size      [0, ∞)（0 に届く, 基準 1, ∞ は開）    射影の 3 領域の形 (u, v, r)（triproj）
      Real      (−∞, ∞)（0 に届く, ±∞ は開）          符号 + 入れ替えの印 + 0 以上の対 (s, k, p, q)（real）
      Circle    円（輪; 開いた点なし, 基準方向 1, i, −1, −i）  象限の番号と対 (q, (c, s))（circle）
      Sign      [−1, 0) ∪ (0, 1]（±1 に届き 0 は開）   λ（指数・重み）
      Closed    [−1, 1]（両端に届く, 基準 0）           3 領域の形 (s, r)（tri; ±1 のそばは端までの距離を相対精度で）

  演算（+ − × ÷）は型の組が定義されているときだけ: Size と Size（積・比・和・並列は Size のメソッド）、Real と Real、Circle × Circle（回転）・Circle ÷ Circle、
  Sign × Sign。黙って変換するのは、ちょうど埋め込める Size → Real だけ（Size と Real を混ぜると Real）。それ以外の組（Circle + Real・Circle × Real など）は TypeError。
  型を変える演算は関数で明示する:
      log(Size) → Real          exp(Real) → Size（0 には届かない）     real_abs(Real) → Size        size_to_real(Size) → Real
      to_circle(Real ラジアン) → Circle（π/2 を法に縮める: Cody–Waite / Payne–Hanek）     arg(Circle) → Real
      cos(Circle)・sin(Circle) → Closed                 power(Size, Sign) → Size（n^λ）
  中身の変換は割り算をしない（Size → Real は対 (a, b) を (N, D) = (b, a) に; Real → Size は (N, D) から 3 領域の形を決める）。numpy と torch のどちらでも動く。
  回路なら型の印を数ビット持ち、合わない組は「不明」の語（NaR）を返す形にできる（ライブラリでは TypeError）。
"""
import numpy as np
from ._backend import _xp
from . import real as _re, triproj as _tp, tri as _tri, circle as _ci


class _Typed:
    kind = ''

    def _check(self, other, *kinds):
        if not isinstance(other, _Typed) or other.kind not in kinds:
            raise TypeError(f'{self.kind} と {getattr(other, "kind", type(other).__name__)} のこの演算は定義されていない（型の表: docs/types_and_operations.md §0）')

    def __repr__(self):
        try:
            return f'{self.kind}({self.value()!r})'
        except Exception:
            return f'{self.kind}(…)'

    def _no(self, other, op):
        raise TypeError(f'{self.kind} {op} {getattr(other, "kind", type(other).__name__)} は定義されていない（型の表: docs/types_and_operations.md §0）')

    def __add__(self, o): self._no(o, '+')
    def __sub__(self, o): self._no(o, '−')
    def __mul__(self, o): self._no(o, '×')
    def __truediv__(self, o): self._no(o, '÷')
    __radd__ = __add__; __rsub__ = __sub__; __rmul__ = __mul__; __rtruediv__ = __truediv__


# ---------------------------------------------------------------- 0 以上の量
class Size(_Typed):
    """0 以上の量 [0, ∞)（0 に届く・基準 1・∞ は開）。中身は射影の 3 領域の形 (u, v, r)。"""
    kind = 'Size'

    def __init__(self, P): self.P = P

    @classmethod
    def of(cls, n): return cls(_tp.tp_of_n(n))

    def value(self):
        a, b = _tp._pair(self.P); xp = _xp(a)
        return xp.where(a > 0, b / xp.where(a > 0, a, xp.ones_like(a)), xp.full_like(a, float('inf')))

    def __mul__(self, o):
        if isinstance(o, Real): return size_to_real(self) * o
        self._check(o, 'Size'); return Size(_tp.tp_mul(self.P, o.P))

    def __truediv__(self, o):
        if isinstance(o, Real): return size_to_real(self) / o
        self._check(o, 'Size'); return Size(_tp.tp_div(self.P, o.P))

    def __add__(self, o):
        if isinstance(o, Real): return size_to_real(self) + o
        self._check(o, 'Size'); return Size(_tp.tp_add(self.P, o.P))

    def __sub__(self, o):                                                            # 0 以上の量の差は符号を持つので Real
        if isinstance(o, Real): return size_to_real(self) - o
        self._check(o, 'Size'); return size_to_real(self) - size_to_real(o)

    def parallel(self, o):
        self._check(o, 'Size'); return Size(_tp.tp_parallel(self.P, o.P))

    def recip(self): return Size(_tp.tp_recip(self.P))

    __rmul__ = __mul__; __radd__ = __add__


# ---------------------------------------------------------------- 実数
class Real(_Typed):
    """実数 (−∞, ∞)（0 に届く・±∞ は開）。中身は (s, k, p, q)（real: 符号 + 入れ替えの印 + 0 以上の対）。"""
    kind = 'Real'

    def __init__(self, R): self.R = R

    @classmethod
    def of(cls, x): return cls(_re.re_of(x))

    def value(self): return _re.re_value(self.R)

    def _other(self, o):
        if isinstance(o, Size): return size_to_real(o)                                # ちょうど埋め込める変換だけ黙って
        self._check(o, 'Real'); return o

    def __add__(self, o): return Real(_re.re_add(self.R, self._other(o).R))
    def __sub__(self, o): return Real(_re.re_sub(self.R, self._other(o).R))
    def __mul__(self, o): return Real(_re.re_mul(self.R, self._other(o).R))
    def __truediv__(self, o): return Real(_re.re_div(self.R, self._other(o).R))
    def __rsub__(self, o): return self._other(o) - self
    def __rtruediv__(self, o): return self._other(o) / self
    __radd__ = __add__; __rmul__ = __mul__
    def __neg__(self): return Real(_re.re_neg(self.R))
    def recip(self): return Real(_re.re_recip(self.R))
    def compare(self, o): return _re.re_compare(self.R, self._other(o).R)


# ---------------------------------------------------------------- 円
class Circle(_Typed):
    """円（向き・角度; 輪で開いた点なし）。中身は象限の番号と対 (q, (c, s))。"""
    kind = 'Circle'

    def __init__(self, Q): self.Q = Q

    @classmethod
    def of_xy(cls, x, y): return cls(_ci.qd_of_xy(x, y))

    def value(self): return _ci.qd_angle(self.Q)

    def __mul__(self, o):                                                             # 回転 = 角度の足し算
        self._check(o, 'Circle'); return Circle(_ci.qd_mul(self.Q, o.Q))

    def __truediv__(self, o):
        self._check(o, 'Circle'); return Circle(_ci.qd_mul(self.Q, _ci.qd_inv(o.Q)))

    def inv(self): return Circle(_ci.qd_inv(self.Q))
    __rmul__ = __mul__


# ---------------------------------------------------------------- 符号型
class Sign(_Typed):
    """符号型 λ ∈ [−1, 0) ∪ (0, 1]（±1 に届き 0 は開; 指数・重み）。積 λ₁λ₂ で閉じる（基本の区間の掛け算）。"""
    kind = 'Sign'

    def __init__(self, lam):
        xp = _xp(lam)
        if bool((lam == 0).any()) or bool((xp.abs(lam) > 1).any()):
            raise ValueError('符号型は [−1, 0) ∪ (0, 1]（0 は開いた点で届かない）')
        self.lam = lam

    @classmethod
    def of(cls, lam): return cls(lam)

    def value(self): return self.lam

    def __mul__(self, o):
        self._check(o, 'Sign'); return Sign(self.lam * o.lam)

    def __neg__(self): return Sign(-self.lam)
    __rmul__ = __mul__


# ---------------------------------------------------------------- 閉区間 [−1, 1]
class Closed(_Typed):
    """閉区間 [−1, 1]（両端に届く・基準 0; cos・sin の出力）。中身は 3 領域の形 (s, r)（x = r + s; ±1 のそばは端までの距離 s を相対精度で）。"""
    kind = 'Closed'

    def __init__(self, T): self.T = T

    def value(self):
        s, r = self.T; xp = _xp(s)
        return (r.to(s.dtype) if xp.__name__ == 'torch' else r.astype(s.dtype)) + s


# ---------------------------------------------------------------- 型を変える関数
def size_to_real(x):
    """Size → Real（ちょうど埋め込める）: 対 (a, b)（n = b/a）をそのまま (N, D) = (b, a) に。"""
    if not isinstance(x, Size): raise TypeError('size_to_real は Size だけ')
    a, b = _tp._pair(x.P); xp = _xp(a)
    one = xp.ones_like(a); s = one.to(xp.int8) if xp.__name__ == 'torch' else one.astype(np.int8)
    return Real(_re._make(xp, s, b, a))


def real_abs(x):
    """Real → Size（|x|）: (N, D) から 3 領域の形を決める（n = N/D, 割り算なし）。"""
    if not isinstance(x, Real): raise TypeError('real_abs は Real だけ')
    s, k, p, q = x.R; xp = _xp(p); out = k == 1; N, D = xp.where(out, q, p), xp.where(out, p, q)
    hi, lo = N >= 3 * D, D >= 3 * N; z = xp.zeros_like(N)
    return Size(_tp._from_AB(xp, D, N, N - D, N + D, (hi, lo, False)))


def log(x):
    """Size → Real（log n; 0 は log 0 = 0 の予約語）。log n は射影の 3 領域の形から端までの距離を直接使って（sv_log_tp）。"""
    if not isinstance(x, Size): raise TypeError('log は Size だけ（0 以上の量の log）')
    from .signed import sv_log_tp
    S, d = sv_log_tp(x.P); z = S[..., 1] / S[..., 0] * (d[..., 0] - d[..., 1])
    return Real.of(z)


def exp(x):
    """Real → Size（e^x; 0 には届かない）。3 領域の形を log n = x から（tri_of_logn: 1 のそばも両端も相対精度）。"""
    if not isinstance(x, Real): raise TypeError('exp は Real だけ')
    return Size(_tp.tp_of_tri(_tri.tri_of_logn(x.value())))


def power(x, lam):
    """Size ** Sign → Size（n^λ; 端は対のべき, 真ん中は tanh(λ·log n/2): tri_scale）。指数が配列なら要素ごとに。"""
    if not isinstance(x, Size): raise TypeError('power の底は Size だけ')
    if not isinstance(lam, Sign): raise TypeError('power の指数は Sign だけ（符号型 [−1, 0) ∪ (0, 1]）')
    e = lam.lam; T = _tp.tri_of_tp(x.P)
    if np.ndim(e) == 0: return Size(_tp.tp_of_tri(_tri.tri_scale(T, float(e))))
    raise NotImplementedError('指数が配列の power はまだない（スカラーの λ だけ）')


def to_circle(x):
    """Real（ラジアン）→ Circle（π/2 を法に縮める: |θ| < 2¹⁹·π/2 は Cody–Waite, それより大きいと Payne–Hanek）。"""
    if not isinstance(x, Real): raise TypeError('to_circle は Real だけ（ラジアン）')
    return Circle(_ci.qd_of_angle(x.value()))


def arg(x):
    """Circle → Real（ラジアン [0, 2π)）。"""
    if not isinstance(x, Circle): raise TypeError('arg は Circle だけ')
    return Real.of(_ci.qd_angle(x.Q))


def _cos_sin(Q, which):
    """向き → cos または sin を閉区間の 3 領域の形で。対 (c, s) と長さ ρ = √(c² + s²) から: 値 a/ρ（a は対の一方）、
    |値| ≥ ½ なら端までの距離 1 − a/ρ = b²/(ρ(ρ + a))（b はもう一方; 引き算なしで相対精度）。"""
    q, P = Q; xp = _xp(P); c, s = P[..., 0], P[..., 1]; rho = xp.sqrt(c * c + s * s)
    # cos θ: q = 0 → c, 1 → −s, 2 → −c, 3 → s;  sin θ: q = 0 → s, 1 → c, 2 → −s, 3 → −c
    if which == 'cos':
        a = xp.where((q == 0) | (q == 2), c, s); sg = xp.where((q == 0) | (q == 3), 1.0, -1.0); b = xp.where((q == 0) | (q == 2), s, c)
    else:
        a = xp.where((q == 0) | (q == 2), s, c); sg = xp.where((q == 0) | (q == 1), 1.0, -1.0); b = xp.where((q == 0) | (q == 2), c, s)
    sg = xp.where(a == 0, xp.ones_like(sg), sg) if xp is np else xp.where(a == 0, xp.ones_like(a), xp.as_tensor(sg, dtype=a.dtype, device=a.device))
    v = a / rho; dist = b * b / (rho * (rho + a))
    near = v >= 0.5
    r = xp.where(near, sg, xp.zeros_like(sg))
    sv = xp.where(near, -sg * dist, sg * v)
    ri = r.to(xp.int8) if xp.__name__ == 'torch' else r.astype(np.int8)
    return Closed((sv, ri))


def cos(x):
    """Circle → Closed（cos θ; ±1 のそばは端までの距離を相対精度で）。ラジアンからは to_circle を通す（型の誤りで止める）。"""
    if not isinstance(x, Circle): raise TypeError('cos は Circle だけ（ラジアンは to_circle で円にしてから）')
    return _cos_sin(x.Q, 'cos')


def sin(x):
    """Circle → Closed（sin θ）。"""
    if not isinstance(x, Circle): raise TypeError('sin は Circle だけ（ラジアンは to_circle で円にしてから）')
    return _cos_sin(x.Q, 'sin')
