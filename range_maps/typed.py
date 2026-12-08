# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""型つきの値 — 値と一緒に型（下限・基準・上限と、どれが開いているか; docs/types_and_operations.md §0）を持ち、型の組が定義されていない演算は型の誤りにする。

      型        区間・届く点                        中身
      Size      [0, ∞)（0 に届く, 基準 1, ∞ は開）    射影の 3 領域の形 (u, v, r)（triproj）
      Real      [−∞, ∞) = [−∞, −1)・[−1, 0)・[0, 1)・[1, ∞) の張り合わせ（−∞ に届く; 符号反転で向きの逆な型へ）  符号 + 入れ替えの印 + 0 以上の対 (s, k, p, q)（real）
      Difference (−∞, ∞)（差の型: 0 に届く, ±∞ は開; [0, ∞) の 2 本が 0 を共有）  2 つの大きさ (n₊, n₋)（Size の対, 値は n₊ − n₋; 引き算は読むときだけ）
      Circle    円（輪; 開いた点なし, 基準方向 1, i, −1, −i）  象限の番号と対 (q, (c, s))（circle）
      Sign      [−1, 0) ∪ (0, 1]（±1 に届き 0 は開）   λ（指数・重み）
      Refutable / Verifiable  反証型 [偽, 真)・確証型 [真, 偽)（座標 t, 符号つきの読みで [−1, 0)・(0, 1]）  docs §7
      Statistic [0, 1)（0 = 決して起こらない, 反証からだけ）  確率そのもの（AND・OR なし）

  演算（+ − × ÷）は型の組が定義されているときだけ: Size と Size（積・比・和・並列は Size のメソッド; 差は Difference）、Difference と Difference（和・差・積）、Real と Real、Circle × Circle（回転）・Circle ÷ Circle、
  Sign × Sign。黙って変換するのは、ちょうど埋め込める Size → Difference → Real だけ（混ぜると広い方の型）。それ以外の組（Circle + Real・Circle × Real など）は TypeError。
  型を変える演算は関数で明示する:
      difference_to_real(Difference) → Real（ちょうど埋め込める）   real_to_difference(Real) → Difference（±∞ は差の型にないので ValueError）
      log(Size) → Real          exp(Real) → Size（0 には届かない）     real_abs(Real) → Size        size_to_real(Size) → Real
      to_circle(Real ラジアン) → Circle（π/2 を法に縮める: Cody–Waite / Payne–Hanek）     arg(Circle) → Real
      power(Size, Sign) → Size（n^λ）
  cos・sin は単独では出さない: 一つの向きの 2 つの座標なので、片方だけだと θ と −θ の区別が消え、±1 のそばでは角度のずれが値に埋もれる
  （1 − cos の打ち消し・丸めた cos からの acos）。向きは円のまま回転で計算し、見るときだけ表示用の to_float_xy で 2 つ一緒に出す。
  表示用: to_float（どの型も普通の float へ; 一方通行で、float から計算に戻すときは入口 Size.of・Real.of・to_circle などを通す）・to_float_xy（円を (cos, sin) で）。
  中身の変換は割り算をしない（Size → Real は対 (a, b) を (N, D) = (b, a) に; Real → Size は (N, D) から 3 領域の形を決める）。numpy と torch のどちらでも動く。
  回路なら型の印を数ビット持ち、合わない組は「不明」の語（NaR）を返す形にできる（ライブラリでは TypeError）。
"""
import numpy as np
import numpy as _np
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
        a, b = _tp._pair(self.P); xp = _xp(a)                                         # float の範囲を超える n は ∞（= 最大の値より大きい）として読み出す
        with _np.errstate(over='ignore'):
            return xp.where(a > 0, b / xp.where(a > 0, a, xp.ones_like(a)), xp.full_like(a, float('inf')))

    def __mul__(self, o):
        if isinstance(o, Real): return size_to_real(self) * o
        self._check(o, 'Size'); return Size(_tp.tp_mul(self.P, o.P))

    def __truediv__(self, o):
        if isinstance(o, Real): return size_to_real(self) / o
        self._check(o, 'Size'); return Size(_tp.tp_div(self.P, o.P))

    def __add__(self, o):
        if isinstance(o, (Real, Difference)): return o + self
        self._check(o, 'Size'); return Size(_tp.tp_add(self.P, o.P))

    def __sub__(self, o):                                                            # 0 以上の量の差は差の型（両端とも開・0 に届く）
        if isinstance(o, Real): return size_to_real(self) - o
        if isinstance(o, Difference): return Difference.of_size(self) - o
        self._check(o, 'Size'); return Difference(self.P, o.P)

    def parallel(self, o):
        self._check(o, 'Size'); return Size(_tp.tp_parallel(self.P, o.P))

    def recip(self): return Size(_tp.tp_recip(self.P))

    __rmul__ = __mul__; __radd__ = __add__


# ---------------------------------------------------------------- 実数
class Real(_Typed):
    """実数 [−∞, ∞) = 半開の値域の張り合わせ [−∞, −1)・[−1, 0)・[0, 1)・[1, ∞)（−∞ に届く・+∞ は開; 符号反転で向きの逆な型 (−∞, ∞] へ）。中身は (s, k, p, q)（real: 符号 + 入れ替えの印 + 0 以上の対）。"""
    kind = 'Real'

    def __init__(self, R): self.R = R

    @classmethod
    def of(cls, x): return cls(_re.re_of(x))

    def value(self): return _re.re_value(self.R)

    def _other(self, o):
        if isinstance(o, Size): return size_to_real(o)                                # ちょうど埋め込める変換だけ黙って
        if isinstance(o, Difference): return difference_to_real(o)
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


# ---------------------------------------------------------------- 差の型
class Difference(_Typed):
    """差の型 (−∞, ∞)（0 に届く・±∞ は開）: 0 以上の量 [0, ∞) の 2 本を、届く始まり 0 で背中合わせに共有したもの（docs §2）。
    中身は 2 つの大きさ (n₊, n₋)（Size の 3 領域の形の対）で、値は n₊ − n₋。引き算は読み出す（value・difference_to_real・compare）まで
    しない（2 つの絶対電位を持っておき、電位差は最後に取るのと同じ）。符号反転は 2 本の入れ替えで、同じ型のまま（向きは変わらない;
    張り合わせの Real は −∞ に届くので反転で向きが逆になる）。和は成分ごと、積は (x₊y₊ + x₋y₋, x₊y₋ + x₋y₊)。比は 0 で割ると型の外
    （±∞）に出るので定義しない（Real に移して割る）。同じ値の持ち方は打ち消された分 n₊ = n₋ > 0 の違いで複数あるが、読み出す値・大小は 1 つ。"""
    kind = 'Difference'

    def __init__(self, Pp, Pm): self.Pp, self.Pm = Pp, Pm

    @classmethod
    def of(cls, z):
        """float → 差の型（正の部分は n₊、負の部分は n₋; ±∞ と NaN は差の型にないので ValueError）。"""
        xp = _xp(z)
        if bool((~xp.isfinite(z)).any()): raise ValueError('差の型は (−∞, ∞)（±∞ は開いた端で届かない）')
        zero = xp.zeros_like(z)
        return cls(_tp.tp_of_n(xp.where(z > 0, z, zero)), _tp.tp_of_n(xp.where(z < 0, -z, zero)))

    @classmethod
    def of_size(cls, n):
        """Size → 差の型（ちょうど埋め込める: n₋ = 0）。"""
        if not isinstance(n, Size): raise TypeError('of_size は Size だけ')
        return cls(n.P, _zeroP(n.P))

    def parts(self):
        """(n₊, n₋) を Size の組で（打ち消される前の 2 本）。"""
        return Size(self.Pp), Size(self.Pm)

    def value(self): return difference_to_real(self).value()

    def _other(self, o):
        if isinstance(o, Size): return Difference.of_size(o)
        self._check(o, 'Difference'); return o

    def __add__(self, o):
        if isinstance(o, Real): return difference_to_real(self) + o
        o = self._other(o); return Difference(_tp.tp_add(self.Pp, o.Pp), _tp.tp_add(self.Pm, o.Pm))

    def __sub__(self, o):
        if isinstance(o, Real): return difference_to_real(self) - o
        return self + (-self._other(o))

    def __mul__(self, o):
        if isinstance(o, Real): return difference_to_real(self) * o
        o = self._other(o); m = _tp.tp_mul
        return Difference(_tp.tp_add(m(self.Pp, o.Pp), m(self.Pm, o.Pm)), _tp.tp_add(m(self.Pp, o.Pm), m(self.Pm, o.Pp)))

    def __rsub__(self, o): return self._other(o) - self if not isinstance(o, Real) else o - difference_to_real(self)
    __radd__ = __add__; __rmul__ = __mul__
    def __neg__(self): return Difference(self.Pm, self.Pp)

    def compare(self, o):
        """大小 → −1・0・1（x < y ⇔ x₊ + y₋ < y₊ + x₋: 和どうしを比べる; 差は読み出しの形で誤差なし）。"""
        o = self._other(o)
        return _re.re_compare(size_to_real(Size(_tp.tp_add(self.Pp, o.Pm))).R, size_to_real(Size(_tp.tp_add(o.Pp, self.Pm))).R)

    def sign(self):
        """符号 −1・0・1（n₊ と n₋ の大小; 打ち消して 0 なら 0）。"""
        Z = _zeroP(self.Pp); return self.compare(Difference(Z, Z))


def _zeroP(P):
    """P と同じ形の 0（Size の 3 領域の形）。"""
    a, b = _tp._pair(P); return _tp.tp_of_n(b * 0)


def difference_to_real(d):
    """Difference → Real（ちょうど埋め込める: n₊ − n₋ を実数の差で; 打ち消しは誤差なしの積）。"""
    if not isinstance(d, Difference): raise TypeError('difference_to_real は Difference だけ')
    return size_to_real(Size(d.Pp)) - size_to_real(Size(d.Pm))


def real_to_difference(x):
    """Real → Difference（正なら n₊ = |x|、負なら n₋ = |x|）。−∞（と反転した型の +∞）は差の型にないので ValueError。"""
    if not isinstance(x, Real): raise TypeError('real_to_difference は Real だけ')
    s, k, p, q = x.R; xp = _xp(p)
    if bool(((k == 1) & (p == 0) & (q > 0)).any()): raise ValueError('±∞ は差の型にない（差の型は両端とも開いている）')
    if bool((q == 0).any()): raise ValueError('未決定の値は差の型にない')
    A = real_abs(x).P; Z = _tp.tp_of_n(xp.zeros_like(p))
    pick = lambda m: tuple(xp.where(m, a, z) for a, z in zip(A, Z))
    return Difference(pick(s > 0), pick(s < 0))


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


# ---------------------------------------------------------------- 型を変える関数
def size_to_real(x):
    """Size → Real（ちょうど埋め込める）: 対 (a, b)（n = b/a）をそのまま (N, D) = (b, a) に。"""
    if not isinstance(x, Size): raise TypeError('size_to_real は Size だけ')
    a, b = _tp._pair(x.P); xp = _xp(a)
    one = xp.where(b > 0, xp.ones_like(a), xp.zeros_like(a)); s = one.to(xp.int8) if xp.__name__ == 'torch' else one.astype(np.int8)   # 0 は s = 0 の 1 点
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


# ---------------------------------------------------------------- 表示用（一方通行の出口）
def to_float(v):
    """表示用に普通の float へ（一方通行: 計算は型の中で、float から戻すときは Size.of・Real.of・to_circle などの入口を通す）。
    Size → n、Real → x、Sign → λ、Circle → 角度（ラジアン [0, 2π)）。"""
    if not isinstance(v, _Typed): raise TypeError('to_float は型つきの値だけ')
    return v.value()


def to_float_xy(v):
    """Circle を表示用に (cos θ, sin θ) の 2 つ一緒に。cos と sin は一つの向きの 2 つの座標なので、片方だけは出さない
    （片方だけだと θ と −θ の区別が消え、±1 のそばでは角度のずれが値に埋もれる）。"""
    if not isinstance(v, Circle): raise TypeError('to_float_xy は Circle だけ')
    return _ci.qd_xy(v.Q)


# ---------------------------------------------------------------- 真偽値の型（docs §7）
from .ops import oplus as _oplus, boxplus as _boxplus


class _Truth(_Typed):
    """真偽値の型: 自分の届く端を座標の始まり t = −1 に置く（反証型では偽、確証型では真）。t → 1 は開いた向き（届かない）、間は未決定（どちらの端にも届いていない）、t = 0 は基準（何も見ていない）。
    届く端を吸い込む ⊕（n の積）と、届く端が単位元の ⊞（n の和）を、型ごとに AND・OR に割り当てる。否定は座標をそのままに型の印だけ入れ替える。"""
    absorb = ''                                                                        # ⊕ がどちらの演算か（'and' か 'or'）

    def __init__(self, t): self.t = t

    def value(self): return self.t

    def _same(self, o, op):
        if not isinstance(o, _Truth) or o.kind != self.kind:
            raise TypeError(f'{self.kind} {op} {getattr(o, "kind", type(o).__name__)}: 反証型と確証型を混ぜた結果はどちらの型にもならない（片方の端が開いている保証がない; docs §7.3）')

    def __and__(self, o):
        self._same(o, '∧'); return type(self)((_oplus if self.absorb == 'and' else _boxplus)(self.t, o.t))

    def __or__(self, o):
        self._same(o, '∨'); return type(self)((_oplus if self.absorb == 'or' else _boxplus)(self.t, o.t))

    def __invert__(self):
        return (Verifiable if isinstance(self, Refutable) else Refutable)(self.t)

    def reached(self):
        """届く端に届いたか（反証型なら偽が確定, 確証型なら真が確定）。"""
        return self.t == -1

    def signed(self):
        """符号つきの読み（偽 = −1・真 = +1 の一本の線; docs §7.7）: 反証型は s = −(1 − t)/2 ∈ [−1, 0)、確証型は s = +(1 − t)/2 ∈ (0, 1]。
        届く端が ∓1（n = 0）、何も見ていない基準 t = 0 が ∓1/2、開いた向き t → 1 が 0 に寄る（s = ∓1/(1 + n)）。
        否定（型の入れ替え, t はそのまま）はこの読みでは符号の反転。値は表示と受け渡し用で、⊕・⊞ は座標 t の上で計算する。"""
        h = (1 - self.t) / 2
        return -h if isinstance(self, Refutable) else h

    def as_sign(self):
        """符号つきの読みを符号型 Sign（[−1, 0) ∪ (0, 1]）の値として。"""
        return Sign(self.signed())


class Refutable(_Truth):
    """反証型 [偽, 真): 偽に届く（t = −1）、真には届かない（開いた向き）。全称の命題（反例一つで偽が確定）。AND = ⊕（偽を吸い込む）・OR = ⊞（偽が単位元）。"""
    kind = 'Refutable'; absorb = 'and'


class Verifiable(_Truth):
    """確証型 [真, 偽): 真に届く（t = −1）、偽には届かない（開いた向き）。存在の命題（例一つで真が確定）。OR = ⊕（真を吸い込む）・AND = ⊞（真が単位元）。"""
    kind = 'Verifiable'; absorb = 'or'


def truth_of_sign(s):
    """符号つきの読み s から真偽値の型へ（signed の逆）: 全部 s < 0 なら反証型 t = 1 + 2s、全部 s > 0 なら確証型 t = 1 − 2s。
    符号が混ざった配列は一つの型にならないので TypeError（0 は開いた点で届かない）。"""
    if isinstance(s, Sign): s = s.lam
    if bool((s < 0).all()) and bool((s >= -1).all()): return Refutable(1 + 2 * s)
    if bool((s > 0).all()) and bool((s <= 1).all()): return Verifiable(1 - 2 * s)
    raise TypeError('truth_of_sign: 全部 [−1, 0)（反証型）か全部 (0, 1]（確証型）のときだけ（混ざると一つの型にならない; docs §7.7）')


class Statistic(_Typed):
    """統計型 p ∈ [0, 1)（確率そのもの; docs §7.7）。確からしさの度合いを持つ。
    0 は「決して起こらない」で届く。ただし届くのは反証から来たときだけ（`excluding`）: 数えた統計（softmax・シグモイド）は 0 に届かない
    （出なかったことは反証ではない）。1（必ず起こる）には届かない（真は確定しない; 確証型の届いた端は「起こりうる」で「必ず」ではない）。
    [0, 1) は range-maps の基本の形（届く始まり・届かない終わり）そのままで、座標の変換なしに確率と同じ表現。
    AND・OR は持たない（範囲を決めるのは反証型・確証型、統計型はその中で選ぶ順位だけ）。否定 ~p = 1 − p は p > 0 のときだけ
    （決して起こらないの裏は「必ず起こる」で、届かない）。"""
    kind = 'Statistic'

    def __init__(self, p):
        if bool(((p < 0) | (p >= 1)).any()):
            raise ValueError('統計型は [0, 1)（0 = 決して起こらない に届く・1 = 必ず起こる には届かない）')
        self.p = p

    def prob(self): return self.p

    def value(self): return self.p

    def never(self):
        """決して起こらない（p = 0）に届いたか。"""
        return self.p == 0

    def excluding(self, refuted):
        """反証に届いたものを「決して起こらない」（p = 0）にする。refuted: 反証型（届いたか = reached()）か bool の配列。"""
        xp = _xp(self.p)
        m = refuted.reached() if isinstance(refuted, Refutable) else refuted
        return Statistic(xp.where(m, xp.zeros_like(self.p), self.p))

    def __invert__(self): return Statistic(1 - self.p)

    def _no_logic(self, o):
        raise TypeError('統計型は AND・OR を持たない（範囲を決めるのは反証型・確証型, docs §7.7）')
    __and__ = __or__ = __rand__ = __ror__ = _no_logic


def implies(p, q):
    """P ⇒ Q = ¬P ∨ Q。¬P と Q が同じ型のときだけ（反証型 ⇒ 確証型 は確証型・確証型 ⇒ 反証型 は反証型; 同じ型どうしの含意は型の誤り）。"""
    return (~p) | q
