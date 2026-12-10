# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""実数 = 符号 + 入れ替えの印 + 0 以上の対（docs/types_and_operations.md §2.5）。

  型は半開の値域の張り合わせ [−∞, −1)・[−1, 0)・[0, 1)・[1, ∞) = [−∞, ∞)（各値の表し方は 1 通り; −∞ に届き +∞ は開く; −ε は [−1, 0) の開いた終わり = 下からの 0）。
  符号反転は順序を逆にするので型の向きも逆（(−∞, −1]・(−1, 0]・(0, 1]・(1, ∞] = +∞ に届き +ε を持つ型）。どちらの型かは値に出る（±1 が内側か外側か・届いた ∞・ε の符号）。
  計算は区切りによらず共通の形 |x| = N/D で行い、端の行き先は式から決まる。区切りを符号 s（0 は s = 0）と印 k（0 = 内側・1 = 外側）で表し、
  どの区切りも 0 以上の対 (p : q)（p ≤ q）の射影の形で持つ: 内側は |x| = p/q、外側は u と v を入れ替えて |x| = q/p。比 p/q はいつも [0, 1] に入り、
  対は保存するときに 2 のべきで幾何平均が 1 の近く（p ≤ 1 ≤ q）にそろえる（丸めなし; 指数を直接ずらす; 回路なら指数の差 1 つと仮数 2 つで持てて、
  そろえる処理そのものがいらない）。こうすると、表せる結果である限り途中の積も保存も
  アンダーフロー・オーバーフローしない（q を [½, 1) にそろえる形だと、大きな値どうしの和の D₁D₂ がアンダーフローし x − x が NaN に、正規数の下の端では
  p が非正規数に落ちて桁が減っていた: 外部の独立測定の指摘）。比は float の範囲のほぼ 2 乗まで持てる。0 のそばは p そのもの、±∞ のそばは入れ替えた p で、どこでも x 自身を相対精度で持つ。
  （x − 1 の相対精度は持たない: それは 1 が基準の量（比・オッズ・t・log の大きさ）の性質で、そちらは射影の 3 領域の形 triproj。）

  演算規則は一つ: |x| = N/D と読み（内側 (N, D) = (p, q)・外側 (q, p)）、出力の (N, D) を積と和で作り、N ≥ D なら外側・それ以外は内側として
  (小さい方 : 大きい方) を持ち、2 のべきで割り直す。内側と外側で式が同じ（並びを入れ替えるだけ）なので、境目 |x| ≈ 1 の判定を誤っても値も精度も変わらない
  （正確な判定はいらない）。
      積 (N₁N₂, D₁D₂)・比 (N₁D₂, D₁N₂)・同じ符号の和 (N₁D₂ + N₂D₁, D₁D₂)・違う符号の和 (|N₁D₂ − N₂D₁|, D₁D₂)（差は誤差なしの積と補正つきの和）
      符号反転 = s の反転（型の向きが逆になる; 2 回で元に戻る）・逆数 = k の反転 = 区間の中身の入れ替え（動かない点: 0 → 0 = 擬似逆・±1 → ±1; ±ε ↔ ±∞）・0 で割ると 0・ε で割ると ∞
  0 は 1 点（s = 0, 内側の p = 0; −0 も）。±ε は s = ±1 の内側の p = 0、届いた ±∞ は外側の p = 0、未決定（−∞ + ∞・∞·0・NaN）は q = 0。有限の値から ∞ は出ない（外側の p は 0 より大きい最小の数で止める）。範囲は比で float の範囲のほぼ 2 乗まで（読み出す re_value は float の範囲）。

      re_of(x) / re_value(R) / re_folded(R) / re_neg / re_abs / re_recip / re_mul / re_div / re_add / re_sub / re_compare
  形は組 (s, k, p, q)（s・k は int8）。numpy と torch のどちらでも動く。
"""
import numpy as np
from ._backend import _xp, _floor_tiny
from . import _backend as _B


def _i8(xp, x):
    return x.to(xp.int8) if xp.__name__ == 'torch' else x.astype(np.int8)


def _exp(xp, x):
    return xp.frexp(x)[1] if xp.__name__ == 'torch' else np.frexp(x)[1]


def _shift(xp, x, e):
    """x · 2^e を指数を直接ずらして（倍率 2^e を数として作らない: 作ると e が大きいとき倍率そのものがあふれる）。"""
    return _B._ldexp(x, e)                                                             # torch の ldexp は勾配が 0 になるので _backend の形で


def _renorm(xp, p, q):
    """大きい方 q を [½, 1) に（指数を直接ずらす; 丸めなし。q = 0 は 0 のまま）。"""
    m = xp.maximum(p, q); e = _exp(xp, m); e = xp.where(m > 0, e, xp.zeros_like(e))
    return _shift(xp, p, -e), _shift(xp, q, -e)


def _center(xp, N, D):
    """積の前に、対 (N, D) を 2 のべきでずらして幾何平均を 1 の近くに（値 N/D は変わらない）。外側の大きな値は D が小さく、そのまま
    D₁D₂ を作るとアンダーフローする（x − x が 0/0 = NaN になっていた）。ずらすと N と D は 1 をはさんで対称になり、表せる結果の途中の積は
    アンダーフローもオーバーフローもしない。0 の成分は指数 0 として扱う。"""
    eN = xp.where(N > 0, _exp(xp, N), xp.zeros_like(_exp(xp, N))); eD = xp.where(D > 0, _exp(xp, D), xp.zeros_like(_exp(xp, D)))
    c = -((eN + eD) // 2)
    return _shift(xp, N, c), _shift(xp, D, c)


def _make(xp, s, N, D):
    """(符号, N, D)（|x| = N/D）→ (s, k, p, q)。区切りは [−∞, −1)・[−1, 0)・[0, 1)・[1, ∞): 正は N ≥ D で外側（1 は外側）、負は N > D で外側（−1 は内側）。
    D = 0（∞）: N > 0 なら届いた ∞（p = 0 のまま）。N = D = 0 は未決定（q = 0, s = 0）。N = 0 で D > 0: s = 0 なら 0、s = ±1 なら ±ε。
    それ以外の外側の p は最小の数で止める（有限の値から ∞ は出ない）。"""
    inf = (D == 0) & (N > 0); und = (D == 0) & (N == 0)
    out = xp.where(s < 0, N > D, N >= D)
    p = xp.where(out, D, N); q = xp.where(out, N, D)
    p, q = _center(xp, p, q)                                                           # 幾何平均を 1 の近くに: p ≤ 1 ≤ q で、表せる結果なら p も q も正規数
    p = xp.where(out & ~inf & ~und, _floor_tiny(p), p)
    s = xp.where(und, xp.zeros_like(s), s)
    return s, _i8(xp, out), p, q


def _ND(R):
    """|x| = N/D（内側 (p, q)・外側 (q, p)）。保存するとき（_make）に幾何平均を 1 の近くへそろえてあり、並びを入れ替えても変わらないので、
    積の前にもう一度そろえる必要はない（二重にすると numpy で積が 1.6 倍遅かった）。"""
    s, k, p, q = R; xp = _xp(p); out = k == 1
    return xp.where(out, q, p), xp.where(out, p, q)


def _mag(xp, d):
    """大きさ |d| を d × (d < 0 なら −1・それ以外 +1) で（値は同じ）。継ぎ目 d = 0 では、0 が属する区間 [0, 1) の側の傾き +1 が通る
    （|·| だと継ぎ目で左右の傾きが打ち消し合い、どちらの区間でもない 0 になる）。"""
    return d * xp.where(d < 0, -xp.ones_like(d), xp.ones_like(d))


def re_of(x):
    """float → (s, k, p, q)。内側 (|x|, 1)・外側 (1, |x|) を 2 のべきで割り直すだけ（割り算なし）。0（−0 も）は s = 0 の 1 点、±∞ は届いた ∞、NaN は未決定。"""
    xp = _xp(x); a = _mag(xp, x); one = xp.ones_like(a); zero = xp.zeros_like(a)
    s = _i8(xp, xp.sign(xp.where(a == a, x, zero)))
    inf = xp.isinf(a); nan = a != a
    N = xp.where(inf, one, xp.where(nan, zero, a)); D = xp.where(inf | nan, zero, one)
    return _make(xp, s, N, D)


def re_value(R):
    """(s, k, p, q) → float（割り算はここだけ）。"""
    s, k, p, q = R; xp = _xp(p); out = k == 1; N, D = xp.where(out, q, p), xp.where(out, p, q)
    s1 = xp.where(s == 0, xp.ones_like(s), s)                                          # 0 の値は N = 0 が運ぶ（符号 0 を掛けると勾配が消える）
    sf = s1.to(p.dtype) if xp.__name__ == 'torch' else s1.astype(p.dtype)
    if xp.__name__ != 'torch':                                                         # float の範囲を超える |x| は ±∞（= 最大の値より大きい）として読み出す
        with np.errstate(over='ignore', divide='ignore', invalid='ignore'):          # ±∞ は q/0、±ε は ±0.0、未決定は NaN として読み出す
            return sf * N / D
    return sf * N / D


def re_folded(R):
    """折り返しの読み（型は元の区切りのまま; 読み方の一つ）: (s, k, m)。m = p/q ∈ [0, 1] は 1 を基準に折り返した大きさ
    （内側 |x| = m・外側 |x| = 1/m; 1 は外側・−1 は内側として持つ・0 と ±ε は m = 0・±∞ も m = 0）。逆数は k の反転だけ（m はそのまま）、符号反転は s の反転だけ。"""
    s, k, p, q = R; xp = _xp(p)
    return s, k, xp.where(q > 0, p / xp.where(q > 0, q, xp.ones_like(q)), xp.zeros_like(p))


def re_neg(R):
    """−x = 符号の反転（順序が逆になるので型の向きも逆: −∞ に届く型 ↔ +∞ に届く型; k・p・q はそのまま、2 回で元に戻る）。0 と未決定は s = 0 のまま。"""
    s, k, p, q = R; return -s, k, p, q


def re_abs(R):
    s, k, p, q = R; xp = _xp(p); return xp.abs(s), k, p, q


def re_recip(R):
    """1/x = 区間の中身の入れ替え = 印の反転。動かない点: 0 → 0（擬似逆）・±1 → ±1（自分の区間に留まる）・未決定。±ε ↔ ±∞（届いた端と開いた終わり）。"""
    s, k, p, q = R; xp = _xp(p)
    keep = (s == 0) | (q == 0) | ((p == q) & (p > 0))
    return s, xp.where(keep, k, 1 - k), p, q


def _sel(xp, m, A, B):
    return tuple(xp.where(m, a, b) for a, b in zip(A, B))


def _inf(R):
    s, k, p, q = R; return (k == 1) & (p == 0) & (q > 0)


def _und(R):
    return R[3] == 0


def re_mul(X, Y):
    """x·y = (N₁N₂, D₁D₂)。±ε·有限 = ±ε・±∞·有限 = ±∞・∞·0 と ∞·ε は未決定（0/0）。"""
    N1, D1 = _ND(X); N2, D2 = _ND(Y); xp = _xp(N1)
    return _make(xp, X[0] * Y[0], N1 * N2, D1 * D2)


def re_div(X, Y):
    """x/y = (N₁D₂, D₁N₂)。0 で割ると 0（擬似逆; ε で割ると ∞ になる）。未決定は 0 ではない（値域のどこにあるか分からない）ので、
    未決定で割っても、未決定を 0 で割っても未決定のまま（0 と未決定はどちらも s = 0 だが、未決定は q = 0 で見分ける）。"""
    N1, D1 = _ND(X); N2, D2 = _ND(Y); xp = _xp(N1)
    z = (Y[0] == 0) & ~_und(Y) & ~_und(X)
    N = xp.where(z, xp.zeros_like(N1), N1 * D2); D = xp.where(z, xp.ones_like(D1), D1 * N2)
    return _make(xp, xp.where(z, xp.zeros_like(X[0]), X[0] * Y[0]), N, D)


def re_add(X, Y):
    """x + y: 同じ符号は (N₁D₂ + N₂D₁, D₁D₂)、違う符号は (|N₁D₂ − N₂D₁|, D₁D₂)（差は誤差なしの積と補正つきの和; 符号は差の符号 × x の符号）。
    0 は足しても変わらない。±ε は有限の値に吸われ、ε − ε = 0。∞ + 有限 = ∞・同じ符号の ∞ どうしはその ∞・−∞ + ∞ は未決定。"""
    N1, D1 = _ND(X); N2, D2 = _ND(Y); xp = _xp(N1); s1, s2 = X[0], Y[0]
    a, ea = _B._two_prod(N1, D2); b, eb = _B._two_prod(N2, D1)
    same = s1 == s2
    Ns = a + b
    d = _B._sum_c([a, -b, ea, -eb]); sd = xp.sign(d)
    sdi = sd.to(xp.int8) if xp.__name__ == 'torch' else sd.astype(np.int8)
    N = xp.where(same, Ns, _mag(xp, d)); s = xp.where(same, s1, s1 * sdi)
    R = _make(xp, s, N, D1 * D2)
    i1, i2 = _inf(X), _inf(Y)
    R = _sel(xp, i1 & i2 & ~same, _make(xp, s1, xp.zeros_like(N1), xp.zeros_like(D1)), R)      # −∞ + ∞ = 未決定
    R = _sel(xp, i1 & (i2 & same | ~i2), X, R)                                                  # ∞ + 有限・同じ ∞
    R = _sel(xp, i2 & ~i1, Y, R)
    R = _sel(xp, s2 == 0, X, R); R = _sel(xp, (s1 == 0) & ~_und(X), Y, R)                       # 0 は足しても変わらない
    und = _und(X) | _und(Y)
    return _sel(xp, und, _make(xp, s1 * 0, xp.zeros_like(N1), xp.zeros_like(D1)), R)


def re_sub(X, Y):
    return re_add(X, re_neg(Y))


def re_compare(X, Y):
    """x と y の大小 → x − y の符号（−1・0・1; 未決定も 0）。差は誤差なしの積で取るので、ほとんど等しくても正しい。"""
    return re_sub(X, Y)[0]
