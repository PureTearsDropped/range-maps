# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""射影化した 3 領域の形 — t = r + u/v（ユーザ案）。3 領域の形（range_maps.tri）の精度を保ったまま、演算に割り算を使わない。

  r ∈ {−1, 0, 1} は最も近い点、u/v はそこからの符号つきのずれ（tri の s）を比のまま持つ。v は 2 のべきで [½, 2¹⁶) に保つ
  （指数をずらすだけ; 小さくする向きは v が大きすぎるときだけにする — 非正規数の u を右にずらすと丸まるため）。
  二つの数の倍率は計算の前にまとめて決める（_joint: 積はどれも X の成分 × Y の成分なので合計だけが効く）。
  打ち消しの起きる所（反対の端どうしの積 = 同じ端どうしの比、真ん中の ⊕）は、展開して差を式の中で取り、積は Dekker の方法で誤差なしに分ける（掛け算と足し算だけ）。割り算が要るのは、最後に t や s として読み出すとき（t_of_tp・tri_of_tp）だけ。

      対（共通因子 1/v を払った形）  端の領域 (|u|, 2v − |u|)、真ん中 (v − u, v + u)（|u| ≤ v/2 なので桁落ちしない）
      領域の判定                   n = B/A を B ≥ 3A・A ≥ 3B の比較だけで
      積   tp_mul                  A = a₁a₂, B = b₁b₂ → 端は (−2A, A + B)・(2B, A + B)、真ん中は反対の端どうしなら (B − A, A + B)、
                                   それ以外は ⊕ = (u₁v₂ + u₂v₁, v₁v₂ + u₁u₂)
      和   tp_add                  A = a₁a₂, B = b₁a₂ + b₂a₁（a どうしを掛ける前に 2 のべきで縮める）→ 真ん中は ⊞ の分子分母、
                                   始まりの近く＋真ん中は引き算のない形（tri と同じ式に v₁v₂ を掛けたもの）
      逆数 tp_recip                (u, v, r) → (−u, v, −r)（0 は 0 のまま）、比 tp_div = 積 × 逆数、並列 tp_parallel = 逆数の双対
      べき tp_pow                  二乗と掛け算の繰り返し（2 進のべき乗）
  終わりは u を 0 にしない（届かない）、始まりは (0, v, −1) でちょうど届く。numpy と torch のどちらでも動く（2 のべきの割り直しには勾配を流さない）。
"""
import numpy as np
from ._backend import _xp, _const
from . import _backend as _B
from . import tri as _tri

def _f(xp, c, a, b):
    return xp.where(c, a, b)


def _tiny(xp, like):
    if xp.__name__ == 'torch':
        z = xp.zeros((), dtype=like.dtype, device=like.device); return xp.nextafter(z, xp.ones_like(z))
    return np.nextafter(like.dtype.type(0), like.dtype.type(1))


def _pow2(xp, x, e):
    """x · 2^(−e)（e は整数; 丸めなし）。"""
    if xp.__name__ == 'torch':                                                         # 倍率を半分ずつ 2 回（一度に作ると |e| が大きいときあふれる）
        e1 = e // 2
        return x * _const(xp.ldexp(xp.ones_like(x), -e1)) * _const(xp.ldexp(xp.ones_like(x), -(e - e1)))
    return np.ldexp(x, -e)


def _exp2(xp, x):
    """x の 2 進の指数（frexp）。0 は 0。"""
    if xp.__name__ == 'torch':
        return _const(xp.frexp(x)[1])
    return np.frexp(x)[1]


def _big(x):
    """v を 2 のべきで縮めるのは 2^_big を超えたときだけ（縮めると非正規数の u が丸まるため）。上限は型の指数の範囲の 1/8
    （float16 で 2²、float32 で 2¹⁶、float64 で 2¹²⁸; 対の積・⊞ の分子が型の範囲に収まるように）。"""
    return _B._finfo(x)[1] // 8


def _lazy(xp, e, big):
    """2 のべきの指数のずらし: 大きくする向き（e ≤ 0）は毎回（非正規数でも正確）、小さくする向きは e > big のときだけ。"""
    return _f(xp, e <= 0, e, _f(xp, e > big, e, xp.zeros_like(e)))


def _renorm(xp, u, v):
    """v を [½, 2^big) に（u も同じ 2 のべきで）。非正規数の u を右にずらして丸めないよう、縮めるのは v が大きすぎるときだけ。"""
    ev = _exp2(xp, v); e = _lazy(xp, ev, _big(v))
    if xp is np and not np.any(e > 0):                                                   # 近道（numpy）: 縮める要素がなければ調整は要らない
        return _pow2(xp, u, e), _pow2(xp, v, e)
    e = _cap(xp, e, xp.abs(u))
    force = ev - (_B._finfo(v)[1] - 4)                                                  # v が型の範囲の近くまで来たら、そこまではかならず縮める（あふれ防止; 二つの数の倍率は _joint で合わせる）
    e = _f(xp, force > e, force, e)
    return _pow2(xp, u, e), _pow2(xp, v, e)


def _cap(xp, e, small):
    """縮める向き（e > 0）は、small が非正規数に落ちない幅まで（すでに非正規数なら縮めない; 0 は気にしない）。
    縮めて非正規数に落とすと、その数の桁が少なくなり丸まる（レビュー指摘の続き）。"""
    tiny = _B._finfo(small)[2]; et = _exp2(xp, tiny * xp.ones_like(small)); es = _exp2(xp, small)
    room = _f(xp, small >= tiny, es - et, xp.zeros_like(es))
    return _f(xp, (e > 0) & (small != 0), xp.minimum(e, room), e)


def _lift_k(xp, a, b, u=None, r=None):
    """対 (a, b) の小さいほう（真ん中の領域では u そのものも）が非正規数なら、2 のべきで大きくする指数 k
    （大きいほうが型の指数の範囲の半分を超えない所まで）、それ以外は 0。真ん中では対 (v − u, v + u) がどちらも正規の大きさでも
    u が非正規数だと積 u·v でアンダーフローする（レビュー指摘: (δ, ½, 0) × 1 で δ が消えた）。"""
    p, maxexp, tiny = _B._finfo(a); m = xp.maximum(a, b); small = xp.minimum(a, b)
    if u is not None:
        au = xp.abs(u); small = _f(xp, (r == 0) & (u != 0), xp.minimum(small, au), small)
    k = (maxexp // 2 - 2) - _exp2(xp, m)
    return _f(xp, (small < tiny) & (k > 0), k, xp.zeros_like(k))


def _lift_P(P):
    """(u, v, r) の対の小さいほうが非正規数なら u・v を同じ 2 のべきで大きくする（値は同じ; 後の計算は全部この倍率でそろう）。
    最小の非正規数どうしの積が丸まって 0.2 が 0.67 になっていた（レビュー指摘）。"""
    u, v, r = P; xp = _xp(u); a, b = _pair(P); k = _lift_k(xp, a, b, u, r)
    return _pow2(xp, u, -k), _pow2(xp, v, -k), r


def _lift_small(xp, a, b):
    """対 (a, b) の小さいほうが非正規数なら、2 のべきで大きくして正規数に戻す（大きいほうが型の指数の範囲の半分を超えない所まで;
    大きいほうどうしを掛けてもあふれない）。対は共通の数を掛けても値が同じ。最小の非正規数どうしの積が丸まって 0.2 が 0.67 になっていた（レビュー指摘）。"""
    p, maxexp, tiny = _B._finfo(a); m = xp.maximum(a, b); small = xp.minimum(a, b)
    k = (maxexp // 2 - 2) - _exp2(xp, m); k = _f(xp, (small < tiny) & (k > 0), k, xp.zeros_like(k))
    return _pow2(xp, a, -k), _pow2(xp, b, -k)


def _dot2(xp, a, b, c, d):
    return _B._dot2(a, b, c, d)


def _close(xp, u, v, r):
    """終わりの領域で u を 0 にしない（届かない）、全部 0 の v を 1 に。"""
    ok = v > 0; v = _f(xp, ok, v, xp.ones_like(v)); u, v = _renorm(xp, u, v)
    u = _f(xp, (r == 1) & (u > -_tiny(xp, u)), -_tiny(xp, u) * xp.ones_like(u), u)
    return u, v, r


def tp_of_tri(T):
    s, r = T; xp = _xp(s); return s, xp.ones_like(s), r


def tri_of_tp(P):
    """(u, v, r) → (s, r)（割り算 1 回）。"""
    u, v, r = P; xp = _xp(u); s = u / v
    return _f(xp, (r == 1) & (s >= 0), -_tiny(xp, s) * xp.ones_like(s), s), r


def t_of_tp(P):
    return _tri.t_of_tri(tri_of_tp(P))


def tp_of_t(t):
    return tp_of_tri(_tri.tri_of_t(t))


def tp_of_n(n):
    """n → (u, v, r) を割り算なしで: 端は (−2, n + 1)・(2n, n + 1)、真ん中は (n − 1, n + 1)。∞ は終わりの一つ手前。"""
    xp = _xp(n); hi, lo = n >= 3, n <= 1 / 3; fin = n < float('inf'); nf = _f(xp, fin, n, xp.ones_like(n))
    one = xp.ones_like(n)
    u = _f(xp, hi, -2 * one, _f(xp, lo, 2 * _f(xp, lo, nf, 0 * one), nf - 1)); v = nf + 1     # 使わない側に大きな n を入れない（2n があふれて警告になる）
    u = _f(xp, fin, u, -one); v = _f(xp, fin, v, one / _tiny(xp, n) if False else one)
    r = _tri._region(xp, hi, lo)
    u, v, r = _close(xp, u, v, r)
    return _f(xp, fin, u, -_tiny(xp, u) * one), v, r


# ---------------------------------------------------------------- 入力の範囲の組み合わせで演算を分ける
# 入力の範囲は t の 4 つの区切り（= 領域 r と u の符号）:
#   0 = 始まり [−1, −½]（n ≤ ⅓）、1 = 真ん中の負 (−½, 0)、2 = 真ん中の正 [0, ½)、3 = 終わり [½, 1)（n ≥ 3）
# 組み合わせごとに、真ん中の結果に使う式と、出力が入りうる領域（ビット: 1 = 始まり、2 = 真ん中、4 = 終わり）が決まる。
# 出力の領域（_regions）: 候補が一つならそれ。二つ以上なら B ≥ 3A・A ≥ 3B を比べる — 丸めた A・B の差が丸めの上限より大きければ
# 比較は正しい。境目から丸め数単位以内（A を上に・3B を下に丸めると差が消える）だけ、判定式を 4 つの積の整数係数の和にして
# 誤差なしの積（Dekker）と誤差なしの足し重ね（Shewchuk）で符号をちょうど出す。領域はいつも数学的に正しい。
#                 2 つ目:  始まり  真ん中負  真ん中正  終わり
_MUL_OUT = ((1, 1, 3, 7),        # 1 つ目 = 始まり       積 n₁n₂
            (1, 3, 2, 6),        #          真ん中の負
            (3, 2, 6, 4),        #          真ん中の正
            (7, 6, 4, 4))        #          終わり
_ADD_OUT = ((3, 2, 6, 4),        # 1 つ目 = 始まり       和 n₁ + n₂
            (2, 2, 6, 4),
            (6, 6, 6, 4),
            (4, 4, 4, 4))
# 真ん中の結果の式。積: 0 = ⊕ (T₁v₂ + T₂v₁, v₁v₂ + T₁T₂)、1 = 反対の端どうし（差を展開して式の中で取る）。
_MUL_MID = ((0, 0, 0, 1),
            (0, 0, 0, 0),
            (0, 0, 0, 0),
            (1, 0, 0, 0))
# 和: 0 = ⊞ の分子分母、1 = 始まり＋真ん中（引き算のない形）。
_ADD_MID = ((0, 1, 1, 0),
            (1, 0, 0, 0),
            (1, 0, 0, 0),
            (0, 0, 0, 0))


# 対 (a, b) は (v, u) の一次式: 始まり (2v − u, u)・真ん中 (v − u, v + u)・終わり (−u, 2v + u)（u は符号つき）
_PAIR_FORM = {-1: ((2, -1), (0, 1)), 0: ((1, -1), (1, 1)), 1: ((0, -1), (2, 1))}


def _bil(p, q):
    """一次式 p（数 1）と q（数 2）の積 → 4 つの積 (v₁v₂, v₁u₂, u₁v₂, u₁u₂) の係数。"""
    return (p[0] * q[0], p[0] * q[1], p[1] * q[0], p[1] * q[1])


def _dec_rows(op):
    """(r₁, r₂) → 判定式 B − 3A と A − 3B の、4 つの積の整数係数（積 A = a₁a₂, B = b₁b₂・和 A = a₁a₂, B = b₁a₂ + a₁b₂）。"""
    rows = {}
    for r1, r2 in ((x, y) for x in (-1, 0, 1) for y in (-1, 0, 1)):
        (a1, b1), (a2, b2) = _PAIR_FORM[r1], _PAIR_FORM[r2]; A = _bil(a1, a2)
        B = _bil(b1, b2) if op == 'mul' else tuple(x + y for x, y in zip(_bil(b1, a2), _bil(a1, b2)))
        rows[r1, r2] = (tuple(b - 3 * a for a, b in zip(A, B)), tuple(a - 3 * b for a, b in zip(A, B)))
    return rows


def _csd(c):
    """整数 c → ±2^i の和（2 項以内; 係数の掛け算を 2 のべきのずらしだけで、丸めなしに）。"""
    out, i = [], 0
    while c:
        if c & 1:
            d = 2 - (c & 3); out.append((d, i)); c -= d
        c >>= 1; i += 1
    assert len(out) <= 2
    return out + [(0, 0)] * (2 - len(out))


_DEC = {op: _dec_rows(op) for op in ('mul', 'add')}


def _dec_digits(op, which, r1, r2):
    """判定式（which = 0: B − 3A, 1: A − 3B）の各係数の CSD の桁を、要素ごとに引く → [(符号, 指数) × 2] × 4。"""
    xp = _xp(r1); k = 3 * (r1.astype(np.int64) + 1) + (r2.astype(np.int64) + 1) if xp is np else 3 * (r1.long() + 1) + (r2.long() + 1)
    out = []
    for j in range(4):
        digs = [_csd(_DEC[op][a, b][which][j]) for a in (-1, 0, 1) for b in (-1, 0, 1)]
        per = []
        for t in range(2):
            sg = [d[t][0] for d in digs]; ex = [d[t][1] for d in digs]
            if xp is np: per.append((np.take(np.asarray(sg), k), np.take(np.asarray(ex), k)))
            else: per.append((xp.as_tensor(sg, device=k.device)[k], xp.as_tensor(ex, device=k.device)[k]))
        out.append(per)
    return out


def _exact_sign(X, Y, op, which):
    """判定式の符号をちょうど（−1, 0, 1）。判定式は 4 つの積 v₁v₂・v₁u₂・u₁v₂・u₁u₂ の整数係数の和。
    速い道: 積を誤差なしに分け（Dekker）、係数は 2 のべきのずらしで、16 項を誤差なしに足し重ねる（Shewchuk の grow-expansion）。
    ただし項が型の上限を超えると ∞ − ∞ = NaN で符号を誤り（float16 の長い積の鎖で起きた; 外部の独立測定の後に警告から見つけた）、
    積が非正規数の近くだと Dekker の誤差の項が丸まって「ちょうど」でなくなる。その要素だけ正確な分数で足し直す。"""
    (u1, v1, r1), (u2, v2, r2) = X, Y; xp = _xp(u1)
    terms = []; small = None
    fi = (xp.finfo if xp.__name__ == 'torch' else np.finfo)(u1.dtype); lim = float(fi.tiny) * 2.0 ** (fi.nmant + 3 if hasattr(fi, 'nmant') else int(-np.log2(float(fi.eps))) + 3)
    with np.errstate(all='ignore'):
        for (x, y), per in zip(((v1, v2), (v1, u2), (u1, v2), (u1, u2)), _dec_digits(op, which, r1, r2)):
            p, e = _B._two_prod(x, y)
            lowp = (xp.abs(p) < lim) & (p != 0)
            small = lowp if small is None else (small | lowp)
            for sg, ex in per:
                for h in (p, e):
                    terms.append(_pow2(xp, h, -ex) * sg)
        bad = small
        for q in terms:
            bad = bad | ~xp.isfinite(q)
        comp = []
        for q in terms:
            new = []
            for c in comp:
                q, h = _B._two_sum(q, c); new.append(h)
            comp = new + [q]
        sgn = 0 * terms[0]
        for c in comp:
            bad = bad | ~xp.isfinite(c)
            sgn = _f(xp, c != 0, xp.sign(c), sgn)
    if not bool(bad.any()):
        return sgn
    from fractions import Fraction as _Fr
    tonp = (lambda a: a.detach().cpu().numpy()) if xp.__name__ == 'torch' else np.asarray
    U1, V1, R1, U2, V2, R2, BAD = (tonp(a).reshape(-1) for a in (u1, v1, r1, u2, v2, r2, bad))
    fix = np.zeros(len(U1))
    for i in np.nonzero(BAD)[0]:
        c = _DEC[op][int(R1[i]), int(R2[i])][which]
        x1, y1, x2, y2 = _Fr(float(V1[i])), _Fr(float(U1[i])), _Fr(float(V2[i])), _Fr(float(U2[i]))
        d = c[0] * x1 * x2 + c[1] * x1 * y2 + c[2] * y1 * x2 + c[3] * y1 * y2
        fix[i] = (d > 0) - (d < 0)
    fix = fix.reshape(tuple(u1.shape))
    fix = xp.as_tensor(fix, dtype=u1.dtype, device=u1.device) if xp.__name__ == 'torch' else fix.astype(np.asarray(u1).dtype)
    return _f(xp, bad, fix, sgn)


def _regions(X, Y, A, B, op):
    """出力の領域 (hi = 終わり, lo = 始まり, 境目のそばがあったか)。丸めた A・B の差が丸めの上限（対・積・和・3 倍の丸めで 5u 以内; 余裕をみて 8 eps）
    より大きければ比較が正しい。境目のそばの要素だけ、表の候補（候補が一つならそれ）と正確な符号で決める。"""
    xp = _xp(A); As, Bs = A * 0.25, B * 0.25                                          # ¼ 倍して比べる（2 のべきなので丸めない; 3A が型の上限を超えないように）
    hi, lo = Bs >= 3 * As, As >= 3 * Bs
    tol = 8 * float(_eps(A)); tiny = 8 * _B._finfo(A)[2]
    amb_hi = xp.abs(Bs - 3 * As) <= tol * (Bs + 3 * As) + tiny
    amb_lo = xp.abs(As - 3 * Bs) <= tol * (As + 3 * Bs) + tiny
    amb = amb_hi | amb_lo
    if not bool(amb.any()):
        return hi, lo, False
    sub = lambda P: tuple(x[amb] for x in P)
    Xs, Ys = sub(X), sub(Y)
    cand = _lookup(_MUL_OUT if op == 'mul' else _ADD_OUT, _range4(Xs), _range4(Ys))
    canS, canM, canE = (cand & 1) != 0, (cand & 2) != 0, (cand & 4) != 0
    hs, ls = hi[amb], lo[amb]
    hs = _f(xp, amb_hi[amb] & canE & (canM | canS), _exact_sign(Xs, Ys, op, 0) >= 0, hs)
    ls = _f(xp, amb_lo[amb] & canS & (canM | canE), _exact_sign(Xs, Ys, op, 1) >= 0, ls)
    hi, lo = (hi.clone(), lo.clone()) if xp.__name__ == 'torch' else (hi.copy(), lo.copy())
    hi[amb] = (hs & canE) | (cand == 4); lo[amb] = (ls & canS) | (cand == 1)
    return hi, lo, True


def _eps(x):
    return np.finfo(np.dtype(str(x.dtype).replace('torch.', ''))).eps


def _range4(P):
    """(u, v, r) → 入力の範囲 0〜3（始まり・真ん中の負・真ん中の正・終わり）。"""
    u, v, r = P; xp = _xp(u); i8 = _tri._i8
    return 3 * i8(xp, r == 1) + i8(xp, r == 0) * (1 + i8(xp, u >= 0))


def _lookup(table, i, j):
    """4 × 4 の表を、二つの数の範囲（配列）で引く。"""
    xp = _xp(i); k = 4 * i + j; flat = [x for row in table for x in row]
    if xp.__name__ == 'torch':
        return xp.as_tensor(flat, dtype=xp.int8, device=i.device)[k.long()]
    return np.take(np.asarray(flat, dtype=np.int8), k)


def _pair(P):
    u, v, r = P; xp = _xp(u); au = xp.abs(u)
    a = _f(xp, r == 1, au, _f(xp, r == -1, 2 * v - au, v - u)); b = _f(xp, r == 1, 2 * v - au, _f(xp, r == -1, au, v + u))
    return a, b


def _tnum(P):
    """t = (u + r·v)/v の分子（端の領域でも |u| ≤ v/2 なので桁落ちしない）。⊕・⊞ の式には t を渡す（ずれ u/v ではない）。"""
    u, v, r = P; xp = _xp(u)
    return u + (r.to(u.dtype) if xp.__name__ == 'torch' else r.astype(u.dtype)) * v


def _is_zero(P):
    return (P[2] == -1) & (P[0] == 0)


def _from_AB(xp, A, B, um, vm, hilo=None):
    """n = B/A → (u, v, r)。領域は hilo（_regions）、なければ比較。真ん中は渡された (um, vm)。
    境目のすぐそばで丸めが |u| を v/2 の少し外に出したら v/2 に（値は境目 t = ±½ の数単位以内）。"""
    em = _exp2(xp, xp.maximum(A, B)); e = _lazy(xp, em, _big(A))
    if not (xp is np and not np.any(e > 0)):                                             # 近道（numpy）: 縮める要素がなければ調整は要らない
        e = _cap(xp, e, xp.minimum(A, B))
        force = em - (_B._finfo(A)[1] - 4); e = _f(xp, force > e, force, e)              # 型の範囲の近くまで来たらそこまでは縮める
    A, B = _pow2(xp, A, e), _pow2(xp, B, e)                                              # 小さすぎれば大きくする（丸めなし）
    if hilo is None: hi, lo, near = B >= 3 * A, A >= 3 * B, False
    else: hi, lo, near = hilo
    tot = A + B
    if near:                                                                             # 境目のそばがあったときだけ |u| ≤ v/2 に収める
        half = tot / 2; hm = vm / 2                                                   # はみ出したときだけ置き換える（minimum だと等しいとき勾配が半分ずつに分かれる）
        cl = lambda x, h: _f(xp, x > h, h, x)
        u = _f(xp, hi, -cl(2 * A, half), _f(xp, lo, cl(2 * B, half), _f(xp, um > hm, hm, _f(xp, um < -hm, -hm, um))))
    else:
        u = _f(xp, hi, -2 * A, _f(xp, lo, 2 * B, um))
    v = _f(xp, hi | lo, tot, vm)
    return _close(xp, u, v, _tri._region(xp, hi, lo))


def _prep(P):
    """計算の前に: v を割り直す（小さすぎれば大きく・型の範囲の近くなら縮める）。"""
    u, v, r = P; xp = _xp(u)
    if xp is np and not np.any((v >= 2.0 ** _big(v)) | (v < 0.5)):                     # 近道（numpy）
        return P
    u, v = _renorm(xp, u, v); return u, v, r


def _small(P):
    """その数の成分（対の a・b と、真ん中では u）のうち 0 でない最小のもの。"""
    u, v, r = P; xp = _xp(u); a, b = _pair(P); big = xp.ones_like(a) * 2 * v
    m = xp.minimum(_f(xp, a > 0, a, big), _f(xp, b > 0, b, big))
    return _f(xp, (r == 0) & (u != 0), xp.minimum(m, xp.abs(u)), m)


def _joint(X, Y):
    """二つの数の倍率をまとめて決める。積・和で作る積はどれも「X の成分 × Y の成分」なので、効くのは倍率の合計 k₁ + k₂ だけ。
    合計は、小さい成分どうしの積が非正規数に落ちない所まで上げる（ただし v₁v₂ が 2^(maxexp − 3) を超えない所まで: 対の a + b = 2v・|u| ≤ v/2 から
    積の A + B ≤ 4v₁v₂、和の分子・分母 ≤ 6.75v₁v₂ なので、これでどの式もあふれない）、
    超えていれば下げる。上げるのは v の小さいほうの数に、下げるのは小さい成分が非正規数に落ちない幅の大きい数から先に。
    同じ値を違う倍率で表した数を掛けても結果が変わらないように（レビュー指摘: 単位元 (0, ½, 0) を掛けると δ/2⁶¹ が消えた）。"""
    (u1, v1, r1), (u2, v2, r2) = X, Y; xp = _xp(u1); p, maxexp, tiny = _B._finfo(u1)
    s1, s2 = _small(X), _small(Y)
    if xp is np:                                                                         # 近道（numpy）: 合計の倍率が 0 になる範囲（境目は型から; 型で表せる数で比べる）
        et0 = int(np.frexp(np.float64(tiny))[1]); vhi = 2.0 ** ((maxexp - 3) // 2); slo = 2.0 ** ((et0 + p) // 2 + 1)
        if np.all((v1 < vhi) & (v2 < vhi) & (s1 >= slo) & (s2 >= slo)):
            return X, Y
    et = _exp2(xp, tiny * xp.ones_like(u1)); ev1, ev2 = _exp2(xp, v1), _exp2(xp, v2); es1, es2 = _exp2(xp, s1), _exp2(xp, s2)
    room = (maxexp - 3) - (ev1 + ev2); need = (et + p) - (es1 + es2)                  # v₁v₂ ≤ 2^(maxexp−3) ならどの式もあふれない（A+B ≤ 4v₁v₂・和の分母 ≤ 6.75v₁v₂）
    K = _f(xp, room < 0, room, xp.minimum(room, xp.maximum(need, xp.zeros_like(need))))
    up1 = ev1 <= ev2
    r1d, r2d = xp.maximum(es1 - et, xp.zeros_like(es1)), xp.maximum(es2 - et, xp.zeros_like(es2))   # 下げても非正規数に落ちない幅
    first1 = r1d >= r2d                                                                  # 縮めるのは非正規数に落ちない幅の大きいほうから先に
    d1 = _f(xp, first1, -xp.minimum(-K, r1d), K + xp.minimum(-K, r2d)); d2 = K - d1
    k1 = _f(xp, K >= 0, _f(xp, up1, K, xp.zeros_like(K)), d1); k2 = _f(xp, K >= 0, _f(xp, up1, xp.zeros_like(K), K), d2)
    return (_pow2(xp, u1, -k1), _pow2(xp, v1, -k1), r1), (_pow2(xp, u2, -k2), _pow2(xp, v2, -k2), r2)


def tp_mul(X, Y):
    X, Y = _joint(_prep(X), _prep(Y))
    xp = _xp(X[0]); (a1, b1), (a2, b2) = _pair(X), _pair(Y); A, B = a1 * a2, b1 * b2
    (u1, v1, r1), (u2, v2, r2) = X, Y; i1, i2 = _range4(X), _range4(Y); T1, T2 = _tnum(X), _tnum(Y)
    opp = _lookup(_MUL_MID, i1, i2) == 1
    # 反対の端どうし: B − A = 2(v_終わり·e_始まり − v_始まり·e_終わり)（展開して打ち消しを式の中で済ませ、積は誤差なしに分ける）
    e1, e2 = xp.abs(u1), xp.abs(u2); x_end = r1 == 1
    ve, ee, vs, es = _f(xp, x_end, v1, v2), _f(xp, x_end, e1, e2), _f(xp, x_end, v2, v1), _f(xp, x_end, e2, e1)
    d_opp = 2 * _dot2(xp, ve, es, -vs, ee)
    um = _f(xp, opp, d_opp, _dot2(xp, T1, v2, T2, v1)); vm = _f(xp, opp, A + B, v1 * v2 + T1 * T2)
    u, v, r = _from_AB(xp, A, B, um, vm, _regions(X, Y, A, B, 'mul')); z = _is_zero(X) | _is_zero(Y)
    return _f(xp, z, xp.zeros_like(u), u), _f(xp, z, xp.ones_like(v), v), _f(xp, z, -xp.ones_like(r), r)


def tp_add(X, Y):
    X, Y = _joint(_prep(X), _prep(Y))
    xp = _xp(X[0]); (a1, b1), (a2, b2) = _pair(X), _pair(Y); (u1, v1, r1), (u2, v2, r2) = X, Y
    em = _exp2(xp, xp.maximum(a1, a2)); e = _lazy(xp, em, _big(a1))
    if not (xp is np and not np.any(e > 0)):
        e = _cap(xp, e, xp.minimum(a1, a2)); force = em - (_B._finfo(a1)[1] - 4); e = _f(xp, force > e, force, e)
    a1s, a2s = _pow2(xp, a1, e), _pow2(xp, a2, e)   # a が小さすぎれば大きくしてから掛ける（丸めなし）
    A, B = a1 * a2s, b1 * a2s + b2 * a1s                                            # (a₁a₂, b₁a₂ + b₂a₁) を同じ 2^(−e) で
    # 真ん中の結果: どちらも真ん中なら ⊞ の分子分母, 始まりの近く＋真ん中は引き算のない形（tri._add_mid に v₁v₂ を掛けたもの）
    T1, T2 = _tnum(X), _tnum(Y)
    # 真ん中どうし: ⊞ の分子 v₁v₂ + T₁v₂ + T₂v₁ − 3T₁T₂ は結果が基準に近いと打ち消す → 積を誤差なしに分け、補正つきで足す（3 = 1 + 2 でちょうど）
    P = [_B._two_prod(v1, v2), _B._two_prod(T1, v2), _B._two_prod(T2, v1), _B._two_prod(T1, T2)]
    num_b = _B._sum_c([P[0][0], P[1][0], P[2][0], -P[3][0], -2 * P[3][0], P[0][1], P[1][1], P[2][1], -P[3][1], -2 * P[3][1]])
    den_b = 3 * v1 * v2 - T1 * v2 - T2 * v1 - T1 * T2                                    # 3v₁v₂ が勝つので打ち消さない
    sw = (r2 == -1) & (r1 == 0); us, vs_, um_, vm_ = _f(xp, sw, u2, u1), _f(xp, sw, v2, v1), _f(xp, sw, u1, u2), _f(xp, sw, v1, v2)
    q1 = 2 * vs_ - us                                                                  # a₁·v₁
    # 始まりの近く＋真ん中: 分子 u_s(v_m − u_m) + 2q₁u_m を展開して u_s·v_m + 4u_m·v_s − 3u_m·u_s（積を誤差なしに分け、3 = 1 + 2 で補正つきで足す）
    p1, p2, p3 = _B._two_prod(us, vm_), _B._two_prod(um_, vs_), _B._two_prod(um_, us)
    num_m = _B._sum_c([p1[0], 4 * p2[0], -p3[0], -2 * p3[0], p1[1], 4 * p2[1], -p3[1], -2 * p3[1]])
    den_m = us * (vm_ - um_) + (vm_ + um_) * q1 + q1 * (vm_ - um_)
    i1, i2 = _range4(X), _range4(Y); mixed = _lookup(_ADD_MID, i1, i2) == 1
    return _from_AB(xp, A, B, _f(xp, mixed, num_m, num_b), _f(xp, mixed, den_m, den_b), _regions(X, Y, A, B, 'add'))


def _lin_tp(xp, P):
    """(u, v, r) → w と、対 a・b の (v, w) の係数（a = a_v·v + a_w·w, b = b_v·v + b_w·w; w は真ん中なら u, 端なら |u|; 係数は 0・±1・2）。
         始まり (2v − w, w)・真ん中 (v − u, v + u)・終わり (w, 2v − w)"""
    u, v, r = P; w = _f(xp, r == 0, u, xp.abs(u)); one = xp.ones_like(u); z = xp.zeros_like(u)
    av = _f(xp, r == -1, 2 * one, _f(xp, r == 0, one, z)); aw = _f(xp, r == 1, one, -one)
    bv = _f(xp, r == 1, 2 * one, _f(xp, r == 0, one, z)); bw = _f(xp, r == -1, one, _f(xp, r == 0, one, -one))
    return w, av, aw, bv, bw


def tp_diff(X, Y):
    """n₁ − n₂ → (符号 −1・0・1, |n₁ − n₂| の射影の 3 領域の形)。対の成分は (v, w) の一次式なので、D = b₁a₂ − b₂a₁ と A = a₁a₂ は
    4 つの積 v₁v₂・v₁w₂・w₁v₂・w₁w₂ の整数係数の和（回路 tri64 と同じ形）: 各積を誤差なしに分け（Dekker）、係数は 2 のべきなので丸めず、補正つきで足す。
    倍率は積と同じく二つの数をまとめて決める（_joint: 小さい成分どうしの積がアンダーフローしない）。結果の領域も |D| と 3A を同じ項で比べ、
    真ん中は (|D| − A, |D| + A) を同じ項で。割り算なし（tri_diff の射影版）。"""
    X, Y = _joint(_prep(X), _prep(Y))
    xp = _xp(X[0]); w1, av1, aw1, bv1, bw1 = _lin_tp(xp, X); w2, av2, aw2, bv2, bw2 = _lin_tp(xp, Y); v1, v2 = X[1], Y[1]
    prods = [_B._two_prod(v1, v2), _B._two_prod(v1, w2), _B._two_prod(w1, v2), _B._two_prod(w1, w2)]
    def terms(p, q):                                                                  # (p_v v₁ + p_w w₁)(q_v v₂ + q_w w₂) の項
        (pv, pw), (qv, qw) = p, q; cs = [pv * qv, pv * qw, pw * qv, pw * qw]
        return [c * h for c, (h, e) in zip(cs, prods)] + [c * e for c, (h, e) in zip(cs, prods)]
    Dt = terms((bv1, bw1), (av2, aw2)) + [-x for x in terms((av1, aw1), (bv2, bw2))]
    At = terms((av1, aw1), (av2, aw2))
    D = _B._sum_c(Dt); A = _B._sum_c(At); sg = xp.sign(D); Dabs = [sg * x for x in Dt]
    hi = _B._sum_c(Dabs + [-3 * x for x in At]) >= 0
    lo = _B._sum_c(At + [-3 * x for x in Dabs]) >= 0
    B = xp.abs(D); um = _B._sum_c(Dabs + [-x for x in At]); vm = B + A
    u, v, r = _from_AB(xp, A, B, um, vm, (hi & ~lo, lo, True))
    sgn = sg.to(xp.int8) if xp.__name__ == 'torch' else sg.astype(np.int8)
    return sgn, (u, v, r)


def tp_recip(P):
    u, v, r = P; xp = _xp(u); z = _is_zero(P)
    return _f(xp, z, u, -u), v, _f(xp, z, r, -r)


def tp_div(X, Y):
    return tp_mul(X, tp_recip(Y))


def tp_parallel(X, Y):
    xp = _xp(X[0]); u, v, r = tp_recip(tp_add(tp_recip(X), tp_recip(Y))); z = _is_zero(X) | _is_zero(Y)
    return _f(xp, z, xp.zeros_like(u), u), _f(xp, z, xp.ones_like(v), v), _f(xp, z, -xp.ones_like(r), r)


def tp_pow(P, k):
    """n^k（k は正の整数）: 二乗と掛け算の繰り返し。"""
    if int(k) != k or k < 1:
        raise ValueError('k は正の整数')
    k = int(k); out, base = None, P
    while k:
        if k & 1: out = base if out is None else tp_mul(out, base)
        k >>= 1
        if k: base = tp_mul(base, base)
    return out
