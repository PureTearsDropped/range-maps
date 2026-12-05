# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""射影座標 — 多元数 z を比 z = w/s（w は多元数, s ≥ 0 は実数）で持ち、内部の計算を有界のまま続ける。

  三つの表し方:   z（元の値） ─ proj ─▶ P = (w, s)（内部の計算・情報の保持） ─ lift_of_proj ─▶ (a, h)（滑らかな読み取り・学習）

  (w, s) と (λw, λs)（λ > 0）は同じ数。演算のたびに 2 段で割り直す: 最大成分で割り（値は変わらない・あふれない）、
  次に M = √(|w|² + s²) で割る（|w|² + s² = 1）。すると Lift への変換は割り算なしの (a, h) = (2ws, |w|² − s²)。

      演算        射影座標の上で
      z₁ + z₂     (w₁s₂ + w₂s₁, s₁s₂)
      z₁ z₂       (w₁w₂, s₁s₂)        w₁w₂ はケイリー＝ディクソンの積（順番・括り方・零因子はそのまま; 分母が実数なので干渉しない）
      −z, z̄       (−w, s), (w̄, s)
      0, 1, ∞     (0, 1), (1, 1), (w, 0)

  割り直しの最大成分は切り替わる所で微分できないが、読み取り（Lift, w/s）は (w, s) の 0 次同次関数なので、
  λ が変わる方向の微分は掛かる相手が 0（オイラーの関係）。入力から出力までの関数は滑らかなままで、autograd の勾配も正しい。

  (0, 0) は値が決まらない（∞ × 0・∞ − ∞ で、近づき方の情報が丸めで消えた後）。0 = (0, 1)（始まり）と約束する。
  指数つきでは w も s もちょうど 0 には落ちない（遠さが E に残る）ので、∞ × 0 も計算で出る（10⁶⁰⁰ × 10⁻⁶⁰⁰ = 1）。

  浮動小数点の範囲の外（float64 で |z| ≳ 10³⁰⁸）まで大きさを保つなら指数つき: z = (w/s)·2^E（E は整数）。
  w か s が小さくなったら 2 のべき（frexp/ldexp, 丸めなし）で E へ移す。大きさの読み取り log|z| = log|w| − log s + E·log 2 は
  どこまでも正確。Lift で読む値はそこまで行くと極（±1）に張り付いている（指数が効くのは大きさそのものや unlift が要るとき）。
numpy と torch のどちらでも動く。
"""
import math
from ._backend import _xp, _where, _cat, _norm, _safe_div
from .hyper import cd_prod, cd_conj

SHIFT = 64                                                             # 指数つきで E へ移す単位（2^64）


def _amax(xp, a):
    m = xp.abs(a)
    return (m.amax(-1, keepdim=True) if xp.__name__ == 'torch' else m.max(-1, keepdims=True))


def _dot(xp, u, v):
    return (u * v).sum(-1, keepdim=True) if xp.__name__ == 'torch' else (u * v).sum(-1, keepdims=True)


def _split(P):
    return P[..., :-1], P[..., -1:]


def normalize(P):
    """最大成分で割ってから √(|w|² + s²) で割る（|w|² + s² = 1）。表す数は変わらない。
    (0, 0)（∞ × 0・∞ − ∞ など, 丸めで端に落ちた後だけ起きる）は 0 = (0, 1) と約束する。"""
    xp = _xp(P)
    m = _amax(xp, P); P = _safe_div(xp, P, m)
    P = _safe_div(xp, P, xp.sqrt(_dot(xp, P, P)))
    zero = _cat(xp, [xp.zeros_like(P[..., :-1]), xp.ones_like(P[..., -1:])])
    return _where(xp, m == 0, zero, P)


def proj(z):
    """z → (z, 1) を割り直したもの。"""
    xp = _xp(z); return normalize(_cat(xp, [z, xp.ones_like(z[..., :1])]))


def unproj(P):
    """(w, s) → z = w/s（s = 0 は ∞ で、a/0 = 0 の規約で 0 と読む）。"""
    xp = _xp(P); w, s = _split(P); return _safe_div(xp, w, s)


def lift_of_proj(P):
    """(w, s) → (a, h) = (2ws, |w|² − s²)（割り直した後なので割り算なし）。"""
    xp = _xp(P); w, s = _split(normalize(P))
    return _cat(xp, [2 * w * s, _dot(xp, w, w) - s * s])


def proj_of_lift(L):
    """(a, h) → (w, s)。南側 (h ≤ 0) は (a, 1 − h)、北側は (向き·(1 + h), |a|)（桁落ちしない書き方を場所で選ぶ）。"""
    xp = _xp(L); a, h = L[..., :-1], L[..., -1:]
    m = _amax(xp, a); an = _safe_div(xp, a, m); nn = _norm(xp, an)[..., None]
    north = h > 0
    w = _where(xp, north, _safe_div(xp, an, nn) * (1 + h), a)
    s = _where(xp, north, m * nn, 1 - h)
    pole = north & (m == 0)                                                     # ちょうど北極（∞, 向きなし）は実軸の向きの ∞
    w = _where(xp, pole, _cat(xp, [xp.ones_like(w[..., :1]), xp.zeros_like(w[..., 1:])]), w)
    return normalize(_cat(xp, [w, s]))


def logsize(P):
    """log|z| = log|w| − log s（s = 0 で +∞、w = 0 で −∞）。"""
    xp = _xp(P); w, s = _split(P); return xp.log(_norm(xp, w)) - xp.log(s[..., 0])


def add(P1, P2):
    """(w₁s₂ + w₂s₁, s₁s₂)。両方が ∞（s = 0）なら (w₁ + w₂, 0)（同じ向きの ∞ + ∞ は ∞; ちょうど逆向きだけ (0, 0)）。"""
    xp = _xp(P1); (w1, s1), (w2, s2) = _split(P1), _split(P2)
    m = xp.maximum(s1, s2); r1, r2 = _safe_div(xp, s1, m), _safe_div(xp, s2, m)   # 大きい s で先に割る（両方巨大なとき s₁s₂ がアンダーフローしない）
    both = m == 0
    return normalize(_cat(xp, [_where(xp, both, w1 + w2, w1 * r2 + w2 * r1), s1 * r2]))


def mul(P1, P2, gammas=None):
    xp = _xp(P1); (w1, s1), (w2, s2) = _split(P1), _split(P2)
    return normalize(_cat(xp, [cd_prod(w1, w2, gammas), s1 * s2]))


def neg(P):
    xp = _xp(P); return _cat(xp, [-P[..., :-1], P[..., -1:]])


def conj(P):
    xp = _xp(P); return _cat(xp, [cd_conj(P[..., :-1]), P[..., -1:]])


def inv(P):
    """z⁺ = z̄/|z|² を射影座標で (w̄ s, |w|²)（割り算なし）。0（w = 0）は擬似逆で 0 = (0, 1)、∞（s = 0）の逆数は 0。"""
    xp = _xp(P); w, s = _split(P)
    m = _amax(xp, w); wn = _safe_div(xp, w, m)                               # |w|² のアンダーフローを避ける: (w̄/m · s, |w/m|² · m)
    return normalize(_cat(xp, [cd_conj(wn) * s, _dot(xp, wn, wn) * m]))


def div(P1, P2, gammas=None, side='right'):
    """z₁ z₂⁺（'right'）か z₂⁺ z₁（'left'）。0 で割ると 0。"""
    return mul(P1, inv(P2), gammas) if side == 'right' else mul(inv(P2), P1, gammas)


# ---------------------------------------------------------------- 指数つき: z = (w/s)·2^E
def _pow2(xp, e, like):
    return xp.ldexp(xp.ones_like(like), e) if xp.__name__ == 'torch' else __import__('numpy').ldexp(xp.ones_like(like), e)


def rebalance(P, E):
    """w か s が 2^−SHIFT より小さければ 2^SHIFT 倍して E を動かす（丸めなし）。値 (w/s)·2^E は変わらない。"""
    xp = _xp(P); w, s = _split(P); wm = _amax(xp, w)
    small_s = (s < 2.0 ** -SHIFT) & (s > 0); small_w = (wm < 2.0 ** -SHIFT) & (wm > 0)
    k = SHIFT * (small_s.astype(int) if xp.__name__ != 'torch' else small_s.long())[..., 0] \
        - SHIFT * (small_w.astype(int) if xp.__name__ != 'torch' else small_w.long())[..., 0]
    f = _pow2(xp, k[..., None], s)                                        # small_s: s を 2^SHIFT 倍し E を +SHIFT（z = w/(s 2^S)·2^{E+S}）
    s = _where(xp, small_s, s * f, s); w = _where(xp, small_w, w / f, w)
    return normalize(_cat(xp, [w, s])), E + k


def proj_e(z):
    xp = _xp(z); P = proj(z); E = (xp.zeros(z.shape[:-1], dtype=xp.int64) if xp.__name__ == 'torch' else xp.zeros(z.shape[:-1], dtype=int))
    return rebalance(P, E)


def logsize_e(P, E):
    return logsize(P) + E * math.log(2.0)


def mul_e(P1, E1, P2, E2, gammas=None):
    xp = _xp(P1); (w1, s1), (w2, s2) = _split(P1), _split(P2)
    P = _cat(xp, [cd_prod(w1, w2, gammas), s1 * s2])
    return rebalance(normalize(P), E1 + E2)


def add_e(P1, E1, P2, E2):
    """指数をそろえてから足す（差が大きすぎる側は浮動小数点の中で 0 に落ちる = 正しい丸め）。"""
    xp = _xp(P1); E = xp.maximum(E1, E2)
    (w1, s1), (w2, s2) = _split(P1), _split(P2)
    d1, d2 = (E1 - E)[..., None], (E2 - E)[..., None]                     # ≤ 0
    w1 = w1 * _pow2(xp, d1, s1); w2 = w2 * _pow2(xp, d2, s2)
    P = _cat(xp, [w1 * s2 + w2 * s1, s1 * s2])
    return rebalance(normalize(P), E)


def lift_of_proj_e(P, E):
    """指数つきの Lift の読み取り（E が大きいと極に張り付く）。E を w か s へ戻してから読む。"""
    xp = _xp(P); w, s = _split(P)
    f = _pow2(xp, xp.abs(E)[..., None], s); pos = (E > 0)[..., None]
    w2 = _where(xp, pos, w, w / f); s2 = _where(xp, pos, s / f, s)        # E > 0: z が大きい → s を小さく
    return lift_of_proj(_cat(xp, [w2, s2]))


# ---------------------------------------------------------------- 丸めを範囲として持つ印（指数なしの形で ∞ × 0・∞ − ∞ を決める）
# 0 が出てくる道は限られている: 0 の入力・0 との積・ちょうどの打ち消し・零因子 → 本当の 0。丸めで落ちた → 本当は有限。∞ は丸めでしか出ない。
# 丸めた値は 1 点でなく範囲（境界の値と向きを持つ）:
#   ROUNDED_ZERO  0 より大きく境界（その型の最小の正規数）以下, 向きは分かる     w = 向き·tiny, s = 1
#   ROUNDED_INF   境界（≈ 1/tiny）以上, 向きは分かる                          w = 向き,      s = tiny
#   UNKNOWN_NONZERO  ε〜∞: 0 ではないが大きさ不明（丸めの 0 × 丸めの ∞, ほぼ逆向きの ∞ + ∞）. 代表値は基準 = 大きさ 1, 向きは分かれば持つ
#   UNKNOWN          0〜∞: 0 かもしれず向きも不明（ちょうど逆向きの ∞ + ∞）. 代表値は大きさ 1・実軸の向き（arg 0 = 0 と同じ約束）
# 範囲どうしの計算で答えが決まる: 本当の 0 × 丸めの ∞ = ちょうど 0、丸めの ∞ + 丸めの ∞ は向きが 90° 以内なら ∞（|z₁ + z₂| ≥ 境界）。
# rng（numpy の Generator か torch の Generator）を渡すと、不明の値を代表値の代わりに乱数で引く（学習中の揺らぎ; 代表値はその平均 t = 0）:
#   大きさ: t = (|z|² − 1)/(|z|² + 1) を (−1, 1) で一様に（ε〜∞）/ [−1, 1) で一様に（0〜∞）。射影座標で (u√(1 + t), √(1 − t))（割り算なし）
#   向き: 分かっていればその向き、0〜∞ では球の上で一様に。乱数で埋めた値には入力からの勾配は流れない（もともと決まらない）
#   CONVENTION_ZERO  約束の 0: 本当の 0 で割った（有限値 ÷ 0, 0 ÷ 0 = 0 は a/0 = 0 の約束）。値は 0 として計算し、印は後へ引き継ぐ
#                    （計算の結果として本当に 0 になった = 0 ÷ 非零・零因子・打ち消し とは区別する）
NORMAL, ROUNDED_ZERO, ROUNDED_INF, UNKNOWN_NONZERO, UNKNOWN, CONVENTION_ZERO = 0, 1, 2, 3, 4, 5
NAMES = {NORMAL: '普通', ROUNDED_ZERO: '丸めで 0（境界以下）', ROUNDED_INF: '丸めで ∞（境界以上）', UNKNOWN_NONZERO: 'ε〜∞（大きさ不明）',
         UNKNOWN: '0〜∞（大きさ・向き不明）', CONVENTION_ZERO: '約束の 0（0 で割った）'}
_TINY_PROD = 2.0 ** -120                                                # これより小さい積の大きさで 0 になったら丸め（零因子ではない）


def _tiny(xp, x):
    import numpy as np
    return float(xp.finfo(x.dtype).tiny) if xp.__name__ == 'torch' else float(np.finfo(x.dtype).tiny)


def _dir(xp, w):
    """単位の向き（最大成分で割ってから測る; 0 は 0）。"""
    m = _amax(xp, w); wn = _safe_div(xp, w, m); return _safe_div(xp, wn, _norm(xp, wn)[..., None])


def _e0(xp, w):
    return _cat(xp, [xp.ones_like(w[..., :1]), xp.zeros_like(w[..., 1:])])


def _pack(xp, w, s):
    return normalize(_cat(xp, [w, s]))


def _K(xp, k, v):
    return xp.full_like(k, v)


def _uniform(xp, like, shape, rng):
    if xp.__name__ == 'torch':
        return xp.rand(shape, generator=rng, dtype=like.dtype, device=like.device)
    return rng.random(shape).astype(like.dtype)


def _normal(xp, like, shape, rng):
    if xp.__name__ == 'torch':
        return xp.randn(shape, generator=rng, dtype=like.dtype, device=like.device)
    return rng.standard_normal(shape).astype(like.dtype)


def _random_size(xp, u, rng, lo):
    """向き u（単位）と、t ∈ (lo, 1) 一様の大きさ → 射影座標 (u√(1 + t), √(1 − t))。"""
    t = lo + (1 - lo) * _uniform(xp, u, u.shape[:-1] + (1,), rng)
    return normalize(_cat(xp, [u * xp.sqrt(1 + t), xp.sqrt(1 - t)]))


def _random_dir(xp, w, rng):
    return _dir(xp, _normal(xp, w, w.shape, rng))


def _state(xp, P, k):
    w, s = _split(P)
    zero = ((_amax(xp, w) == 0)[..., 0]) & ((k == NORMAL) | (k == CONVENTION_ZERO))   # 0 として計算する値（本当の 0 と約束の 0）
    inf = (k == ROUNDED_INF) | ((s == 0)[..., 0])                        # s = 0（ちょうど ∞ の入力）も丸めの ∞
    return w, s, zero, inf, k == ROUNDED_ZERO, (k == UNKNOWN_NONZERO) | (k == UNKNOWN), k == UNKNOWN


def mul_k(P1, k1, P2, k2, gammas=None, rng=None):
    """印つきの積。返り値 (P, k)。rng を渡すと不明の値を乱数で引く。"""
    xp = _xp(P1); tiny = _tiny(xp, P1)
    w1, s1, z1, i1, r1, u1, uu1 = _state(xp, P1, k1); w2, s2, z2, i2, r2, u2, uu2 = _state(xp, P2, k2)
    w = cd_prod(w1, w2, gammas); s = s1 * s2
    ud = _dir(xp, cd_prod(_dir(xp, w1), _dir(xp, w2), gammas))           # 積の向き（丸めの前の向き）
    one = _pack(xp, ud, xp.ones_like(s))                                  # 代表値: その向きの大きさ 1
    base = _pack(xp, w, s)
    under = ((_amax(xp, w) == 0)[..., 0]) & ~z1 & ~z2 & (((_amax(xp, w1) * _amax(xp, w2))[..., 0]) < _TINY_PROD)
    over = ((s == 0)[..., 0]) & ~i1 & ~i2
    k = _K(xp, k1, NORMAL)
    k = xp.where(r1 | r2 | under, _K(xp, k, ROUNDED_ZERO), k)
    k = xp.where(i1 | i2 | over, _K(xp, k, ROUNDED_INF), k)
    k = xp.where((r1 & i2) | (i1 & r2), _K(xp, k, UNKNOWN_NONZERO), k)
    k = xp.where(u1 | u2, xp.where(uu1 | uu2, _K(xp, k, UNKNOWN), _K(xp, k, UNKNOWN_NONZERO)), k)
    k = xp.where(z1 | z2, _K(xp, k, NORMAL), k)                          # 本当の 0 × 何でも = ちょうど 0
    k = xp.where((k1 == CONVENTION_ZERO) | (k2 == CONVENTION_ZERO), _K(xp, k, CONVENTION_ZERO), k)   # 約束の 0 は引き継ぐ
    P = base
    P = _where(xp, ((k == ROUNDED_ZERO) & under)[..., None], _pack(xp, ud * tiny, xp.ones_like(s)), P)
    P = _where(xp, ((k == ROUNDED_INF) & ((s == 0)[..., 0]))[..., None], _pack(xp, ud, xp.full_like(s, tiny)), P)
    if rng is None:
        one_u, one_x = one, _pack(xp, _e0(xp, w), xp.ones_like(s))
    else:
        one_u, one_x = _random_size(xp, ud, rng, -1.0), _random_size(xp, _random_dir(xp, w, rng), rng, -1.0)
    P = _where(xp, (k == UNKNOWN_NONZERO)[..., None], one_u, P)
    P = _where(xp, (k == UNKNOWN)[..., None], one_x, P)
    P = _where(xp, (z1 | z2)[..., None], _cat(xp, [xp.zeros_like(w), xp.ones_like(s)]), P)
    return P, k


def inv_k(P, k):
    """印つきの逆数: 本当の 0 → 0（印は約束の 0）、丸めの 0 → 丸めの ∞、丸めの ∞ → 丸めの 0（向きは共役）、不明は不明のまま。"""
    xp = _xp(P); tiny = _tiny(xp, P); w, s = _split(P)
    I = inv(P); d = _dir(xp, cd_conj(w))
    k2 = xp.where(k == ROUNDED_ZERO, _K(xp, k, ROUNDED_INF), xp.where(k == ROUNDED_INF, _K(xp, k, ROUNDED_ZERO), k))
    k2 = xp.where(((_amax(xp, w) == 0)[..., 0]) & ((k == NORMAL) | (k == CONVENTION_ZERO)), _K(xp, k, CONVENTION_ZERO), k2)   # 0 で割った
    k2 = xp.where(((s == 0)[..., 0]) & (k == NORMAL), _K(xp, k, ROUNDED_ZERO), k2)   # ちょうど ∞ の入力は丸めの ∞ とみなす
    I = _where(xp, (k2 == ROUNDED_INF)[..., None], _pack(xp, d, xp.full_like(s, tiny)), I)
    I = _where(xp, (k2 == ROUNDED_ZERO)[..., None], _pack(xp, d * tiny, xp.ones_like(s)), I)
    return I, k2


def div_k(P1, k1, P2, k2, gammas=None, side='right', rng=None):
    """印つきの割り算 z₁ z₂⁺（'right'）か z₂⁺ z₁（'left'）。0 で割ると 0（印は約束の 0）。0 ÷ 非零 = 本当の 0（普通）。"""
    I, ki = inv_k(P2, k2)
    return mul_k(P1, k1, I, ki, gammas, rng) if side == 'right' else mul_k(I, ki, P1, k1, gammas, rng)


def add_k(P1, k1, P2, k2, rng=None):
    """印つきの和。丸めの ∞ どうしは、向きが 90° 以内なら ∞、ほぼ逆向きなら ε〜∞、ちょうど逆向きなら 0〜∞。rng で不明を乱数に。"""
    xp = _xp(P1); tiny = _tiny(xp, P1)
    w1, s1, z1, i1, r1, u1, uu1 = _state(xp, P1, k1); w2, s2, z2, i2, r2, u2, uu2 = _state(xp, P2, k2)
    m = xp.maximum(s1, s2); q1, q2 = _safe_div(xp, s1, m), _safe_div(xp, s2, m)
    both = (m == 0)[..., 0]
    w = _where(xp, both[..., None], w1 + w2, w1 * q2 + w2 * q1); s = s1 * q2
    base = _pack(xp, w, s)
    d1, d2 = _dir(xp, w1), _dir(xp, w2); c = _dot(xp, d1, d2)[..., 0]; dsum = _dir(xp, d1 + d2)
    k = _K(xp, k1, NORMAL)
    k = xp.where(r1 & r2, _K(xp, k, ROUNDED_ZERO), k)                     # 丸めの 0 どうし（普通の値が来れば普通）
    k = xp.where(r1 & z2 | z1 & r2, _K(xp, k, ROUNDED_ZERO), k)
    k = xp.where(((s == 0)[..., 0]) & ~i1 & ~i2, _K(xp, k, ROUNDED_INF), k)   # 普通どうしであふれた
    k = xp.where(i1 ^ i2, _K(xp, k, ROUNDED_INF), k)
    bi = i1 & i2
    k = xp.where(bi & (c >= 0), _K(xp, k, ROUNDED_INF), k)
    k = xp.where(bi & (c < 0), xp.where((_amax(xp, d1 + d2) == 0)[..., 0], _K(xp, k, UNKNOWN), _K(xp, k, UNKNOWN_NONZERO)), k)
    k = xp.where(u1 | u2, _K(xp, k, UNKNOWN), k)
    k = xp.where(((k1 == CONVENTION_ZERO) | (k2 == CONVENTION_ZERO)) & (k <= ROUNDED_INF), _K(xp, k, CONVENTION_ZERO), k)   # 約束の 0 を足した
    P = base
    P = _where(xp, ((k == ROUNDED_INF) & ((s == 0)[..., 0]))[..., None], _pack(xp, _dir(xp, w), xp.full_like(s, tiny)), P)
    if rng is None:
        one_u, one_x = _pack(xp, dsum, xp.ones_like(s)), _pack(xp, _e0(xp, w), xp.ones_like(s))
    else:
        one_u, one_x = _random_size(xp, dsum, rng, -1.0), _random_size(xp, _random_dir(xp, w, rng), rng, -1.0)
    P = _where(xp, (k == UNKNOWN_NONZERO)[..., None], one_u, P)
    P = _where(xp, (k == UNKNOWN)[..., None], one_x, P)
    return P, k
