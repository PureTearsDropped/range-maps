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
    both = (s1 == 0) & (s2 == 0)
    return normalize(_cat(xp, [_where(xp, both, w1 + w2, w1 * s2 + w2 * s1), s1 * s2]))


def mul(P1, P2, gammas=None):
    xp = _xp(P1); (w1, s1), (w2, s2) = _split(P1), _split(P2)
    return normalize(_cat(xp, [cd_prod(w1, w2, gammas), s1 * s2]))


def neg(P):
    xp = _xp(P); return _cat(xp, [-P[..., :-1], P[..., -1:]])


def conj(P):
    xp = _xp(P); return _cat(xp, [cd_conj(P[..., :-1]), P[..., -1:]])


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


# ---------------------------------------------------------------- 0 の出方の印（指数なしの形で ∞ × 0 を決めるため）
# 0 が出てくる道は限られている: 入力が 0・0 との積・ちょうどの打ち消し・零因子 → 本当の 0（始まりに届いた）。丸めで小さすぎて 0 に落ちた → 本当は有限。
# ∞ は厳密な計算では届かないので、s = 0 は必ず「丸めであふれた」。印 k を値に添えると、
#   本当の 0 × 何でも（丸めであふれた ∞ も本当は有限）= ちょうど 0（約束ではなく計算の結果）
#   丸めの 0 × 丸めの ∞ だけが決まらない → 0（始まり）を返し、印 3 で知らせる
NORMAL, ROUNDED_ZERO, ROUNDED_INF, UNDETERMINED = 0, 1, 2, 3
_TINY = 2.0 ** -120                                                     # これより小さい積の大きさで 0 になったら丸め（零因子ではない）


def _kind_of(xp, P, k):
    w, s = _split(P); wz = (_amax(xp, w) == 0)[..., 0]; sz = (s == 0)[..., 0]
    k = xp.where(sz, xp.full_like(k, ROUNDED_INF), k)                  # s = 0 は必ず丸めの ∞
    return wz, sz, k


def mul_k(P1, k1, P2, k2, gammas=None):
    """印つきの積。返り値 (P, k)。"""
    xp = _xp(P1); (w1, s1), (w2, s2) = _split(P1), _split(P2)
    z1, i1, k1 = _kind_of(xp, P1, k1); z2, i2, k2 = _kind_of(xp, P2, k2)
    exact0 = (z1 & (k1 == NORMAL)) | (z2 & (k2 == NORMAL))
    undet = ((k1 == ROUNDED_ZERO) & (k2 == ROUNDED_INF)) | ((k1 == ROUNDED_INF) & (k2 == ROUNDED_ZERO))
    w = cd_prod(w1, w2, gammas); s = s1 * s2
    wz = (_amax(xp, w) == 0)[..., 0]; tiny = ((_amax(xp, w1) * _amax(xp, w2))[..., 0] < _TINY)
    k = xp.where(k1 > k2, k1, k2)                                        # 丸めの印は引き継ぐ
    k = xp.where(wz & ~z1 & ~z2 & tiny, xp.full_like(k, ROUNDED_ZERO), k)  # 積が小さすぎて 0 に
    k = xp.where(wz & ~z1 & ~z2 & ~tiny & (k == NORMAL), xp.full_like(k, NORMAL), k)   # 零因子: 本当の 0
    k = xp.where((s == 0)[..., 0] & ~(i1 | i2) & ~exact0, xp.full_like(k, ROUNDED_INF), k)
    k = xp.where(exact0, xp.full_like(k, NORMAL), xp.where(undet, xp.full_like(k, UNDETERMINED), k))
    P = normalize(_cat(xp, [w, s]))
    zero = _cat(xp, [xp.zeros_like(w), xp.ones_like(s)])
    return _where(xp, (exact0 | undet)[..., None], zero, P), k


def add_k(P1, k1, P2, k2):
    """印つきの和。丸めの ∞ どうしが打ち消して (0, 0) になったら決まらない（印 3）。"""
    xp = _xp(P1); (w1, s1), (w2, s2) = _split(P1), _split(P2)
    _, i1, k1 = _kind_of(xp, P1, k1); _, i2, k2 = _kind_of(xp, P2, k2)
    m = xp.maximum(s1, s2); r1, r2 = _safe_div(xp, s1, m), _safe_div(xp, s2, m)
    both_inf = i1 & i2
    w = _where(xp, both_inf[..., None], w1 + w2, w1 * r2 + w2 * r1); s = s1 * r2     # ∞ + ∞ は向きを足す
    wz = (_amax(xp, w) == 0)[..., 0]
    k = xp.where(k1 > k2, k1, k2)
    k = xp.where(i1 | i2, xp.full_like(k, ROUNDED_INF), xp.where((k1 == NORMAL) & (k2 == NORMAL), xp.full_like(k, NORMAL), k))
    k = xp.where(both_inf & wz, xp.full_like(k, UNDETERMINED), k)
    k = xp.where(~(i1 | i2) & ((s == 0)[..., 0]), xp.full_like(k, ROUNDED_INF), k)
    return normalize(_cat(xp, [w, s])), k
