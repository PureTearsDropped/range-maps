# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""符号つき基底の真偽値ベクトル — 多元数の積を持ち、[−1, 1) の箱から出ない代数。

  ケイリー＝ディクソン代数（2^L 成分）の基底を符号つきで別々に数える: +e₀ … +e_{A−1}, −e₀ … −e_{A−1}（2A 成分）。
  各成分 t ∈ [−1, 1) は「その向きにどれだけ証拠があるか」の真偽値（偽 −1 = 0 は確定・真 1 には届かない）で、n = (1 + t)/(1 − t)。
  元の多元数は z = Σ_k (n_{+k} − n_{−k}) e_k（sv_value）。

      積      (x·y)_g = ⊞_{a·b = g} (x_a ⊕ y_b)       基底の積の表（signed_table）に従って AND ⊕ で掛け OR ⊞ で集める
      和      成分ごとの ⊞
      符号反転 +e と −e の成分を入れ替える（約束はいらない）
      共役    e₀ 以外の ± を入れ替える

  n の上では正の数の掛け算と足し算だけ（符号つき基底のループの半環代数）なので、引き算も正規化もなく箱の中で閉じる。
  性質（tests/test_range_maps.py の test_signed で確かめる）:
    - sv_value(x·y) = sv_value(x)·sv_value(y)（元の多元数の積と一致）
    - 非可換; 結合は四元数（Q₈）以下だけ; ⊞ の上で分配; 単位元は sv_one; 全部偽は吸い込む
    - 総量 Σn は積でちょうど掛け算になる → ノードは「大きさ = 総量」と「向き = 符号つき基底の上の配分」に分かれる（sv_split）。
      総量が掛け算なので零因子がない: セデニオンの零因子 (e₁ + e₁₀)(e₄ − e₁₅) も箱の中では偽でない成分が残り、
      sv_value に写したときに初めて打ち消して 0 になる
    - +e と −e の両方に証拠がある状態（どちらの向きも反証されていない）をそのまま持てる。sv_value はそれを打ち消して見えなくする

  有限精度: 箱の中の値どうしの一回の積は n で float の範囲に収まる（float64 で n ≤ 2·10¹⁶ の積）。結果が 1 に丸まるのは
  ops の ⊕ と同じ（float64 で n ≳ 10¹⁵）。numpy と torch のどちらでも動く。
"""
import numpy as np
from ._backend import _xp, _cat, _safe_div, _like
from .ops import t_of_n, n_of_t, boxplus
from .hyper import cd_prod

_TABLES = {}


def signed_table(A, gammas=None):
    """符号つき基底の積の表（numpy の整数 (2A, 2A)）: 番号 k は +e_k, k + A は −e_k。T[a, b] = a·b の番号。"""
    key = (A, None if gammas is None else tuple(gammas))
    if key not in _TABLES:
        if A & (A - 1) or A < 1:
            raise ValueError('A は 2 のべき（ケイリー＝ディクソン代数の成分数）')
        E = np.eye(A); T = np.zeros((2 * A, 2 * A), dtype=np.int64)
        for a in range(2 * A):
            for b in range(2 * A):
                p = cd_prod(E[a % A] * (-1 if a >= A else 1), E[b % A] * (-1 if b >= A else 1), gammas)
                k = int(np.argmax(np.abs(p))); T[a, b] = k + (A if p[k] < 0 else 0)
        _TABLES[key] = T
    return _TABLES[key]


def _onehot(A, gammas):
    T = signed_table(A, gammas); S = np.zeros((4 * A * A, 2 * A))
    S[np.arange(4 * A * A), T.reshape(-1)] = 1
    return S


def sv_of(z):
    """多元数 z（最後の軸が A 成分）→ 符号つき真偽値ベクトル（2A 成分）: 正の部分は +e_k、負の部分は −e_k に置き、反対側は偽 −1。"""
    xp = _xp(z); zero = xp.zeros_like(z)
    return t_of_n(_cat(xp, [xp.where(z > 0, z, zero), xp.where(z < 0, -z, zero)]))


def sv_value(x):
    """符号つき真偽値ベクトル → 元の多元数 z = n₊ − n₋（A 成分）。"""
    A = x.shape[-1] // 2; n = n_of_t(x)
    return n[..., :A] - n[..., A:]


def sv_mul(x, y, gammas=None):
    """積 (x·y)_g = ⊞_{a·b = g}(x_a ⊕ y_b)。n の上の正の数の積と和だけ。"""
    xp = _xp(x * y); A = x.shape[-1] // 2
    nx, ny = n_of_t(x), n_of_t(y)
    P = nx[..., :, None] * ny[..., None, :]
    P = P.reshape(P.shape[:-2] + (4 * A * A,))
    return t_of_n(P @ _like(_onehot(A, gammas), P))


def sv_add(x, y):
    """和: 成分ごとの ⊞（OR）。"""
    return boxplus(x, y)


def sv_neg(x):
    """符号反転: +e と −e の成分を入れ替えるだけ。"""
    A = x.shape[-1] // 2
    return _cat(_xp(x), [x[..., A:], x[..., :A]])


def sv_conj(x):
    """共役: e₀ はそのまま、ほかの ± を入れ替える。"""
    A = x.shape[-1] // 2; xp = _xp(x)
    return _cat(xp, [x[..., :1], x[..., A + 1:], x[..., A:A + 1], x[..., 1:A]])


def sv_one(A, like=None):
    """単位元: +e₀ の成分だけ基準 0、ほかは偽 −1。"""
    v = -np.ones(2 * A); v[0] = 0.0
    return v if like is None else _like(v, like)


def sv_size(x):
    """大きさ = 総量 Σn の t。積でちょうど ⊕ になる: sv_size(x·y) = sv_size(x) ⊕ sv_size(y)。"""
    return t_of_n(n_of_t(x).sum(-1))


def sv_split(x):
    """(大きさ t, 向き = 符号つき基底の上の配分 n/Σn)。全部偽（総量 0）では向きは全部 0（決まらない）。"""
    n = n_of_t(x); s = n.sum(-1)
    return t_of_n(s), _safe_div(_xp(x), n, s[..., None])
