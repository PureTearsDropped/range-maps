# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""写した値のあいだの関係（関係子）の側の道具。

・自己関係の正規化: 関係 ρ_ij = e1·ℓ_i + e2·ℓ_j + ℓ_r のうちノード自身に依る部分 (e1+e2)ℓ を両端から半分ずつ引く
      ρ_ij ← a(ℓ_i − ℓ_j) + ℓ_r,  a = (e1 − e2)/2      （n の世界で n_ij / √(n_ii n_jj)）
  どのノードも自分との関係が同じ（恒等の関係子なら n = 1 = 基準, t = 0）。関係子の定数 ℓ_r（ずれ）は残る。
・座標の上の関係子 = 共役:  T^c = φ ∘ T ∘ φ⁻¹（φ: x = log n → 座標）。合成は保たれる。
      平行移動 x → x + a（n を定数倍）: 端は動かない、基準が動く（Tanh では t ↦ t ⊕ tanh(a/2)）
      伸縮 x → e·x（n^e）            : 基準は動かない。e > 0 なら端も動かず、e < 0 なら逆数の向き（終わりの方の値は始まりの方へ）。
                                       始まりそのもの（n = 0）はどの e ≠ 0 でもちょうど始まりのまま（0^e = 0; e < 0 は擬似逆 a/0 = 0 で recip と同じ）、
                                       e = 0 は 0⁰ = 1（どの値も基準に = 因子が抜ける）
・はみ出し: 関係子を通した値が、その量の区間から出た量 — 関係子の誤りの印。
"""
from ._backend import _xp, _clip
from .charts import Tanh

_T = Tanh()


def selfnorm_exponents(e1, e2):
    """(e1, e2) → 自己関係を揃えた (a, −a), a = (e1 − e2)/2。"""
    a = (e1 - e2) / 2
    return a, -a


def selfnorm_relation(li, lj, e1, e2, lr=0.0):
    """ρ_ij = a(ℓ_i − ℓ_j) + ℓ_r。li, lj は放送できる配列。"""
    a, _ = selfnorm_exponents(e1, e2)
    return a * (li - lj) + lr


def translate(y, a, chart=_T):
    """座標 chart の上の「x → x + a」（n を e^a 倍）。"""
    return chart.conjugate(lambda x: x + a)(y)


def scale(y, e, chart=_T):
    """座標 chart の上の「x → e·x」（n^e）。e = −1 は否定（逆数）。
    始まり（n = 0）はどの e ≠ 0 でもちょうど始まりのまま: x = log n を経由すると、始まりの手前に切り詰めた x から計算するので、
    正の e では 0 にちょうど戻らず（e = ½ で n ≈ 7·10⁻⁹）、負の e では終わりの一つ手前（n ≈ 10¹⁶）に飛んで recip（0 の逆数は 0）と食い違っていた。
    e = 0 は 0⁰ = 1（どの値も基準）。対の上で端をちょうど保つ実数のべきは ops.pscale。"""
    xp = _xp(y); out = chart.conjugate(lambda x: e * x)(y)
    start = chart.ends[0]
    if start is None:
        return out
    at = (y == start) & (xp.asarray(e) != 0) if xp.__name__ != 'torch' else (y == start) & (xp.as_tensor(e) != 0)
    return xp.where(at, xp.ones_like(out) * start, out)


def exceed(y, lo=-1.0, hi=1.0):
    """y が区間 [lo, hi] からどれだけ外か（0 なら内側）。既定は t の区間。"""
    xp = _xp(y)
    return _clip(xp, lo - y, lo=0.0) + _clip(xp, y - hi, lo=0.0)
