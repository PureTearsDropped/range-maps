# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""写した値のあいだの関係（関係子）の側の道具。

・自己関係 2 への正規化: 関係 ρ_ij = e1·ℓ_i + e2·ℓ_j + ℓ_r のうちノード自身に依る部分 (e1+e2)ℓ を両端から半分ずつ引く
      ρ_ij ← a(ℓ_i − ℓ_j) + ℓ_r,  a = (e1 − e2)/2      （n の世界で n_ij / √(n_ii n_jj)）
  どのノードも自分との関係が同じ（恒等の関係子なら n = 1, f = 2）。関係子の定数 ℓ_r（ずれ）は残る。
・顔を移したときの関係子 = 共役:  T^f = φ ∘ T ∘ φ⁻¹（φ: k → f）。合成は保たれる（(T₁∘T₂)^f = T₁^f ∘ T₂^f）。
      平行移動 k → k + a : f の顔で 1 と e は動かない、2 は f(2^a) へ
      伸縮 k → e·k      : 2 は動かない。e > 0 なら 1 と e も動かず、e < 0 なら 1 と e が入れ替わる（否定）
  f の値どうしの積は合成ではない（f(2)·f(½) = 3.90 ≠ 4）。
・はみ出し: 関係子を通した値が、その量の区間（既定 [1, e], 正の量なら [2, e)）から出た量 — 関係子の誤りの印。
"""
import math
from .faces import _xp, _clip, f_of_k, k_of_f


def selfnorm_exponents(e1, e2):
    """(e1, e2) → 自己関係を揃えた (a, −a), a = (e1 − e2)/2。"""
    a = (e1 - e2) / 2
    return a, -a


def selfnorm_relation(li, lj, e1, e2, lr=0.0):
    """ρ_ij = a(ℓ_i − ℓ_j) + ℓ_r。li, lj は放送できる配列。"""
    a, _ = selfnorm_exponents(e1, e2)
    return a * (li - lj) + lr


def conjugate(T_on_k, base=2.0):
    """k の顔の写像 T を f の顔へ移す: f ↦ f(T(k(f)))。"""
    return lambda f: f_of_k(T_on_k(k_of_f(f, base)), base)


def translate_f(f, a, base=2.0):
    """f の顔での「a 歩」（k → k + a の共役）。"""
    return conjugate(lambda k: k + a, base)(f)


def scale_f(f, e, base=2.0):
    """f の顔での「べき」（k → e·k の共役）。e = −1 は否定（1 と e が入れ替わる）。"""
    return conjugate(lambda k: e * k, base)(f)


def exceed(f, lo=1.0, hi=math.e):
    """f が区間 [lo, hi] からどれだけ外か（log の単位。0 なら内側）。"""
    xp = _xp(f)
    lf = xp.log(_clip(xp, f, lo=1e-300))
    return _clip(xp, math.log(lo) - lf, lo=0.0) + _clip(xp, lf - math.log(hi), lo=0.0)
