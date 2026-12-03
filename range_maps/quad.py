# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""二次代数（Cayley–Dickson とその分解型）の極形式の行。

  Cayley–Dickson の積 (a,b)(c,d) = (ac + γ·d̄b, da + bc̄)（段ごとの符号 γ = ±1。全段 −1 が ℂ/ℍ/𝕆/セデニオン、
  どこかが +1 なら分解型: (+1) 分解型複素数, (−1, +1) 分解型四元数 ≅ M₂(ℝ), (−1, −1, +1) 分解型八元数）。
  total-arith-cuda の total_core.cd_prod と同じ規約（依存はしない。両方あるときはテストが表の一致を確かめる）。

  元 x = a + v（a = 実部, v = 虚部）では v² = −q(v)（実数）。q の符号で虚部の向きが三種類に分かれる:
      q > 0  楕円型（回転）: a + v は複素数 a + i√q と同じ平面 → PolarMap（大きさを写し、位相はそのまま）
      q < 0  双曲型（ブースト）: 分解型複素数 a + j√|q| と同じ平面 → SplitPolarMap（大きさ・ラピディティを写す, 光円錐 = 零因子）
      q = 0  放物型（光的・v ≠ 0）: 双対数 a + ε|v| と同じ → 大きさ |a| とずれ |v|/a を写す
  向き u = v/√|q|（放物型は v/|v|）はそのまま持つ。どの種類も、その平面の中の掛け算は保たれる（異なる向きどうしの積は一般には平面を出る）。
"""
import math
import numpy as np
from .polar import PolarMap, SplitPolarMap
from .rows import Positive
from .targets import Probability as ProbabilityTarget, Tanh


def cd_conj(x):
    return np.concatenate([x[..., :1], -x[..., 1:]], -1)


def cd_prod(x, y, gammas=None):
    """Cayley–Dickson の積（最後の軸が 2^L 成分, gammas は段ごとの ±1, 既定 全段 −1）。"""
    n = x.shape[-1]
    if n == 1:
        return x * y
    h = n // 2; lvl = h.bit_length() - 1
    g = -1 if gammas is None else gammas[lvl]; inner = None if gammas is None else gammas[:lvl]
    a, b, c, d = x[..., :h], x[..., h:], y[..., :h], y[..., h:]
    return np.concatenate([cd_prod(a, c, inner) + g * cd_prod(cd_conj(d), b, inner),
                           cd_prod(d, a, inner) + cd_prod(b, cd_conj(c), inner)], -1)


def basis_squares(M, gammas=None):
    """e_i² の実部（±1）。q(v) = −Σ_i e_i²·v_i²。"""
    E = np.eye(M)
    return np.array([cd_prod(E[i], E[i], gammas)[0] for i in range(M)])


class QuadPolarMap:
    """M 成分の二次代数の元を、種類（楕円・双曲・放物）・向き・写した大きさとその角度/ラピディティ/ずれ に分ける。"""
    def __init__(self, M, gammas=None, row=None, target=None, tol=1e-12):
        self.M, self.gammas, self.tol = M, gammas, tol
        self.s = basis_squares(M, gammas)                                     # e_i²（e_0² = 1）
        self.row = row if row is not None else Positive()
        self.target = target if target is not None else ProbabilityTarget()
        self.ell = PolarMap(self.row, self.target); self.hyp = SplitPolarMap(self.row, self.target, Tanh())

    def q(self, v):
        return -(v * v * self.s[1:]).sum(-1)

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64); a, v = X[..., 0], X[..., 1:]
        nrm = np.abs(a * a + self.q(v)); self.row.fit(np.sqrt(nrm[nrm > 0]))   # 大きさの尺度 = √|ノルム|
        return self

    def forward(self, X):
        X = np.asarray(X, dtype=np.float64); a, v = X[..., 0], X[..., 1:]
        q = self.q(v); vn = np.sqrt(np.abs(q)); kind = np.where(q > self.tol, 1, np.where(q < -self.tol, -1, 0))
        vabs = np.linalg.norm(v, axis=-1)
        u = np.where(kind[..., None] != 0, v / np.where(vn > 0, vn, 1)[..., None], v / np.where(vabs > 0, vabs, 1)[..., None])
        out = dict(kind=kind, u=u, a=a)
        z = a + 1j * vn; out['ell'] = self.ell.forward(z)                     # 楕円型の像（他の種類では使わない）
        out['hyp'] = self.hyp.forward(np.stack([a, vn], -1))                  # 双曲型の像
        aa = np.where(a == 0, 1.0, np.abs(a))                                 # 放物型: 大きさ |a|, ずれ |v|/a
        out['par'] = (np.sign(a), self.target.forward(self.row.logn(aa)), Tanh().forward(vabs / aa))
        return out

    def inverse(self, out):
        kind, u = out['kind'], out['u']
        ze = self.ell.inverse(out['ell']); xe = np.concatenate([ze.real[..., None], ze.imag[..., None] * u], -1)
        ab = self.hyp.inverse(*out['hyp']); xh = np.concatenate([ab[..., :1], ab[..., 1:2] * u], -1)
        sg, Rp, Sp = out['par']; ap = sg * self.row.x_of_logn(self.target.inverse(Rp)); vp = Tanh().inverse(Sp) * np.abs(ap)
        xp_ = np.concatenate([ap[..., None], vp[..., None] * u], -1)
        k = kind[..., None]
        return np.where(k == 1, xe, np.where(k == -1, xh, xp_))
