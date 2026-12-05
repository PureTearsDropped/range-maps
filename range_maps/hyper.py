# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""多元数（ケイリー＝ディクソンの代数）と、その値を有界に持つ座標 Lift、Lift の座標のまま閉じた演算。

  ベクトルは最後の軸が成分（0 番 = 実部）。成分数 A = 1, 2, 4, 8, 16, …（実数・複素数・四元数・八元数・セデニオン …）。

  cd_prod(x, y, gammas)   (a,b)(c,d) = (ac + γ·d̄b, da + bc̄)。段ごとの符号 γ（既定 全段 −1。+1 を混ぜると分解型）。
                          total-arith-cuda の total_core.cd_prod と同じ規約（依存はしない）。

  lift(z) = (a, h) = (2z/(1 + |z|²), (|z|² − 1)/(|z|² + 1))       A+1 次元の単位球の上（立体射影の逆, 中心 = 北極 = ∞）
      h は n = |z|² の t（range_maps.ops）: z = 0 → −1（始まり, 届く）・|z| = 1 → 0（基準）・∞ → 1（届かない）
      a は向きを持ち、始まりと終わりで 0（向きの決まらない所で自然に消える）。z の有理式で、原点も含めて何回でも微分できる。
      |z| そのもの（原点で微分できない）ではなく |z|² を n にするのが要点。unlift(L) = a/(1 − h)。
      有限精度: 北極の近く（|z| 大）では h が精度の上限（1 の一つ手前）で止まる（∞ = 北極には届かせない）が、横 a ≈ 2z/|z|² は相対精度を保つ。|a|² + h² = 1 なので
      1 − h = |a|²/(1 + h)、1 + h = |a|²/(1 − h) と引き算なしで出せる（_om, _op）。unlift と和・積はこれを使うので、
      h だけを見ると float32 では |z| ≈ 10⁴ で 1 に丸まるが、lift・unlift は |z|² を作らず a から読むので、普通の型の積（簡単な形）を重ねても
      float32 で 10³⁸ あたりまで大きさを保つ（測定: 10 の 30 乗まで相対 1e-7）。和と一般形の積も射影座標で計算するので同じ範囲まで。

  Lift の座標のまま閉じた演算（どれも有理式で、球の上から出ない）:
      lift_mul   どの代数でも: D = (1 − h₁)(1 − h₂), p = a₁a₂（多元数の積）→ (2Dp, |p|² − D²)/(|p|² + D²)   = lift(z₁z₂)
                 |z₁z₂| = |z₁||z₂| の代数（普通の型の A = 1, 2, 4, 8 = フルヴィッツ）では数学的に (a₁a₂, h₁ + h₂)/(1 + h₁h₂) に縮む（高さは ⊕）。
                 実装はどちらも射影座標で（簡単な形は float32 の 10³⁰ × 10⁻³⁰ で高さが ±1 に丸まり 0/0 になる）。
                 セデニオン・分解型でも一般形で成り立ち、零因子の積（p = 0）は始まり（南極 h = −1）に落ちる
      lift_add   d = ⟨a₁, a₂⟩（向きの交差項）, Q = 3 − h₁ − h₂ − h₁h₂ + 2d →
                 h = (1 + h₁ + h₂ − 3h₁h₂ + 2d)/Q,  a = 2((1 − h₂)a₁ + (1 − h₁)a₂)/Q          = lift(z₁ + z₂)。どの A でも
      実装は同じ関数を射影座標 z = w/s で計算する（場所で書き方を変える: 南側 (a, 1 − h)・北側 (向き·(1 + h), |a|), 和 (w₁s₂ + w₂s₁, s₁s₂)・
      積 (w₁w₂, s₁s₂), 毎回 最大成分 1 に割り直す, 戻すのは (2ws, |w|² − s²)/(|w|² + s²)）。小さな数を 2 乗しないので浮動小数点の範囲まで正確
                 d = 0（向きが直交）のとき高さは ops.boxplus（|z|² どうしの足し算）。同じ向きなら大きさが足され、逆向きなら打ち消して始まりへ
      lift_conj  (ā, h) = lift(z̄)        lift_neg (−a, h) = lift(−z)
      lift_inv   (ā, −h) = lift(z⁻¹)     始まりと終わりを入れ替える（h = −1 → 1）ので、0 では使わない
  分母 1 + h₁h₂ と |v|² + D² が 0 になるのは、どちらかが北極（∞, 届かない点）のときだけ。

  向きのほかの持ち方（どれも全域では使い分けが要る）:
      polar_tanh(z) = z·(|z|² − 1)/(|z|² + 1)   掛ける数は [−1, 1) だが、出力の大きさ r|r² − 1|/(r² + 1) は有界でない
      polar_g(z)    = z·log(1 + 1/|z|)          大きさは [0, 1) に有界だが、原点で微分できない（ヤコビアンが log(1/|z|) で発散）
      Stereo        向きだけを立体射影の座標 v で（射影の中心 = 実軸の逆向き）。|v| = tan(φ/2)
numpy と torch のどちらでも動く。
"""
from ._backend import _below, _xp, _where, _cat, _norm, _safe_div
from .charts import g_of_logn

NORMED = (1, 2, 4, 8)                                                  # |pq| = |p||q| と割り算が成り立つ次元（フルヴィッツ）; lift_mul の簡単な形が使える


# ---------------------------------------------------------------- ケイリー＝ディクソンの代数
def cd_conj(x):
    xp = _xp(x); return _cat(xp, [x[..., :1], -x[..., 1:]])


def cd_prod(x, y, gammas=None):
    """ケイリー＝ディクソンの積（最後の軸が 2^L 成分, gammas は段ごとの ±1, 既定 全段 −1）。"""
    n = x.shape[-1]
    if n == 1:
        return x * y
    h = n // 2; lvl = h.bit_length() - 1
    g = -1 if gammas is None else gammas[lvl]; inner = None if gammas is None else gammas[:lvl]
    a, b, c, d = x[..., :h], x[..., h:], y[..., :h], y[..., h:]
    xp = _xp(x)
    return _cat(xp, [cd_prod(a, c, inner) + g * cd_prod(cd_conj(d), b, inner),
                     cd_prod(d, a, inner) + cd_prod(b, cd_conj(c), inner)])


def basis_squares(M, gammas=None):
    """e_i² の実部（±1）。"""
    import numpy as np
    E = np.eye(M)
    return np.array([cd_prod(E[i], E[i], gammas)[0] for i in range(M)])


# ---------------------------------------------------------------- Lift
def _amax(xp, a):
    m = xp.abs(a)
    return (m.amax(-1, keepdim=True) if xp.__name__ == 'torch' else m.max(-1, keepdims=True))


def _w(z):
    """w = 2/(|z|² + 1) を 1/(½|z|² + ½) で（|z|² があふれても値・勾配に NaN を出さない）。"""
    return 1 / (0.5 * (z * z).sum(-1)[..., None] + 0.5)


def lift(z):
    """z（A 成分）→ (a, h)（A+1 成分, 単位球の上）。|z| > 1 では u = z/|z|, q = 1/|z| として a = 2uq/(1 + q²), h = (1 − q²)/(1 + q²)
    （|z|² を作らないので float32 でも 3e38 まで a が大きさを持つ; |z| は最大成分で割ってから測る）。"""
    xp = _xp(z)
    m = _amax(xp, z); zn = _safe_div(xp, z, m); nn = _norm(xp, zn)[..., None]; r = m * nn
    big = r > 1
    zs = _where(xp, big, xp.zeros_like(z), z); w = _w(zs)                      # 小さい側の式は |z| ≤ 1 の値だけで（使わない側をあふれさせない）
    rb = _where(xp, big, r, xp.ones_like(r)); q = 1 / rb; u = _safe_div(xp, zn, nn); den = 1 + q * q
    return _open(xp, _cat(xp, [_where(xp, big, 2 * u * q / den, zs * w), _where(xp, big, (1 - q * q) / den, 1 - w)]))


def _open(xp, L):
    """Lift の高さを精度の上限で止める（北極 = ∞ には届かせない; 横 a はそのまま残すので大きさは読み戻せる）。"""
    return _cat(xp, [L[..., :-1], _below(L[..., -1:])])


def lift_height(z):
    """h = (|z|² − 1)/(|z|² + 1)（= n = |z|² の t）。"""
    return _below(1 - _w(z)[..., 0])


def _om(xp, a, h):
    """1 − h を桁落ちなく: h > 0 では |a|²/(1 + h)。"""
    return _where(xp, h > 0, _safe_div(xp, _dot(xp, a, a), 1 + h), 1 - h)


def _op(xp, a, h):
    """1 + h を桁落ちなく: h < 0 では |a|²/(1 − h)。"""
    return _where(xp, h < 0, _safe_div(xp, _dot(xp, a, a), 1 - h), 1 + h)


def unlift(L):
    """(a, h) → z = a/(1 − h)。北極側（h > 0）では z = (a/|a|)·(1 + h)/|a| として、1 − h の桁落ちも |a|² のアンダーフローも避ける
    （|a| は最大成分で割ってから測る）。北極（a = 0, h = 1, ∞）は a/0 = 0 の規約で 0 と読む（lift_outside が 1）。"""
    xp = _xp(L); a, h = _split(L)
    m = _amax(xp, a); an = _safe_div(xp, a, m); nn = _norm(xp, an)[..., None]     # |a| = m·nn, nn ∈ [1, √A]（a ≠ 0）
    north = _safe_div(xp, an, nn) * _safe_div(xp, 1 + h, m * nn)
    return _where(xp, h > 0, north, _safe_div(xp, a, 1 - h))


def lift_outside(L):
    """北極（a = 0 で高さが精度の上限以上 = ∞ の位置; 演算は ∞ に届かせないので、外から渡されたときだけ）で 1。
    高さが上限で止まっただけの巨大な値（横に大きさが残る）は 0。"""
    xp = _xp(L); h = L[..., -1]; pole = (h >= _below(xp.ones_like(h))) & (_amax(xp, L[..., :-1])[..., 0] == 0)
    return _where(xp, pole, xp.ones_like(h), xp.zeros_like(h))


def _split(L):
    return L[..., :-1], L[..., -1:]


def _dot(xp, u, v):
    return (u * v).sum(-1, keepdim=True) if xp.__name__ == 'torch' else (u * v).sum(-1, keepdims=True)


def _sq(xp, v):
    return _dot(xp, v, v)


# ---- 射影座標 z = w/s（場所で書き方を変える: 南側 (a, 1 − h), 北側 (向き·(1 + h), |a|)）。同じ関数なので滑らかさは変わらない
def _to_proj(xp, a, h):
    m = _amax(xp, a); an = _safe_div(xp, a, m); nn = _norm(xp, an)[..., None]; r = m * nn      # r = |a|（最大成分で割ってから）
    north = h > 0
    w = _where(xp, north, _safe_div(xp, an, nn) * (1 + h), a)
    s_ = _where(xp, north, r, 1 - h)
    pole = north & (r == 0)                                                     # ちょうど北極: 向きがないので実軸の向きの ∞（arg 0 = 0 と同じ約束）
    e0 = _cat(xp, [xp.ones_like(w[..., :1]), xp.zeros_like(w[..., 1:])])
    return _where(xp, pole, e0, w), s_


def _renorm(xp, w, s_):
    """最大成分 1 に。(0, 0)（∞ × 0 など）は 0 = (0, 1) と約束する。"""
    k = xp.maximum(_amax(xp, w), s_)
    return _safe_div(xp, w, k), _where(xp, k == 0, xp.ones_like(s_), _safe_div(xp, s_, k))


def _from_proj(xp, w, s_):
    w, s_ = _renorm(xp, w, s_); ww = _sq(xp, w); den = ww + s_ * s_          # 最大成分が 1 なので den ≥ 1
    return _open(xp, _cat(xp, [2 * w * s_ / den, (ww - s_ * s_) / den]))


def lift_mul(L1, L2, gammas=None):
    """lift(z₁z₂) を Lift の座標のまま。どの代数でも射影座標 (w₁w₂, s₁s₂) で計算する。
    （普通の型の 1, 2, 4, 8 次元では数学的に (a₁a₂, h₁ + h₂)/(1 + h₁h₂) と同じだが、その形は有限精度で両極の近くの組
    （例: float32 で 10³⁰ × 10⁻³⁰）の高さが ±1 に丸まって 0/0 になるので使わない。）"""
    (a1, h1), (a2, h2) = _split(L1), _split(L2); xp = _xp(L1)
    w1, s1 = _renorm(xp, *_to_proj(xp, a1, h1)); w2, s2 = _renorm(xp, *_to_proj(xp, a2, h2))
    return _from_proj(xp, cd_prod(w1, w2, gammas), s1 * s2)


def lift_add(L1, L2):
    """lift(z₁ + z₂) を Lift の座標のまま（どの成分数でも）。向きの交差項 d = ⟨a₁, a₂⟩ が入る。"""
    (a1, h1), (a2, h2) = _split(L1), _split(L2); xp = _xp(L1)
    w1, s1 = _renorm(xp, *_to_proj(xp, a1, h1)); w2, s2 = _renorm(xp, *_to_proj(xp, a2, h2))
    k = xp.maximum(s1, s2); r1, r2 = _safe_div(xp, s1, k), _safe_div(xp, s2, k)              # (w₁s₂ + w₂s₁, s₁s₂) を大きい s で割ってから
    both = k == 0                                                                             # 両方 ∞（北極）: 向きを足す
    return _from_proj(xp, _where(xp, both, w1 + w2, w1 * r2 + w2 * r1), s1 * r2)


def lift_conj(L):
    xp = _xp(L); return _cat(xp, [cd_conj(L[..., :-1]), L[..., -1:]])


def lift_neg(L):
    xp = _xp(L); return _cat(xp, [-L[..., :-1], L[..., -1:]])


def cd_inv(z):
    """共役による逆元 z⁺ = z̄/|z|²（z ≠ 0; どのケイリー＝ディクソン代数でも z z⁺ = z⁺ z = 1 = z 自身の逆元）、z = 0 なら 0（a/0 = 0 の約束）。
    |z|² は作らず最大成分で割ってから測る。注意: a·b⁺ が「x b = a を解く」と一致するのは交代的な代数（八元数まで）だけ。
    セデニオンや零因子のある分解型で解くなら cd_solve（掛け算を行列として見たムーア＝ペンローズの擬似逆）。"""
    xp = _xp(z); m = _amax(xp, z); zn = _safe_div(xp, z, m); nn2 = _dot(xp, zn, zn)
    return _safe_div(xp, cd_conj(zn), nn2 * m)


def _mulmat(b, side, gammas):
    """x ↦ b x（side='left'）か x ↦ x b（'right'）の行列（最後の 2 軸, 列が基底の像）。"""
    import numpy as np
    xp = _xp(b); A = b.shape[-1]
    E = xp.eye(A, dtype=b.dtype) if xp.__name__ == 'torch' else np.eye(A, dtype=b.dtype)
    bb = b[..., None, :] * xp.ones_like(E)                                # (..., A, A): 行 i に b
    img = cd_prod(bb, E, gammas) if side == 'left' else cd_prod(E, bb, gammas)    # 行 i = b e_i か e_i b
    return xp.swapaxes(img, -1, -2) if xp.__name__ != 'torch' else img.transpose(-1, -2)


def cd_solve(a, b, side='right', gammas=None):
    """割り算を「解く」: side='right' は x b = a、'left' は b x = a。掛け算を行列として見て、ムーア＝ペンローズの擬似逆で
    最小ノルムの最小二乗解を出す（零因子や b = 0 でも有限: b = 0 なら 0）。八元数までは a·b⁺（右）・b⁺·a（左）と一致。"""
    import numpy as np
    xp = _xp(a); Mx = _mulmat(b, 'right' if side == 'right' else 'left', gammas)
    P = xp.linalg.pinv(Mx) if xp.__name__ == 'torch' else np.linalg.pinv(Mx)
    return (P @ a[..., None])[..., 0]


def lift_inv(L):
    """lift(z⁺) = (ā, −h)。0（南極）の逆数は擬似逆で 0（南極のまま; 届かない北極を作らない）。"""
    xp = _xp(L); south = (L[..., -1:] == -1) & (_amax(xp, L[..., :-1]) == 0)      # ちょうど 0 だけ（高さが −1 に丸まった極小の値は横に大きさが残る）
    return _open(xp, _where(xp, south, L, _cat(xp, [cd_conj(L[..., :-1]), -L[..., -1:]])))


def lift_div(L1, L2, gammas=None, side='right'):
    """lift(z₁ z₂⁺)（side='right'）または lift(z₂⁺ z₁)（'left'）。0 で割ると 0。
    z₂⁺ は共役による逆元なので、「x z₂ = z₁ を解く」と一致するのは八元数まで（セデニオンは cd_solve）。"""
    I = lift_inv(L2)
    return lift_mul(L1, I, gammas) if side == 'right' else lift_mul(I, L1, gammas)


# ---------------------------------------------------------------- 向きのほかの持ち方
def polar_tanh(z):
    """z·(|z|² − 1)/(|z|² + 1)。掛ける数は [−1, 1)、何回でも微分できるが、出力は有界でない。"""
    return z - z * _w(z)


def polar_g(z):
    """z·log(1 + 1/|z|)。大きさは [0, 1) に有界、向きはそのまま、z = 0 → 0。原点で微分できない。"""
    xp = _xp(z)
    r = _norm(xp, z)[..., None]; nz = r > 0
    rs = _where(xp, nz, r, xp.ones_like(r))
    return z * _where(xp, nz, xp.log1p(1.0 / rs), xp.zeros_like(r))


def g_of_n(n):
    """g = n·log(1 + 1/n)。端も値で返す: n = 0 → 0、n = ∞ → 1。"""
    xp = _xp(n)
    ok = (n > 0) & (n < float('inf'))
    ns = _where(xp, ok, n, xp.ones_like(n))
    return _where(xp, ok, g_of_logn(xp.log(ns)), _where(xp, n > 0, xp.ones_like(n), xp.zeros_like(n)))


class Stereo:
    """向きを立体射影の座標 v ∈ ℝ^{M−1} で持つ（射影の中心 = 実軸の逆向き −1 の点）。
         v = 0 → φ = 0（実軸の向き, 届く）・|v| = 1 → φ = π/2（直交 = 自己関係）・|v| → ∞ → φ → π（逆向き, 届かない）
       |v| = tan(φ/2) は座標 HalfAngle の n。lift と同じ球（高さの符号と置き場所だけ違う）。"""

    @staticmethod
    def to_dir(v):
        xp = _xp(v); s = (v * v).sum(-1)[..., None]
        return _cat(xp, [1 - s, 2 * v]) / (1 + s)

    @staticmethod
    def of_vector(z):
        """任意のベクトル → v = Im z / (|z| + Re z)。z = 0 は v = 0、負の実軸（φ = π）は v = 0 で outside = 1。"""
        xp = _xp(z)
        den = (_norm(xp, z) + z[..., 0])[..., None]
        return _safe_div(xp, z[..., 1:], den)

    @staticmethod
    def outside(z):
        xp = _xp(z); r = _norm(xp, z); den = r + z[..., 0]
        return _where(xp, (den == 0) & (r > 0), xp.ones_like(r), xp.zeros_like(r))

    @staticmethod
    def tan_half(v):
        return _norm(_xp(v), v)

    @staticmethod
    def angle(v):
        xp = _xp(v); return 2 * xp.arctan(_norm(xp, v))

    @staticmethod
    def g(v):
        return g_of_n(Stereo.tan_half(v))

    @staticmethod
    def f(v):
        return _xp(v).exp(Stereo.g(v))


# ---------------------------------------------------------------- exp・log・べき（Lift の座標で, あふれない）
#   z = a + v（a 実部, v 虚部）。e^z = e^a (cos|v| + v̂ sin|v|)（どのケイリー＝ディクソン代数でも: 純虚 v は v² = −|v|²）
#     Lift(e^z) = (sech(a)·(cos|v|, v̂ sin|v|), tanh(a))   実部 → 高さ, 虚部 → 回転。e^z は 0 にも ∞ にもならず高さは開いた (−1, 1)
#   log: Lift (a, h) から log|z| = atanh(h) = ½(log(1 + h) − log(1 − h))、角度 θ = 実軸からの角（0〜π）, log z = log|z| + v̂ θ。
#     0（南極）は log(0) = 0 の約束（予約語）。北極（∞）には有限の log がない（実部 +∞ を返す）
#   べき z^p = |z|^p (cos pθ + v̂ sin pθ): 高さはラピディティを p 倍 tanh(p·atanh h)、向きは角度を p 倍。
#     べき結合性があるので 1 つの元のべきはどの代数でも順番・括り方によらない。
#     p > 0 は 0・1・∞ を動かさない。p < 0 は端を入れ替える（0 の側は擬似逆の約束で 0）。0⁰ = 1 と約束する。
#   負の実軸（θ = π, 虚部の向きが決まらない）は整数でない p で枝の切れ目: 向きは最初の虚の基底 e₁ と約束する（arg 0 = 0 と同じ流儀）。
#   1 成分（実数）では虚部がないので、負の数の整数でない p は実部 |z|^p cos(pπ) を返す。

def _sinc_mul(xp, v, nv):
    """v·sin|v|/|v|（|v| = 0 でも滑らか）。"""
    import numpy as np
    s = xp.sinc(nv / np.pi) if xp.__name__ == 'torch' else np.sinc(nv / np.pi)
    return v * s


def _sech(xp, y):
    e = xp.exp(-xp.abs(y)); return 2 * e / (1 + e * e)


def lift_exp(z):
    """Lift(e^z)（z は A 成分のまま; 実部がどれだけ大きくてもあふれない）。"""
    xp = _xp(z); a, v = z[..., :1], z[..., 1:]
    nv = _norm(xp, v)[..., None]
    rot = _cat(xp, [xp.cos(nv), _sinc_mul(xp, v, nv)])
    return _open(xp, _cat(xp, [_sech(xp, a) * rot, xp.tanh(a)]))


def _logsize(xp, a, h):
    """log|z| = ½(log(1 + h) − log(1 − h))、1 ± h は桁落ちなく。南極（0）は 0（log(0) = 0 の約束）。"""
    op, om = _op(xp, a, h), _om(xp, a, h)
    south, north = (op == 0), (om == 0)
    opn, omn = _where(xp, south, xp.ones_like(op), op), _where(xp, north, xp.ones_like(om), om)
    ls = 0.5 * (xp.log(opn) - xp.log(omn))
    return _where(xp, south, xp.zeros_like(op), _where(xp, north, xp.full_like(op, float('inf')), ls))


def _angle_axis(xp, a):
    """向き u = a/|a| の実軸からの角度 θ ∈ [0, π] と虚部の向き v̂（負の実軸では e₁ と約束）。"""
    m = _amax(xp, a); an = _safe_div(xp, a, m)
    u0, uv = an[..., :1], an[..., 1:]
    nv = _norm(xp, uv)[..., None]
    th = xp.arctan2(nv, u0) if xp.__name__ == 'torch' else __import__('numpy').arctan2(nv, u0)
    if uv.shape[-1] == 0:
        return th, uv
    e1 = _cat(xp, [xp.ones_like(uv[..., :1]), xp.zeros_like(uv[..., 1:])])
    vh = _where(xp, nv > 0, _safe_div(xp, uv, nv), e1)
    return th, vh


def lift_log(L):
    """log z を A 成分で（log|z| + v̂ θ, θ ∈ [0, π]）。0 → 0（log(0) = 0）。"""
    xp = _xp(L); a, h = _split(L)
    ls = _logsize(xp, a, h); th, vh = _angle_axis(xp, a)
    return _cat(xp, [ls, vh * th]) if vh.shape[-1] else ls


def lift_pow(L, p):
    """Lift(z^p)（実数 p）。高さはラピディティを p 倍、向きは角度を p 倍。0 と ∞ の扱いは上の約束。"""
    xp = _xp(L); a, h = _split(L)
    south, north = (_op(xp, a, h) == 0), (_om(xp, a, h) == 0)
    x = _where(xp, north, xp.zeros_like(h), 2 * _logsize(xp, a, h))       # log|z|²（= log n）; 両極は下で決める
    y = p * x / 2
    h2, sh = xp.tanh(y), _sech(xp, y)
    th, vh = _angle_axis(xp, a)
    if vh.shape[-1]:
        u2 = _cat(xp, [xp.cos(p * th), vh * xp.sin(p * th)])
    else:
        u2 = xp.cos(p * th)                                               # 実数: 負の数の整数でない p は実部
    out = _cat(xp, [sh * u2, h2])
    A = a.shape[-1]; ones = xp.ones_like(h)
    pole = lambda sgn: _cat(xp, [xp.zeros_like(a), sgn * ones])
    one = _cat(xp, [_cat(xp, [ones, xp.zeros_like(a[..., 1:])]) if A > 1 else ones, xp.zeros_like(h)])
    if p > 0:
        out = _where(xp, south, pole(-1), _where(xp, north, pole(1), out))
    elif p < 0:
        out = _where(xp, south | north, pole(-1), out)                    # 0⁻ᵖ は擬似逆で 0、∞⁻ᵖ = 0
    else:
        out = _where(xp, south | north | (out[..., -1:] == out[..., -1:]), one, out)   # 0⁰ = 1（どこでも 1）
    return _open(xp, out)


