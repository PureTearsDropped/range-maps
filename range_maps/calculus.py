# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""掛け算の世界の微分と積分（非ニュートン微積分 / 積の積分）— 差を比に、和を積に取り替える。

  スカラー（n > 0, t の座標）:
    対数微分        (log n)′ = n′/n。t の座標では「ラピディティ 2·atanh t の普通の微分」。隣どうしの比 t_{k+1} ⊖ t_k から読む
    積の積分        n(x) = n(0)·exp(∫ r dx)（Volterra）。t の座標では t ← t ⊕ tanh(r·dx/2) を足し続けるだけで、[−1, 1) から出ない
    この世界の「直線」は指数関数 C·e^{kx}（対数微分が一定）。x も比で測れば log-log の傾き（弾性）、べき乗則が直線

  多元数（非可換）: 微分が左右二つに分かれ、積分は順序つきの指数（経路順序積）
    体の側（右）    ω = F⁻¹ F′      F′ = F ω       離散: F_{k+1} = F_k · e^{ω_k dx}
    外の側（左）    Ω = F′ F⁻¹      F′ = Ω F       離散: F_{k+1} = e^{Ω_k dx} · F_k
    回転（単位四元数）なら ω は体に固定した座標の角速度、Ω は外から見た角速度。円環の積やループ（ホロノミー）はこの積分の離散版。
    積分は Lift の座標のまま（lift_exp で一歩を作り lift_mul で掛ける）なので、どこまで積分しても有界。
    一歩の指数は e^{ω dx}（中点の ω を使うと 2 次の精度）。逆元は共役による逆元（0 で割ると 0）。
numpy と torch のどちらでも動く。
"""
from ._backend import _xp, _cat
from .ops import ominus, oplus
from .hyper import lift_exp, lift_log, lift_mul, lift_inv, lift, unlift, cd_prod, cd_inv


# ---------------------------------------------------------------- スカラー（t の座標）
def log_deriv_t(t, dx):
    """並んだ t（最後の軸）から対数微分 (log n)′ を中心差分で（隣の比 t_{k+1} ⊖ t_{k−1} の log / 2dx）。長さは 2 短い。"""
    xp = _xp(t); q = ominus(t[..., 2:], t[..., :-2])                    # n_{k+1}/n_{k−1} の t
    return (xp.log1p(q) - xp.log1p(-q)) / (2 * dx)


def product_integral_t(rate, dx, t0):
    """対数微分 rate（最後の軸）を積の積分して t の並びを返す（中点則; t ← t ⊕ tanh(r·dx/2)）。長さは rate + 1。"""
    xp = _xp(rate); out = [t0 * xp.ones_like(rate[..., 0])]
    mid = (rate[..., 1:] + rate[..., :-1]) / 2
    for k in range(mid.shape[-1]):
        out.append(oplus(out[-1], xp.tanh(mid[..., k] * dx / 2)))
    return xp.stack(out, -1)


# ---------------------------------------------------------------- 多元数
def log_deriv(F, dx, side='right'):
    """並んだ多元数 F（軸 −2 が時間, 最後の軸が成分）から左右の対数微分を中心差分で。
    side='right': ω_k = log(F_{k−1}⁺ F_{k+1}) / 2dx（体の側）、'left': Ω_k = log(F_{k+1} F_{k−1}⁺) / 2dx（外の側）。長さは 2 短い。"""
    a, b = F[..., :-2, :], F[..., 2:, :]
    step = cd_prod(cd_inv(a), b) if side == 'right' else cd_prod(b, cd_inv(a))
    return lift_log(lift(step)) / (2 * dx)


def ordered_exp(w, dx, F0, side='right'):
    """順序つきの指数（積の積分）: 一歩ごとに e^{w dx} を右（'right': F ← F e^{w dx}）か左から掛ける。Lift の座標で返す（長さ +1）。
    w は軸 −2 が時間。中点の w を使う。"""
    xp = _xp(w); L = [lift(F0)]
    mid = (w[..., 1:, :] + w[..., :-1, :]) / 2
    for k in range(mid.shape[-2]):
        E = lift_exp(mid[..., k, :] * dx)
        L.append(lift_mul(L[-1], E) if side == 'right' else lift_mul(E, L[-1]))
    return xp.stack(L, -2)
