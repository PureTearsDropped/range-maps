# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""向き（単位球の上の点）の写像 — 多元数のベクトル（最後の軸 = 成分, 0 番 = 実部）を「大きさ」と「向き」に分け、
小さな値を足さずに扱う。

  polar_g(z) = z·log(1 + 1/|z|)
      大きさだけを NapierG で写し（|z| → g(|z|) = |z|·log(1 + 1/|z|) ∈ [0, 1)）、向きはそのまま。g(r)/r = log(1 + 1/r) なので
      ÷|z| も log|z| も現れない。z = 0 は 1/0 = 0（a/0 = 0 の規約）→ log 1 = 0 → 出力 0。網の活性化に使える。
      複素数なら PolarMap(Positive 尺度 1, NapierG) と同じ写像。
      注意: 原点では微分できない（ヤコビアンが log(1/|z|) で発散, 2 階は 1/|z|）。torch の勾配は z = 0 で 0 を返すが、それは規約の値。

  polar_tanh(z) = z·tanh(log|z|) = z·(|z|² − 1)/(|z|² + 1)
      掛ける数 t = tanh(log|z|) ∈ [−1, 1) が「0 で始まり（届く）・基準 1・∞ は限りなく続く」を −1・0・1 へ移す
      （|z|² の写し先 Tanh そのもの: t = Tanh.forward(log |z|²)）。t < 0（|z| < 1）は向きが反転する。
      成分の有理式で分母 ≥ 1、√ を使わないので全域で何回でも微分できる（原点のまわりでは −z とほぼ同じ）。
      基準 |z| = 1 が 0 になるので、足し算の b なしで「半径 1 より上か下か」を作れる（回転と同じだけ回る網でも使える）。

  Lift — A 成分のベクトルを A+1 次元の単位球へ持ち上げる（立体射影の逆, 射影の中心 = 北極 = ∞）。
      forward(z) = (2z/(1 + |z|²), (|z|² − 1)/(|z|² + 1))  高さ = tanh(log|z|): z = 0 → 南極 −1（届く）・|z| = 1 → 赤道 0・∞ → 北極 1（届かない）
      inverse(n) = n[:A]/(1 − 高さ)。北極は a/0 = 0 で 0 と読み outside = 1。全域で何回でも微分できる。
      浮動小数の限界: float64 では |z| ≳ 1e8（float32 では ≳ 6e3）で高さが 1 に丸まり、北極（外）と読まれる。
      |z|² があふれても（float32 で |z| ≳ 2e19, 浮動小数の最大値の近くまで）値にも勾配にも NaN を出さない: w = 1/(½|z|² + ½) で計算する。
      Stereo.to_dir と同じ球（高さの符号と置き場所だけ違う: Lift の高さ = −Stereo の 0 番, Lift の残り = Stereo の残り）。

  Stereo — 向きを立体射影の座標 v ∈ ℝ^{M−1} で持つ（射影の中心 = 実軸の逆向き −1 の点）。
      to_dir(v)  n = ((1 − |v|²), 2v) / (1 + |v|²)（分母 ≥ 1）
      |v| = tan(φ/2)（φ = 実軸からの角, 0 ≤ φ < π）, v の向き = 回転の軸（虚部の向き）。
          v = 0      → φ = 0（実軸の向き, 届く）        f = 1
          |v| = 1    → φ = π/2（直交 = 自己関係）       f = 2
          |v| → ∞    → φ → π（逆向き, 届かない = 外）   f → e
      |v| は写し先 HalfAngle（θ = 2·arctan n）の n の顔そのもの: angle(v) = HalfAngle.forward(log|v|)。
      角の f・g は g_of_n(|v|) = |v|·log(1 + 1/|v|)（v = 0 で 0）。
      of_vector(z)  ベクトル z（単位でなくてよい）→ v = Im z / (|z| + Re z)。z = 0 は 0/0 = 0 で v = 0（予約語 arg 0 = 0 と同じ読み）。
                    負の実軸の上（φ = π）は分母 0 で、v = 0 と読み outside = 1 を立てる（a/0 = 0 は φ = 0 と同じ点に落とすため）。
      ネットワークで角を学ぶなら、出口の虚部をそのまま v と読めば π には構造上届かない（割り算なし）。
numpy と torch のどちらでも動く。
"""
import math
from .faces import _xp, _where, g_of_n
from .targets import HalfAngle


def _norm(xp, v):
    """|v|。v = 0 では 0 で、torch でもそこの勾配は 0（√ の傾き ∞ × 0 の NaN を出さない）。"""
    s = (v * v).sum(-1)
    nz = s > 0
    return _where(xp, nz, xp.sqrt(_where(xp, nz, s, xp.ones_like(s))), xp.zeros_like(s))


def _safe_div(xp, a, b):
    """a / b、ただし b = 0 では 0（a/0 = 0 の規約）。torch でも勾配が NaN にならない。"""
    nz = b != 0
    return _where(xp, nz, a / _where(xp, nz, b, xp.ones_like(b)), xp.zeros_like(a))


def polar_g(z):
    """z·log(1 + 1/|z|)（最後の軸が成分）。大きさ → g(|z|) ∈ [0, 1)、向きはそのまま、z = 0 → 0。"""
    xp = _xp(z)
    r = _norm(xp, z)[..., None]
    nz = r > 0
    rs = _where(xp, nz, r, xp.ones_like(r))
    return z * _where(xp, nz, xp.log1p(1.0 / rs), xp.zeros_like(r))


def polar_tanh(z):
    """z·(|z|² − 1)/(|z|² + 1)（最後の軸が成分）= z·tanh(log|z|)。0 → 0、全域で滑らか。"""
    w = _w(z)
    return z - z * w                                                    # = z·(s − 1)/(s + 1)。|z|² があふれても値・勾配に NaN を出さない


def _w(z):
    """w = 2/(|z|² + 1) を 1/(½|z|² + ½) で（2 倍を後で掛けない: 勾配が浮動小数の最大値の近くであふれないように）。"""
    return 1 / (0.5 * (z * z).sum(-1)[..., None] + 0.5)


def _cat(xp, parts):
    return xp.cat(parts, -1) if xp.__name__ == 'torch' else xp.concatenate(parts, -1)


class Lift:
    name = 'Lift（A+1 次元の単位球へ持ち上げる, 高さ = tanh(log|z|)）'
    ends, self_value = (-1.0, 1.0), 0.0                                 # 高さ: 0 で −1（届く）・|z| = 1 で 0・∞ で 1（届かない）

    @staticmethod
    def forward(z):
        xp = _xp(z)
        w = _w(z)
        return _cat(xp, [z * w, 1 - w])

    @staticmethod
    def height(z):
        return 1 - _w(z)[..., 0]

    @staticmethod
    def inverse(n):
        xp = _xp(n)
        return _safe_div(xp, n[..., :-1], (1 - n[..., -1])[..., None])

    @staticmethod
    def outside(n):
        """北極（高さ 1 = ∞）で 1。"""
        xp = _xp(n); h = n[..., -1]
        return _where(xp, h == 1, xp.ones_like(h), xp.zeros_like(h))


class Stereo:
    name = 'Stereo（π の点から射影した向きの座標）'
    self_value = 1.0                                                    # |v| = 1 = 直交 = f 2

    @staticmethod
    def to_dir(v):
        xp = _xp(v)
        s = (v * v).sum(-1)[..., None]
        return xp.concatenate([1 - s, 2 * v], -1) / (1 + s) if xp.__name__ != 'torch' else xp.cat([1 - s, 2 * v], -1) / (1 + s)

    @staticmethod
    def of_vector(z):
        xp = _xp(z)
        den = (_norm(xp, z) + z[..., 0])[..., None]
        return _safe_div(xp, z[..., 1:], den)

    @staticmethod
    def outside(z):
        """φ = π（負の実軸の上, z ≠ 0）で 1。"""
        xp = _xp(z)
        r = _norm(xp, z)
        return _where(xp, (r > 0) & (r + z[..., 0] == 0), xp.ones_like(r), xp.zeros_like(r))

    @staticmethod
    def tan_half(v):
        return _norm(_xp(v), v)

    @staticmethod
    def angle(v):
        """φ = 2·arctan|v| ∈ [0, π)。"""
        return 2 * _xp(v).arctan(Stereo.tan_half(v))

    @staticmethod
    def g(v):
        return g_of_n(Stereo.tan_half(v))

    @staticmethod
    def f(v):
        return _xp(v).exp(Stereo.g(v))
