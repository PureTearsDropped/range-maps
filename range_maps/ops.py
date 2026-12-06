# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""t ∈ [−1, 1) の上で閉じた演算 — n ∈ [0, ∞) の掛け算と足し算を、t = (n − 1)/(n + 1) の座標のまま行う。

  [0, ∞) は足し算と掛け算で閉じていて、三つの点は代数そのものが持つ:
      0 = 足し算の単位元・掛け算で吸い込む   → 始まり（届く）      t = −1
      1 = 掛け算の単位元                     → 基準               t = 0
      ∞ = 有限回の + と × では作れない        → 終わり（届かない）   t → 1

      n の世界        t の上の式                                           性質
      n₁ · n₂        t₁ ⊕ t₂ = (t₁ + t₂)/(1 + t₁t₂)                       単位元 0, −1 は吸い込む
      n₁ + n₂        t₁ ⊞ t₂ = (1 + t₁ + t₂ − 3t₁t₂)/(3 − t₁ − t₂ − t₁t₂)    単位元 −1, 分母 = (1−t₁)(1−t₂) + 2(1 − t₁t₂) > 0
      n^k（k = 1,2,…） tanh(k·atanh t) = ((1 + t)^k − (1 − t)^k)/((1 + t)^k + (1 − t)^k)   k が正の整数なら t = −1 でも何回でも微分できる
      1/n            −t、ただし t = −1（0）は −1                            擬似逆（a/0 = 0, ムーア＝ペンローズ）: 終わり 1 を作らない
      n₁/n₂          t₁ ⊖ t₂ = (t₁ − t₂)/(1 − t₁t₂)、ただし t₂ = −1 なら −1     同じ約束。これで ⊕・⊞・⊖・逆数が全部 [−1, 1) の中で閉じる
      n₁n₂/(n₁+n₂)   parallel = (t₁ + t₂ + 3t₁t₂ − 1)/(3 + t₁ + t₂ − t₁t₂)        並列の和。単位元 1（届かない）, −1 は吸い込む

  真偽値として読む（偽 −1 は確定して届く・どちらとも言えない 0・真 1 は開いた向きで届かない; 間は未決定, docs §7.1）: AND = ⊕（偽は吸い込む）, OR = ⊞（偽は単位元）,
  否定 = recip（偽の否定は偽 = 反証の裏は真ではない）。⊕ は ⊞ の上で分配し、逆は成り立たない（冪等でない = 証拠を積む半環）。
  recip は ⊞ と parallel を入れ替える（ド・モルガンの形）が、偽 −1 が入った所でだけ崩れる。

  どれも [−1, 1) の中で閉じた有理式（逆数を除く）で、クリップも正規化もいらない。numpy と torch のどちらでも動く。
  t を逆に n に戻すのは n = (1 + t)/(1 − t)（t = 1 は ∞ で、a/0 = 0 の規約で 0 と読まない — 届かない点なので呼ばない）。

  有限精度: t は 1 と −1 の近くで浮動小数点の間隔が一定なので、float32 では n ≳ 10⁷（float64 では ≳ 10¹⁵）で 1 の一つ手前に止まる
  （どの演算も丸めで終わり 1 には届かせない: 結果を「1 より小さい最大の数」で止め、対の a = 1 − t は最小の正の数で止める）。
  場所で式を変える（意味は同じ）: 打ち消しが起きる所だけ、⊞ は両方正なら 1 − t から・べきは全域で tanh(k·atanh t)（大きな k でもあふれない）・並列は −(−t₁ ⊞ −t₂)・
  t_of_n は ∞ だけ 1 − 2/(n + 1)。60 桁の計算と比べ、どの演算も場所によらず入力の丸めで避けられない誤差のおよそ 2 倍以内。
  補助座標の対 P = (a, b) = (1 − t, 1 + t) = (2/(n + 1), 2n/(n + 1))（a + b = 2, n = b/a）で持つと、大きな n は小さな a、小さな n は
  小さな b として相対精度のまま持てる（float32 で 10^±38 まで, その先は非正規数で精度が落ち 10^±45 で a = 0 か b = 0 = 端そのもの）。
  対の演算は正の数の掛け算と足し算だけで、引き算（桁落ち）がない:
      pmul   (2a₁a₂, 2b₁b₂)/(a₁a₂ + b₁b₂)                         n₁·n₂
      padd   (2a₁a₂, 2(a₁b₂ + a₂b₁))/(a₁a₂ + a₁b₂ + a₂b₁)            n₁ + n₂
      ppow   (2aᵏ, 2bᵏ)/(aᵏ + bᵏ)                                  n^k（k は正の整数）
      pparallel (b₁a₂ + b₂a₁, b₁b₂) を割り直す                       n₁n₂/(n₁ + n₂)
      precip (b, a)                                                1/n（0 の逆数は 0 のまま; 終わりは a の最小の正の数 = 一つ手前で表す）
  残る誤差は演算ごとの相対誤差 ε（積み重なる）と、表せる範囲の外での端の一つ手前へのつぶれ。a = 0 と b = 0 を掛ける（∞ × 0）は近づき方の情報が
  丸めで消えた後の形なので値が決まらない — 0（始まり）と約束する（測度論の 0·∞ = 0、a/0 = 0 と同じ流儀: 届く点が届かない点を吸い込む）。
  遠さを残したいなら range_maps.proj の指数つき（∞ も 0 もちょうどには落ちないので、積が計算で出る）。
"""
from ._backend import _xp, _below, _floor_tiny, _const
from . import _backend as _B


def t_of_n(n):
    """n ∈ [0, ∞) → t = (n − 1)/(n + 1) ∈ [−1, 1)。"""
    xp = _xp(n); fin = n < float('inf')                                             # 有限なら (n − 1)/(n + 1)（n − 1 が正確）、∞ だけ 1 − 2/(n + 1)
    nf = xp.where(fin, n, xp.ones_like(n))
    return _below(xp.where(fin, (nf - 1) / (nf + 1), 1 - 2 / (n + 1)))


def _n_of_t(t):
    """計算用: t ∈ [−1, 1) → n = (1 + t)/(1 − t)（いつも有限; 終わりの一つ手前は有限の大きな数）。"""
    return (1 + t) / (1 - t)


def n_of_t(t):
    """読み出し用: t ∈ [−1, 1) → n = (1 + t)/(1 − t)。ただし終わりの一つ手前（その型で 1 より小さい最大の数）は ∞ と読む:
    t の形ではそこが「この値か、それより大きい」をまとめた一区画なので、有限の一点として見せると大きな値が黙って小さく化ける
    （float64 なら 1.3e308 が 1.8e16 に）。∞ = その型の最大の値より大きい。計算の途中では _n_of_t を使う。"""
    xp = _xp(t); n = _n_of_t(t)
    last = t >= _below(xp.ones_like(t))
    return xp.where(last, xp.full_like(n, float('inf')), n)


def oplus(t1, t2):
    """n₁·n₂ の t（掛け算 = 関係を繋ぐ）。0 × ∞（−1 と 1, 丸めで端に落ちた後だけ起きる）は 0（始まり, −1）と約束する。"""
    xp = _xp(t1 * t2); den = 1 + t1 * t2; bad = den == 0
    return _below(xp.where(bad, -xp.ones_like(den), (t1 + t2) / xp.where(bad, xp.ones_like(den), den)))


def boxplus(t1, t2):
    """n₁ + n₂ の t（足し算）。両方が正（1 の近くで分子・分母が両方 0 に近づき桁落ちする所）は a = 1 − t, b = 1 + t で
    t = (b₁a₂ + b₂a₁ − a₁a₂)/(b₁a₂ + b₂a₁ + a₁a₂)、それ以外は t の式のまま（−1 ⊞ t = t がちょうど成り立つ）。"""
    xp = _xp(t1 * t2); t1, t2 = _below(t1), _below(t2)                               # 入力がちょうど 1（範囲の外）でも精度の上限として受け取る
    a1, b1, a2, b2 = 1 - t1, 1 + t1, 1 - t2, 1 + t2
    s, q = b1 * a2 + b2 * a1, a1 * a2
    near = (t1 > 0) & (t2 > 0)
    # それ以外: 分子 1 + t₁ + t₂ − 3t₁t₂ は結果が基準に近いと打ち消す → 積を誤差なしに分け、3 = 1 + 2 として補正つきで足す
    p, e = _B._two_prod(t1, t2); one = xp.ones_like(t1 * t2)
    num = _B._sum_c([one, t1 + 0 * t2, t2 + 0 * t1, -p, -2 * p, -e, -2 * e])
    out = xp.where(near, (s - q) / (s + q), num / (3 - t1 - t2 - t1 * t2))
    out = xp.where(t1 == -1, t2 + 0 * t1, xp.where(t2 == -1, t1 + 0 * t2, out))         # 0 は和の単位元: −1 ⊞ t = t をちょうど（補正つきの式は分母の丸めで 1 ulp ずれた）
    return _below(out)


def tpow(t, k):
    """n^k の t（k は正の整数）。"""
    if int(k) != k or k < 1:
        raise ValueError('k は正の整数（それ以外の n^k は n = 0 で滑らかでない）')
    if int(k) == 1:                                                                # 恒等: −1 でも傾き 1 のまま（分岐で 0 にしない）
        return _below(t)
    xp = _xp(t); k = int(k); t = _below(t); start = t == -1                       # 全域で tanh(k·atanh t)（(1 ± t)ᵏ を作らないのであふれない）
    #                                                                                k ≥ 2 の −1 での傾きは数学的にも 0（1 + t が k 乗で効く）
    ts = xp.where(start, xp.zeros_like(t), t)                                      # 始まり −1 だけ別に（atanh(−1) = −∞ の勾配を出さない）
    return _below(xp.where(start, -xp.ones_like(t), xp.tanh(k * xp.arctanh(ts))))


def recip(t):
    """1/n の t = −t。0（t = −1）の逆数は擬似逆で 0（−1 のまま; 届かない終わり 1 を作らない）。t = −1 の一点だけ連続でない。"""
    xp = _xp(t); return xp.where(t == -1, t, -t)


def ominus(t1, t2):
    """n₁/n₂ の t = (t₁ − t₂)/(1 − t₁t₂)。0 で割る（t₂ = −1）は擬似逆の約束で 0（−1）。"""
    xp = _xp(t1 * t2); bad = t2 == -1; den = 1 - t1 * t2
    return _below(xp.where(bad, -xp.ones_like(den), (t1 - t2) / xp.where(bad | (den == 0), xp.ones_like(den), den)))


def parallel(t1, t2):
    """n₁n₂/(n₁ + n₂) の t（並列の和, 1/(1/n₁ + 1/n₂)）= (t₁ + t₂ + 3t₁t₂ − 1)/(3 + t₁ + t₂ − t₁t₂)。
    単位元は届かない 1、−1 は吸い込む（0 と何を並べても 0; 両方 −1 も −1）。t > −1 では recip で ⊞ と入れ替わる:
    recip(t₁ ⊞ t₂) = parallel(recip t₁, recip t₂)。−1 が入るとこの対応だけ崩れる（−1 の逆数は −1 なので）。"""
    xp = _xp(t1 * t2); t1, t2 = _below(t1), _below(t2)                               # 入力の 1 は精度の上限として（−1 に反転して ⊞ の単位元にしない）
    start = (t1 == -1) | (t2 == -1)                                                    # 偽 −1 は吸い込む
    return _below(xp.where(start, -xp.ones_like(t1 * t2), -boxplus(-t1, -t2)))         # recip の双対 −(−t₁ ⊞ −t₂): ⊞ はどの場所でも精度が良い


def scale(t, c):
    """c·n（c > 0 の定数を掛ける）。"""
    return oplus(t, t_of_n(c))


def shift(t, c):
    """n + c（c ≥ 0 の定数を足す）。"""
    return boxplus(t, t_of_n(c))


# ---------------------------------------------------------------- 補助座標の対 P = (a, b) = (1 − t, 1 + t)（最後の軸が 2）
def _pair(xp, a, b):
    return xp.stack([a, b], -1)


def pair_of_n(n):
    """n → (2/(n + 1), 2n/(n + 1))。n ≥ 1 では b = 2/(1 + 1/n) として ∞ も (0, 2) に。"""
    xp = _xp(n); big = n >= 1; ns = xp.where(big, n, xp.ones_like(n)); nl = xp.where(big, xp.zeros_like(n), n)
    a = _floor_tiny(2 / (n + 1))                                              # ∞ でも a を 0 にしない（終わりの一つ手前）
    b = xp.where(big, 2 / (1 + 1 / ns), 2 * nl / (nl + 1))                 # 使わない側に ∞ を入れない
    return _pair(xp, a, b)


def pair_of_t(t):
    xp = _xp(t); t = _below(t); return _pair(xp, 1 - t, 1 + t)                      # 入力の 1 は精度の上限として


def t_of_pair(P):
    return _below((P[..., 1] - P[..., 0]) / (P[..., 0] + P[..., 1]))


def logn_of_pair(P):
    """log n = log b − log a（a = 0 で +∞、b = 0 で −∞）。"""
    xp = _xp(P); return xp.log(P[..., 1]) - xp.log(P[..., 0])


def _ratio(xp, a, b):
    """(a, b) を a + b = 2 に。両方 0（∞ × 0 など）は 0 = (2, 0) と約束する。"""
    s = a + b; bad = s == 0; ss = xp.where(bad, xp.ones_like(s), s)
    return _pair(xp, xp.where(bad, 2 * xp.ones_like(a), _floor_tiny(2 * a / ss)), xp.where(bad, xp.zeros_like(b), 2 * b / ss))


def pmul(P1, P2):
    xp = _xp(P1); return _ratio(xp, P1[..., 0] * P2[..., 0], P1[..., 1] * P2[..., 1])


def padd(P1, P2):
    """n₁ + n₂ = (a₁a₂, a₁b₂ + a₂b₁) を割り直す。a₁a₂ を作る前に s = max(a₁, a₂) で割る（対は共通の数で割っても値が同じ;
    両方が終わりに近いと a₁a₂ がアンダーフローするが、結果の a ≈ a₁a₂/(a₁ + a₂) は表せるので途中で落とさない）。"""
    xp = _xp(P1); a1, b1, a2, b2 = P1[..., 0], P1[..., 1], P2[..., 0], P2[..., 1]
    s = _const(xp.maximum(a1, a2)); ok = s > 0; ss = xp.where(ok, s, xp.ones_like(s)); r1, r2 = a1 / ss, a2 / ss   # 縮める数は比に効かない（勾配を流さない）
    return _ratio(xp, xp.where(ok, a1 * r2, a1 * a2), xp.where(ok, r1 * b2 + r2 * b1, a1 * b2 + a2 * b1))


def ppow(P, k):
    if int(k) != k or k < 1:
        raise ValueError('k は正の整数')
    xp = _xp(P); a, b = P[..., 0], P[..., 1]; m = _const(xp.maximum(a, b))        # 大きいほうで割ってから（1 以下のべきなのであふれない）
    return _ratio(xp, (a / m) ** int(k), (b / m) ** int(k))


def pparallel(P1, P2):
    """並列の和 n₁n₂/(n₁ + n₂) を対で: (b₁a₂ + b₂a₁, b₁b₂) を割り直す（正の数の積と和だけ; 0 は吸い込む）。"""
    xp = _xp(P1); a1, b1, a2, b2 = P1[..., 0], P1[..., 1], P2[..., 0], P2[..., 1]
    s = _const(xp.maximum(b1, b2)); ok = s > 0; ss = xp.where(ok, s, xp.ones_like(s)); r1, r2 = b1 / ss, b2 / ss   # b₁b₂ を作る前に max(b₁, b₂) で割る（padd の双対）
    return _ratio(xp, xp.where(ok, r1 * a2 + r2 * a1, b1 * a2 + b2 * a1), xp.where(ok, b1 * r2, b1 * b2))


def precip(P):
    """1/n = (b, a) の入れ替え。0 = (2, 0) の逆数は擬似逆で 0 のまま。"""
    xp = _xp(P); zero = P[..., 1] == 0
    return _pair(xp, xp.where(zero, P[..., 0], P[..., 1]), xp.where(zero, P[..., 1], P[..., 0]))


def pscale(P, e):
    """n^e（e は任意の実数）を対の上で: e > 0 は (a^e, b^e) を割り直し（大きいほうで割ってからなのであふれない）、e < 0 は逆数のべき、e = 0 は 1（0⁰ = 1）。
    割り算なしで端をちょうど保つ: 始まり 0 = (2, 0) は e ≠ 0 で始まりのまま（e < 0 は擬似逆: 0 の逆数は 0）。
    n = 0 で滑らかなのは e = 1 だけ（|e| < 1 は傾きが無限大; 滑らかさが要るなら正の整数の ppow）。"""
    xp = _xp(P)
    if e == 0:
        return _pair(xp, xp.ones_like(P[..., 0]), xp.ones_like(P[..., 1]))
    if e < 0:
        P, e = precip(P), -e
    a, b = P[..., 0], P[..., 1]; m = _const(xp.maximum(a, b))
    return _ratio(xp, (a / m) ** e, (b / m) ** e)


def pdiv(P1, P2):
    """n₁/n₂（0 で割ると 0）。"""
    return pmul(P1, precip(P2))
