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

  一般化（積の決まりそのもの）: n の上の双線形な積 (x·y)_g = Σ C[a, b, g] n_a n_b は、C ≥ 0 なら箱から出ず、
  各 (a, b) で Σ_g C[a, b, g] = 1（行き先の配分）なら総量がちょうど掛け算（大きさと向きが分かれ、零因子なし）。成分の数は何個でもよい。
  C が 0/1 で、a を固めても b を固めても並べ替えになる表（ラテン方陣 = 準群）なら、頂点（0 が一つ・残り −1 = 基底）どうしの積が頂点で向きがぼやけない。
  ケイリー＝ディクソン代数はその特別な場合（符号を成分に入れると Q₈・八元数のループ 16・セデニオンのループ 32）で、任意の群・ループも table_of で入る。
  頂点でない配分の C は確率的な積で、掛けるたびに向きが混ざる。法則は C の条件として読める（table_laws）。

  分けた形（sv_factor・sv_mul_f・sv_unfactor）: 大きさは補助座標の対、向きは配分のまま掛けるので、深い鎖でも途中で n を作らず極に丸まらない。
  法則は写した値では元の代数どおりだが、箱の中の表現でも保たれるとは限らない: 各 (a, b) が一つの行き先だけを持つ表（ケイリー＝ディクソン・群・
  ループ・係数 0/1 の行列）では保たれる（八元数の交代性 x(xy) = (xx)y も箱の中で成り立つ）が、基底を替えて係数が混ざった結合的な代数
  （乱数の基底の 2×2 行列）は箱の中では結合しない。同じ値を表す箱のベクトルが、打ち消された分 c の違いで複数あるため。
  負の係数（打ち消し）のある代数: table_signed は任意の実数の構造定数を、成分を 2 倍にした負でない表にする（写すと元の積）。
  そのとき増幅 s(a, b) = Σ_g |c| が組ごとに違い、大きさが向きに依存する（sv_mul_f はその倍率も扱う）。
  構造定数の数: 一般の C は m³ 個。整数の表（ラテン方陣など）なら m² 個で、積も各 g に集まる項を足すだけ（O(m²)）。

  有界性: sv_mul・sv_factor・sv_mul_f（対）・sv_unfactor は途中で n を作らず、どの値も [−1, 1)（対の a = 1 − t は 0 にしない）に収まる。
  届かない終わり 1 には丸めでも届かず、その一つ手前で止まる（float64 で総量 ≳ 10¹⁵ の t, 対では ≳ 10³⁰⁸）。そこから先も NaN にならない
  （1 の一つ手前に止まった成分は向きのほとんどを持つ）。有界でないのは sv_factor(x, log=True) だけ（深さを優先するときに選ぶ）。
  log と exp（sv_log・sv_log_tp・sv_exp）: log n は n = 1 でつながった鏡像の 2 本なので、大きさ |log n| と向き（符号）の組 = 基底 ±e₀ の
  符号つきベクトルの分けた形で持つ（逆数 = 向きの ± の入れ替え; log 0 = 0 は予約語）。
  numpy と torch のどちらでも動く。
"""
import numpy as np
from ._backend import _xp, _cat, _safe_div, _like, _below, _floor_tiny
from .ops import t_of_n, n_of_t, _n_of_t, boxplus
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


def _softplus(xp, x):
    if xp.__name__ == 'torch':
        import torch
        return torch.nn.functional.softplus(x)
    return np.logaddexp(0, x)


def sv_of(z, beta=None):
    """多元数 z（最後の軸が A 成分）→ 符号つき真偽値ベクトル（2A 成分）。
    beta = None: 正の部分は +e_k、負の部分は −e_k に置き、反対側は偽 −1（max(z, 0) なので原点で滑らかでない）。
    beta > 0: n₊ = softplus(βz)/β, n₋ = softplus(−βz)/β。softplus(u) − softplus(−u) = u なので sv_value は z にちょうど戻り、
      何回でも微分できる。代わりに両側に打ち消される分 c = softplus(−β|z|)/β（原点で log 2/β）が残る。β → ∞ で beta = None に近づく。"""
    xp = _xp(z)
    if beta is None:
        zero = xp.zeros_like(z)
        return t_of_n(_cat(xp, [xp.where(z > 0, z, zero), xp.where(z < 0, -z, zero)]))
    return t_of_n(_cat(xp, [_softplus(xp, beta * z) / beta, _softplus(xp, -beta * z) / beta]))


def _size_pair(xp, N):
    """大きさ N ≥ 0 → 対 (2/(N + 1), 2N/(N + 1))（N が小さくても大きくても相対精度のまま）。"""
    one = xp.ones_like(N); den = N + 1
    return _cat(xp, [_floor_tiny((2 * one / den)[..., None]), (2 * N / den)[..., None]])


def _log_factored(xp, z, zero, beta, log):
    """log n = z（符号つき）から、符号つきベクトル（+e₀, −e₀）の分けた形 (S, d)。zero: log n = 0 として扱う要素（log 0 = 0 の予約語）。
    z は符号つきのまま渡す（|z| と符号に分けてから組むと、z = 0 で |·| の勾配 0 が入り、softplus の滑らかさが消える）。"""
    z = xp.where(zero, xp.zeros_like(z), z)
    if beta is None:                                                                  # 向きは頂点: 正なら (1, 0)・負なら (0, 1)・0 なら全部偽（向き 0）
        zero_ = xp.zeros_like(z); p, m = xp.where(z > 0, z, zero_), xp.where(z < 0, -z, zero_)
    else:                                                                             # softplus で分ける: n± = softplus(±βz)/β（差はちょうど z, 何回でも微分できる）
        p, m = _softplus(xp, beta * z) / beta, _softplus(xp, -beta * z) / beta
    N = p + m; d = _cat(xp, [_safe_div(xp, p, N)[..., None], _safe_div(xp, m, N)[..., None]])
    if log:
        return xp.log(N), d
    return _size_pair(xp, N), d


def _log_ratio(xp, x, y):
    """log((y + x)/(y − x))（|x| < y）を符号つきのまま滑らかに: x ≥ 0 は log1p(2x/(y − x))・x < 0 は −log1p(−2x/(y + x))
    （どちらの側も端に近い方の差を直接使うので相対精度のまま; 境目 x = 0 での微分も 2/y で一致）。"""
    zero = xp.zeros_like(x); pos = x >= 0
    xp_, xm = xp.where(pos, x, zero), xp.where(pos, zero, x)                          # 選ばれない枝にも安全な値だけを渡す（torch の where は NaN の勾配を混ぜる）
    return xp.where(pos, xp.log1p(2 * xp_ / (y - xp_)), -xp.log1p(-2 * xm / (y + xm)))


def sv_log(t, beta=None, log=False):
    """n（t ∈ [−1, 1) の値）→ log n の符号つき真偽値ベクトル（基底 +e₀, −e₀）を分けた形 (S, d) で。
    log は n = 1 でつながった鏡像の 2 本（t < 0 で負・t ≥ 0 で正, log(1/n) = −log n = 向きの ± の入れ替え）なので、
    大きさ |log n| = 2 atanh|t| と向き（符号）の組で持つ。S = 大きさの対（log=True なら log 大きさ）、d = 向き（和 1, 0 のときは全部 0）。
    beta = None: 向きは頂点（t = 0 で滑らかでない）。beta > 0: sv_of と同じ softplus の分け方（何回でも微分できる; 原点で両側に log 2/β
      が打ち消し合うので、n = 1 のすぐそばの log n は相対精度ではなく絶対精度 ≈ eps·log 2/β になる）。
    t = −1（n = 0）は log 0 = 0（予約語: 級数 Σ(1/k)((n − 1)/n)^k が a/0 = 0 で項ごとに 0）として大きさ 0。exp で戻すと n = 1（予約語の代金）。
    t のままでは端のそばの精度が t の丸めで決まる（float64 で |log n| ≈ 37 まで）。遠い値は sv_log_tp（射影の 3 領域の形）から。"""
    xp = _xp(t); zero = t <= -1
    z = _log_ratio(xp, xp.where(zero, xp.zeros_like(t), t), xp.ones_like(t))          # 2 atanh t = log((1 + t)/(1 − t))
    return _log_factored(xp, z, zero, beta, log)


def sv_log_tp(P, beta=None, log=False):
    """射影化した 3 領域の形 (u, v, r)（range_maps.triproj）→ sv_log と同じ分けた形。端からの距離 |u|/v を直接使うので、
    t では 1 に丸まる遠い値（|log n| が数百・数千）でも相対精度のまま: 端 |log n| = log(2v − |u|) − log|u|・真ん中 log((v + u)/(v − u))。"""
    u, v, r = P; xp = _xp(u); au = xp.abs(u); one = xp.ones_like(au)
    end = r != 0; zero = (r == -1) & (u == 0)
    L_end = xp.log(2 * v - au) - xp.log(xp.where(au > 0, au, one))
    z_end = xp.where(r == 1, L_end, -L_end)
    z = xp.where(end, z_end, _log_ratio(xp, xp.where(end, xp.zeros_like(u), u), v))
    return _log_factored(xp, z, zero, beta, log)


def sv_log_tri(T, beta=None, log=False):
    """3 領域の形 (s, r)（range_maps.tri）→ sv_log と同じ分けた形。log n = logn_of_tri（真ん中 log1p(s) − log1p(−s)・端 log e − log(2 − e)）で、
    n ≈ 1 のそばも両端も相対精度。始まり 0 は log 0 = 0（予約語）。"""
    from .tri import logn_of_tri, _is_zero
    xp = _xp(T[0]); zero = _is_zero(T)
    with np.errstate(divide='ignore') if xp is np else _nullctx():
        z = logn_of_tri(T)
    return _log_factored(xp, xp.where(zero, xp.zeros_like(z), z), zero, beta, log)


def sv_exp(f, pair=False, form=None):
    """sv_log の逆: 符号つきベクトルの分けた形 (S, d)（基底 +e₀, −e₀）の値 z → n = e^z。form: 't'（既定）・'pair'（対 (1 − t, 1 + t);
    pair=True と同じ）・'tri'（3 領域の形: n ≈ 1 のそばは tanh(z/2), 端は 2σ(∓z) で、どこでも相対精度）。
    z = N(d₊ − d₋)。対は (2σ(−z), 2σ(z))（σ はロジスティック関数）で、t に丸めると 1 に届くほど大きい z でも端からの距離を保つ。"""
    S, d = f; xp = _xp(d)
    if S.ndim == d.ndim - 1: N = xp.exp(S)
    else: a, b = S[..., 0], S[..., 1]; N = b / a
    z = N * (d[..., 0] - d[..., 1])
    form = 'pair' if pair else (form or 't')
    if form == 'tri':
        from .tri import tri_of_logn
        return tri_of_logn(z)
    if form == 'pair':
        return _cat(xp, [_floor_tiny((2 * _sigmoid(xp, -z))[..., None]), (2 * _sigmoid(xp, z))[..., None]])
    return _below(xp.tanh(z / 2))


def _sigmoid(xp, x):
    return xp.exp(-_softplus(xp, -x))


def sv_sign_abs(x):
    """符号つきベクトル（±e₀）→ (符号 −1・0・1, |z| = |n₊ − n₋| の 3 領域の形)。打ち消しは tri_diff（領域ごとの式・誤差なしの積）で相対精度のまま。"""
    from .tri import tri_of_t, tri_diff
    return tri_diff(tri_of_t(x[..., 0]), tri_of_t(x[..., 1]))


def sv_compare(x, y):
    """符号つきベクトル（±e₀）の大小 → −1・0・1（z₁ < z₂ ⇔ n₁₊ + n₂₋ < n₂₊ + n₁₋: 和どうしの比較で、引き算は tri_diff の中だけ）。
    和を 3 領域の形で作る所に丸めが入るので、差が和の 64 eps 以内の要素だけ、t から作った正確な分数で比べ直す（境目のそばの正確な符号）。"""
    from fractions import Fraction as _Fr
    from .tri import tri_of_t, tri_add, tri_diff, n_of_tri
    xp = _xp(x)
    P = tri_add(tri_of_t(x[..., 0]), tri_of_t(y[..., 1])); Q = tri_add(tri_of_t(y[..., 0]), tri_of_t(x[..., 1]))
    sg, D = tri_diff(Q, P)                                                            # z₂ − z₁ の符号 = (n₂₊ + n₁₋) − ... の逆; ここでは P − Q を見る
    sg = -sg
    with np.errstate(all='ignore') if xp is np else _nullctx():
        nd, nP, nQ = n_of_tri(D), n_of_tri(P), n_of_tri(Q)
        band = nd <= 64 * float(np.finfo(np.dtype(str(x.dtype).replace('torch.', ''))).eps) * (nP + nQ)
    if bool(band.any()):
        tonp = (lambda a: a.detach().cpu().numpy()) if xp.__name__ == 'torch' else np.asarray
        idx = np.nonzero(tonp(band).reshape(-1))[0]
        X, Y = tonp(x).reshape(-1, 2), tonp(y).reshape(-1, 2); out = tonp(sg).reshape(-1).copy()
        nf = lambda t: (1 + _Fr(float(t))) / (1 - _Fr(float(t)))
        for k in idx:
            d = (nf(X[k, 0]) + nf(Y[k, 1])) - (nf(Y[k, 0]) + nf(X[k, 1]))
            out[k] = (d > 0) - (d < 0)
        out = out.reshape(tonp(sg).shape)
        sg = xp.as_tensor(out, device=x.device) if xp.__name__ == 'torch' else out.astype(np.int8)
    return sg


class _nullctx:
    def __enter__(self): return self
    def __exit__(self, *a): return False


def sv_value(x):
    """符号つき真偽値ベクトル → 元の多元数 z = n₊ − n₋（A 成分）。"""
    A = x.shape[-1] // 2; n = n_of_t(x)                                               # 終わりの一つ手前は ∞（= 最大の値より大きい）
    return n[..., :A] - n[..., A:]                                                     # 両側とも ∞ なら差は決まらない（NaN）


def table_of(elements, mul, key=None):
    """有限の集まりとその積から整数の表 T[a, b] = a·b の番号を作る（群・ループ・準群など, 成分の数は何個でも）。
    key は要素を比べる形（既定は repr）。積が集まりの外に出たら ValueError。"""
    key = key or repr; idx = {key(e): i for i, e in enumerate(elements)}; m = len(elements)
    T = np.zeros((m, m), dtype=np.int64)
    for a, ea in enumerate(elements):
        for b, eb in enumerate(elements):
            k = key(mul(ea, eb))
            if k not in idx:
                raise ValueError(f'{ea}·{eb} が集まりの外')
            T[a, b] = idx[k]
    return T


def table_tensor(T):
    """整数の表 (m, m) → 構造定数 C[a, b, g]（0/1, numpy）。"""
    T = np.asarray(T); m = T.shape[0]; C = np.zeros((m, m, m))
    C[np.arange(m)[:, None], np.arange(m)[None, :], T] = 1
    return C


_GATHER = {}


def _gather_index(T):
    """整数の表 T → 各 g に集まる (a, b) の番号の表 (m, k)（足りない所は m² = 0 の列を指す）。"""
    T = np.asarray(T); key = (T.shape, T.dtype.str, T.tobytes())                     # 形は tuple で（bytes(形) は 256 以上で壊れる）
    if key not in _GATHER:
        m = T.shape[0]; flat = T.reshape(-1); cnt = np.bincount(flat, minlength=m); k = int(cnt.max())
        G = np.full((m, k), m * m, dtype=np.int64)
        for g in range(m):
            ids = np.nonzero(flat == g)[0]; G[g, :len(ids)] = ids
        _GATHER[key] = G
    return _GATHER[key]


def _bilinear(nx, ny, table, gammas):
    """Σ_{a,b} C[a, b, g] nx_a ny_b。整数の表なら m³ の行列を作らず、各 g に集まる m 個（ラテン方陣なら）を足すだけ（O(m²)）。"""
    xp = _xp(nx); m = nx.shape[-1]
    P = nx[..., :, None] * ny[..., None, :]
    P = P.reshape(P.shape[:-2] + (m * m,))
    if table is None or getattr(table, 'ndim', np.ndim(table)) == 2:
        T = signed_table(m // 2, gammas) if table is None else table
        G = _gather_index(T if xp is np else np.asarray(T))
        P = _cat(xp, [P, xp.zeros_like(P[..., :1])])
        if xp.__name__ == 'torch':
            G = xp.as_tensor(G, device=P.device)
        return P[..., G].sum(-1)
    C = table if xp.__name__ == 'torch' and _xp(table).__name__ == 'torch' else _like(np.asarray(table, dtype=float), nx)
    return P @ C.reshape(m * m, m)


def sv_mul(x, y, gammas=None, table=None):
    """積 (x·y)_g = Σ_{a,b} C[a, b, g] n_a n_b を t で。n の上の正の数の積と和だけ。
    途中で n を作らず、分けた形（大きさは補助座標の対, 向きは配分）を通して計算するので、入力も途中も出力も [−1, 1] に収まる
    （届かない終わり 1 には丸めでだけ届き、その後も NaN にならない）。
    table: None = ケイリー＝ディクソンの符号つき表（成分 2A, gammas で段ごとの符号）; 整数の表 (m, m)（table_of など）;
    構造定数 C (m, m, m)（numpy か torch, 学習する重みでもよい）。
    C ≥ 0 なら箱 [−1, 1) から出ず、各 (a, b) で Σ_g C = 1 なら総量はちょうど掛け算（table_laws で確かめられる）。"""
    return sv_unfactor(sv_mul_f(sv_factor(x), sv_factor(y), gammas, table))


def sv_factor(x, log=False):
    """t のベクトル → 分けた形 (S, d): 向き d = 配分（和 1）。大きさ S は
    log=False: 総量の補助座標の対 (1 − t, 1 + t)（ops.pair_of_n）— 有界で相対精度のまま。ただし float の下限で尽きる
              （float64 で総量 ≈ 10^±308, float32 で 10^±38 を越えると a か b が 0 = 端そのものに落ちる）。
    log=True : log 総量（実数一つ, 積は足し算）— 有界ではないが、深い鎖でもアンダーフローもオーバーフローもしない
              （float64 で log が 10³⁰⁸ まで）。総量 0（全部偽）は −inf。"""
    xp = _xp(x); x = _below(x); a, b = 1 - x, 1 + x                                   # 成分ごとの対, n_k = b_k/a_k を作らない（入力の 1 は精度の上限として）
    amin = a.amin(-1, keepdim=True) if xp.__name__ == 'torch' else a.min(-1, keepdims=True)
    zero, pos = a == 0, amin > 0
    w = xp.where(zero, b, xp.where(pos, b * amin / xp.where(zero, xp.ones_like(a), a), xp.zeros_like(a)))   # w_k = n_k · amin ≤ b_k
    W = w.sum(-1); am = amin[..., 0]; d = _safe_div(xp, w, W[..., None])                 # 丸めで 1 の成分があれば、向きはそこだけに
    if log:                                                                           # log N = log W − log amin（全部偽は −inf, 丸めで 1 なら +inf）
        one = xp.ones_like(W); p0 = pos[..., 0]
        L = xp.log(xp.where(W > 0, W, one)) - xp.log(xp.where(p0, am, one))
        return xp.where(~p0, xp.inf * one, xp.where(W > 0, L, -xp.inf * one)), d
    den = W + am                                                                      # 総量 N = W/amin の対 (2/(N+1), 2N/(N+1)) = (2amin, 2W)/(W + amin)
    P = _cat(xp, [(2 * am / xp.where(den > 0, den, xp.ones_like(den)))[..., None], (2 * W / xp.where(den > 0, den, xp.ones_like(den)))[..., None]])
    start = _cat(xp, [2 * xp.ones_like(P[..., :1]), xp.zeros_like(P[..., 1:])])       # 全部偽 = 始まり (2, 0)（入力と同じ型のまま）
    P = xp.where((den > 0)[..., None], P, start)
    return _cat(xp, [_floor_tiny(P[..., :1]), P[..., 1:]]), d


def _is_log(f):
    return f[0].ndim == f[1].ndim - 1


def sv_mul_f(f1, f2, gammas=None, table=None):
    """分けた形のままの積: (P₁, d₁)·(P₂, d₂) = (P₁ ⊗ P₂ ⊗ k, r/k)、r = Σ C d₁ d₂, 倍率 k = Σ_g r_g（増幅 s(a, b) を向きで平均したもの）。
    配分の表なら k = 1 で、大きさと向きはちょうど分かれる。増幅のある表（table_signed の行列・リー代数など）では、大きさは向きに
    依存して k 倍になり、向きは割り直して配分のまま（t で [−1, 0]）。k = 0（構造の 0）は大きさ 0・向き全部 0。
    大きな n を作らず、深い鎖でも大きさは対で相対精度のまま・向きは和 1 のまま（極に丸まらない）。"""
    from .ops import pmul, pair_of_n
    xp = _xp(f1[1]); r = _bilinear(f1[1], f2[1], table, gammas); k = r.sum(-1); d = _safe_div(xp, r, k[..., None])
    if _is_log(f1):                                                                   # log の大きさ: 足すだけ（k = 0 は −inf）
        return f1[0] + f2[0] + xp.log(k), d
    return pmul(pmul(f1[0], f2[0]), pair_of_n(k)), d


def sv_unfactor(f):
    """分けた形 → t のベクトル: n_k = d_k · b/a を t_k = (d_k b − a)/(d_k b + a) で（割り算 b/a をしない）。"""
    xp = _xp(f[1])
    if _is_log(f):                                                                    # t_k = tanh((log N + log d_k)/2), d_k = 0 は −1
        L, d = f; pos = d > 0
        u = L[..., None] + xp.log(xp.where(pos, d, xp.ones_like(d)))
        return _below(xp.where(pos, xp.tanh(0.5 * u), -xp.ones_like(d)))
    P, d = f; a, b = _floor_tiny(P[..., :1]), P[..., 1:]
    num, den = d * b - a, d * b + a
    return _below(xp.where(den == 0, -xp.ones_like(den), _safe_div(xp, num, den)))        # 0·∞ の約束で始まり（型は入力のまま）


def table_signed(c):
    """実数の構造定数 c[a, b, g]（符号は任意: 行列・リー代数・乱数の代数など, m 成分）→ 負でない表 (2m, 2m, 2m)。
    各基底を +e と −e に分け、(σe_a)(τe_b) の係数 c は符号 στ·sign(c) の側の e_g へ |c| を送る。引き算はどこにも出ず、
    sv_value（n₊ − n₋）に写すと元の積に一致する（打ち消しは写すときに初めて起きる）。
    増幅 s(a, b) = Σ_g |c[a, b, g]| が全部 1 でないと総量は掛け算にならない（ケイリー＝ディクソン・群は全部 1）。
    s = 0（表に項がない = 構造の 0, 例: 行列の E₁₁E₂₂）は箱の中でも全部偽になる; 打ち消しの 0（例: 外積の v × v）は箱の中に成分が残る。"""
    c = np.asarray(c, dtype=float); m = c.shape[0]; C = np.zeros((2 * m, 2 * m, 2 * m))
    a, b, g = np.nonzero(c); v = c[a, b, g]
    for sa in (0, 1):
        for sb in (0, 1):
            neg = ((sa ^ sb) ^ (v < 0).astype(int))
            np.add.at(C, (a + sa * m, b + sb * m, g + neg * m), np.abs(v))
    return C


def table_laws(table, tol=1e-9):
    """表（整数 (m, m) か構造定数 (m, m, m)）の性質: 負でない・配分（Σ_g C = 1 = 総量が掛け算）・増幅 s(a, b) = Σ_g C の範囲・
    構造の 0（s = 0 の組がある = 箱の中にも零因子）・ラテン方陣（頂点どうしの積が頂点で、
    左右どちらから掛けても並べ替え = 準群; 向きがぼやけない）・交換・結合・単位元の番号（なければ None）。"""
    C = np.asarray(table_tensor(table) if np.ndim(table) == 2 else table, dtype=float); m = C.shape[0]
    vertex = np.all((np.abs(C) < tol) | (np.abs(C - 1) < tol))
    rows = C.sum(-1)
    latin = bool(vertex and np.allclose(rows, 1) and np.allclose(C.sum(0), 1) and np.allclose(C.sum(1), 1))
    left = np.einsum('abh,hcg->abcg', C, C); right = np.einsum('bch,ahg->abcg', C, C)
    eye = np.eye(m); unit = None
    for e in range(m):
        if np.allclose(C[e], eye, atol=tol) and np.allclose(C[:, e], eye, atol=tol):
            unit = e; break
    return {'負でない': bool(np.all(C >= -tol)), '配分': bool(np.allclose(rows, 1, atol=tol)),
            '増幅の範囲': (float(rows.min()), float(rows.max())), '構造の 0': bool(np.any(rows < tol)), 'ラテン方陣': latin,
            '交換': bool(np.allclose(C, C.transpose(1, 0, 2), atol=tol)), '結合': bool(np.allclose(left, right, atol=tol)), '単位元': unit}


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
    return t_of_n(_n_of_t(x).sum(-1))


def sv_split(x):
    """(大きさ t, 向き = 符号つき基底の上の配分 n/Σn)。全部偽（総量 0）では向きは全部 0（決まらない）。"""
    n = _n_of_t(x); s = n.sum(-1)
    return t_of_n(s), _safe_div(_xp(x), n, s[..., None])
