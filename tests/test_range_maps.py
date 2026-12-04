# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""range_maps の検算。python tests/test_range_maps.py（pytest があれば pytest でも）。"""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import range_maps as rm

R = np.random.default_rng(0)


def test_faces_landmarks():
    # f(n): n → 0 で 1, n = 1 で 2, n → ∞ で e。g = log f は単調
    n = np.array([1e-12, 0.5, 1.0, 2.0, 1e12])
    f = rm.f_of_n(n)
    assert abs(f[0] - 1) < 1e-9 and abs(f[2] - 2) < 1e-12 and abs(f[4] - math.e) < 1e-9
    assert np.all(np.diff(f) > 0)
    x = np.linspace(-30, 30, 2001); g = rm.g_of_logn(x)                      # 倍精度で 1 と区別できる範囲
    assert np.all(np.diff(g) > 0) and np.all(g > 0) and np.all(g < 1)
    gw = rm.g_of_logn(np.linspace(-700, 700, 2001)); assert np.all(np.diff(gw) >= 0) and gw.min() >= 0 and gw.max() <= 1
    # 遠い値でも桁あふれしない
    assert np.isfinite(rm.g_of_logn(np.array([-1e4, 1e4]))).all()


def test_faces_roundtrip():
    k = np.linspace(-30, 30, 241)
    assert np.allclose(rm.k_of_f(rm.f_of_k(k)), k, atol=1e-6)
    n = np.exp(np.linspace(-20, 20, 101))
    assert np.allclose(rm.n_of_f(rm.f_of_n(n)), n, rtol=1e-6)


def test_f_product_is_not_composition():
    # 繋ぐのは n（k）、f の積は合成ではない: f(2)·f(1/2) ≠ f(1)² = 4
    assert abs(rm.f_of_n(np.array(2.0)) * rm.f_of_n(np.array(0.5)) - 4) > 0.05


def _roundtrip(m, x, tol=1e-6):
    back = m.inverse_g(m.g(x)); return np.max(np.abs(back - x) / (np.abs(x) + 1))


def test_rows_roundtrip_and_center():
    d = R.normal(3, 2, 5000)
    m = rm.RealLine().fit(d); assert abs(m.f(np.array(m.c)) - 2) < 1e-12; assert _roundtrip(m, d) < 1e-6
    p = R.pareto(1.5, 5000) + 0.5
    m = rm.Positive().fit(p); assert abs(m.f(np.median(p)) - 2) < 1e-9; assert _roundtrip(m, p) < 1e-6
    m = rm.NonNegative().fit(p); assert abs(m.f(np.array(0.0)) - 2) < 1e-12; assert m.f(p).min() >= 2 - 1e-12
    q = R.random(5000)
    m = rm.Probability(); assert abs(m.f(np.array(0.5)) - 2) < 1e-12; assert _roundtrip(m, q[(q > 1e-6) & (q < 1 - 1e-6)]) < 1e-6
    m = rm.Interval(0, 10).fit(q * 10); assert abs(m.f(np.median(q * 10)) - 2) < 1e-9; assert _roundtrip(m, q * 10) < 1e-6


def test_outside_flags():
    p = R.pareto(1.5, 2000) + 0.5
    assert rm.Positive().fit(p).outside(np.array([-1.0, 0.5]))[0] > 0
    assert rm.NonNegative().fit(p).outside(np.array([-0.3]))[0] > 0           # 負の大きさ = 2 未満 = 値域の外
    assert rm.Probability().outside(np.array([1.2]))[0] > 0
    m = rm.Interval(0, 1).fit(R.random(100)); assert m.outside(np.array([1.5]))[0] > 0 and m.outside(np.array([0.5]))[0] == 0


def test_cdf_one_hump_and_ends():
    # どんな分布も累積分布で写せば一山（F が一様）: ふた山でも
    d = np.concatenate([R.normal(0, 0.3, 3000), R.normal(4, 0.3, 3000)])
    m = rm.EmpiricalCDF().fit(d); F = m.F(d)
    hist = np.histogram(F, bins=10, range=(0, 1))[0]; assert hist.min() > 0.8 * hist.mean()
    v = rm.find_valley(d); assert v is not None and 1.0 < v < 3.0
    assert abs(m.f(np.array(v)) - 2) < 0.15                                     # 山が半々なら谷 ≈ 2
    assert rm.find_valley(R.normal(0, 1, 5000)) is None
    # 見た範囲の外は端へ（beyond='end'）、outside > 0
    assert m.f(np.array([d.max() + 1.0]))[0] > math.e - 1e-6 and m.outside(np.array([d.max() + 1.0]))[0] > 0
    assert _roundtrip(m, np.quantile(d, [0.1, 0.5, 0.9])) < 1e-3


def test_tail_ends():
    R = np.random.default_rng(7)                                                # 他のテストの乱数の消費に左右されないように
    u = R.uniform(-2, 2, 20000)
    t = rm.TailCDF().fit(u)
    assert abs(t.ends[0] + 2) < 0.02 and abs(t.ends[1] - 2) < 0.02           # 一様: 端 ±2（20000 点・8 種の乱数で ずれ最大 0.012）
    assert t.outside(np.array([3.0]))[0] > 0 and t.outside(np.array([1.0]))[0] == 0
    p = R.pareto(1.5, 20000) + 0.5
    s = rm.tail_shape(p, 'hi'); assert s['xi'] > 0.3 and s['end'] == math.inf  # 重い裾: 端は ∞
    tp = rm.TailCDF().fit(p); g = tp.g(np.array([p.max(), 10 * p.max(), 100 * p.max()]))
    assert np.all(np.diff(g) > 0)                                               # 見た最大の先でも順序が残る
    q = np.quantile(u, [0.05, 0.5, 0.95]); assert _roundtrip(t, q) < 1e-3


def test_suggest():
    _, why = rm.suggest(R.pareto(1.5, 5000) + 0.5); assert 'Positive' in why
    _, why = rm.suggest(R.uniform(0, 1, 5000)); assert 'TailCDF' in why


def test_selfnorm_and_conjugation():
    li = R.normal(size=50)
    # 自己関係: 自分との関係は値に依らず ℓ_r
    assert np.allclose(rm.selfnorm_relation(li, li, 1.3, 0.4, lr=0.7), 0.7)
    f = np.array([1.0 + 1e-9, 1.5, 2.0, 2.5, math.e - 1e-9])
    # 平行移動は端を動かさず、2 を動かす; 合成が保たれる
    t = rm.translate_f(f, 1.0)
    assert abs(t[0] - 1) < 1e-6 and abs(t[-1] - math.e) < 1e-6 and abs(t[2] - rm.f_of_k(np.array(1.0))) < 1e-9
    assert np.allclose(rm.translate_f(rm.translate_f(f[1:-1], 0.7), 0.5), rm.translate_f(f[1:-1], 1.2), atol=1e-9)
    # 伸縮は 2 を動かさない; 負は 1 と e を入れ替える（否定）
    assert abs(rm.scale_f(np.array(2.0), 3.0) - 2) < 1e-9
    s = rm.scale_f(np.array([1.5, 2.5]), -1.0); assert s[0] > 2 and s[1] < 2
    assert np.allclose(rm.scale_f(rm.scale_f(f[1:-1], -1.0), -1.0), f[1:-1], atol=1e-9)
    # はみ出し
    assert rm.exceed(np.array([0.9]))[0] > 0 and rm.exceed(np.array([2.0]))[0] == 0
    assert rm.exceed(np.array([1.9]), lo=2.0)[0] > 0


def test_targets():
    from range_maps import targets as T
    x = np.linspace(-12, 12, 97); x1, x2 = R.normal(0, 3, 200), R.normal(0, 3, 200)
    for t in T.ALL:
        y = t.forward(x)
        assert np.allclose(t.forward(np.array(0.0)), t.self_value, atol=1e-12), t.name          # 基準 x = 0 は自己関係の値
        FAR = 1e8 if isinstance(t, T.Arctan) else 60.0                                          # Arctan は端へ 1/k でゆっくり（設計どおり）
        far = t.forward(np.array([-FAR, FAR])); lo, hi = t.ends
        assert abs(far[0] - lo) < 1e-6 and abs(far[1] - hi) < 1e-6, t.name                     # 端
        assert np.allclose(t.inverse(y), x, atol=1e-6), t.name                                  # 往復
        if not np.iscomplexobj(y): assert np.all(np.diff(y) > 0), t.name                       # 単調（実数の写し先）
        else: assert np.allclose(np.abs(y), 1, atol=1e-12), t.name                             # 円の上
        c = t.compose(t.forward(x1), t.forward(x2))
        assert np.allclose(c, t.forward(x1 + x2), atol=1e-6), t.name                           # 合成 = x の足し算
        # 共役した平行移動は端を動かさない
        sh = t.conjugate(lambda v: v + 1.5)(t.forward(np.array([-FAR, FAR])))
        assert abs(sh[0] - lo) < 1e-5 and abs(sh[1] - hi) < 1e-5, t.name
    assert sum(t.closed for t in T.ALL) == 4                                                    # 閉じた式: 確率・tanh・半角・ケーリー
    m = rm.Positive().fit(R.pareto(1.5, 1000) + 0.5); v = np.array([0.7, 3.0])
    assert np.allclose(m.from_(rm.Tanh(), m.to(rm.Tanh(), v)), v)                               # 行 × 写し先


def test_convert_between_targets():
    from range_maps import targets as T
    x1, x2 = R.normal(0, 2, 300), R.normal(0, 2, 300)
    for a in T.ALL:
        for b in T.ALL:
            y = a.forward(x1); z = T.convert(y, a, b)
            assert np.allclose(z, b.forward(x1), atol=1e-6), (a.name, b.name)                  # 同じ x の像へ
            assert np.allclose(T.convert(a.forward(np.array(0.0)), a, b), b.self_value, atol=1e-9)   # 自己関係 → 自己関係
            # 合成を保つ（同型）: convert(a の合成) = b の合成(convert, convert)
            lhs = T.convert(a.compose(a.forward(x1), a.forward(x2)), a, b)
            rhs = b.compose(T.convert(a.forward(x1), a, b), T.convert(a.forward(x2), a, b))
            assert np.allclose(lhs, rhs, atol=1e-5), (a.name, b.name)
    # 閉じた式と x 経由が一致
    for (s, d) in T._CLOSED:
        A, B = getattr(T, s)(), getattr(T, d)(); y = A.forward(x1)
        assert np.allclose(T.convert(y, A, B), T.convert(y, A, B, closed=False), atol=1e-9), (s, d)


def test_polar():
    from range_maps import targets as T
    z = R.normal(0, 3, 500) + 1j * R.normal(0, 3, 500); z[:3] = [0, 1e-9, 1e9]
    m = rm.PolarMap().fit(z)                                                                    # 既定: 円板
    w = m.forward(z)
    assert np.all(np.abs(w) < 1 + 1e-12) and abs(w[0]) == 0                                     # 0 → 中心
    assert abs(abs(w[2]) - 1) < 1e-6                                                             # ∞ → 縁
    assert np.allclose(np.angle(w[3:]), np.angle(z[3:]))                                          # 位相はそのまま
    assert np.allclose(m.inverse(w[3:]), z[3:], rtol=1e-6)                                       # 往復
    assert m.inverse(w[:1])[0] == 0
    med = np.median(np.abs(z[z != 0])); assert abs(abs(m.forward(np.array([med + 0j]))[0]) - 0.5) < 1e-9   # 中央値の大きさ → 半径 ½
    i1, i2 = R.integers(3, 500, 50), R.integers(3, 500, 50)                                      # 掛け算が保たれる
    assert np.allclose(m.inverse(m.mul(w[i1], w[i2])), z[i1] * z[i2], rtol=1e-6)
    a = rm.PolarMap(target=T.Napier()).fit(z); wa = a.forward(z[3:])                              # 円環 1 < |w| < e
    assert np.all((np.abs(wa) > 1) & (np.abs(wa) < math.e)) and np.allclose(a.inverse(wa), z[3:], rtol=1e-6)
    try:
        rm.PolarMap(target=T.Tanh()); assert False
    except ValueError:
        pass


def test_split_polar():
    ab = R.normal(0, 3, (600, 2))
    m = rm.SplitPolarMap().fit(ab)
    su, sw, Rr, V = m.forward(ab)
    assert np.allclose(m.inverse(su, sw, Rr, V), ab, atol=1e-8)                                 # 往復（四つの扇形すべて）
    fut = (ab[:, 0] > np.abs(ab[:, 1]))                                                          # 未来の円錐の内側: v = b/a
    assert np.allclose(V[fut], ab[fut, 1] / ab[fut, 0], atol=1e-12)
    assert np.all(np.abs(V) < 1) and np.all((Rr > 0) & (Rr < 1))                               # 速度は ±1（光速）の内側
    i1, i2 = R.integers(0, 600, 80), R.integers(0, 600, 80)                                      # 掛け算が保たれる
    m1 = tuple(t[i1] for t in (su, sw, Rr, V)); m2 = tuple(t[i2] for t in (su, sw, Rr, V))
    assert np.allclose(m.inverse(*m.mul(m1, m2)), rm.split_mul(ab[i1], ab[i2]), rtol=1e-6, atol=1e-8)
    null = np.array([[1.0, 1.0], [2.0, -2.0], [0.0, 0.0]])                                       # 光円錐の上 = 零因子
    nu, nw, nR, nV = m.forward(null)
    assert np.allclose(nV, [1.0, -1.0, 0.0]) and np.allclose(nR, 0) and np.all(m.outside(null) == 1)
    assert np.all(m.outside(ab) == 0)
    assert np.allclose(rm.split_mul(null[:1], null[1:2]), 0)                                     # 零因子どうしの積は 0


def test_quad_polar():
    R = np.random.default_rng(11)
    for M, g in [(2, None), (2, (1,)), (4, None), (4, (-1, 1)), (8, (-1, -1, 1)), (16, None)]:
        E = np.eye(M); X = R.normal(0, 2, (400, M))
        # 二次代数: v² は実数（−q(v)）
        v = X.copy(); v[:, 0] = 0; sq = rm.cd_prod(v, v, g)
        assert np.allclose(sq[:, 1:], 0, atol=1e-9), (M, g)
        m = rm.QuadPolarMap(M, g).fit(X); out = m.forward(X)
        assert np.allclose(m.inverse(out), X, atol=1e-6), (M, g)                                # 往復
        if g is None or all(x == -1 for x in g):
            assert np.all(out['kind'][np.linalg.norm(X[:, 1:], axis=1) > 0] == 1), (M, g)       # 普通の型は楕円だけ
        elif M == 2:
            assert np.all(out['kind'] == -1), (M, g)                                            # 分解型複素数は虚部が j 一本 = 双曲だけ
        else:
            assert set(np.unique(out['kind'])) >= {-1, 1}, (M, g)                              # 4 次元以上の分解型は楕円と双曲が混ざる
    # 放物型（光的な向き）: 分解型四元数で q(v) = 0, v ≠ 0
    m = rm.QuadPolarMap(4, (-1, 1)).fit(R.normal(size=(200, 4)))
    s = rm.basis_squares(4, (-1, 1)); i_ell, i_hyp = int(np.argmin(s[1:]) + 1), int(np.argmax(s[1:]) + 1)
    Xp = np.zeros((3, 4)); Xp[:, 0] = [1.0, -2.0, 0.5]; Xp[:, i_ell] = [0.3, 1.0, -2.0]; Xp[:, i_hyp] = Xp[:, i_ell]
    op = m.forward(Xp); assert np.all(op['kind'] == 0) and np.allclose(m.inverse(op), Xp, atol=1e-9)
    # 同じ平面の中の掛け算は保たれる（楕円型どうし・双曲型どうし）
    for gk, idx in [((-1, 1), i_ell), ((-1, 1), i_hyp)]:
        A = np.zeros((50, 4)); B = np.zeros((50, 4)); A[:, 0], A[:, idx] = R.normal(size=50), R.normal(size=50)
        B[:, 0], B[:, idx] = R.normal(size=50), R.normal(size=50)
        P = rm.cd_prod(A, B, gk); mm = rm.QuadPolarMap(4, gk).fit(np.concatenate([A, B]))
        assert np.allclose(mm.inverse(mm.forward(P)), P, atol=1e-6)


def test_quad_matches_total_arith():
    """total-arith-cuda が手元にあるときだけ: 二つの Cayley–Dickson の表（符号 γ つき）が一致するか。"""
    here = os.path.dirname(os.path.abspath(__file__))
    ta = os.path.join(here, '..', '..', 'total-arith-cuda')
    if not os.path.isdir(ta): return
    sys.path.insert(0, ta)
    try:
        import total_core as tc
    except ImportError:
        return
    try:
        tc.cd_prod(np.ones(2), np.ones(2), (1,))
    except TypeError:
        return                                                                                # 符号 γ の無い古い版
    for M, g in [(2, (1,)), (4, (-1, 1)), (8, (-1, -1, 1)), (16, None), (16, (1, -1, 1, -1))]:
        E = np.eye(M)
        for i in range(M):
            for j in range(M):
                assert np.array_equal(rm.cd_prod(E[i], E[j], g), tc.cd_prod(E[i], E[j], g)), (M, g, i, j)


def test_torch_parity():
    try:
        import torch
    except ImportError:
        return
    x = np.linspace(-40, 40, 101)
    assert np.allclose(rm.g_of_logn(torch.tensor(x)).numpy(), rm.g_of_logn(x), atol=1e-12)
    d = R.normal(size=1000); m = rm.RealLine().fit(d)
    assert np.allclose(m.g(torch.tensor(d)).numpy(), m.g(d), atol=1e-12)
    m = rm.EmpiricalCDF().fit(d); assert np.allclose(m.g(torch.tensor(d)).numpy(), m.g(d), atol=1e-12)
    xt = torch.tensor(x, requires_grad=True); rm.g_of_logn(xt).sum().backward()
    assert np.allclose(xt.grad.numpy(), rm.dg_dlogn(x), atol=1e-6)        # 微分も通る
    from range_maps import targets as T
    for t in T.ALL:
        a = t.forward(torch.tensor(x[::5])); b = t.forward(x[::5])
        assert np.allclose(a.numpy(), b, atol=1e-12), t.name
    z = R.normal(size=50) + 1j * R.normal(size=50); m = rm.PolarMap().fit(z)
    assert np.allclose(m.forward(torch.tensor(z)).numpy(), m.forward(z), atol=1e-12)


def test_direction():
    """向き: 全域の g・大きさだけ写す活性化・立体射影の座標（小さな値なし）。"""
    assert rm.g_of_n(np.array([0.0]))[0] == 0.0 and rm.g_of_n(np.array([np.inf]))[0] == 1.0
    assert abs(rm.g_of_n(np.array([1.0]))[0] - rm.LOG2) < 1e-15
    # polar_g = 大きさを g(|z|) に、向きはそのまま、0 → 0
    Z = R.normal(size=(200, 4)) * np.exp(R.normal(size=(200, 1)) * 3); Z[0] = 0
    W = rm.polar_g(Z); r = np.linalg.norm(Z, axis=-1)
    assert np.all(W[0] == 0)
    assert np.allclose(np.linalg.norm(W[1:], axis=-1), rm.g_of_logn(np.log(r[1:])), atol=1e-14)
    assert np.allclose(W[1:] / np.linalg.norm(W[1:], axis=-1, keepdims=True), Z[1:] / r[1:, None], atol=1e-12)
    z = R.normal(size=30) + 1j * R.normal(size=30); m = rm.PolarMap(target=rm.NapierG()); m.row.fit(np.ones(3))
    assert np.allclose(m.forward(z), (lambda w: w[:, 0] + 1j * w[:, 1])(rm.polar_g(np.stack([z.real, z.imag], -1))), atol=1e-12)
    # 立体射影: 端と自己関係
    S = rm.Stereo
    V = np.array([[0.0, 0, 0], [1.0, 0, 0], [0, 0.6, 0.8], [1e8, 0, 0]])
    n = S.to_dir(V); assert np.allclose(np.linalg.norm(n, axis=-1), 1)
    assert np.allclose(n[0], [1, 0, 0, 0]) and np.allclose(n[1], [0, 1, 0, 0]) and n[3, 0] < -1 + 1e-15
    assert np.allclose(S.f(V)[:3], [1, 2, 2]) and abs(S.f(V)[3] - np.e) < 1e-7
    assert np.allclose(S.angle(V)[:3], [0, np.pi / 2, np.pi / 2])
    assert np.allclose(S.angle(V), rm.HalfAngle().forward(np.log(np.where(S.tan_half(V) > 0, S.tan_half(V), 1)))[[0, 1, 2, 3]] * [0, 1, 1, 1], atol=1e-7)
    # 往復: v → 向き → v、任意のベクトル → v → 向き = z/|z|
    Vr = R.normal(size=(300, 7)) * 3; assert np.allclose(S.of_vector(S.to_dir(Vr)), Vr, atol=1e-9)
    Zr = R.normal(size=(300, 8)); assert np.allclose(S.to_dir(S.of_vector(Zr)), Zr / np.linalg.norm(Zr, axis=-1, keepdims=True), atol=1e-12)
    # 0 は v = 0（arg 0 = 0）、負の実軸は外
    E = np.array([[0.0, 0, 0], [-2.0, 0, 0], [3.0, 0, 0]])
    assert np.all(S.of_vector(E) == 0) and list(S.outside(E)) == [0, 1, 0]
    try:
        import torch
    except ImportError:
        return
    zt = torch.tensor(np.concatenate([np.zeros((1, 4)), R.normal(size=(5, 4))]), requires_grad=True)
    rm.polar_g(zt).sum().backward(); assert torch.isfinite(zt.grad).all()
    vt = torch.tensor(np.concatenate([np.zeros((1, 3)), R.normal(size=(5, 3))]), requires_grad=True)
    S.g(vt).sum().backward(); assert torch.isfinite(vt.grad).all()
    assert np.allclose(S.to_dir(vt.detach()).numpy(), S.to_dir(vt.detach().numpy()))
    et = torch.tensor(E, requires_grad=True); S.of_vector(et).sum().backward(); assert torch.isfinite(et.grad).all()



def test_polar_tanh_lift():
    """大きさを −1〜1 へ: 0 で始まり（届く）・基準 1・∞ は限りなく続く、全域で滑らか。"""
    Z = R.normal(size=(200, 4)) * np.exp(R.normal(size=(200, 1)) * 2); Z[0] = 0
    r = np.linalg.norm(Z, axis=-1); W = rm.polar_tanh(Z)
    assert np.all(W[0] == 0)
    t = np.sum(W * Z, -1)[1:] / r[1:] ** 2                            # 掛けた数
    assert np.allclose(t, np.tanh(np.log(r[1:])), atol=1e-12) and np.allclose(t, rm.Tanh().forward(np.log(r[1:] ** 2)), atol=1e-12)
    E = np.array([[0.0, 0], [1.0, 0], [0, -1.0], [1e7, 0]])
    assert np.allclose(rm.Lift.height(E), [-1, 0, 0, 1], atol=1e-13) and rm.Lift.height(E)[3] < 1   # float64 では |z| ≳ 1e8 で 1 に丸まる
    # 持ち上げ: 単位球・往復・北極は外・Stereo と同じ球
    n = rm.Lift.forward(Z); assert np.allclose(np.linalg.norm(n, axis=-1), 1)
    assert np.allclose(n[:, -1], rm.Lift.height(Z)) and np.allclose(rm.Lift.inverse(n), Z, rtol=1e-9, atol=1e-12)
    st = rm.Stereo.to_dir(Z); assert np.allclose(n[:, -1], -st[:, 0]) and np.allclose(n[:, :-1], st[:, 1:])
    P = np.array([[0.0, 0, 1], [0.0, 0, -1]]); assert np.all(rm.Lift.inverse(P) == 0) and list(rm.Lift.outside(P)) == [1, 0]
    try:
        import torch
    except ImportError:
        return
    # 全域で 2 回微分できる: 原点に近づくと 2 階は 0 へ（polar_g は 1 階から発散する）
    d = torch.tensor([0.6, -0.8], dtype=torch.float64)
    for fn, lim in [(rm.polar_tanh, 1e-3), (lambda v: rm.Lift.forward(v), 6.0)]:
        for h in (1e-2, 1e-5, 1e-8, 0.0):
            J = torch.autograd.functional.jacobian(fn, h * d); H = torch.autograd.functional.hessian(lambda v: fn(v).sum(), h * d)
            assert torch.isfinite(J).all() and J.norm() < 3 and H.norm() < (lim if h < 1e-2 else 10)
    # どこでも壊れない: |z|² があふれる大きさでも値・勾配は有限
    for dt in (torch.float32, torch.float64):
        for v in ((1e20, 3e38) if dt == torch.float32 else (1e160, 1.7e308)):
            big = torch.tensor([[v, 0.0], [0.0, -v]], dtype=dt, requires_grad=True)
            y = rm.polar_tanh(big); y.sum().backward(); bl = big.detach().clone().requires_grad_(); L = rm.Lift.forward(bl); L.sum().backward()
            assert torch.isfinite(y).all() and torch.isfinite(big.grad).all() and torch.isfinite(L).all() and torch.isfinite(bl.grad).all()
    Jg = [torch.autograd.functional.jacobian(rm.polar_g, h * d).norm().item() for h in (1e-2, 1e-8)]
    assert Jg[1] > 3 * Jg[0]


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for t in tests:
        t(); print('  ✓', t.__name__)
    print(f'\n{len(tests)}/{len(tests)} 通過')
