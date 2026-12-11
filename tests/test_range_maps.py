# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""range_maps の検算。python tests/test_range_maps.py（pytest があれば pytest でも）。"""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import range_maps as rm
from range_maps import charts as C

R = np.random.default_rng(0)


# ---------------------------------------------------------------- 行
def _roundtrip(m, x):
    back = m.inverse_t(m.t(x)); return np.max(np.abs(back - x) / (np.abs(x) + 1))


def test_rows_three_points_and_roundtrip():
    d = R.normal(3, 2, 5000)
    m = rm.RealLine().fit(d); assert abs(m.t(np.array(m.c))) < 1e-12 and _roundtrip(m, d) < 1e-6
    p = R.pareto(1.5, 5000) + 0.5
    m = rm.NonNegative().fit(p)
    t = m.t(np.array([0.0, np.median(p), 1e300]))
    assert t[0] == -1 and abs(t[1]) < 1e-9 and t[2] < 1 + 1e-15          # 始まり 0 は −1 に届く・中央値が基準・∞ の側は 1 に近づく
    assert _roundtrip(m, p) < 1e-6 and np.all(np.diff(m.t(np.sort(p))) >= 0)
    q = R.random(5000)
    m = rm.Probability(); assert list(m.t(np.array([0.0, 0.5, 1.0]))) == [-1, 0, np.nextafter(1.0, 0)]     # p = 1 も終わりの一つ手前
    assert _roundtrip(m, q[(q > 1e-6) & (q < 1 - 1e-6)]) < 1e-6
    m = rm.Interval(0, 10).fit(q * 10); assert abs(m.t(np.median(q * 10))) < 1e-9 and _roundtrip(m, q * 10) < 1e-6
    assert np.allclose(m.n(np.array([2.0, 7.0])), np.exp(m.logn(np.array([2.0, 7.0]))))


def test_outside_flags():
    p = R.pareto(1.5, 2000) + 0.5
    assert rm.NonNegative().fit(p).outside(np.array([-1.0, 0.0]))[0] > 0 and rm.NonNegative().fit(p).outside(np.array([0.0]))[0] == 0
    assert rm.Probability().outside(np.array([1.2]))[0] > 0
    m = rm.Interval(0, 1).fit(R.random(100)); assert m.outside(np.array([1.5]))[0] > 0 and m.outside(np.array([0.5]))[0] == 0


def test_cdf_one_hump_and_ends():
    d = np.concatenate([R.normal(0, 0.3, 3000), R.normal(4, 0.3, 3000)])
    m = rm.EmpiricalCDF().fit(d); F = m.F(d)
    hist = np.histogram(F, bins=10, range=(0, 1))[0]; assert hist.min() > 0.8 * hist.mean()
    assert np.allclose(m.t(d), 2 * F - 1, atol=1e-9)                                   # t = 2F − 1
    v = rm.find_valley(d); assert v is not None and 1.0 < v < 3.0
    assert abs(m.t(np.array(v))) < 0.08                                                 # 山が半々なら谷 ≈ 基準
    assert rm.find_valley(R.normal(0, 1, 5000)) is None
    assert m.t(np.array([d.max() + 1.0]))[0] > 1 - 1e-6 and m.outside(np.array([d.max() + 1.0]))[0] > 0
    assert _roundtrip(m, np.quantile(d, [0.1, 0.5, 0.9])) < 1e-3


def test_tail_ends():
    R = np.random.default_rng(7)
    u = R.uniform(-2, 2, 20000)
    t = rm.TailCDF().fit(u)
    assert abs(t.ends[0] + 2) < 0.02 and abs(t.ends[1] - 2) < 0.02
    assert t.outside(np.array([3.0]))[0] > 0 and t.outside(np.array([1.0]))[0] == 0
    p = R.pareto(1.5, 20000) + 0.5
    s = rm.tail_shape(p, 'hi'); assert s['xi'] > 0.3 and s['end'] == math.inf
    tp = rm.TailCDF().fit(p); g = tp.logn(np.array([p.max(), 10 * p.max(), 100 * p.max()]))
    assert np.all(np.diff(g) > 0)                                                       # 見た最大の先でも順序が残る
    q = np.quantile(u, [0.05, 0.5, 0.95]); assert _roundtrip(t, q) < 1e-3


def test_suggest():
    _, why = rm.suggest(R.pareto(1.5, 5000) + 0.5); assert 'NonNegative' in why
    _, why = rm.suggest(R.uniform(0, 1, 5000)); assert 'TailCDF' in why


# ---------------------------------------------------------------- 座標
def test_charts():
    x = np.linspace(-12, 12, 97); x1, x2 = R.normal(0, 3, 200), R.normal(0, 3, 200)
    for c in C.ALL:
        y = c.forward(x)
        assert np.allclose(c.forward(np.array(0.0)), c.self_value, atol=1e-12), c.name          # 基準 x = 0
        FAR = 1e8 if isinstance(c, C.Arctan) else 60.0
        far = c.forward(np.array([-FAR, FAR])); lo, hi = c.ends
        assert abs(far[0] - lo) < 1e-6 and abs(far[1] - hi) < 1e-6, c.name                     # 端
        assert np.allclose(c.inverse(y), x, atol=1e-6), c.name                                  # 往復
        if not np.iscomplexobj(y): assert np.all(np.diff(y) > 0), c.name
        else: assert np.allclose(np.abs(y), 1, atol=1e-12), c.name
        assert np.allclose(c.compose(c.forward(x1), c.forward(x2)), c.forward(x1 + x2), atol=1e-6), c.name
        sh = c.conjugate(lambda v: v + 1.5)(c.forward(np.array([-FAR, FAR])))
        assert abs(sh[0] - lo) < 1e-5 and abs(sh[1] - hi) < 1e-5, c.name                       # 平行移動は端を動かさない
    assert sum(c.closed for c in C.ALL) == 4
    assert np.allclose(rm.Tanh().forward(np.log(np.array([0.5, 1.0, 3.0]))), rm.t_of_n(np.array([0.5, 1.0, 3.0])))
    m = rm.NonNegative().fit(R.pareto(1.5, 1000) + 0.5); v = np.array([0.7, 3.0])
    assert np.allclose(m.from_(rm.HalfAngle(), m.to(rm.HalfAngle(), v)), v)


def test_convert_between_charts():
    x1, x2 = R.normal(0, 2, 300), R.normal(0, 2, 300)
    for a in C.ALL:
        for b in C.ALL:
            assert np.allclose(C.convert(a.forward(x1), a, b), b.forward(x1), atol=1e-6), (a.name, b.name)
            assert np.allclose(C.convert(a.forward(np.array(0.0)), a, b), b.self_value, atol=1e-9)
            lhs = C.convert(a.compose(a.forward(x1), a.forward(x2)), a, b)
            rhs = b.compose(C.convert(a.forward(x1), a, b), C.convert(a.forward(x2), a, b))
            assert np.allclose(lhs, rhs, atol=1e-5), (a.name, b.name)
    for (s, d) in C._CLOSED:
        A, B = getattr(C, s)(), getattr(C, d)(); y = A.forward(x1)
        assert np.allclose(C.convert(y, A, B), C.convert(y, A, B, closed=False), atol=1e-9), (s, d)


def test_napier_chart():
    n = np.array([1e-12, 0.5, 1.0, 2.0, 1e12]); f = rm.Napier().forward(np.log(n))
    assert abs(f[0] - 1) < 1e-9 and abs(f[2] - 2) < 1e-12 and abs(f[4] - math.e) < 1e-9 and np.all(np.diff(f) > 0)
    gw = rm.g_of_logn(np.linspace(-700, 700, 2001)); assert np.all(np.diff(gw) >= 0) and gw.min() >= 0 and gw.max() <= 1
    assert np.isfinite(rm.g_of_logn(np.array([-1e4, 1e4]))).all()
    assert abs(f[3] * rm.Napier().forward(np.log(0.5)) - 4) > 0.05                     # f の積は合成ではない


# ---------------------------------------------------------------- t の上の演算
def test_ops_closed():
    n1 = np.concatenate([[0.0, 0.0, 1.0], R.exponential(2, 500), np.exp(R.normal(0, 5, 500))])
    n2 = np.concatenate([[0.0, 3.0, 1.0], R.exponential(2, 500), np.exp(R.normal(0, 5, 500))])
    t1, t2 = rm.t_of_n(n1), rm.t_of_n(n2)
    assert np.allclose(rm.oplus(t1, t2), rm.t_of_n(n1 * n2), atol=1e-12)                # 掛け算
    assert np.allclose(rm.boxplus(t1, t2), rm.t_of_n(n1 + n2), atol=1e-12)              # 足し算
    for k in (1, 2, 3, 5):
        assert np.allclose(rm.tpow(t1, k), rm.t_of_n(n1 ** k), atol=1e-12)
    m = n1 > 0; assert np.allclose(rm.recip(t1[m]), rm.t_of_n(1 / n1[m]), atol=1e-12)
    assert np.allclose(rm.scale(t1, 2.5), rm.t_of_n(2.5 * n1)) and np.allclose(rm.shift(t1, 0.7), rm.t_of_n(n1 + 0.7))
    # 三つの点が代数から: −1 は掛け算で吸い込み足し算の単位元、0 は掛け算の単位元
    assert rm.oplus(-1.0, 0.3) == -1 and rm.boxplus(-1.0, 0.3) == 0.3 and rm.oplus(0.0, 0.3) == 0.3
    # [−1, 1) の中で閉じる（格子の全組）・分母は正
    g = np.linspace(-1, 1 - 1e-3, 201); A, B = np.meshgrid(g, g)                     # 1 に近すぎると倍精度で 1 に丸まる（終わりへの近づき）
    for op in (rm.oplus, rm.boxplus):
        v = op(A, B); assert np.all(v >= -1 - 1e-15) and np.all(v < 1)
    assert np.all((3 - A - B - A * B) > 0) and np.all((1 + A * B) > 0)
    try:
        rm.tpow(t1, 0.5); assert False
    except ValueError:
        pass


# ---------------------------------------------------------------- 多元数と Lift
def test_cd_algebra():
    R = np.random.default_rng(11)
    for M, g in [(2, None), (2, (1,)), (4, None), (4, (-1, 1)), (8, (-1, -1, 1)), (16, None)]:
        v = R.normal(0, 2, (400, M)); v[:, 0] = 0
        assert np.allclose(rm.cd_prod(v, v, g)[:, 1:], 0, atol=1e-9), (M, g)          # v² は実数
    for M in (1, 2, 4, 8, 16):                                                        # |pq| = |p||q| は 8 次元まで
        p, q = R.normal(size=(300, M)), R.normal(size=(300, M))
        err = np.abs(np.linalg.norm(rm.cd_prod(p, q), axis=-1) - np.linalg.norm(p, axis=-1) * np.linalg.norm(q, axis=-1)).max()
        assert (err < 1e-9) == (M in rm.NORMED), (M, err)


def test_lift_algebra():
    R = np.random.default_rng(3)
    for M in (1, 2, 4, 8, 16):
        z1 = R.normal(size=(500, M)) * np.exp(R.normal(size=(500, 1)) * 2); z2 = R.normal(size=(500, M)) * np.exp(R.normal(size=(500, 1)) * 2)
        z1[0] = 0; z2[1] = 0
        L1, L2 = rm.lift(z1), rm.lift(z2)
        assert np.allclose(np.linalg.norm(L1, axis=-1), 1) and np.all(L1[:, -1] >= -1) and np.all(L1[:, -1] < 1)
        assert np.allclose(rm.lift_add(L1, L2), rm.lift(z1 + z2), atol=1e-12), M      # 和はどの次元でも
        assert np.allclose(rm.lift_conj(L1), rm.lift(rm.cd_conj(z1)), atol=1e-12) and np.allclose(rm.lift_neg(L1), rm.lift(-z1), atol=1e-12)
        assert np.allclose(rm.lift_mul(L1, L2), rm.lift(rm.cd_prod(z1, z2)), atol=1e-12), M      # 積: 8 次元までは簡単な形、16 は一般形
        if M in rm.NORMED:
            nz = np.linalg.norm(z1, axis=-1) > 0
            inv = rm.cd_conj(z1[nz]) / (z1[nz] ** 2).sum(-1, keepdims=True)
            assert np.allclose(rm.lift_inv(L1[nz]), rm.lift(inv), atol=1e-12)
        assert np.allclose(rm.unlift(L1), z1, rtol=1e-9, atol=1e-12)
    for M, g in [(2, (1,)), (4, (-1, 1)), (8, (-1, -1, 1))]:                                       # 分解型も一般形で
        z1, z2 = R.normal(size=(300, M)) * 2, R.normal(size=(300, M)) * 2
        assert np.allclose(rm.lift_mul(rm.lift(z1), rm.lift(z2), g), rm.lift(rm.cd_prod(z1, z2, g)), atol=1e-12), (M, g)
    E = np.eye(16); x, y = (E[1] + E[10])[None], (E[4] - E[15])[None]                              # セデニオンの零因子 → 始まり
    assert np.abs(rm.cd_prod(x, y)).max() < 1e-12 and np.allclose(rm.lift_mul(rm.lift(x), rm.lift(y)), [[0] * 16 + [-1]])
    # 和の向きの交差項: 大きさ 1 の二つを角度だけ変えて足す → t = 0.6, 1/3, 0, −1（同方向・直交・120°・逆向き）
    for th, want in [(0, 0.6), (90, 1 / 3), (120, 0.0), (180, -1.0)]:
        a = math.radians(th); s = rm.lift_add(rm.lift(np.array([[1.0, 0]])), rm.lift(np.array([[math.cos(a), math.sin(a)]])))
        assert abs(s[0, -1] - want) < 1e-12, th
    zo = np.array([[1.0, 0, 0, 0]]); zp = np.array([[0.0, 2.0, 0, 0]])                              # 直交なら高さは ops.boxplus
    assert abs(rm.lift_add(rm.lift(zo), rm.lift(zp))[0, -1] - rm.boxplus(rm.lift_height(zo), rm.lift_height(zp))[0]) < 1e-12
    # 始まり（南極）は掛け算で吸い込み、足し算の単位元
    S = rm.lift(np.zeros((1, 4))); L = rm.lift(R.normal(size=(1, 4)))
    assert np.allclose(S, [[0, 0, 0, 0, -1]]) and np.allclose(rm.lift_mul(S, L), S) and np.allclose(rm.lift_add(S, L), L)
    assert np.allclose(rm.lift_mul(rm.lift(np.array([[1.0, 0, 0, 0]])), L), L)         # 基準 1 は掛け算の単位元
    P = np.array([[0.0, 0, 1], [0.0, 0, -1]]); assert np.all(rm.unlift(P) == 0) and list(rm.lift_outside(P)) == [1, 0]


def test_polar_tanh_and_g():
    Z = R.normal(size=(200, 4)) * np.exp(R.normal(size=(200, 1)) * 2); Z[0] = 0
    r = np.linalg.norm(Z, axis=-1); W = rm.polar_tanh(Z)
    assert np.all(W[0] == 0)
    t = np.sum(W * Z, -1)[1:] / r[1:] ** 2
    assert np.allclose(t, rm.t_of_n(r[1:] ** 2), atol=1e-12) and np.allclose(t, rm.lift_height(Z[1:]), atol=1e-12)
    assert np.linalg.norm(rm.polar_tanh(np.array([[100.0, 0]]))) > 99                   # 有界でない
    G = rm.polar_g(Z); assert np.all(G[0] == 0)
    assert np.allclose(np.linalg.norm(G[1:], axis=-1), rm.g_of_logn(np.log(r[1:])), atol=1e-14)
    assert rm.g_of_n(np.array([0.0]))[0] == 0.0 and rm.g_of_n(np.array([np.inf]))[0] == 1.0


def test_stereo():
    S = rm.Stereo
    V = np.array([[0.0, 0, 0], [1.0, 0, 0], [0, 0.6, 0.8], [1e8, 0, 0]])
    n = S.to_dir(V); assert np.allclose(np.linalg.norm(n, axis=-1), 1)
    assert np.allclose(n[0], [1, 0, 0, 0]) and np.allclose(n[1], [0, 1, 0, 0]) and n[3, 0] < -1 + 1e-15
    assert np.allclose(S.angle(V)[:3], [0, np.pi / 2, np.pi / 2]) and np.allclose(S.f(V)[:3], [1, 2, 2])
    Vr = R.normal(size=(300, 7)) * 3; assert np.allclose(S.of_vector(S.to_dir(Vr)), Vr, atol=1e-9)
    Zr = R.normal(size=(300, 8)); assert np.allclose(S.to_dir(S.of_vector(Zr)), Zr / np.linalg.norm(Zr, axis=-1, keepdims=True), atol=1e-12)
    E = np.array([[0.0, 0, 0], [-2.0, 0, 0], [3.0, 0, 0]])
    assert np.all(S.of_vector(E) == 0) and list(S.outside(E)) == [0, 1, 0]
    Z = R.normal(size=(50, 4)); L = rm.lift(Z); st = S.to_dir(Z)
    assert np.allclose(L[:, -1], -st[:, 0]) and np.allclose(L[:, :-1], st[:, 1:])     # lift と同じ球


# ---------------------------------------------------------------- 複素・分解型・二次代数
def test_polar():
    z = R.normal(0, 3, 500) + 1j * R.normal(0, 3, 500); z[:3] = [0, 1e-9, 1e9]
    m = rm.PolarMap().fit(z); w = m.forward(z)
    assert np.all(np.abs(w) < 1 + 1e-12) and abs(w[0]) == 0 and abs(abs(w[2]) - 1) < 1e-6
    assert np.allclose(np.angle(w[3:]), np.angle(z[3:])) and np.allclose(m.inverse(w[3:]), z[3:], rtol=1e-6)
    med = np.median(np.abs(z[z != 0])); assert abs(abs(m.forward(np.array([med + 0j]))[0]) - 0.5) < 1e-9
    i1, i2 = R.integers(3, 500, 50), R.integers(3, 500, 50)
    assert np.allclose(m.inverse(m.mul(w[i1], w[i2])), z[i1] * z[i2], rtol=1e-6)
    a = rm.PolarMap(target=rm.Napier()).fit(z); wa = a.forward(z[3:])
    assert np.all((np.abs(wa) > 1) & (np.abs(wa) < math.e)) and np.allclose(a.inverse(wa), z[3:], rtol=1e-6)
    try:
        rm.PolarMap(target=rm.Tanh()); assert False
    except ValueError:
        pass


def test_split_polar():
    ab = R.normal(0, 3, (600, 2)); m = rm.SplitPolarMap().fit(ab)
    su, sw, Rr, V = m.forward(ab)
    assert np.allclose(m.inverse(su, sw, Rr, V), ab, atol=1e-8)
    fut = (ab[:, 0] > np.abs(ab[:, 1])); assert np.allclose(V[fut], ab[fut, 1] / ab[fut, 0], atol=1e-12)
    i1, i2 = R.integers(0, 600, 80), R.integers(0, 600, 80)
    m1 = tuple(t[i1] for t in (su, sw, Rr, V)); m2 = tuple(t[i2] for t in (su, sw, Rr, V))
    assert np.allclose(m.inverse(*m.mul(m1, m2)), rm.split_mul(ab[i1], ab[i2]), rtol=1e-6, atol=1e-8)
    null = np.array([[1.0, 1.0], [2.0, -2.0], [0.0, 0.0]]); nu, nw, nR, nV = m.forward(null)
    assert np.allclose(nV, [1.0, -1.0, 0.0]) and np.allclose(nR, 0) and np.all(m.outside(null) == 1)


def test_quad_polar():
    R = np.random.default_rng(11)
    for M, g in [(2, None), (2, (1,)), (4, None), (4, (-1, 1)), (8, (-1, -1, 1)), (16, None)]:
        X = R.normal(0, 2, (400, M)); m = rm.QuadPolarMap(M, g).fit(X); out = m.forward(X)
        assert np.allclose(m.inverse(out), X, atol=1e-6), (M, g)
        if g is None: assert np.all(out['kind'][np.linalg.norm(X[:, 1:], axis=1) > 0] == 1)
        elif M == 2: assert np.all(out['kind'] == -1)
        else: assert set(np.unique(out['kind'])) >= {-1, 1}
    m = rm.QuadPolarMap(4, (-1, 1)).fit(R.normal(size=(200, 4)))
    s = rm.basis_squares(4, (-1, 1)); i_ell, i_hyp = int(np.argmin(s[1:]) + 1), int(np.argmax(s[1:]) + 1)
    Xp = np.zeros((3, 4)); Xp[:, 0] = [1.0, -2.0, 0.5]; Xp[:, i_ell] = [0.3, 1.0, -2.0]; Xp[:, i_hyp] = Xp[:, i_ell]
    op = m.forward(Xp); assert np.all(op['kind'] == 0) and np.allclose(m.inverse(op), Xp, atol=1e-9)


def test_cd_matches_total_arith():
    """total-arith-cuda が手元にあるときだけ: 二つのケイリー＝ディクソンの表（符号 γ つき）が一致するか。"""
    ta = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'total-arith-cuda')
    if not os.path.isdir(ta): return
    sys.path.insert(0, ta)
    try:
        import total_core as tc
        tc.cd_prod(np.ones(2), np.ones(2), (1,))
    except (ImportError, TypeError):
        return
    for M, g in [(2, (1,)), (4, (-1, 1)), (8, (-1, -1, 1)), (16, None), (16, (1, -1, 1, -1))]:
        E = np.eye(M)
        for i in range(M):
            for j in range(M):
                assert np.array_equal(rm.cd_prod(E[i], E[j], g), tc.cd_prod(E[i], E[j], g)), (M, g, i, j)


# ---------------------------------------------------------------- 関係子
def test_relators():
    li = R.normal(size=50); assert np.allclose(rm.selfnorm_relation(li, li, 1.3, 0.4, lr=0.7), 0.7)
    t = np.array([-1 + 1e-12, -0.5, 0.0, 0.5, 1 - 1e-12])
    s = rm.translate(t, 1.0)
    assert abs(s[0] + 1) < 1e-6 and abs(s[-1] - 1) < 1e-6 and abs(s[2] - math.tanh(0.5)) < 1e-12       # 端は動かず基準が動く
    assert np.allclose(s[1:-1], rm.oplus(t[1:-1], math.tanh(0.5)))                                     # = t ⊕ tanh(a/2)
    assert np.allclose(rm.scale_chart(np.array([0.0]), 3.0), 0) and np.allclose(rm.scale_chart(t[1:-1], -1.0), -t[1:-1])
    assert rm.exceed(np.array([1.2]))[0] > 0 and rm.exceed(np.array([0.3]))[0] == 0


# ---------------------------------------------------------------- torch: 同じ値・微分・壊れない
def test_torch():
    try:
        import torch
    except ImportError:
        return
    x = np.linspace(-40, 40, 101)
    assert np.allclose(rm.g_of_logn(torch.tensor(x)).numpy(), rm.g_of_logn(x), atol=1e-12)
    xt = torch.tensor(x, requires_grad=True); rm.g_of_logn(xt).sum().backward(); assert np.allclose(xt.grad.numpy(), rm.dg_dlogn(x), atol=1e-6)
    d = R.normal(size=1000)
    for m in (rm.RealLine().fit(d), rm.EmpiricalCDF().fit(d)): assert np.allclose(m.t(torch.tensor(d)).numpy(), m.t(d), atol=1e-12)
    for c in C.ALL: assert np.allclose(c.forward(torch.tensor(x[::5])).numpy(), c.forward(x[::5]), atol=1e-12), c.name
    z = R.normal(size=50) + 1j * R.normal(size=50); m = rm.PolarMap().fit(z)
    assert np.allclose(m.forward(torch.tensor(z)).numpy(), m.forward(z), atol=1e-12)
    # 多元数の演算も同じ値
    a, b = R.normal(size=(20, 8)), R.normal(size=(20, 8))
    assert np.allclose(rm.lift_mul(rm.lift(torch.tensor(a)), rm.lift(torch.tensor(b))).numpy(), rm.lift_mul(rm.lift(a), rm.lift(b)))
    assert np.allclose(rm.lift_add(rm.lift(torch.tensor(a)), rm.lift(torch.tensor(b))).numpy(), rm.lift_add(rm.lift(a), rm.lift(b)))
    # 原点のまわりで 2 回微分が有界（lift, polar_tanh, Lift の座標の積・和）; polar_g は 1 階から発散
    dv = torch.tensor([0.6, -0.8, 0.0, 0.0], dtype=torch.float64); other = torch.tensor([0.3, 0.2, -0.5, 0.1], dtype=torch.float64)
    o16 = torch.tensor(R.normal(size=16), dtype=torch.float64)
    fns = [lambda v: rm.lift(v), rm.polar_tanh, lambda v: rm.lift_mul(rm.lift(v), rm.lift(other)), lambda v: rm.lift_add(rm.lift(v), rm.lift(other)),
           lambda v: rm.lift_mul(rm.lift(torch.cat([v, v.new_zeros(12)])), rm.lift(o16))]
    for fn in fns:                                                                              # 原点へ近づけても 1 階・2 階が有限のまま同じ値へ
        nJ, nH = [], []
        for h in (1e-2, 1e-5, 1e-8, 0.0):
            J = torch.autograd.functional.jacobian(fn, h * dv); H = torch.autograd.functional.hessian(lambda v: fn(v).sum(), h * dv)
            assert torch.isfinite(J).all() and torch.isfinite(H).all(); nJ.append(J.norm().item()); nH.append(H.norm().item())
        assert abs(nJ[2] - nJ[3]) < 1e-6 * (1 + nJ[3]) and abs(nH[2] - nH[3]) < 1e-5 * (1 + nH[3])
    d2 = dv[:2]; Jg = [torch.autograd.functional.jacobian(rm.polar_g, h * d2).norm().item() for h in (1e-2, 1e-8)]
    assert Jg[1] > 3 * Jg[0]
    # どこでも壊れない: |z|² があふれる大きさでも値・勾配は有限
    for dt in (torch.float32, torch.float64):
        for v in ((1e20, 3e38) if dt == torch.float32 else (1e160, 1.7e308)):
            big = torch.tensor([[v, 0.0], [0.0, -v]], dtype=dt, requires_grad=True)
            y = rm.polar_tanh(big); y.sum().backward(); bl = big.detach().clone().requires_grad_(); L = rm.lift(bl); L.sum().backward()
            assert torch.isfinite(y).all() and torch.isfinite(big.grad).all() and torch.isfinite(L).all() and torch.isfinite(bl.grad).all()
    # t の上の演算も [−1, 1) の端まで勾配が有限
    tt = torch.tensor([-1.0, -0.3, 0.0, 0.9], dtype=torch.float64, requires_grad=True)
    (rm.oplus(tt, tt.flip(0)) + rm.boxplus(tt, tt.flip(0)) + rm.tpow(tt, 3)).sum().backward(); assert torch.isfinite(tt.grad).all()


# ---------------------------------------------------------------- 有限精度（float32）: 補助座標の対と、Lift の桁落ちしない逆写像
def test_float32_range():
    f = np.float32
    t, P = f(0.0), rm.pair_of_n(np.array(1.0, dtype=f)); t10, P10 = f(9 / 11), rm.pair_of_n(np.array(10.0, dtype=f))
    for k in range(1, 41):
        t = rm.oplus(t, t10); P = rm.pmul(P, P10)
        assert P.dtype == f and abs(rm.logn_of_pair(P.astype(np.float64)) / math.log(10) - k) < 2e-4 * k, k     # 対は 10⁴⁰ まで（float32 の最大 3e38 を超えても）
    assert t < 1 and t == np.nextafter(f(1), f(0))                                                    # t だけでは 1 の一つ手前で止まる（届かない）
    Q = rm.pair_of_n(np.array(1e-30, dtype=f)); S = rm.padd(Q, Q)                                        # 小さい側も（b に持つ）
    assert abs(rm.logn_of_pair(S.astype(np.float64)) - math.log(2e-30)) < 1e-4
    assert np.allclose(rm.precip(P10), rm.pair_of_n(np.array(0.1, dtype=f)), atol=1e-7)
    assert np.allclose(rm.ppow(P10, 3), rm.pair_of_n(np.array(1000.0, dtype=f)), rtol=1e-5)
    I = rm.pair_of_n(np.array([0.0, np.inf])); assert np.array_equal(I, [[2, 0], [np.nextafter(0.0, 1), 2]])  # 0 はちょうど・∞ は終わりの一つ手前
    # Lift: 大きさ 10 の四元数を 30 回掛けて、float32 のまま読み戻す（h は 1 に丸まるが a が大きさを持つ）
    R = np.random.default_rng(5); u = R.normal(size=(30, 4)).astype(f); u = 10 * u / np.linalg.norm(u, axis=-1, keepdims=True)
    L = rm.lift(u[:1]); z = u[0].astype(np.float64)[None]
    for i in range(1, 30):
        L = rm.lift_mul(L, rm.lift(u[i:i + 1])); z = rm.cd_prod(z, u[i:i + 1].astype(np.float64))
    assert L.dtype == f and L[0, -1] == np.nextafter(f(1), f(0))                                      # 高さは精度の上限（1 の一つ手前）で止まる
    zz = rm.unlift(L).astype(np.float64)
    assert abs(np.log10(np.linalg.norm(zz)) - 30) < 1e-3 and np.allclose(zz / np.linalg.norm(zz), z / np.linalg.norm(z), atol=1e-4)
    # 和と一般形の積（射影座標）も float32 の全域で: 大きさ 1e-30 〜 1e37 の同じ向き・逆向き・直交、セデニオンの積
    for e in (-30, -10, 0, 10, 20, 30, 37):
        v = 10.0 ** e; a = np.array([[v, 0, 0, 0]], dtype=f); b = np.array([[0, v, 0, 0]], dtype=f)
        for L, want in [(rm.lift_add(rm.lift(a), rm.lift(2 * a)), 3 * v), (rm.lift_add(rm.lift(-a), rm.lift(2 * a)), v),
                        (rm.lift_add(rm.lift(a), rm.lift(b)), math.sqrt(2) * v)]:
            assert L.dtype == f and abs(np.linalg.norm(rm.unlift(L).astype(np.float64)) / want - 1) < 1e-6, e
        z1 = (R.normal(size=(1, 16)) * math.sqrt(v)).astype(f); z2 = (R.normal(size=(1, 16)) * math.sqrt(v)).astype(f)
        true = rm.cd_prod(z1.astype(np.float64), z2.astype(np.float64)); got = rm.unlift(rm.lift_mul(rm.lift(z1), rm.lift(z2))).astype(np.float64)
        assert np.abs(got - true).max() < 1e-6 * np.abs(true).max(), e
    for M in (4, 8, 16):                                                                     # 極端から基準へ戻る: 10^e × 10^−e（両極の近くの組）
        u = R.normal(size=(1, M)); u /= np.linalg.norm(u); w_ = R.normal(size=(1, M)); w_ /= np.linalg.norm(w_)
        for e in (10, 30, 37):
            got = rm.unlift(rm.lift_mul(rm.lift((u * 10.0 ** e).astype(f)), rm.lift((w_ * 10.0 ** -e).astype(f)))).astype(np.float64)
            assert np.allclose(got, rm.cd_prod(u, w_), rtol=1e-5, atol=1e-6), (M, e)
    # lift と unlift の往復: float32 で 1e-30 〜 1e38 まで（|z|² を作らない）
    for v in (1e-30, 1e-5, 1.0, 1e5, 1e20, 1e30, 1e38):                                      # |z| が float32 の最大 3.4e38 未満
        zv = np.array([[v, -v / 2, 0, v / 3]], dtype=f); back = rm.unlift(rm.lift(zv))
        assert np.allclose(back.astype(np.float64), zv.astype(np.float64), rtol=1e-6), v


# ---------------------------------------------------------------- 射影座標 z = w/s
def test_proj():
    from range_maps import proj as P
    R = np.random.default_rng(9)
    for M, g in [(4, None), (8, None), (16, None), (8, (-1, -1, 1))]:
        z1, z2 = R.normal(size=(300, M)) * 3, R.normal(size=(300, M)) * 3; A, B = P.proj(z1), P.proj(z2)
        assert np.allclose(np.linalg.norm(A, axis=-1), 1)                                          # 割り直し: |w|² + s² = 1
        assert np.allclose(P.unproj(P.add(A, B)), z1 + z2, atol=1e-12) and np.allclose(P.unproj(P.mul(A, B, g)), rm.cd_prod(z1, z2, g), atol=1e-11)
        assert np.allclose(P.unproj(P.neg(A)), -z1) and np.allclose(P.unproj(P.conj(A)), rm.cd_conj(z1))
        assert np.allclose(P.lift_of_proj(P.mul(A, B, g)), rm.lift(rm.cd_prod(z1, z2, g)), atol=1e-12)   # Lift へ割り算なし
        assert np.allclose(P.unproj(P.proj_of_lift(rm.lift(z1))), z1, atol=1e-12)
    assert np.allclose(P.lift_of_proj(P.proj(np.zeros((1, 4)))), [[0, 0, 0, 0, -1]])                # 0 → 始まり
    assert np.allclose(P.lift_of_proj(np.array([[1.0, 0, 0, 0, 0]])), [[0, 0, 0, 0, 1]])              # s = 0 → ∞（北極）
    # 指数つき（float32 のまま 10¹⁰⁰⁰・10⁻³³⁰）
    f = np.float32; X, E = P.proj_e(np.array([[1.0, 0, 0, 0]], dtype=f)); T, ET = P.proj_e(np.array([[10.0, 0, 0, 0]], dtype=f))
    for _ in range(1000): X, E = P.mul_e(X, E, T, ET)
    assert X.dtype == f and abs(P.logsize_e(X.astype(np.float64), E)[0] / math.log(10) - 1000) < 1e-3
    S, ES = P.add_e(X, E, X, E); assert abs(P.logsize_e(S.astype(np.float64), ES)[0] / math.log(10) - 1000 - math.log10(2)) < 1e-3
    Y, EY = P.proj_e(np.array([[1e-30, 0, 0, 0]], dtype=f)); Q = P.proj(np.array([[1e-3, 0, 0, 0]], dtype=f))
    for _ in range(100): Y, EY = P.mul_e(Y, EY, Q, 0 * EY)
    assert abs(P.logsize_e(Y.astype(np.float64), EY)[0] / math.log(10) + 330) < 1e-3
    try:
        import torch
    except ImportError:
        return
    # 割り直しの最大成分が切り替わる所でも、読み取りの勾配は Lift の勾配と同じ（0 次同次）
    z = torch.tensor([[1.0, 1.0, 0.3, -0.2]], dtype=torch.float64, requires_grad=True)       # 最大成分が同点
    o = torch.tensor([[0.4, -0.7, 0.2, 0.9]], dtype=torch.float64)
    g1 = torch.autograd.grad(P.lift_of_proj(P.mul(P.proj(z), P.proj(o))).sum(), z)[0]
    g2 = torch.autograd.grad(rm.lift(rm.cd_prod(z, o)).sum(), z)[0]
    assert torch.allclose(g1, g2, atol=1e-12)


# ---------------------------------------------------------------- ∞ × 0 の約束（指数なし）と、指数つきでは計算で出ること
def test_inf_times_zero():
    from range_maps import proj as P
    assert rm.oplus(-1.0, 1.0) == -1 and np.array_equal(rm.pmul(rm.pair_of_n(np.array(0.0)), rm.pair_of_n(np.array(np.inf))), [2, 0])
    N, S = rm.lift(np.zeros((1, 4))), np.array([[0.0, 0, 0, 0, 1]])                        # 南極（0）と北極（∞）
    for M in (rm.lift_mul(N, S), rm.lift_mul(S, N), P.lift_of_proj(P.mul(P.proj(np.zeros((1, 4))), np.array([[1.0, 0, 0, 0, 0]])))):
        assert np.allclose(M, [[0, 0, 0, 0, -1]])                                            # 左右どちらでも 0（始まり）
    S16 = np.zeros((1, 17)); S16[0, -1] = 1; assert np.allclose(rm.lift_mul(rm.lift(np.zeros((1, 16))), S16), np.r_[np.zeros(16), -1][None])
    inf_m = P.add(np.array([[1.0, 0, 0, 0, 0]]), np.array([[-1.0, 0, 0, 0, 0]])); assert np.allclose(inf_m, [[0, 0, 0, 0, 1]])   # ∞ − ∞ も 0
    f = np.float32; B, EB = P.proj_e(np.array([[1e30, 0, 0, 0]], dtype=f)); S, ES = P.proj_e(np.array([[1e-30, 0, 0, 0]], dtype=f))
    b, eb, s_, es = B, EB, S, ES
    for _ in range(19): b, eb = P.mul_e(b, eb, B, EB); s_, es = P.mul_e(s_, es, S, ES)
    X, EX = P.mul_e(b, eb, s_, es); assert abs(P.logsize_e(X.astype(np.float64), EX)[0]) < 1e-5          # 10⁶⁰⁰ × 10⁻⁶⁰⁰ = 1
    try:
        import torch
    except ImportError:
        return
    tt = torch.tensor([-1.0, 0.3], requires_grad=True); rm.oplus(tt, torch.tensor([1.0, 0.5])).sum().backward(); assert torch.isfinite(tt.grad).all()


def test_zero_kinds():
    """丸めを範囲として持つ印: 本当の 0 × 丸めの ∞ はちょうど 0、丸めの 0 × 丸めの ∞ は ε〜∞（向きは分かる, 代表値は大きさ 1）、
    ∞ + ∞ は向きが 90° 以内なら ∞・ほぼ逆向きなら ε〜∞・ちょうど逆向きなら 0〜∞。"""
    from range_maps import proj as P
    f = np.float32; E = np.eye(16)
    N = lambda z: (P.proj(np.asarray(z, dtype=f)), np.zeros(len(z), dtype=int))
    size = lambda PK: np.linalg.norm(P.unproj(PK[0].astype(np.float64)))
    zero, one = N([[0, 0, 0, 0]]), N([[1, 0, 0, 0]])
    INF = P.mul_k(*N([[1e30, 0, 0, 0]]), *N([[1e30, 0, 0, 0]])); Z = P.mul_k(*N([[0, 1e-30, 0, 0]]), *N([[0, 1e-30, 0, 0]]))
    assert INF[1][0] == P.ROUNDED_INF and size(INF) > 1e37 and Z[1][0] == P.ROUNDED_ZERO and 0 < size(Z) < 1e-37
    assert np.allclose(P.unproj(Z[0].astype(np.float64))[0] / size(Z), [-1, 0, 0, 0])                 # 丸めの 0 も向き（j·j = −1）を持つ
    for a, b in [(zero, INF), (INF, zero)]:
        R_ = P.mul_k(*a, *b); assert R_[1][0] == P.NORMAL and size(R_) == 0                              # ちょうど 0（左右どちらでも）
    for a, b in [(Z, INF), (INF, Z)]:
        R_ = P.mul_k(*a, *b); assert R_[1][0] == P.UNKNOWN_NONZERO and abs(size(R_) - 1) < 1e-6           # ε〜∞, 代表値は大きさ 1
        assert np.allclose(P.unproj(R_[0].astype(np.float64)), [[-1, 0, 0, 0]], atol=1e-6)               # 向きは分かる
    assert P.mul_k(*Z, *N([[2, 0, 0, 0]]))[1][0] == P.ROUNDED_ZERO and P.mul_k(*INF, *one)[1][0] == P.ROUNDED_INF
    zd = P.mul_k(P.proj((E[1] + E[10])[None].astype(f)), np.zeros(1, int), P.proj((E[4] - E[15])[None].astype(f)), np.zeros(1, int))
    assert zd[1][0] == P.NORMAL and size(zd) == 0                                                         # 零因子は本当の 0
    assert P.add_k(*N([[3, 1, 0, 0]]), *N([[-3, -1, 0, 0]]))[1][0] == P.NORMAL                         # ちょうどの打ち消し
    INFm = P.mul_k(*N([[-1e30, 0, 0, 0]]), *N([[1e30, 0, 0, 0]])); INFy = P.mul_k(*N([[0, 1e30, 0, 0]]), *N([[1e30, 0, 0, 0]]))
    INFa = P.mul_k(*N([[-1e30, 1e29, 0, 0]]), *N([[1e30, 0, 0, 0]]))
    assert P.add_k(*INF, *INF)[1][0] == P.ROUNDED_INF and P.add_k(*INF, *INFy)[1][0] == P.ROUNDED_INF
    U = P.add_k(*INF, *INFm); assert U[1][0] == P.UNKNOWN and abs(size(U) - 1) < 1e-6                    # 0〜∞, 代表値は大きさ 1
    assert P.add_k(*INF, *INFa)[1][0] == P.UNKNOWN_NONZERO
    assert P.add_k(*INF, *one)[1][0] == P.ROUNDED_INF and P.add_k(*Z, *one)[1][0] == P.NORMAL
    assert P.mul_k(*U, *one)[1][0] == P.UNKNOWN and P.mul_k(*U, *zero)[1][0] == P.NORMAL                 # 不明 × 本当の 0 = 0
    # rng を渡すと不明を乱数で引く: ε〜∞ は向きを保ち大きさの t が (−1, 1) で一様（平均 ≈ 0 = 代表値）
    g = np.random.default_rng(0); Zr, Ir = (np.repeat(x, 4000, 0) for x in Z), (np.repeat(x, 4000, 0) for x in INF)
    Rr, kr = P.mul_k(*Zr, *Ir, rng=g); tt = P.lift_of_proj(Rr.astype(np.float64))[:, -1]
    assert np.all(kr == P.UNKNOWN_NONZERO) and abs(tt.mean()) < 0.05 and tt.min() > -1 and tt.max() < 1 and np.histogram(tt, 4, (-1, 1))[0].min() > 800
    dirs = P.unproj(Rr.astype(np.float64)); assert np.allclose(dirs / np.linalg.norm(dirs, axis=-1, keepdims=True), [[-1, 0, 0, 0]], atol=1e-5)
    Ur, ku = P.add_k(*(np.repeat(x, 2000, 0) for x in INF), *(np.repeat(x, 2000, 0) for x in INFm), rng=g)
    du = P.unproj(Ur.astype(np.float64)); du /= np.linalg.norm(du, axis=-1, keepdims=True)
    assert np.all(ku == P.UNKNOWN) and np.abs(du.mean(0)).max() < 0.06                                    # 0〜∞ の向きは球の上で一様
    # 同じ向きの ∞ + ∞ は ∞（印なしの add でも）、ちょうど北極
    inf_x, inf_y = np.array([[1.0, 0, 0, 0, 0]]), np.array([[0, 1.0, 0, 0, 0]])
    assert np.allclose(P.add(inf_x, inf_x), inf_x) and np.allclose(P.add(inf_x, inf_y)[0, :2], [2 ** -0.5, 2 ** -0.5])
    N_ = np.array([[0, 0, 0, 0, 1.0]]); one4 = rm.lift(np.array([[1.0, 0, 0, 0]]))
    assert np.allclose(rm.lift_add(N_, one4), N_) and np.allclose(rm.lift_mul(N_, rm.lift(np.array([[2.0, 0, 0, 0]]))), N_)
    assert np.allclose(rm.lift_add(N_, N_), N_) and np.allclose(P.unproj(P.proj_of_lift(N_)), 0)

def test_division_pseudo_inverse():
    """割り算: 0 で割ると 0（擬似逆, a/0 = 0）。これで ⊕・⊞・⊖・逆数が [−1, 1) の中で閉じる。"""
    from range_maps import proj as P
    R = np.random.default_rng(13)
    n1, n2 = np.exp(R.normal(0, 4, 500)), np.exp(R.normal(0, 4, 500))
    assert np.allclose(rm.ominus(rm.t_of_n(n1), rm.t_of_n(n2)), rm.t_of_n(n1 / n2), atol=1e-12)
    assert rm.ominus(0.3, -1.0) == -1 and rm.ominus(-1.0, -1.0) == -1 and rm.recip(-1.0) == -1 and rm.recip(0.4) == -0.4
    g = np.linspace(-1, 1 - 1e-3, 101); A, B = np.meshgrid(g, g); v = rm.ominus(A, B); assert np.all((v >= -1) & (v < 1))
    assert np.allclose(rm.logn_of_pair(rm.pdiv(rm.pair_of_n(n1), rm.pair_of_n(n2))), np.log(n1 / n2))
    assert np.array_equal(rm.precip(rm.pair_of_n(np.array(0.0))), [2, 0])
    for M in (1, 2, 4, 8, 16):
        z = R.normal(size=(200, M)) * np.exp(R.normal(size=(200, 1)) * 3); z[0] = 0; zi = rm.cd_inv(z)
        assert np.all(zi[0] == 0)
        assert np.allclose(rm.cd_prod(z[1:], zi[1:]), np.eye(M)[0], atol=1e-9) and np.allclose(rm.cd_prod(zi[1:], z[1:]), np.eye(M)[0], atol=1e-9)
        if M in rm.NORMED:
            z2 = R.normal(size=(200, M)) * 2
            assert np.allclose(rm.lift_div(rm.lift(z2), rm.lift(z)), rm.lift(rm.cd_prod(z2, zi)), atol=1e-12)
            assert np.allclose(rm.lift_div(rm.lift(z2), rm.lift(z), side='left'), rm.lift(rm.cd_prod(zi, z2)), atol=1e-12)
            assert np.allclose(P.unproj(P.div(P.proj(z2), P.proj(z))), rm.cd_prod(z2, zi), atol=1e-9)
    S = rm.lift(np.zeros((1, 4))); assert np.allclose(rm.lift_inv(S), S)                       # 0 の逆数は 0（南極のまま）
    assert np.allclose(P.inv(P.proj(np.zeros((1, 4)))), [[0, 0, 0, 0, 1]])
    f = np.float32; zt = np.array([[1e-30, 2e-30, 0, 0]], dtype=f)                              # float32 でも |z|² を作らない
    assert np.allclose(rm.cd_inv(zt).astype(np.float64), rm.cd_inv(zt.astype(np.float64)), rtol=1e-5)
    N = lambda z: (P.proj(np.asarray(z, dtype=f)), np.zeros(len(z), dtype=int))                # 印つき: 丸めの 0 ↔ 丸めの ∞
    Z = P.mul_k(*N([[0, 1e-30, 0, 0]]), *N([[0, 1e-30, 0, 0]])); I = P.inv_k(*Z)
    assert I[1][0] == P.ROUNDED_INF and P.inv_k(*I)[1][0] == P.ROUNDED_ZERO and P.inv_k(*N([[0, 0, 0, 0]]))[1][0] == P.CONVENTION_ZERO


def test_solve_and_convention_zero():
    """割り算を解く（ムーア＝ペンローズ）と、約束の 0 の印。"""
    from range_maps import proj as P
    R = np.random.default_rng(21)
    for M in (4, 8):                                                                         # 八元数までは a·b⁺ が x b = a を解く
        a, b = R.normal(size=(100, M)), R.normal(size=(100, M))
        x = rm.cd_solve(a, b); assert np.allclose(rm.cd_prod(x, b), a, atol=1e-9) and np.allclose(x, rm.cd_prod(a, rm.cd_inv(b)), atol=1e-9)
        y = rm.cd_solve(a, b, 'left'); assert np.allclose(rm.cd_prod(b, y), a, atol=1e-9) and np.allclose(y, rm.cd_prod(rm.cd_inv(b), a), atol=1e-9)
    E = np.eye(16); a, b = (E[1] + E[10])[None], (E[4] - E[15])[None]                         # セデニオン: ab = 0
    assert np.abs(rm.cd_prod(rm.cd_prod(a, b), rm.cd_inv(b))).max() < 1e-12                    # (ab)b⁺ = 0 ≠ a
    c = R.normal(size=(1, 16)); x = rm.cd_solve(c, b)                                          # 零因子 b で x b = c を最小二乗で
    Rb = rm.hyper._mulmat(b, 'right', None)[0]; assert np.allclose(Rb.T @ (Rb @ x[0] - c[0]), 0, atol=1e-9)
    assert np.allclose(rm.cd_solve(c, np.zeros((1, 16))), 0)                                     # 0 で割ると 0
    f = np.float32; N = lambda z: (P.proj(np.asarray(z, dtype=f)), np.zeros(len(z), dtype=int))
    zero, two, one = N([[0, 0, 0, 0]]), N([[2, 0, 0, 0]]), N([[1, 0, 0, 0]])
    q, k = P.div_k(*two, *zero); assert k[0] == P.CONVENTION_ZERO and np.allclose(P.unproj(q), 0)   # 有限 ÷ 本当の 0 = 約束の 0
    q, k = P.div_k(*zero, *zero); assert k[0] == P.CONVENTION_ZERO
    q, k = P.div_k(*zero, *two); assert k[0] == P.NORMAL and np.allclose(P.unproj(q), 0)          # 0 ÷ 非零 = 本当の 0
    q, k = P.div_k(*two, *one); assert k[0] == P.NORMAL and np.allclose(P.unproj(q.astype(np.float64)), [[2, 0, 0, 0]])
    c0 = P.div_k(*two, *zero); assert P.add_k(*c0, *one)[1][0] == P.CONVENTION_ZERO and P.mul_k(*c0, *one)[1][0] == P.CONVENTION_ZERO   # 引き継ぐ
    Z = P.mul_k(*N([[0, 1e-30, 0, 0]]), *N([[0, 1e-30, 0, 0]])); assert P.div_k(*one, *Z)[1][0] == P.ROUNDED_INF   # 丸めの 0 で割ると丸めの ∞
    try:
        import torch
    except ImportError:
        return
    at, bt = torch.randn(5, 8, dtype=torch.float64), torch.randn(5, 8, dtype=torch.float64)
    assert torch.allclose(rm.cd_solve(at, bt), torch.as_tensor(rm.cd_solve(at.numpy(), bt.numpy())))


def test_exp_log_pow():
    """Lift の座標で exp・log・べき: 実部 → 高さ, 虚部 → 回転; べきはラピディティと角度を p 倍。"""
    R = np.random.default_rng(31)
    def exp_series(z, K=80):
        out = np.zeros_like(z); out[..., 0] = 1; term = out.copy()
        for k in range(1, K): term = rm.cd_prod(term, z) / k; out = out + term
        return out
    for M in (1, 2, 4, 8, 16):
        z = R.normal(size=(200, M)) * 1.2
        assert np.allclose(rm.lift_exp(z), rm.lift(exp_series(z)), atol=1e-12), M
        zz = z.copy()
        if M > 1: zz[:, 1:] *= np.minimum(1, 2.5 / np.linalg.norm(z[:, 1:], axis=1, keepdims=True))     # 主値（|虚部| < π）
        assert np.allclose(rm.lift_log(rm.lift_exp(zz)), zz, atol=1e-12), M
        p3 = rm.cd_prod(rm.cd_prod(z, z), z); assert np.allclose(rm.lift_pow(rm.lift(z), 3), rm.lift(p3), atol=1e-12), M
        zp = np.abs(z) if M == 1 else z
        r = rm.unlift(rm.lift_pow(rm.lift(zp), 0.5)); assert np.allclose(rm.cd_prod(r, r), zp, atol=1e-12), M
        q = rm.unlift(rm.lift_pow(rm.lift(zp), -1.0)); nz = np.linalg.norm(zp, axis=-1) > 0
        assert np.allclose(q[nz], rm.cd_inv(zp[nz]), atol=1e-12), M                                   # p = −1 は逆元
    L = rm.lift(np.array([[0.0, 0, 0, 0], [1e300, 0, 0, 0]]))
    assert np.allclose(rm.lift_pow(L, 0.5), [[0, 0, 0, 0, -1], [0, 0, 0, 0, 1]])                     # p > 0: 0 と ∞ はそのまま
    assert np.allclose(rm.lift_pow(L, -1.0), [[0, 0, 0, 0, -1], [0, 0, 0, 0, -1]])                   # p < 0: 0 は擬似逆で 0、∞ は 0
    assert np.allclose(rm.lift_pow(L, 0), [[1, 0, 0, 0, 0]] * 2)                                     # 0⁰ = 1
    assert np.allclose(rm.lift_log(rm.lift(np.zeros((1, 4)))), 0)                                     # log(0) = 0
    h = rm.lift_exp(np.array([[800.0, 0], [-800.0, 0]]))[:, -1]; assert h[0] <= 1 and h[1] >= -1 and np.isfinite(h).all()
    t = np.array([-1.0, -0.5, 0.0, 0.5, 0.9]); assert np.allclose(rm.lift_pow(np.stack([np.sqrt(1 - t ** 2), t], -1), 2)[:, -1], rm.tpow(t, 2))
    try:
        import torch
    except ImportError:
        return
    zt = torch.tensor(R.normal(size=(6, 8)), requires_grad=True); rm.lift_exp(zt).sum().backward(); assert torch.isfinite(zt.grad).all()
    z0 = torch.zeros(1, 8, dtype=torch.float64, requires_grad=True); rm.lift_exp(z0).sum().backward(); assert torch.isfinite(z0.grad).all()   # |v| = 0 でも滑らか


def test_calculus():
    """掛け算の世界の微分・積分: 対数微分・積の積分（t のまま有界）、多元数の左右の対数微分と順序つきの指数。"""
    dx = 0.01; x = np.arange(0, 5, dx)
    r = 0.5 + np.sin(x); t = rm.t_of_n(np.exp(0.5 * x + 1 - np.cos(x)))
    assert np.abs(rm.product_integral_t(r, dx, rm.t_of_n(1.0)) - t).max() < 1e-5
    assert np.abs(rm.log_deriv_t(t, dx) - r[1:-1]).max() < 1e-4
    big = rm.product_integral_t(np.full(2000, 50.0), dx, 0.0); assert np.all((big >= -1) & (big <= 1))     # 有界
    om = lambda x: np.stack([0 * x, np.cos(x), np.sin(2 * x), 0.5 + 0 * x], -1)
    def rk4(F, side, n=20000):
        h = x[-1] / n; xx = 0.0
        f = lambda F, x_: rm.cd_prod(F, om(np.array(x_))) if side == 'right' else rm.cd_prod(om(np.array(x_)), F)
        for _ in range(n):
            k1 = f(F, xx); k2 = f(F + h / 2 * k1, xx + h / 2); k3 = f(F + h / 2 * k2, xx + h / 2); k4 = f(F + h * k3, xx + h)
            F = F + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4); xx += h
        return F
    F0 = np.array([2.0, 0, 0, 0]); ends = {}
    for side in ('right', 'left'):
        L = rm.ordered_exp(om(x), dx, F0, side); ends[side] = rk4(F0, side)
        assert np.abs(rm.unlift(L[-1]) - ends[side]).max() < 1e-3, side                      # F′ = Fω / F′ = ΩF（中点則）
        assert np.abs(rm.log_deriv(rm.unlift(L), dx, side) - om(x[1:-1])).max() < 1e-3, side  # 対数微分で ω を戻す
    assert np.abs(ends['right'] - ends['left']).max() > 1                                      # 非可換: 左右で違う


def test_rounded_poles_regressions():
    """丸めで極に見える値を、ちょうどの極と取り違えない（ユーザが GitHub のソースを読んで見つけた点）。"""
    from range_maps import proj as P
    for z, dt in [(1e-10, np.float64), (1e-4, np.float32)]:                         # 高さは −1 に丸まるが横に大きさが残る
        L = rm.lift(np.array([[z, 0, 0, 0]], dtype=dt)); assert L[0, -1] == -1
        assert abs(rm.unlift(rm.lift_inv(L))[0, 0] / (1 / z) - 1) < 1e-3
    assert rm.lift_outside(rm.lift(np.array([[1e9, 0, 0, 0]])))[0] == 0 and rm.lift_outside(np.array([[0, 0, 0, 0, 1.0]]))[0] == 1
    for v in (1e20, 1e25, 1e30):                                                     # proj.add: 両方巨大でも s₁s₂ をアンダーフローさせない
        A = P.proj(np.array([[v, 0, 0, 0]], dtype=np.float32))
        assert abs(P.unproj(P.add(A, A).astype(np.float64))[0, 0] / (2 * v) - 1) < 1e-6, v



def test_truth_values():
    """真偽値の読み: AND = ⊕, OR = ⊞, 否定 = recip, 並列 parallel。偽の否定は偽・ド・モルガンは偽でだけ崩れる。"""
    R = np.random.default_rng(3); x = np.concatenate([[-1.0, 0.0, 0.999], R.uniform(-1, 0.99, 60)])
    a, b, c = np.meshgrid(x, x[:20], x[:20], indexing='ij')
    nof = lambda t: (1 + t) / (1 - t)
    m = (a > -1) & (b > -1)
    P = rm.parallel(a, b); assert np.all((P >= -1) & (P < 1))
    na, nb = nof(a)[m], nof(b)[m]; assert np.allclose(nof(P[m]), na * nb / (na + nb))               # 並列の和
    assert np.all(rm.parallel(-np.ones_like(b), b) == -1) and rm.parallel(np.array(-1.0), np.array(-1.0)) == -1
    assert np.allclose(rm.oplus(a, rm.boxplus(b, c)), rm.boxplus(rm.oplus(a, b), rm.oplus(a, c)))   # AND は OR の上で分配
    assert not np.allclose(rm.boxplus(a, rm.oplus(b, c)), rm.oplus(rm.boxplus(a, b), rm.boxplus(a, c)))
    assert rm.recip(np.array(-1.0)) == -1                                                       # 反証の裏は真ではない
    assert np.allclose(rm.recip(rm.boxplus(a, b))[m], rm.parallel(rm.recip(a), rm.recip(b))[m])  # ド・モルガン（t > −1）
    assert rm.recip(rm.boxplus(np.array(-1.0), np.array(0.5))) != rm.parallel(rm.recip(np.array(-1.0)), rm.recip(np.array(0.5)))


def test_signed():
    """符号つき基底の真偽値ベクトル: 箱で閉じる・元の多元数の積と一致・総量が掛け算・零因子なし・torch。"""
    R = np.random.default_rng(4)
    for A in (4, 8, 16):
        x, y, w = (R.uniform(-1, 0.6, (50, 2 * A)) for _ in range(3))
        xy = rm.sv_mul(x, y); assert np.all((xy >= -1) & (xy < 1))
        assert np.allclose(rm.sv_value(xy), rm.cd_prod(rm.sv_value(x), rm.sv_value(y)), rtol=1e-10, atol=1e-10)
        assert not np.allclose(xy, rm.sv_mul(y, x))
        assert np.allclose(rm.sv_mul(xy, w), rm.sv_mul(x, rm.sv_mul(y, w))) == (A == 4)          # 結合は Q₈ だけ
        assert np.allclose(rm.sv_mul(x, rm.sv_add(y, w)), rm.sv_add(xy, rm.sv_mul(x, w)))
        assert np.allclose(rm.sv_mul(rm.sv_one(A), x), x) and np.allclose(rm.sv_mul(x, rm.sv_one(A)), x)
        assert np.all(rm.sv_mul(-np.ones(2 * A), x) == -1)
        assert np.allclose(rm.sv_size(xy), rm.oplus(rm.sv_size(x), rm.sv_size(y)))              # 総量は積でちょうど掛け算
        assert np.allclose(rm.sv_value(rm.sv_neg(x)), -rm.sv_value(x))
        assert np.allclose(rm.sv_value(rm.sv_conj(x)), rm.cd_conj(rm.sv_value(x)))
        z = R.normal(size=(5, A)); assert np.allclose(rm.sv_value(rm.sv_of(z)), z)
        s, d = rm.sv_split(x); assert np.allclose(d.sum(-1), 1) and np.allclose(s, rm.sv_size(x))
    a = -np.ones(32); a[1] = a[10] = 0.0; b = -np.ones(32); b[4] = 0.0; b[16 + 15] = 0.0           # セデニオンの零因子 (e₁ + e₁₀)(e₄ − e₁₅)
    ab = rm.sv_mul(a, b); assert (ab > -1).sum() == 4 and np.abs(rm.sv_value(ab)).max() < 1e-12
    s, d = rm.sv_split(-np.ones(8)); assert s == -1 and np.all(d == 0)
    try:
        import torch
    except ImportError:
        return
    xt = torch.tensor(R.uniform(-1, 0.6, (3, 16)), requires_grad=True); yt = torch.tensor(R.uniform(-1, 0.6, (3, 16)))
    out = rm.sv_mul(xt, yt); out.sum().backward()
    assert torch.allclose(out, torch.as_tensor(rm.sv_mul(xt.detach().numpy(), yt.numpy()))) and torch.isfinite(xt.grad).all()



def test_general_tables():
    """積の決まりの一般化: 任意の群の表・配分の構造定数・学習（torch）。"""
    import itertools
    S3 = list(itertools.permutations(range(3))); T = rm.table_of(S3, lambda p, q: tuple(p[q[i]] for i in range(3)))
    L = rm.table_laws(T); assert L['ラテン方陣'] and L['結合'] and not L['交換'] and L['単位元'] == 0
    assert rm.table_laws(rm.signed_table(8))['結合'] is False and rm.table_laws(rm.signed_table(8))['ラテン方陣']
    for a in range(6):                                                                      # 頂点どうしの積は頂点（a·b の場所だけ 0）
        for b in range(6):
            va, vb = -np.ones(6), -np.ones(6); va[a] = vb[b] = 0.0
            r = rm.sv_mul(va, vb, table=T); assert r[T[a, b]] == 0 and (r == -1).sum() == 5
    R = np.random.default_rng(5); C = R.random((6, 6, 6)); C /= C.sum(-1, keepdims=True)
    L = rm.table_laws(C); assert L['配分'] and not L['ラテン方陣'] and L['単位元'] is None
    x, y = R.uniform(-1, 0.6, (2, 7, 6)); xy = rm.sv_mul(x, y, table=C)
    assert np.all((xy >= -1) & (xy < 1)) and np.allclose(rm.sv_size(xy), rm.oplus(rm.sv_size(x), rm.sv_size(y)))
    assert np.allclose(rm.sv_mul(x, y, table=rm.table_tensor(T)), rm.sv_mul(x, y, table=T))
    try:
        import torch
    except ImportError:
        return
    W = torch.randn(6, 6, 6, dtype=torch.float64, requires_grad=True)
    out = rm.sv_mul(torch.as_tensor(x), torch.as_tensor(y), table=torch.softmax(W, -1)); out.sum().backward()
    assert torch.isfinite(W.grad).all() and torch.allclose(rm.sv_size(out), torch.as_tensor(rm.oplus(rm.sv_size(x), rm.sv_size(y))))



def test_signed_precision_and_smooth():
    """分けた形の積は極に丸まらない・整数の表の O(m²) の道が構造定数と一致・sv_of(beta) は値を保ち滑らか。"""
    R = np.random.default_rng(6); A = 8
    x0 = R.uniform(-1, 0.2, (4, 2 * A)); x0[:, 3] = 0.999999                                    # 大きさが大きい（n ≈ 2·10⁶）
    x, f = x0, rm.sv_factor(x0); logN = np.log(rm.n_of_t(x0).sum(-1))
    with np.errstate(divide='ignore', invalid='ignore'):                                      # t の道は途中で 1 に丸まり、その先は 1/0
        for _ in range(9):
            x = rm.sv_mul(x, x0); f = rm.sv_mul_f(f, rm.sv_factor(x0))
    assert np.all((x >= -1) & (x < 1)) and np.any(x == np.nextafter(1.0, 0))                 # t のままでも NaN にならず、終わりの一つ手前で止まる
    a, b = f[0][..., 0], f[0][..., 1]; assert np.allclose(np.log(b / a), 10 * logN, rtol=1e-12)  # 対なら総量 ≈ 10⁶³ を相対精度で
    assert np.allclose(f[1].sum(-1), 1) and np.all(f[1] >= 0)
    y = rm.sv_unfactor(rm.sv_mul_f(rm.sv_factor(x0[:, :]), rm.sv_factor(x0)))
    assert np.allclose(y, rm.sv_mul(x0, x0))
    u, v = R.uniform(-1, 0.6, (2, 5, 2 * A))
    assert np.allclose(rm.sv_mul(u, v), rm.sv_mul(u, v, table=rm.table_tensor(rm.signed_table(A))))
    z = R.normal(size=(6, A))
    for beta in (1.0, 10.0):
        assert np.allclose(rm.sv_value(rm.sv_of(z, beta)), z)
    try:
        import torch
    except ImportError:
        return
    zt = torch.zeros(1, A, dtype=torch.float64, requires_grad=True)                            # 原点で勾配が決まる（max なら片側だけ）
    rm.sv_value(rm.sv_of(zt, 5.0)).sum().backward(); assert torch.allclose(zt.grad, torch.ones_like(zt.grad))
    ut = torch.tensor(u, requires_grad=True); rm.sv_mul(ut, torch.tensor(v)).sum().backward(); assert torch.isfinite(ut.grad).all()



def test_circle_quadrants():
    """円の上の向き = 象限の番号と 0 以上の対: 回転 = 角度の足し算・半開区間の軸・逆向き・軸のすぐそばでも相対精度・複素数の exp と log。"""
    import math
    R = np.random.default_rng(17); eps = np.finfo(float).eps
    a, b = R.uniform(-10, 10, (2, 5000))
    Q = rm.qd_mul(rm.qd_of_angle(a), rm.qd_of_angle(b)); d = (rm.qd_angle(Q) - (a + b)) % (2 * math.pi)
    assert np.all(np.minimum(d, 2 * math.pi - d) < 1e-13) and np.all(Q[1][..., 0] > 0) and np.all(Q[1][..., 1] >= 0)
    q, P = rm.qd_of_xy(np.array([1.0, 0, -1, 0, 0]), np.array([0.0, 1, 0, -1, 0]))                 # 軸は次の象限の始まり・0 は (0, (1, 0))
    assert q.tolist() == [0, 1, 2, 3, 0] and np.all(P[:, 1] == 0)
    x, y = R.normal(size=(2, 1000)); X, Y = rm.qd_xy(rm.qd_of_xy(x, y)); r = np.hypot(x, y)
    assert np.allclose(X, x / r) and np.allclose(Y, y / r)
    d = (rm.qd_angle(rm.qd_inv(rm.qd_of_angle(a))) + a) % (2 * math.pi); assert np.all(np.minimum(d, 2 * math.pi - d) < 1e-13)
    assert np.allclose(rm.qd_t(rm.qd_of_angle(a)), np.tan(a % (math.pi / 2) - math.pi / 4))
    N = 2000; d1 = 10.0 ** R.uniform(-300, -1, N)                                                 # 軸のすぐそば: (d₁ : 1)·(1 : d₂), 和の軸からの距離 ≈ d₁ − d₂
    d2 = np.where(R.random(N) < 0.5, d1 * (1 + R.choice([-1, 1], N) * 10.0 ** R.uniform(-15, -1, N)), 10.0 ** R.uniform(-300, -1, N))
    q0 = np.zeros(N, np.int8); q, P = rm.qd_mul((q0, np.stack([d1, np.ones(N)], -1)), (q0, np.stack([np.ones(N), d2], -1)))
    assert np.array_equal(q == 1, d1 <= d2)                                                       # 繰り上がりの判定はちょうど
    from fractions import Fraction as Fr
    for k in range(0, N, 7):
        ex = Fr(float(d1[k])) - Fr(float(d2[k])); im = 1 + Fr(float(d1[k])) * Fr(float(d2[k]))
        if ex == 0: continue
        want = (-ex / im) if ex < 0 else (ex / im)
        got = Fr(float(P[k, 1])) / Fr(float(P[k, 0])) if ex < 0 else Fr(float(P[k, 0])) / Fr(float(P[k, 1]))
        assert abs(float(got / want) - 1) <= 2 * eps, k                                         # 軸からの距離の比を相対精度で
    z = R.normal(size=500) + 3j * R.normal(size=500)
    Tz, Qz = rm.qd_cexp(z.real, z.imag); X, Y = rm.qd_xy(Qz)                                    # 大きさは 3 領域の形
    assert np.allclose(rm.n_of_tri(Tz) * (X + 1j * Y), np.exp(z))
    re, th = rm.qd_clog(rm.tri_of_n(np.abs(z)), rm.qd_of_xy(z.real, z.imag))
    assert np.allclose(re, np.log(np.abs(z))) and np.allclose(np.exp(1j * th), z / np.abs(z))
    try:
        import torch
    except ImportError:
        return
    at, bt = torch.tensor(a[:100]), torch.tensor(b[:100])
    Qt = rm.qd_mul(rm.qd_of_angle(at), rm.qd_of_angle(bt))
    assert np.allclose(rm.qd_angle(Qt).numpy(), rm.qd_angle(rm.qd_mul(rm.qd_of_angle(a[:100]), rm.qd_of_angle(b[:100]))))


def test_region_precise_operations():
    """値域の領域ごとの式: tri_diff（差）・sv_sign_abs・sv_compare・tri_scale（実数のべき）・sv_exp(form='tri')・sv_log_tri。正規数の範囲で相対精度。"""
    from fractions import Fraction as Fr
    R = np.random.default_rng(18); eps = np.finfo(float).eps; tiny = np.finfo(float).tiny
    def nval(s, r):
        t = Fr(int(r)) + Fr(float(s)); return (1 + t) / (1 - t)
    def s_of(n):                                                                       # n（分数）→ 3 領域の (r, s)
        r = 1 if n >= 3 else (-1 if n <= Fr(1, 3) else 0); return r, (n - 1) / (n + 1) - r
    N = 2500; r1 = R.integers(-1, 2, N).astype(np.int8); r2 = np.where(R.random(N) < 0.5, r1, R.integers(-1, 2, N)).astype(np.int8)
    def rs(r):
        e = np.where(R.random(N) < 0.5, 10.0 ** R.uniform(-300, np.log10(0.5), N), R.uniform(0.3, 0.5, N))
        return np.where(r == 1, -e, np.where(r == -1, e, R.choice([-1, 1], N) * np.minimum(e, 0.4999)))
    s1 = rs(r1); s2 = np.where(R.random(N) < 0.4, s1 * (1 + R.choice([-1, 1], N) * 10.0 ** R.uniform(-15, -2, N)), rs(r2))
    s2 = np.where((r2 == 1), -np.abs(s2), np.where(r2 == -1, np.abs(s2), np.clip(s2, -0.4999, 0.4999))); s2 = np.clip(s2, -0.5, 0.5)
    sg, (s, r) = rm.tri_diff((s1, r1), (s2, r2))
    for k in range(0, N, 3):                                                           # 差: 符号・領域・相対精度
        d = nval(s1[k], r1[k]) - nval(s2[k], r2[k]); assert ((d > 0) - (d < 0)) == sg[k]
        if d == 0: continue
        rr, want = s_of(abs(d)); assert rr == r[k]
        if abs(want) >= tiny: assert abs(Fr(float(s[k])) / want - 1) <= 2 * eps, k
    z1 = R.normal(0, 3, 1000) * 10.0 ** R.uniform(-5, 5, 1000); z2 = np.where(R.random(1000) < 0.5, z1 * (1 + 10.0 ** R.uniform(-16, -3, 1000)), R.normal(0, 3, 1000)); z2[:50] = z1[:50]
    x, y = rm.sv_of(z1[:, None]), rm.sv_of(z2[:, None]); c = R.uniform(0, 1e3, 1000)
    xc = rm.t_of_n(np.stack([rm.n_of_t(x[:, 0]) + c, rm.n_of_t(x[:, 1]) + c], -1))          # 同じ値を両側に証拠のある形で
    nf = lambda t: (1 + Fr(float(t))) / (1 - Fr(float(t)))
    cmp = rm.sv_compare(xc, y); sga, Ta = rm.sv_sign_abs(xc)
    for k in range(1000):
        d = (nf(xc[k, 0]) - nf(xc[k, 1])) - (nf(y[k, 0]) - nf(y[k, 1])); assert ((d > 0) - (d < 0)) == cmp[k], k
        a = nf(xc[k, 0]) - nf(xc[k, 1]); assert ((a > 0) - (a < 0)) == sga[k]
    for ex in (0.5, 0.01, 2.7, -0.4):                                                     # 実数のべき: 端の入力が真ん中に来る組も
        S, Rr = rm.tri_scale((s1, r1), ex); n = rm.n_of_tri((s1, r1)); ok = (n > 1e-100) & (n < 1e100)
        assert np.allclose(rm.n_of_tri((S, Rr))[ok], n[ok] ** ex, rtol=1e-12)
    S, Rr = rm.tri_scale((np.array([0.0, -0.25]), np.array([-1, 1], np.int8)), 0.5)           # 始まり 0 は 0 のまま・終わりの入力（n = 7）が真ん中に
    assert S[0] == 0 and Rr[0] == -1 and Rr[1] == 0 and abs(rm.n_of_tri((S, Rr))[1] - 7 ** 0.5) < 1e-14
    zz = np.concatenate([R.normal(0, 3, 500), np.sign(R.normal(size=300)) * 10.0 ** R.uniform(-300, 2, 300)])
    from range_maps.signed import _log_factored
    T = rm.sv_exp(_log_factored(np, zz, np.zeros_like(zz, bool), None, False), form='tri')
    small = np.abs(zz) < 1e-3; assert np.allclose(T[0][small], np.tanh(zz[small] / 2), rtol=4 * eps, atol=0)  # n ≈ 1 のそばも相対精度
    G = rm.sv_log_tri(T); z2 = G[0][..., 1] / G[0][..., 0] * (G[1][..., 0] - G[1][..., 1]); assert np.all(np.abs(z2 - zz) <= 4 * eps * np.abs(zz))


def test_special_functions():
    """erf・log Γ・Γ・1/Γ を領域ごとの式で: log Γ は根のそばも相対精度・Γ(0) = 0・Γ が大きい所も・erf は端までの距離を残す。"""
    import math
    eps = np.finfo(float).eps
    x = np.array([1 + 1e-10, 1 - 1e-12, 2 + 1e-14, 2 - 3e-9, 1.4, 2.6, 3.4])
    L = rm.lgamma(x); EG = 0.5772156649015329; z2 = 1.6449340668482264 / 2                     # log Γ(1 + ε) = −γε + ζ(2)ε²/2 − …
    e = x - np.array([1, 1, 2, 2, 0, 0, 0])                                                     # ε はちょうど（1 + 10⁻¹⁰ は float で丸まるので x − 1 から）
    assert abs(L[0] / (-EG * e[0] + z2 * e[0] ** 2) - 1) < 1e-14 and abs(L[1] / (-EG * e[1]) - 1) < 1e-11
    assert abs(L[2] / ((1 - EG) * e[2]) - 1) < 1e-13 and abs(L[3] / ((1 - EG) * e[3]) - 1) < 1e-8  # log Γ(2 + ε) ≈ (1 − γ)ε
    assert np.allclose(L[4:], [math.lgamma(v) for v in x[4:]], rtol=1e-14)
    assert rm.lgamma(np.array([1.0, 2.0, 0.0])).tolist() == [0.0, 0.0, 0.0]
    s, r = rm.tri_gamma(np.array([0.0, 1.0, 2.0, 3.0, 10.0, 1e-300, 200.0]))
    assert s[0] == 0 and r[0] == -1 and s[1] == 0 and s[2] == 0                              # Γ(0) = 0（擬似逆）, Γ(1) = Γ(2) = 1
    n = rm.n_of_tri((s, r)); assert abs(n[3] - 2) < 1e-15 and abs(n[4] / 362880 - 1) < 4 * eps and abs(n[5] / 1e300 - 1) < 4 * eps
    assert r[6] == 1 and -1e-300 < s[6] < 0                                                    # Γ(200) は float の外: 終わりの一つ手前まで（届かない）
    rs, rr = rm.tri_rgamma(np.array([0.0, 3.0])); assert rs[0] == 0 and rr[0] == -1 and abs(rm.n_of_tri((rs, rr))[1] - 0.5) < 1e-15
    F = rm.sv_lgamma(np.array([1 + 1e-10, 0.5])); z = F[0][..., 1] / F[0][..., 0] * (F[1][..., 0] - F[1][..., 1])
    assert abs(z[0] / L[0] - 1) < 4 * eps and abs(z[1] - math.lgamma(0.5)) < 1e-15
    s, r = rm.tri_erf(np.array([0.0, 1e-300, 0.3, 0.4769362762044699, -0.6, 10.0, -10.0, 40.0]))
    assert s[0] == 0 and abs(s[1] / (2 / math.sqrt(math.pi) * 1e-300) - 1) < 4 * eps and abs(s[2] - math.erf(0.3)) < 1e-17
    assert r[3] == 1 and abs(s[3] + 0.5) < 1e-15 and r[4] == -1 and abs(s[4] - math.erfc(0.6)) < 1e-16
    assert r[5] == 1 and abs(s[5] / -math.erfc(10.0) - 1) < 4 * eps and r[6] == -1 and abs(s[6] / math.erfc(10.0) - 1) < 4 * eps  # erf(10) は float で 1 だが s は残る
    assert -1e-300 < s[7] < 0                                                                  # 届かない


def test_angle_reduction():
    """角度の縮小: Cody–Waite と Payne–Hanek（2/π を 1,400 ビットの整数で）。π/2 の倍数にいちばん近い double でも、近い軸からの距離を相対精度で。"""
    import math
    eps = np.finfo(float).eps
    cases = [(6381956970095103.0 * 2.0 ** 797, 1, 4.6871659242546276111e-19), (1e22, 3, 0.55061893423580964591),
             (2.0 ** 1023, 1, 0.59816590407208436278), (193924.23132079074, 3, 1.4267023187352127447e-11), (1e300, 2, 0.61307615735733599249)]
    th = np.array([c[0] for c in cases]); q, P = rm.qd_of_angle(th)                          # 参照は 3,000 ビットの計算で作った値
    for k, (x, qq, d) in enumerate(cases):
        c, s = P[k]; dg = math.atan(min(c, s) / max(c, s))
        assert q[k] == qq and abs(dg / d - 1) < 4 * eps, (x, q[k], dg, d)
    th = -th; q2, P2 = rm.qd_of_angle(th); a1, a2 = rm.qd_angle((q, P)), rm.qd_angle((q2, P2))   # 逆向き
    dd = (a1 + a2) % (2 * math.pi); assert np.all(np.minimum(dd, 2 * math.pi - dd) < 1e-12)
    try:
        import torch
    except ImportError:
        return
    t = torch.tensor([0.3, 2.5, 1e7], dtype=torch.float64, requires_grad=True)                 # torch: 値は同じで、勾配は θ を通る
    qt, Pt = rm.qd_of_angle(t); X, Y = rm.qd_xy((qt, Pt)); (X.sum() + Y.sum()).backward()
    assert torch.allclose(t.grad, -torch.sin(t.detach()) + torch.cos(t.detach()), atol=1e-9)


def test_real_folded():
    """実数の折り返しの読み: 折り返した大きさ m・逆数は印だけ・符号反転は s だけ・0 は 1 点（s = 0, −0 も）・|x| = 1 はどちらの印でも同じ値。"""
    from range_maps import re_of, re_folded, re_recip, re_neg, re_value
    x = np.array([0.0, -0.0, 1.0, -1.0, 0.25, 4.0, -0.5, -2.0, 1e-300, 1e300])
    s, k, m = re_folded(re_of(x))
    assert m[0] == 0 and m[1] == 0 and s[0] == 0 and s[1] == 0                         # 0 は 1 点（−0 も同じ）
    nz = x != 0
    assert ((m[nz] > 0) & (m[nz] <= 1)).all() and (m[2:4] == 1).all() and k[2] == 1 and k[3] == 0   # 1 は [1, ∞)・−1 は [−1, 0)
    assert np.allclose(m[nz], np.minimum(np.abs(x[nz]), 1 / np.abs(x[nz])), rtol=1e-15)
    s2, k2, m2 = re_folded(re_recip(re_of(x)))
    assert (m2 == m).all() and (s2 == s).all()                                           # 逆数は印だけ（m・符号はそのまま）
    assert ((k2 != k) | (m == 1) | (m == 0)).all()
    s3, k3, m3 = re_folded(re_neg(re_of(x)))
    assert (m3 == m).all() and (k3 == k).all() and (s3 == -s).all()                      # 符号反転は s だけ
    one_in = (np.int8([1]), np.int8([0]), np.array([1.0]), np.array([1.0]))
    one_out = (np.int8([1]), np.int8([1]), np.array([1.0]), np.array([1.0]))
    assert re_value(one_in)[0] == re_value(one_out)[0] == 1.0                             # |x| = 1 はどちら側として持っても同じ値


def test_real_glued_pieces():
    """実数 = 半開の値域の張り合わせ [−∞, −1)・[−1, 0)・[0, 1)・[1, ∞)（各値の表し方は 1 通り; ユーザ 2026-12-08）。
    −∞ に届く・−ε は [−1, 0) の開いた終わり（下からの 0）。符号反転は順序を逆にして型の向きを入れ替える（+∞ に届く型, +ε）・2 回で元に戻る。
    逆数は区間の中身の入れ替え: 0 → 0（擬似逆）・±1 → ±1・−∞ ↔ −ε。計算は共通の形 N/D で、端の行き先は式から（∞ + 有限 = ∞・−∞ + ∞ と ∞·0 は未決定）。"""
    v = lambda R: rm.re_value(R)
    x = np.array([-np.inf, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0])
    R = rm.re_of(x)
    assert list(R[1]) == [1, 1, 0, 0, 0, 0, 1, 1]                                        # −1 は内側（[−1, 0)）・1 は外側（[1, ∞)）
    assert list(R[0]) == [-1, -1, -1, -1, 0, 1, 1, 1]
    me = rm.re_recip(rm.re_of(np.array([-np.inf])))                                      # 1/(−∞) = −ε
    assert me[0][0] == -1 and me[1][0] == 0 and me[2][0] == 0 and me[3][0] > 0 and v(me)[0] == 0
    assert v(rm.re_recip(me))[0] == -np.inf                                              # 1/(−ε) = −∞
    assert v(rm.re_recip(rm.re_of(np.array([0.0]))))[0] == 0                             # 1/0 = 0（擬似逆）
    assert np.array_equal(v(rm.re_recip(rm.re_recip(R))), x)                              # 逆数 2 回で元に戻る
    assert np.array_equal(v(rm.re_neg(rm.re_neg(R))), x)                                  # 符号反転 2 回で元に戻る
    assert v(rm.re_neg(rm.re_of(np.array([-np.inf]))))[0] == np.inf                       # −(−∞) = +∞（反転した型の届いた端）
    pe = rm.re_neg(me); assert pe[0][0] == 1 and v(rm.re_recip(pe))[0] == np.inf            # +ε ↔ +∞
    assert list(rm.re_neg(R)[1]) == list(R[1])                                            # 反転した型では 1 が内側（(0, 1]）・−1 が外側
    one = lambda a: rm.re_of(np.array([a]))
    assert v(rm.re_add(one(-np.inf), one(5.0)))[0] == -np.inf                             # −∞ + 有限 = −∞
    assert v(rm.re_sub(one(3.0), one(-np.inf)))[0] == np.inf                              # 有限 − (−∞) = +∞（反転した型へ）
    assert np.isnan(v(rm.re_add(one(-np.inf), one(np.inf)))[0])                           # −∞ + ∞ = 未決定
    assert np.isnan(v(rm.re_mul(one(-np.inf), one(0.0)))[0])                              # ∞·0 = 未決定
    assert v(rm.re_mul(one(-np.inf), one(-2.0)))[0] == np.inf
    assert v(rm.re_add(me, one(2.0)))[0] == 2.0 and rm.re_add(me, pe)[0][0] == 0            # ε は有限に吸われる・ε − ε = 0
    assert rm.re_mul(me, one(3.0))[0][0] == -1 and v(rm.re_mul(me, one(3.0)))[0] == 0       # −ε·3 = −ε
    assert v(rm.re_div(one(1.0), me))[0] == -np.inf and v(rm.re_div(one(1.0), one(0.0)))[0] == 0   # ε で割ると ∞・0 で割ると 0
    und = rm.re_add(one(-np.inf), one(np.inf))                                             # 未決定は 0 ではない（値域のどこか分からない）
    for x in (one(0.0), one(1.0), one(-3.0), me, pe, one(np.inf), one(-np.inf), und):
        assert rm.re_div(x, und)[3][0] == 0 and np.isnan(v(rm.re_div(x, und))[0])           # 未決定で割ると未決定（0 にならない）
    assert rm.re_div(und, one(0.0))[3][0] == 0 and rm.re_div(und, one(2.0))[3][0] == 0     # 未決定を 0 で割っても未決定
    assert v(rm.re_div(one(0.0), one(0.0)))[0] == 0 and rm.re_div(one(0.0), one(0.0))[3][0] > 0   # 本当の 0 ÷ 0 は約束どおり 0
    assert list(rm.re_compare(rm.re_of(np.array([-1.0, 0.0, 2.0])), rm.re_of(np.array([-1.0, 1.0, 1.0])))) == [0, -1, 1]
    assert rm.re_compare(me, one(0.0))[0] == -1 and rm.re_compare(one(-1e-300), me)[0] == -1     # −ε は 0 のすぐ下（どの負の数よりも上）


def test_real_seam_gradient():
    """継ぎ目（0）での勾配: 0 は [0, 1) の届く始まりなので、その側の傾きが通る（|·| だと 0 になっていた）。x(x + 1) の勾配 = 2x + 1 を全点で。"""
    import torch
    x = torch.tensor([0.0, -1.0, 2.0, -0.5, -2.0, 0.3, 1e-200, -1e200], dtype=torch.float64, requires_grad=True)
    R = rm.re_of(x); y = rm.re_value(rm.re_mul(R, rm.re_add(R, rm.re_of(torch.ones_like(x)))))
    y.sum().backward()
    assert torch.allclose(x.grad[:7], 2 * x.detach()[:7] + 1) and torch.allclose(y.detach()[:6], (x * (x + 1)).detach()[:6])


def test_real_type():
    """実数 = 符号 + 入れ替えの印 + 0 以上の対: 和・差（打ち消しを誤差なしの積で）・積・比・大小・逆数・0 は 1 点・規則は一つ。正確な分数と比べる。"""
    from fractions import Fraction as Fr
    R = np.random.default_rng(19); eps = np.finfo(float).eps; N = 1500
    def exact(Z, k):
        s, kk, p, q = Z; P, Q = Fr(float(p[k])), Fr(float(q[k])); return int(s[k]) * ((Q / P) if kk[k] == 1 else (P / Q))
    x = R.choice([-1, 1], N) * np.concatenate([10.0 ** R.uniform(-150, 150, N // 2), R.uniform(0, 5, N - N // 2)])
    y = np.where(R.random(N) < 0.4, -x * (1 + R.choice([-1, 1], N) * 10.0 ** R.uniform(-15, -1, N)),
                 R.choice([-1, 1], N) * np.concatenate([10.0 ** R.uniform(-150, 150, N // 2), R.uniform(0, 5, N - N // 2)]))
    x[:20] = 0.0; y[20:40] = -x[20:40]; x[40:60] = 1.0
    X, Y = rm.re_of(x), rm.re_of(y)
    for k in range(N): assert exact(X, k) == Fr(float(x[k]))                               # 作るのは割り算なしでちょうど
    for f, g in ((rm.re_add, lambda a, b: a + b), (rm.re_sub, lambda a, b: a - b), (rm.re_mul, lambda a, b: a * b), (rm.re_div, lambda a, b: a / b if b else 0)):
        Z = f(X, Y)
        assert np.all(Z[2] <= Z[3])                                                            # p ≤ q（比は [0, 1]）
        for k in range(0, N, 2):
            ex = g(exact(X, k), exact(Y, k)); got = exact(Z, k)
            if ex == 0: assert got == 0 and Z[0][k] == 0, (f.__name__, k); continue                  # 0 は s = 0 の 1 点
            if Fr(1e-290) < abs(ex) < Fr(1e290): assert abs(got / ex - 1) <= eps, (f.__name__, k)
    a, b, c = (rm.re_of(R.normal(size=400) * 10.0 ** R.uniform(-20, 20, 400)) for _ in range(3))      # 連ねても x 自身は相対精度（打ち消しのない式）
    Z = rm.re_mul(rm.re_add(rm.re_mul(a, a), rm.re_mul(b, b)), rm.re_recip(rm.re_add(rm.re_mul(c, c), rm.re_of(np.ones(400)))))
    for k in range(400):
        A, B, C = exact(a, k), exact(b, k), exact(c, k); want = (A * A + B * B) / (C * C + 1)
        assert abs(exact(Z, k) / want - 1) <= 4 * eps
    cmp = rm.re_compare(X, Y)
    for k in range(N):
        u, w = exact(X, k), exact(Y, k); assert ((u > w) - (u < w)) == cmp[k]
    v = rm.re_value(rm.re_recip(rm.re_of(np.array([-4.0, 0.0, 0.5, 1.0])))); assert v.tolist() == [-0.25, 0.0, 2.0, 1.0]
    assert rm.re_value(rm.re_div(rm.re_of(np.array([3.0])), rm.re_of(np.array([0.0]))))[0] == 0                # 0 で割ると 0
    assert rm.re_value(rm.re_neg(rm.re_of(np.array([0.0]))))[0] == 0 and rm.re_neg(rm.re_of(np.array([0.0])))[0][0] == 0   # 0 は 1 点（s = 0）
    for dt in (np.float16, np.float32, np.float64):                                              # 指数の範囲の端まで（外部の独立測定の指摘: 大きな値どうしの和で
        fi = np.finfo(dt); e2 = float(fi.eps); hi = 0.9 * np.log10(float(fi.max)); n = 600        # D₁D₂ がアンダーフローし x − x が NaN・大小(X, X) が 1 だった）
        a = (R.choice([-1, 1], n) * 10.0 ** R.uniform(-hi, hi, n)).astype(dt); b = (R.choice([-1, 1], n) * 10.0 ** R.uniform(-hi, hi, n)).astype(dt)
        b[:100] = (-a[:100] * (1 + R.uniform(-0.01, 0.01, 100))).astype(dt)
        with np.errstate(all='ignore'):
            A, B = rm.re_of(a), rm.re_of(b)
            for f, g in ((rm.re_add, lambda u, w: u + w), (rm.re_mul, lambda u, w: u * w), (rm.re_div, lambda u, w: u / w)):
                Z = f(A, B); assert np.all(np.isfinite(Z[2]) & np.isfinite(Z[3]))
                for k in range(n):
                    ex = g(exact(A, k), exact(B, k))
                    if ex != 0 and Fr(float(fi.tiny)) <= abs(ex) <= Fr(float(fi.max)): assert abs(exact(Z, k) / ex - 1) <= e2 / 2 * 1.01, (dt, f.__name__, k)
            big = rm.re_of(np.array([float(fi.max) * 0.5, -float(fi.max) * 0.3], dtype=dt))
            assert rm.re_value(rm.re_sub(big, big)).tolist() == [0.0, 0.0] and rm.re_compare(big, big).tolist() == [0, 0]
    try:
        import torch
    except ImportError:
        return
    for xv, yv in ((-2.0, 5.0), (0.7, 0.2), (1e-3, -1e-3 * (1 + 1e-9))):                         # torch: 勾配も（境目ちょうどでも）
        xt = torch.tensor([xv], dtype=torch.float64, requires_grad=True); yt = torch.tensor([yv], dtype=torch.float64)
        rm.re_value(rm.re_add(rm.re_of(xt), rm.re_of(yt))).sum().backward(); assert abs(xt.grad.item() - 1) < 1e-12


def test_difference_type():
    """差の型 (−∞, ∞)（0 に届く・±∞ は開）: [0, ∞) の 2 本が 0 を共有。中身は 2 つの大きさ (n₊, n₋)・引き算は読むときだけ。
    符号反転は同じ型のまま（2 本の入れ替え）・和は成分ごと・積は (x₊y₊ + x₋y₋, x₊y₋ + x₋y₊)・比はない・Size → Difference → Real はちょうど埋め込める。"""
    import torch
    from range_maps import typed as T
    R = np.random.default_rng(3)
    x = R.choice([-1, 1], 200) * 10.0 ** R.uniform(-150, 150, 200); y = R.choice([-1, 1], 200) * 10.0 ** R.uniform(-150, 150, 200)
    y[:40] = -x[:40] * (1 + 1e-12)                                                              # 打ち消しのそば
    X, Y = T.Difference.of(x), T.Difference.of(y)
    assert np.allclose(X.value(), x, rtol=4.5e-16, atol=0)                                     # 作って読むと元の値（Size の 3 領域の形の丸め 1 eps 以内）
    assert np.allclose((X + Y).value(), x + y, rtol=1e-15, atol=0) and np.allclose((X * Y).value(), x * y, rtol=1e-15)
    assert np.array_equal((-X).value(), -X.value()) and isinstance(-X, T.Difference)            # 符号反転は同じ型のまま
    assert np.array_equal((-(-X)).value(), X.value())
    assert np.array_equal((X - X).sign(), np.zeros(200)) and np.array_equal((X - X).value(), np.zeros(200))   # 打ち消しの 0 も 0（届く）
    assert np.array_equal(X.compare(Y), np.sign(x - y)) and np.array_equal(X.sign(), np.sign(x))
    a, b = T.Size.of(np.abs(x)), T.Size.of(np.abs(y))
    D = a - b; assert isinstance(D, T.Difference) and np.array_equal(D.compare(T.Difference.of(np.zeros(200))), np.sign(np.abs(x) - np.abs(y)))
    p, m = D.parts(); assert np.allclose(p.value(), np.abs(x)) and np.allclose(m.value(), np.abs(y))   # 2 本はそのまま残る（絶対電位の組）
    assert isinstance(X + a, T.Difference) and isinstance(X + T.Real.of(x), T.Real)            # 混ぜると広い方の型（Size → Difference → Real）
    assert np.allclose(T.real_to_difference(T.Real.of(x)).value(), x, rtol=4.5e-16, atol=0) and np.array_equal(T.difference_to_real(X).value(), X.value())
    for bad in (np.array([np.inf]), np.array([-np.inf]), np.array([np.nan])):
        try: T.Difference.of(bad); assert False
        except ValueError: pass
    try: T.real_to_difference(T.Real.of(np.array([-np.inf]))); assert False                    # −∞ は差の型にない
    except ValueError: pass
    try: X / Y; assert False                                                                    # 比は 0 で割ると型の外（Real に移して割る）
    except TypeError: pass
    try: X * T.Circle.of_xy(np.ones(200), np.zeros(200)); assert False
    except TypeError: pass
    t = torch.tensor([3.0, -2.0, 0.5], dtype=torch.float64)                                     # torch でも
    assert torch.allclose(torch.as_tensor((T.Difference.of(t) * T.Difference.of(t)).value()), t * t)


def test_typed_values():
    """型つきの値: 定義された型の組だけ通し、ほかは型の誤り; 型を変えるのは関数（log・exp・to_circle…）; float は表示用の出口だけ（円は cos と sin を 2 つ一緒に）。"""
    import math
    from range_maps import typed as T
    a, b = T.Size.of(np.array([2.0, 0.0, 1e300])), T.Size.of(np.array([3.0, 5.0, 1e-300]))
    assert np.allclose((a * b).value(), [6, 0, 1]) and np.allclose((a + b).value(), [5, 5, 1e300])
    d = a - b; assert isinstance(d, T.Difference) and np.allclose(d.value(), [-1, -5, 1e300])     # 量の差は差の型
    x = T.Real.of(np.array([-1.5, 2.0, 0.0]))
    assert isinstance(x + a, T.Real) and np.allclose((x + a).value(), [0.5, 2.0, 1e300])          # Size → Real だけ黙って
    assert np.allclose(T.real_abs(x).value(), [1.5, 2.0, 0.0]) and isinstance(T.real_abs(x), T.Size)
    assert np.allclose(T.exp(T.log(T.Size.of(np.array([2.0, 7.0])))).value(), [2, 7])
    assert T.log(T.Size.of(np.array([0.0]))).value()[0] == 0                                       # log 0 = 0（予約語）
    assert np.allclose(T.power(T.Size.of(np.array([4.0, 0.0, 9e10])), T.Sign.of(np.float64(0.5))).value(), [2, 0, 3e5])
    ang = np.array([0.3, math.pi / 2, 1e22, 1e-20, math.pi, -1.0]); c = T.to_circle(T.Real.of(ang))
    X, Y = T.to_float_xy(c); assert np.allclose(X, np.cos(ang), atol=1e-15) and np.allclose(Y, np.sin(ang), atol=1e-15)   # cos と sin は 2 つ一緒にだけ
    assert not hasattr(T, 'cos') and not hasattr(T, 'sin')                                       # 単独では出さない
    assert np.allclose(T.to_float(T.Size.of(np.array([2.5]))), [2.5]) and np.allclose(T.to_float(T.Real.of(np.array([-3.0]))), [-3.0])
    rot = c * c; assert np.allclose(np.cos(rot.value()), np.cos(2 * ang), atol=1e-12)
    th = T.arg(c).value(); assert np.allclose(np.cos(th), np.cos(ang), atol=1e-12) and np.allclose(np.sin(th), np.sin(ang), atol=1e-12)  # 10²² は float の % では縮まらない
    assert np.allclose((T.Sign.of(np.array([0.5, -1.0])) * T.Sign.of(np.array([-0.5, -1.0]))).value(), [-0.25, 1.0])
    sg = T.Sign.of(np.array([0.5]))
    for bad in (lambda: c + x, lambda: c * x, lambda: T.to_float_xy(x), lambda: T.log(x), lambda: a * c, lambda: sg + sg, lambda: x * c,
                lambda: T.exp(a), lambda: T.to_circle(a), lambda: T.power(x, sg), lambda: T.Sign.of(np.array([0.0]))):
        try:
            bad()
        except (TypeError, ValueError):
            continue
        raise AssertionError('型の誤りにならなかった')


def test_scale_chart_start_and_pscale():
    """n^e: 始まり n = 0 はどの e ≠ 0 でもちょうど始まり（e < 0 は recip と同じ擬似逆）・e = 0 は 0⁰ = 1・対の上の実数のべきは遠い値も保つ。"""
    t = rm.t_of_n(np.array([0.0, 0.25, 4.0]))
    for e in (-1.0, -0.5, 0.5, 2.0):
        n = rm.n_of_t(rm.scale_chart(t, e))
        assert n[0] == 0 and np.allclose(n[1:], np.array([0.25, 4.0]) ** e, rtol=1e-12), (e, n)
    assert np.array_equal(rm.scale_chart(t, -1.0), rm.recip(t)) or np.allclose(rm.scale_chart(t, -1.0), rm.recip(t), atol=1e-15)
    assert np.allclose(rm.n_of_t(rm.scale_chart(t, 0.0)), 1.0)
    for c in rm.charts.ALL[:3]:                                                                       # どの座標でも始まりのまま
        y0 = c.forward(np.array([-np.inf]))
        for e in (-1.0, 0.5):
            assert rm.scale_chart(y0, e, c)[0] == y0[0], (c.name, e)
    n = np.array([0.0, 1e-300, 0.25, 4.0, 1e300]); P = rm.pair_of_n(n)
    for e in (-1.0, -0.5, 1 / 3, 0.5):
        Q = rm.pscale(P, e); m = Q[..., 1] / Q[..., 0]
        assert m[0] == 0 and np.allclose(m[1:], n[1:] ** e, rtol=1e-13), (e, m)
    assert np.allclose(rm.pscale(P, 0.0), 1.0)
    assert np.array_equal(rm.pscale(P, 2.0), rm.ppow(P, 2)) or np.allclose(rm.pscale(P, 2.0), rm.ppow(P, 2), rtol=1e-15)


def test_sv_log():
    """log n を大きさ |log n| と向き（±e₀）の組で: 2 atanh t と一致・逆数は向きの入れ替え・exp で戻る・積は和・射影の形から遠い値も・滑らか。"""
    R = np.random.default_rng(16); eps = np.finfo(float).eps
    zval = lambda F: F[0][..., 1] / F[0][..., 0] * (F[1][..., 0] - F[1][..., 1])
    t = np.concatenate([R.uniform(-1, 1, 3000), np.sign(R.normal(size=1000)) * 10.0 ** R.uniform(-300, 0, 1000), 1 - 10.0 ** R.uniform(-15, 0, 500)])
    t = t[(t > -1) & (t < 1) & (t != 0)]
    F = rm.sv_log(t); z = zval(F)
    assert np.all(np.abs(z - 2 * np.arctanh(t)) <= 4 * eps * np.abs(2 * np.arctanh(t)))           # 1 のすぐそば（|t| = 10⁻³⁰⁰）でも相対精度
    G = rm.sv_log(-t); assert np.array_equal(G[0], F[0]) and np.array_equal(G[1], F[1][..., ::-1])   # 逆数 = 向きの ± の入れ替え
    assert np.allclose(rm.sv_exp(F), t, rtol=0, atol=8 * eps)                                      # exp で戻る
    assert np.allclose(rm.sv_log(t, log=True)[0], np.log(np.abs(2 * np.arctanh(t))), rtol=1e-13)
    t1, t2 = R.uniform(-0.95, 0.95, (2, 500))                                                      # 積は和（向きの両側の証拠は打ち消さずに持つ）
    s = rm.sv_add(rm.sv_unfactor(rm.sv_log(t1)), rm.sv_unfactor(rm.sv_log(t2)))
    assert np.allclose(rm.sv_value(s)[..., 0], zval(rm.sv_log(rm.oplus(t1, t2))), atol=1e-12)
    S0, d0 = rm.sv_log(np.array([-1.0, 0.0]))                                                      # n = 0 は log 0 = 0（予約語）, n = 1 も 0: どちらも全部偽
    assert np.array_equal(S0, [[2, 0], [2, 0]]) and np.all(d0 == 0)
    for dt, far in ((np.float64, 300), (np.float32, 37)):                                           # 射影の 3 領域の形から: t では 1 に丸まる遠い値も
        n = np.array([10.0 ** far, 10.0 ** -far, 3.0, 1 / 3, 1 + 1e-6], dtype=dt)
        z = zval(rm.sv_log_tp(rm.tp_of_n(n))).astype(np.float64); ex = np.log(n.astype(np.float64))
        assert np.all(np.abs(z - ex) <= 8 * np.finfo(dt).eps * np.abs(ex)), (dt, z, ex)
    assert zval(rm.sv_log(rm.t_of_tp(rm.tp_of_n(np.array([1e300])))))[0] < 40                     # t のままだと |log n| ≈ 37 で頭打ち
    for beta in (1.0, 8.0):                                                                         # softplus の分け方でも値はそのまま
        assert np.allclose(zval(rm.sv_log(t[:500], beta=beta)), 2 * np.arctanh(t[:500]), rtol=1e-12, atol=1e-15)
    try:
        import torch
    except ImportError:
        return
    tt = torch.zeros(1, dtype=torch.float64, requires_grad=True)                                    # n = 1（つなぎ目）で滑らか: d log n / dt = 2
    S, d = rm.sv_log(tt, beta=4.0); (S[..., 1] / S[..., 0] * (d[..., 0] - d[..., 1])).sum().backward()
    assert torch.allclose(tt.grad, torch.full_like(tt.grad, 2.0))


def test_signed_any_real_algebra():
    """符号まちまちの実代数（乱数・2×2 行列・so(3)）を負でない表に入れる: 写すと元の積・増幅・構造の 0 と打ち消しの 0・分けた形。"""
    R = np.random.default_rng(7)
    E = np.zeros((4, 4, 4))
    for i in range(2):
        for j in range(2):
            for k in range(2):
                E[2 * i + j, 2 * j + k, 2 * i + k] = 1
    L = np.zeros((3, 3, 3))
    for a, b, g in [(0, 1, 2), (1, 2, 0), (2, 0, 1)]:
        L[a, b, g], L[b, a, g] = 1, -1
    for c in (R.normal(size=(4, 4, 4)), E, L):
        m = c.shape[0]; C = rm.table_signed(c); z1, z2 = R.normal(size=(2, 20, m))
        x, y = rm.sv_of(z1), rm.sv_of(z2); xy = rm.sv_mul(x, y, table=C)
        assert np.all((xy >= -1) & (xy < 1)) and np.allclose(rm.sv_value(xy), np.einsum('abg,na,nb->ng', c, z1, z2))
        assert np.allclose(rm.sv_unfactor(rm.sv_mul_f(rm.sv_factor(x), rm.sv_factor(y), table=C)), xy)   # 分けた形も増幅ごと一致
    lw = rm.table_laws(rm.table_signed(E)); assert lw['構造の 0'] and lw['増幅の範囲'] == (0.0, 1.0) and not lw['配分']
    assert rm.table_laws(rm.signed_table(8))['増幅の範囲'] == (1.0, 1.0)
    e11, e22 = np.array([1.0, 0, 0, 0]), np.array([0, 0, 0, 1.0])
    assert np.all(rm.sv_mul(rm.sv_of(e11), rm.sv_of(e22), table=rm.table_signed(E)) == -1)          # 構造の 0: 箱の中でも全部偽
    v = rm.sv_of(np.array([1.0, 2, 3])); vv = rm.sv_mul(v, v, table=rm.table_signed(L))
    assert (vv > -1).sum() == 6 and np.allclose(rm.sv_value(vv), 0)                                   # 打ち消しの 0: 箱には残る



def test_signed_review_points():
    """大きな表（256 成分以上）・log の大きさで下限を越える・法則は写した値では保たれ箱の中では基底による。"""
    T = (np.arange(300)[:, None] + np.arange(300)[None, :]) % 300                              # 巡回群 ℤ₃₀₀
    d = np.zeros((1, 300)); d[0, 5] = 1; e = np.zeros((1, 300)); e[0, 7] = 1
    assert rm.sv_mul(rm.sv_unfactor((np.zeros(1), d)), rm.sv_unfactor((np.zeros(1), e)), table=T)[0, 12] == 0
    R = np.random.default_rng(8); x0 = R.uniform(-1, 0.5, (3, 16)); x0[:, 2] = 0.999999
    fp, fl = rm.sv_factor(x0), rm.sv_factor(x0, log=True); L0 = fl[0]
    for _ in range(80):                                                                       # 総量 ≈ (2·10⁶)⁸¹ ≈ 10⁵¹⁰
        fp = rm.sv_mul_f(fp, rm.sv_factor(x0)); fl = rm.sv_mul_f(fl, rm.sv_factor(x0, log=True))
    assert np.any(fp[0][..., 0] == np.nextafter(0.0, 1)) and np.all((fp[0] > 0) & (fp[0] <= 2))  # 対は float64 の下限で尽き、0 の一つ手前で止まる
    y = rm.sv_unfactor(fp); assert not np.isnan(y).any() and np.all((y >= -1) & (y < 1))
    P, dd = rm.sv_factor(np.array([[0.5, 1.0, -1, 0.2]])); assert np.allclose(P, [[0, 2]]) and P[0, 0] > 0 and np.allclose(dd, [[0, 1, 0, 0]])
    P, dd = rm.sv_factor(-np.ones((1, 4))); assert np.allclose(P, [[2, 0]]) and np.all(dd == 0)
    assert np.allclose(fl[0], 81 * L0) and np.allclose(fl[1].sum(-1), 1)                    # log ならそのまま
    y = rm.sv_mul(x0, x0); assert np.allclose(rm.sv_unfactor(rm.sv_mul_f(rm.sv_factor(x0, log=True), rm.sv_factor(x0, log=True))), y)
    E = np.zeros((4, 4, 4))
    for i in range(2):
        for j in range(2):
            for k in range(2):
                E[2 * i + j, 2 * j + k, 2 * i + k] = 1
    B = R.normal(size=(4, 4)); c = np.einsum('pa,qb,pqr,gr->abg', B, B, E, np.linalg.inv(B))
    C = rm.table_signed(c); x, y, w = (rm.sv_of(R.normal(size=(10, 4))) for _ in range(3))
    l = rm.sv_mul(rm.sv_mul(x, y, table=C), w, table=C); r = rm.sv_mul(x, rm.sv_mul(y, w, table=C), table=C)
    assert np.allclose(rm.sv_value(l), rm.sv_value(r)) and not np.allclose(l, r)               # 写せば結合・箱の中は結合しない
    assert rm.table_laws(rm.table_signed(E))['結合']                                           # 一つの行き先だけの表なら保たれる



def test_open_end():
    """終わり 1 には丸めでも届かない（[−1, 1) の「)」）: どの演算・座標・行も 1 の一つ手前で止まる・⊞ は 1 の近くで桁落ちしない。"""
    for dt in (np.float32, np.float64):
        top = np.nextafter(dt(1), dt(0)); near = np.array([top, dt(1 - 1e-6)], dtype=dt); big = np.array([1e30, np.inf], dtype=dt)
        outs = [rm.t_of_n(big), rm.oplus(near, near), rm.boxplus(near, near), rm.tpow(near, 7), rm.scale(near, 1e30), rm.shift(near, 1e30),
                rm.parallel(near, near), rm.ominus(near, -near), rm.t_of_pair(rm.pair_of_n(big)), rm.Tanh().forward(np.array([1e5], dtype=dt)),
                rm.Probability().t(np.array([1.0], dtype=dt)), rm.sv_mul(np.tile(near[:1], (1, 8)), np.tile(near[:1], (1, 8)))]
        for o in outs:
            assert np.all(o < 1) and np.all(o >= -1), o
        assert np.all(rm.boxplus(near, near) >= near)                                         # 足すと大きくなる（前は 4 に飛んでいた）
        assert np.all(rm.pair_of_n(big)[..., 0] > 0)
    for dt in (np.float32, np.float64):                                                      # Lift の高さも北極（∞）に届かない・大きさは読み戻せる
        Z = np.array([[1e30, 0, 0, 0]], dtype=dt); L = rm.lift(Z)
        hs = [L, rm.lift_mul(L, L), rm.lift_add(L, L), rm.lift_exp(np.array([[1e3, 0.5]], dtype=dt)), rm.lift_pow(L, 3.0), rm.lift_inv(rm.lift(np.array([[1e-30, 0, 0, 0]], dtype=dt)))]
        for H in hs:
            assert np.all(H[..., -1] < 1), H
        assert abs(rm.unlift(L)[0, 0] / 1e30 - 1) < 1e-5 and rm.lift_outside(L)[0] == 0
    r = rm.RealLine(c=0.0, s=1.0); x = np.array([-500.0, 0.0, 500.0, 3000.0])                 # 端の形: 量から t を通さず対へ
    P = r.pair(x); assert np.all(P[..., 0] > 0) and np.all(r.t(x) < 1)
    assert np.allclose(rm.logn_of_pair(P[:3]), r.logn(x[:3]), rtol=1e-12)                    # t なら 1 の一つ手前で止まる所も、対なら n ≈ 2^500 を読み戻す
    m = rm.NonNegative(c=1.0); Pm = m.pair(np.array([0.0, 1e300]))
    assert np.array_equal(Pm[0], [2, 0]) and abs(rm.logn_of_pair(Pm[1:])[0] - np.log(1e300)) < 1e-9
    Pp = rm.Probability().pair(np.array([0.0, 0.25, 1.0])); assert np.allclose(Pp[:2], [[2, 0], [1.5, 0.5]]) and Pp[2, 0] > 0
    A, B = rm.pair_of_n(np.array([2.0, 0.0])), rm.pair_of_n(np.array([3.0, 5.0]))
    Q = rm.pparallel(A, B); assert np.isclose(rm.logn_of_pair(Q[:1])[0], np.log(6 / 5)) and np.array_equal(Q[1], [2, 0])
    for ch, hi in ((rm.HalfAngle(), np.pi), (rm.NapierG(), 1.0), (rm.Napier(), np.e), (rm.ProbabilityChart(), 1.0), (rm.Arctan(), np.pi / 2)):
        assert ch.forward(np.array([1e6]))[0] < hi
    try:
        import torch
    except ImportError:
        return
    xt = torch.tensor([1 - 1e-17, 0.5], dtype=torch.float64, requires_grad=True); y = rm.oplus(xt, xt)
    y.sum().backward(); assert (y < 1).all() and torch.isfinite(xt.grad).all()
    for dt in (torch.float32, torch.float64):                                                # 入力がちょうど 1（範囲の外）でも値は範囲内・勾配は有限
        x = torch.tensor([1.0, 1 - 1e-7, 0.5, 0.0, -0.99999, -1.0, 1.0, 0.3], dtype=dt, requires_grad=True); y = x.flip(0).detach()
        outs = [rm.oplus(x, y), rm.boxplus(x, y), rm.parallel(x, y), rm.parallel(x, x.detach()), rm.ominus(x, y), rm.tpow(x, 3), rm.sv_mul(x.reshape(1, 8), y.reshape(1, 8)), rm.sv_add(x, y)]
        sum(o.sum() for o in outs).backward()
        assert all(((o < 1) & (o >= -1)).all() for o in outs) and torch.isfinite(x.grad).all()



def test_region_formulas():
    """場所で式を変える（意味は同じ）: float32 の結果を float64 で計算した値と比べ、真ん中・上の端・下の端どれでも数 ulp 以内。
    （前は べき が真ん中で数百 ulp・並列が真ん中と上の端で数 ulp ずれていた）"""
    R = np.random.default_rng(9); f = np.float32
    reg = {'中': R.uniform(-0.6, 0.6, 400), '上': 1 - 10.0 ** -R.uniform(1, 6.5, 400), '下': -1 + 10.0 ** -R.uniform(1, 6.5, 400)}
    for r1 in reg:
        for r2 in reg:
            a, b = reg[r1].astype(f), reg[r2].astype(f); A, B = a.astype(np.float64), b.astype(np.float64)
            for fn in (rm.oplus, rm.boxplus, rm.ominus, rm.parallel, lambda x, y: rm.tpow(x, 3), lambda x, y: rm.tpow(x, 7)):
                got, ref = fn(a, b).astype(np.float64), fn(A, B)
                ref32 = np.minimum(ref, float(np.nextafter(f(1), f(0))))
                ulp = np.abs(np.spacing(ref32.astype(f))).astype(np.float64)
                cond = np.abs(fn(A + np.abs(np.spacing(a)).astype(np.float64), B) - ref) + np.abs(fn(A, B + np.abs(np.spacing(b)).astype(np.float64)) - ref)
                assert np.all(np.abs(got - ref32) <= 4 * (ulp + cond)), (r1, r2, fn)



def test_large_powers():
    """大きな k のべき（レビューで見つかった tpow(0.75, 2048) の NaN）: t でも対でも NaN にならず、範囲 [−1, 1) のまま、対では大きさを読み戻す。"""
    for dt in (np.float32, np.float64):
        t = np.array([0.75, -0.75, 0.4, 0.999, -0.999, -1.0, 0.0], dtype=dt)
        for k in (200, 2048, 100000):
            y = rm.tpow(t, k); assert not np.isnan(y).any() and np.all((y >= -1) & (y < 1)), (dt, k, y)
            assert y[5] == -1 and y[6] == 0
            P = rm.ppow(rm.pair_of_t(t), k); assert not np.isnan(P).any() and np.all(P[..., 0] > 0)
    P = rm.ppow(rm.pair_of_n(np.array([2.0])), 1000); assert abs(rm.logn_of_pair(P)[0] / (1000 * np.log(2)) - 1) < 1e-12   # 2¹⁰⁰⁰ を対で
    try:                                                                                      # −1 での傾き: k = 1 は 1（恒等）, k ≥ 2 は 0（数学的にも）
        import torch
        for k, g in ((1, 1.0), (2, 0.0), (3, 0.0)):
            x = torch.tensor([-1.0], dtype=torch.float64, requires_grad=True); rm.tpow(x, k).sum().backward(); assert x.grad.item() == g, (k, x.grad)
    except ImportError:
        pass
    assert np.allclose(rm.tpow(np.array([0.3, -0.6]), 3), [((1.3) ** 3 - 0.7 ** 3) / (1.3 ** 3 + 0.7 ** 3), (0.4 ** 3 - 1.6 ** 3) / (0.4 ** 3 + 1.6 ** 3)])



def test_pair_scaling_and_dtype():
    """対の和・並列は途中の積でアンダーフローさせない（共通の数で割ってから）・float32 を入れたら float32 のまま返す。"""
    import math
    for dt, big in ((np.float32, 1e30), (np.float64, 1e250)):
        P = rm.pair_of_n(np.array([big], dtype=dt)); Q = rm.pair_of_n(np.array([1 / big], dtype=dt))
        assert abs(float(rm.logn_of_pair(rm.padd(P, P).astype(np.float64))[0]) - math.log(2 * big)) < 1e-5
        assert abs(float(rm.logn_of_pair(rm.pparallel(Q, Q).astype(np.float64))[0]) - math.log(0.5 / big)) < 1e-5
    f = np.float32; R = np.random.default_rng(1)
    t, u = R.uniform(-1, 0.9, (2, 4, 8)).astype(f); z = R.normal(size=(4, 4)).astype(f); P1, P2 = rm.pair_of_t(t), rm.pair_of_t(u); L = rm.lift(z)
    outs = [rm.t_of_n(np.abs(t)), rm.oplus(t, u), rm.boxplus(t, u), rm.ominus(t, u), rm.parallel(t, u), rm.tpow(t, 3), rm.pmul(P1, P2), rm.padd(P1, P2),
            rm.pparallel(P1, P2), rm.ppow(P1, 3), rm.sv_of(z), rm.sv_of(z, 2.0), rm.sv_mul(t, u), rm.sv_mul(t, u, table=rm.signed_table(4)), rm.sv_add(t, u),
            rm.sv_size(t), *rm.sv_factor(t), *rm.sv_factor(t, log=True), rm.sv_unfactor(rm.sv_factor(t)), rm.sv_unfactor(rm.sv_factor(t, log=True)),
            L, rm.unlift(L), rm.lift_mul(L, L), rm.lift_add(L, L), rm.lift_pow(L, 2.5), rm.RealLine(c=0, s=1).pair(z[:, 0]), rm.Probability().pair(np.abs(t[:, 0]) / 2)]
    assert all(np.asarray(o).dtype == f for o in outs), [np.asarray(o).dtype for o in outs]



def test_tri():
    """3 領域の形: 三つの点すべての近くで相対精度・変換の往復・演算（積・和・比・並列・べき・逆数）・0 と終わりの約束・型・torch。"""
    for dt in (np.float32, np.float64):
        k = 30 if dt == np.float32 else 300; d = dt(10.0 ** -k)
        for t, r0 in ((d, 0), (-d, 0)):                                                     # 基準の近く: 対は 1 ± t が 1 に丸まり失うが、3 領域は残る
            T = rm.tri_of_t(np.array([t], dtype=dt)); assert T[1][0] == r0 and T[0][0] == t and rm.t_of_pair(rm.pair_of_t(np.array([t], dtype=dt)))[0] == 0
        T = rm.tri_of_n(np.array([0, 10.0 ** -k, 1, 10.0 ** k, np.inf], dtype=dt))
        assert list(T[1]) == [-1, -1, 0, 1, 1] and T[0][0] == 0 and abs(T[0][1] / (2 * d) - 1) < 1e-6 and abs(-T[0][3] / (2 * d) - 1) < 1e-6 and T[0][4] < 0
        assert T[0].dtype == dt
    x = np.concatenate([np.linspace(-0.999, 0.999, 201), [-1.0, 1e-30, -1e-30]])
    assert np.allclose(rm.t_of_tri(rm.tri_of_t(x)), np.minimum(x, np.nextafter(1.0, 0)), rtol=0, atol=0)   # t → 3 領域 → t はちょうど
    A = rm.tri_of_n(np.array([1e200, 1e-200, 2.0, 0.0, 5.0, 1 + 1e-13])); B = rm.tri_of_n(np.array([1e200, 1e200, 0.5, 7.0, 0.0, 1 - 1e-13]))
    L = rm.logn_of_tri
    assert np.allclose(L(rm.tri_add(A, B))[:5], np.log([2e200, 1e200, 2.5, 7.0, 5.0]))
    assert np.allclose(L(rm.tri_mul(A, B))[1:3], 0, atol=1e-15) and rm.tri_mul(A, B)[0][3] == 0 and rm.tri_mul(A, B)[1][3] == -1   # 0 × 7 = 0
    D = rm.tri_div(A, B); assert abs(L(D)[0]) < 1e-12 and np.isclose(L(D)[2], np.log(4)) and D[0][4] == 0 and D[1][4] == -1   # 5/0 = 0（擬似逆）
    assert abs(L(D)[5] / 2e-13 - 1) < 2e-3                                                  # (1 + 10⁻¹³)/(1 − 10⁻¹³): 基準の近くを相対精度で
    S = rm.tri_add(rm.tri_of_n(np.array([1e-200])), rm.tri_of_n(np.array([1.0]))); assert S[1][0] == 0 and abs(S[0][0] / 5e-201 - 1) < 1e-12   # 始まりの近く + 基準: 小さな s を消さない
    P = rm.tri_parallel(A, B); assert np.allclose(L(P)[:3], np.log([5e199, 1e-200 * 1e200 / (1e-200 + 1e200), 0.4])) and P[0][3] == 0
    assert np.allclose(L(rm.tri_pow(rm.tri_of_n(np.array([1e100, 0.5, 1 + 1e-13])), 3)), [690.7755278982137, np.log(0.125), 3e-13], rtol=1e-6)
    R = rm.tri_recip(A); assert np.array_equal(rm.tri_recip(R)[0], A[0]) and np.array_equal(rm.tri_recip(R)[1], A[1])          # 逆数は正確（2 回で戻る）
    assert rm.tri_recip(rm.tri_of_n(np.array([0.0])))[0][0] == 0                            # 0 の逆数は 0
    for dt in (np.float32, np.float64):                                                      # 最小の非正規数まで端に寄った値（レビュー指摘: 0 × それが真ん中になっていた）
        u = np.nextafter(dt(0), dt(1)); i8 = lambda v: np.array([v], dtype=np.int8)
        end, zero, st = (np.array([-u], dtype=dt), i8(1)), (np.array([0], dtype=dt), i8(-1)), (np.array([u], dtype=dt), i8(-1))
        for a, b in ((end, zero), (zero, end)):
            assert rm.tri_mul(a, b)[0][0] == 0 and rm.tri_mul(a, b)[1][0] == -1
        assert rm.tri_mul(end, st)[1][0] == 0 and rm.tri_mul(end, st)[0][0] == 0             # (2/u)(u/2) = 1
        assert rm.tri_div(end, end)[1][0] == 0 and rm.tri_div(end, zero)[1][0] == -1 and rm.tri_div(end, zero)[0][0] == 0
    X = rm.tri_of_t(np.array([-0.9, -0.2, 0.0, 0.3, 0.8, 1 - 1e-12])); Z = rm.tri_recip(X)              # 符号つきのずれ: t = r + s と、逆数 (−s, −r)
    assert np.array_equal(rm.t_of_tri(X), X[1] + X[0]) and np.array_equal(Z[0], -X[0]) and np.array_equal(Z[1], -X[1])
    assert np.all(X[0][X[1] == 1] < 0) and np.all(X[0][X[1] == -1] >= 0)
    m = rm.NonNegative(c=1.0); assert m.tri(np.array([0.0]))[1][0] == -1 and m.tri(np.array([0.0]))[0][0] == 0
    Tp = rm.Probability().tri(np.array([0.0, 0.1, 0.5, 0.9, 1.0])); assert list(Tp[1]) == [-1, -1, 0, 1, 1] and np.allclose(Tp[0][:4], [0, 0.2, 0, -0.2]) and Tp[0][4] < 0
    Tr = rm.RealLine(c=0.0, s=1.0).tri(np.array([-3000.0, 0.0, 3000.0])); assert list(Tr[1]) == [-1, 0, 1] and Tr[0][2] < 0
    try:
        import torch
    except ImportError:
        return
    s = torch.tensor([-0.3, -1e-20, 0.2, 0.4], dtype=torch.float64, requires_grad=True); r = torch.tensor([1, 0, -1, 0], dtype=torch.int8)
    out = rm.tri_mul((s, r), (s.flip(0), r.flip(0)))[0].sum() + rm.tri_add((s, r), (s, r))[0].sum() + rm.tri_pow((s, r), 3)[0].sum()
    out.backward(); assert torch.isfinite(s.grad).all()
    s1 = torch.tensor([-1e-200], dtype=torch.float64, requires_grad=True); s2 = torch.tensor([1e-250], dtype=torch.float64, requires_grad=True)   # 端の近くどうしの勾配が理論値どおり
    o = rm.tri_mul((s1, torch.tensor([1], dtype=torch.int8)), (s2, torch.tensor([-1], dtype=torch.int8))); o[0].sum().backward()
    assert abs(s1.grad.item() / 2e150 - 1) < 1e-9 and abs(s2.grad.item() / 2e200 - 1) < 1e-9
    q = torch.tensor([1e-30, 0.5], dtype=torch.float64, requires_grad=True); Q = torch.stack([q, 2 - q], -1)                         # 対を縮める数に勾配を流さない
    (rm.padd(Q, Q).sum() + rm.pparallel(Q.flip(-1), Q.flip(-1)).sum() + rm.ppow(Q, 5).sum()).backward(); assert torch.isfinite(q.grad).all()



def test_triproj():
    """射影化した 3 領域の形 t = r + u/v: 3 領域の形と同じ値・0 の吸い込み・逆数・終わりに届かない・型・torch の勾配。"""
    R = np.random.default_rng(10)
    for dt in (np.float32, np.float64):
        lim = 30 if dt == np.float32 else 290
        L = np.concatenate([R.uniform(-3, 3, 200), R.choice([-1, 1], 200) * 10.0 ** -R.uniform(0, lim, 200), R.choice([-1, 1], 200) * 10 ** R.uniform(0.2, np.log10(lim * 2.3), 200)]).astype(dt)
        X, Y = rm.tri_of_logn(L), rm.tri_of_logn(L[::-1].copy()); PX, PY = rm.tp_of_tri(X), rm.tp_of_tri(Y)
        for ft, fp in ((rm.tri_mul, rm.tp_mul), (rm.tri_add, rm.tp_add), (rm.tri_div, rm.tp_div), (rm.tri_parallel, rm.tp_parallel)):
            a, b = ft(X, Y), rm.tri_of_tp(fp(PX, PY))
            same = a[1] == b[1]; assert same.mean() > 0.99
            rel = np.abs(a[0] - b[0])[same] / np.maximum(np.abs(a[0][same]), np.finfo(dt).tiny)
            assert np.quantile(rel, 0.99) < 20 * np.finfo(dt).eps, (fp.__name__, dt)
            assert b[0].dtype == dt and not np.isnan(b[0]).any() and np.all(rm.t_of_tri(b) < 1)
        a, b = rm.tri_pow(X, 5), rm.tri_of_tp(rm.tp_pow(PX, 5)); same = a[1] == b[1]
        assert same.mean() > 0.99 and np.quantile(np.abs(a[0] - b[0])[same] / np.maximum(np.abs(a[0][same]), np.finfo(dt).tiny), 0.99) < 50 * np.finfo(dt).eps
        u = np.nextafter(dt(0), dt(1)); zero = rm.tp_of_n(np.array([0], dtype=dt)); end = rm.tp_of_n(np.array([np.inf], dtype=dt))
        for P in (rm.tp_mul(end, zero), rm.tp_mul(zero, end), rm.tp_div(end, zero)):
            assert P[0][0] == 0 and P[2][0] == -1                                           # 0 は吸い込む・0 で割ると 0
        assert end[2][0] == 1 and end[0][0] < 0                                            # ∞ も終わりの一つ手前
        Rc = rm.tp_recip(rm.tp_recip(PX)); assert np.array_equal(Rc[0], PX[0]) and np.array_equal(Rc[2], PX[2])
    assert abs(rm.tri_of_tp(rm.tp_add(rm.tp_of_n(np.array([1e-200])), rm.tp_of_n(np.array([1.0]))))[0][0] / 5e-201 - 1) < 1e-12
    f = np.float32; R2 = np.random.default_rng(11); one = rm.tp_of_n(np.array([1.0], dtype=f))            # 非正規数の u に 1 を掛けても比が変わらない（2 のべきで縮めない）
    u = -f(R2.integers(1, 2 ** 23, 200)) * np.nextafter(f(0), f(1)); v = R2.uniform(0.5, 1, 200).astype(f)
    P = rm.tp_mul((u, v, np.ones(200, dtype=np.int8)), (np.repeat(one[0], 200), np.repeat(one[1], 200), np.repeat(one[2], 200)))
    ratio = (P[0].astype(np.float64) / P[1].astype(np.float64)) / (u.astype(np.float64) / v.astype(np.float64))
    assert np.all(np.abs(ratio - 1) < 2 * np.finfo(f).eps)                                    # 丸め 1 回分以内（非正規数を正規数に戻してから計算する）
    for dt in (np.float32, np.float64):                                                      # 最小の非正規数どうしの積（レビュー指摘: 0.2 が 0.67 に）
        d = np.nextafter(dt(0), dt(1)); i8 = lambda q: np.array([q], np.int8)
        X, Y = (np.array([d], dt), np.array([0.5], dt), i8(-1)), (np.array([-d], dt), np.array([0.75], dt), i8(1))
        assert abs(float(rm.t_of_tp(rm.tp_mul(X, Y))[0]) - 0.2) < 4 * np.finfo(dt).eps
    for dt in (np.float16, np.float32, np.float64):                                           # 真ん中の非正規数（レビュー指摘: (δ, ½, 0) × 1 で δ が消えた）
        d = np.nextafter(dt(0), dt(1)); X = (np.array([d], dt), np.array([0.5], dt), np.array([0], np.int8)); one = rm.tp_of_n(np.array([1.0], dt))
        for P in (rm.tp_mul(X, one), rm.tp_div(X, one), rm.tp_mul(one, X)):
            assert P[2][0] == 0 and float(P[0][0]) / float(P[1][0]) == 2 * float(d)
    for dt in (np.float32, np.float64):                                                      # 同じ端どうしの比（結果が真ん中）: 打ち消しを式の中で済ませる
        e1 = np.array([1e-20, 1e-5, 0.3], dtype=dt); e2 = (e1 * dt(1 + 1e-3)).astype(dt); E1, E2 = e1.astype(np.float64), e2.astype(np.float64)
        AB = E1 * (2 - E2) + (2 - E1) * E2
        for r, X, Y, ex in ((1, -e1, -e2, 2 * (E2 - E1) / AB), (-1, e1, e2, 2 * (E1 - E2) / AB)):    # 展開した正確な形 t = 2(e₂ − e₁)/(A + B)（始まりの側は逆符号）
            X, Y = (X, np.full(3, r, dtype=np.int8)), (Y, np.full(3, r, dtype=np.int8))
            for got in (rm.tri_div(X, Y), rm.tri_of_tp(rm.tp_div(rm.tp_of_tri(X), rm.tp_of_tri(Y)))):
                assert np.all(got[1] == 0) and np.all(np.abs(got[0].astype(np.float64) / ex - 1) < 8 * np.finfo(dt).eps), (dt, r, got[0], ex)
    try:
        import torch
    except ImportError:
        return
    s = torch.tensor([-0.3, -1e-20, 0.2, 0.4, -1e-200], dtype=torch.float64, requires_grad=True); r = torch.tensor([1, 0, -1, 0, 1], dtype=torch.int8)
    P = (s, torch.ones_like(s), r); Q = (s.flip(0), torch.ones_like(s), r.flip(0))
    out = sum(rm.t_of_tp(f(P, Q)).sum() for f in (rm.tp_mul, rm.tp_add, rm.tp_div, rm.tp_parallel)) + rm.t_of_tp(rm.tp_pow(P, 3)).sum()
    out.backward(); assert torch.isfinite(s.grad).all()



def test_sum_cancellation():
    """和の結果が基準に近いときの打ち消し（レビュー指摘: n ≈ 0.5 どうし・始まりの近く＋真ん中）: t の ⊞・3 領域・射影のどれも数 eps 以内。"""
    from fractions import Fraction as Fr
    R = np.random.default_rng(12)
    for dt in (np.float32, np.float64):
        t0 = dt(-1 / 3); a = (t0 + R.integers(-50, 50, 300).astype(dt) * np.spacing(t0)).astype(dt); b = a[::-1].copy()
        n1 = R.uniform(0.05, 0.3, 300); c = rm.t_of_n(n1.astype(dt)); d = rm.t_of_n((1 - n1 + R.uniform(-1e-5, 1e-5, 300)).astype(dt))
        for x, y in ((a, b), (c, d)):
            ex = []
            for xi, yi in zip(x, y):                                                          # 保持した入力から分数でちょうど
                X, Y = Fr(float(xi)), Fr(float(yi)); n = (1 + X) / (1 - X) + (1 + Y) / (1 - Y); ex.append(float((n - 1) / (n + 1)))
            ex = np.array(ex); ok = ex != 0
            for got in (rm.boxplus(x, y), rm.t_of_tri(rm.tri_add(rm.tri_of_t(x), rm.tri_of_t(y))),
                        rm.t_of_tp(rm.tp_add(rm.tp_of_t(x), rm.tp_of_t(y)))):
                assert np.max(np.abs(got.astype(np.float64)[ok] - ex[ok]) / np.abs(ex[ok])) < 4 * np.finfo(dt).eps



def test_sum_strong_cancellation():
    """和が 1 に「たまたま」とても近い組（打ち消しが float32 の刻みより深い）: 補償項の足し算の丸めも拾う（Sum3 相当; レビュー指摘）。"""
    from fractions import Fraction as Fr
    R = np.random.default_rng(7); f = np.float32; K = 6000
    t1 = R.uniform(-0.45, -0.05, K); n1 = (1 + t1) / (1 - t1); t2 = ((1 - n1) - 1) / ((1 - n1) + 1)     # n₁ + n₂ = 1 になる t₂ に最も近い float32
    a, b = t1.astype(f), t2.astype(f); X, Y = rm.tri_of_t(a), rm.tri_of_t(b)
    sc1 = np.ldexp(np.ones(K), R.integers(0, 17, K)).astype(f); sc2 = np.ldexp(np.ones(K), R.integers(0, 17, K)).astype(f)
    P, Q = (X[0] * sc1, sc1, X[1]), (Y[0] * sc2, sc2, Y[1])
    ex = []
    for i in range(K):
        x, y = Fr(float(a[i])), Fr(float(b[i])); n = (1 + x) / (1 - x) + (1 + y) / (1 - y); ex.append((n - 1) / (n + 1))
    ok = np.array([e != 0 for e in ex])
    for got in (rm.boxplus(a, b), rm.t_of_tri(rm.tri_add(X, Y)), rm.tp_add(P, Q)):
        rel = []
        for i in np.nonzero(ok)[0]:
            g = (int(got[2][i]) + Fr(float(got[0][i])) / Fr(float(got[1][i]))) if isinstance(got, tuple) else Fr(float(got[i]))
            rel.append(float(abs(g - ex[i]) / abs(ex[i])))
        assert max(rel) < 4 * np.finfo(f).eps, max(rel)
    X = (np.array([-14747.2177734375], f), np.array([59634.68359375], f), np.array([0], np.int8))     # レビューで最大誤差だった組（Sum2 で 4.37e-5）
    Y = (np.array([-13223.7275390625], f), np.array([30601.69140625], f), np.array([0], np.int8))
    x, y = Fr(float(X[0][0])) / Fr(float(X[1][0])), Fr(float(Y[0][0])) / Fr(float(Y[1][0])); n = (1 + x) / (1 - x) + (1 + y) / (1 - y); e = (n - 1) / (n + 1)
    G = rm.tp_add(X, Y); g = int(G[2][0]) + Fr(float(G[0][0])) / Fr(float(G[1][0]))
    assert float(abs(g - e) / abs(e)) < np.finfo(f).eps



def test_float16_and_long_chains():
    """float16 でも NaN を出さない（誤差なしの積の分割定数・v を縮めずに持つ上限を型から決める; レビュー指摘）・長い鎖で v があふれない。"""
    f = np.float16; R = np.random.default_rng(13)
    t = np.concatenate([R.uniform(-0.99, 0.99, 200), [-1, 0, 0.999, -0.999]]).astype(f); w = t[::-1].copy()
    outs = [fn(t, w) for fn in (rm.oplus, rm.boxplus, rm.parallel, rm.ominus)]
    X, Y = rm.tri_of_t(t), rm.tri_of_t(w); outs += [rm.t_of_tri(fn(X, Y)) for fn in (rm.tri_mul, rm.tri_add, rm.tri_div, rm.tri_parallel)]
    PX, PY = rm.tp_of_tri(X), rm.tp_of_tri(Y); outs += [rm.t_of_tp(fn(PX, PY)) for fn in (rm.tp_mul, rm.tp_add, rm.tp_div, rm.tp_parallel)]
    for o in outs:
        assert not np.isnan(o).any() and np.all(o < 1) and np.all(o >= -1)
    ref = rm.boxplus(t.astype(np.float64), w.astype(np.float64)); assert np.max(np.abs(rm.boxplus(t, w).astype(np.float64) - ref)) < np.finfo(f).eps
    for dt in (np.float16, np.float32, np.float64):
        x = rm.tp_of_t(np.array([0.3, -0.4, 0.999, -0.999, 1e-3], dtype=dt)); z = x
        for _ in range(100):
            z = rm.tp_add(rm.tp_mul(z, x), x)
        y = rm.tp_pow(x, 2048)
        for P in (y, z):
            assert np.all(np.isfinite(P[0])) and np.all(np.isfinite(P[1])) and not np.isnan(rm.t_of_tp(P)).any()



def test_triproj_scale_invariance():
    """同じ値を違う倍率で表した数を掛けても結果が同じ（二つの数の倍率をまとめて決める; レビュー指摘: 単位元 (0, ½, 0) で δ/2⁶¹ が消えた）。"""
    from fractions import Fraction as Fr
    for dt in (np.float16, np.float32, np.float64):
        fi = np.finfo(dt); R = np.random.default_rng(14)
        d = np.nextafter(dt(0), dt(1)); cases = [(d, 2.0 ** (fi.maxexp // 2 - 3), 0)]
        for _ in range(60):
            k = R.integers(-(fi.maxexp // 2 - 4), fi.maxexp // 2 - 4); r = int(R.choice([-1, 0, 1])); s = R.uniform(0, 0.45) * 2.0 ** R.integers(-fi.maxexp // 2, 0)
            s = s if r == -1 else (-s if r == 1 else s * R.choice([-1, 1])); cases.append((s * 2.0 ** k, 2.0 ** k, r))
        for u, v, r in cases:
            X = (np.array([u], dt), np.array([v], dt), np.array([r], np.int8)); res = set()
            for kk in (-5, -1, 0, 1, 7, fi.maxexp // 4):
                for fn in (rm.tp_mul, rm.tp_div):
                    P = fn(X, (np.array([0], dt), np.array([2.0 ** kk], dt), np.array([0], np.int8)))
                    res.add((int(P[2][0]), Fr(float(P[0][0])) / Fr(float(P[1][0]))))
            assert len(res) == 1, (dt, u, v, r, res)
        X = (np.array([d], dt), np.array([2.0 ** (fi.maxexp // 2 - 3)], dt), np.array([0], np.int8))     # 両方の倍率が極端（レビュー指摘: 縮めすぎて 50% ずれた）
        P = rm.tp_mul(X, X); sx = Fr(float(d)) / Fr(float(X[1][0])); e = 2 * sx / (1 + sx * sx)
        assert P[2][0] == 0 and abs(Fr(float(P[0][0])) / Fr(float(P[1][0])) - e) / e < 4 * fi.eps


def test_triproj_range_tables():
    """入力の範囲（t の 4 つの区切り）の組み合わせの表: ①区間の計算から出した候補と同じ ②出力はいつも候補に入る
    ③出力の領域は数学的に正しい（境目のそばは正確な符号で決める; 丸めの向きで隣に出ない）。"""
    from fractions import Fraction as Fr
    from range_maps import triproj as T
    import itertools
    big = Fr(10 ** 30)
    rng4 = [(Fr(0), Fr(1, 3), True, True), (Fr(1, 3), Fr(1), False, False), (Fr(1), Fr(3), True, False), (Fr(3), big, True, True)]
    def cand(lo, hi, lo_in, hi_in):
        m = 0
        for k, (a, b, ai, bi) in enumerate(rng4):
            if (hi > a or (hi == a and hi_in and ai)) and (lo < b or (lo == b and lo_in and bi)): m |= (1, 2, 2, 4)[k]
        return m
    for table, f in ((T._MUL_OUT, lambda x, y: x * y), (T._ADD_OUT, lambda x, y: x + y)):
        for i, j in itertools.product(range(4), range(4)):
            (a0, a1, ai0, ai1), (b0, b1, bi0, bi1) = rng4[i], rng4[j]
            assert table[i][j] == cand(f(a0, b0), min(f(a1, b1), big), ai0 and bi0, ai1 and bi1), (i, j)
    R = np.random.default_rng(15)
    for dt in (np.float32, np.float64):
        n = np.concatenate([np.exp(R.uniform(-40, 40, 20000)), 3.0 ** R.choice([-1, 1], 20000) * (1 + R.normal(0, 1e-6, 20000)),
                            R.choice([0.0, 1 / 3, 1.0, 3.0, np.inf], 2000)]).astype(dt)
        X, Y = T.tp_of_n(n), T.tp_of_n(R.permutation(n))
        for fn, table in ((T.tp_mul, T._MUL_OUT), (T.tp_add, T._ADD_OUT)):
            for A, B in ((X, Y), (T.tp_recip(X), Y), (X, T.tp_recip(Y))):
                Z = fn(A, B); c = T._lookup(table, T._range4(A), T._range4(B)); bit = np.where(Z[2] == -1, 1, np.where(Z[2] == 1, 4, 2))
                assert not ((c & bit) == 0).any(), dt
    # 境目のすぐそば（積・和が ⅓ や 3 から数単位）で、領域を正確な分数と比べる（丸めた A・B の比較だと A を上・3B を下に丸めて隣に出た）
    val = lambda P, k: (lambda t: (1 + t) / (1 - t))(Fr(int(P[2][k])) + Fr(float(P[0][k])) / Fr(float(P[1][k])))
    for dt in (np.float16, np.float32, np.float64):
        e = float(np.finfo(dt).eps)
        x = np.concatenate([np.sqrt(3.0) * (1 + R.normal(0, 2 * e, 3000)), 1 / 3 * (1 + R.normal(0, 4 * e, 3000)), R.uniform(0.2, 0.34, 3000)]).astype(dt)
        y = np.concatenate([np.sqrt(3.0) * (1 + R.normal(0, 2 * e, 3000)), R.uniform(0, 1e-6, 3000), 1 / 3 - R.uniform(0, 0.2, 3000)]).astype(dt)
        X, Y = T.tp_of_n(x), T.tp_of_n(y)
        for fn, f in ((T.tp_mul, lambda a, b: a * b), (T.tp_add, lambda a, b: a + b), (T.tp_div, lambda a, b: a / b)):
            Z = fn(X, Y)
            for k in range(len(x)):
                if fn is T.tp_div and val(Y, k) == 0: continue                                 # 0 で割るのは別の規約（a/0 = 0）
                ex = f(val(X, k), val(Y, k)); r = 1 if ex >= 3 else (-1 if ex <= Fr(1, 3) else 0)
                assert int(Z[2][k]) == r and abs(float(Z[0][k])) <= float(Z[1][k]) / 2, (dt, fn.__name__, k)


def test_edges_of_type_range_review2():
    """外部の独立測定（2 回目, d3c7962）の指摘と、その後に警告から見つけたもの:
    ① qd_of_xy に最小の非正規数を渡すと NaN（正規化の倍率 2^(−e) そのものがあふれていた）→ 45 度。最大の値も。
    ② triproj の領域判定の正確な符号: 型の上限の近くで係数つきの項があふれて NaN になりうる → 正確な分数と照合。"""
    import importlib, warnings
    from fractions import Fraction as Fr
    T = importlib.import_module('range_maps.triproj')
    for dt in (np.float16, np.float32, np.float64):
        for v in (np.nextafter(dt(0), dt(1)), np.finfo(dt).tiny, np.finfo(dt).max):
            a = np.array([v, v], dtype=dt); b = np.array([v, -v], dtype=dt)
            with warnings.catch_warnings():
                warnings.simplefilter('error')
                Q = rm.qd_of_xy(a, b); x, y = rm.qd_xy(Q)
            h = float(np.sqrt(0.5)); e = 4 * float(np.finfo(dt).eps)
            assert np.all(np.isfinite(np.asarray(x, float))) and abs(float(x[0]) - h) <= e and abs(float(y[0]) - h) <= e and abs(float(y[1]) + h) <= e, (dt, v, x, y)
    R = np.random.default_rng(11)
    for dt in (np.float16, np.float32, np.float64):
        n = 400; big = float(np.finfo(dt).max) / 4
        u1 = (R.uniform(-0.5, 0.5, n) * big).astype(dt); v1 = np.full(n, big, dt)
        u2 = (R.uniform(-0.5, 0.5, n) * big).astype(dt); v2 = np.full(n, big, dt)
        r1 = R.integers(-1, 2, n).astype(dt); r2 = R.integers(-1, 2, n).astype(dt)
        for op in ('mul', 'add'):
            for which in (0, 1):
                with np.errstate(all='ignore'):
                    sg = T._exact_sign((u1, v1, r1), (u2, v2, r2), op, which)
                for i in range(n):
                    c = T._DEC[op][int(r1[i]), int(r2[i])][which]
                    x1, y1, x2, y2 = Fr(float(v1[i])), Fr(float(u1[i])), Fr(float(v2[i])), Fr(float(u2[i]))
                    d = c[0] * x1 * x2 + c[1] * x1 * y2 + c[2] * y1 * x2 + c[3] * y1 * y2
                    assert float(sg[i]) == (d > 0) - (d < 0), (dt, op, which, i)


def test_float_exits_beyond_range():
    """表示用の出口: 中の値が float の範囲を超えたら ±∞（= その型の最大の値より大きい）、下にこぼれたら ±0（符号を保つ）。NaN は出さない・警告も出さない。"""
    import warnings
    from range_maps import typed as TY
    for dt in (np.float16, np.float32, np.float64):
        fi = np.finfo(dt); big = np.array([fi.max * 0.75] * 2, dt); sm = np.array([fi.tiny * 2] * 2, dt); sg = np.array([1, -1], dt)
        cases = []
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            R = TY.Real.of(big * sg)
            cases += [(TY.to_float(R + R), [np.inf, -np.inf]), (TY.to_float(R * TY.Real.of(big)), [np.inf, -np.inf]),
                      (TY.to_float(TY.Real.of(sg) / (TY.Real.of(sm) * TY.Real.of(sm))), [np.inf, -np.inf]),
                      (TY.to_float(TY.Real.of(sm * sg) * TY.Real.of(sm)), [0.0, -0.0]),
                      (TY.to_float(TY.Real.of(big) - TY.Real.of(big)), [0.0, 0.0])]
            S = TY.Size.of(big); cases += [(TY.to_float(S * S), [np.inf, np.inf]), (TY.to_float(TY.Size.of(sm) * TY.Size.of(sm)), [0.0, 0.0])]
            Tt = rm.tri_of_n(big); cases += [(rm.n_of_tri(rm.tri_mul(Tt, Tt)), [np.inf, np.inf])]
        for v, want in cases:
            v = np.asarray(v, float); want = np.asarray(want)
            assert not np.isnan(v).any() and np.array_equal(np.isinf(v), np.isinf(want)) and np.array_equal(np.signbit(v), np.signbit(want)), (dt, v, want)


def test_t_form_last_step_reads_as_beyond():
    """t の形の終わりの一つ手前は「この値か、それより大きい」の一区画: 読み出し（n_of_t・sv_value）は ∞、その一つ下は有限。
    計算（sv_size・sv_split）は有限のまま進む（∞/∞ を作らない）。"""
    for dt in (np.float16, np.float32, np.float64):
        last = np.nextafter(dt(1), dt(0)); below = np.nextafter(last, dt(0))
        n = rm.n_of_t(np.array([last, below, -1, 0], dt))
        assert np.isinf(n[0]) and n[0] > 0 and np.all(np.isfinite(n[1:])) and n[2] == 0 and n[3] == 1, (dt, n)
        big = float(np.finfo(dt).max) * 0.75
        z = rm.sv_value(rm.sv_of(np.array([[big], [-big], [3.0]], dt)))
        assert np.isposinf(z[0, 0]) and np.isneginf(z[1, 0]) and abs(float(z[2, 0]) - 3) <= 8 * float(np.finfo(dt).eps) * 3, (dt, z)
        x = rm.sv_of(np.array([[big, 2.0]], dt)); size, dirn = rm.sv_split(x)
        assert np.all(np.isfinite(np.asarray(dirn, float))) and np.all(np.isfinite(np.asarray(size, float))), (dt, size, dirn)


def test_truth_types_against_observation():
    """真偽値の型（docs §7）を観察の列の意味と照合: 反証型 A =「すべてが満たす」（反例で偽が確定）・確証型 B =「どれかが満たす」（例で真が確定）。
    k 個見たときの値は、確定なら t = −1・まだなら n = k + 1。ランダムな式（¬ ∧ ∨ ⇒）で
    ① 数が届く端に届く ⇔ 観察で確定（まだの原子をどう決めても答えが同じ）が各段で一致
    ② 型がつく式は意味でもその型（反証型なら本当に偽のとき必ず確定・確証型なら本当に真のとき必ず確定）= 型は安全側
    ③ 分配は片側だけ（⊕ が ⊞ の上で）・¬¬P = P・届く端は ⊕ で吸い込み ⊞ でちょうど単位元・開いた端には届かない。"""
    import itertools, random
    rng = random.Random(1); L = 8; KIND = ['R', 'R', 'V', 'V']
    def gen(d):
        if d == 0 or rng.random() < 0.3: return ('atom', rng.randrange(4))
        op = rng.choice(['not', 'and', 'or', 'imp'])
        return ('not', gen(d - 1)) if op == 'not' else (op, gen(d - 1), gen(d - 1))
    def ev(f, a):
        if f[0] == 'atom': return a[f[1]]
        if f[0] == 'not': return not ev(f[1], a)
        x, y = ev(f[1], a), ev(f[2], a); return {'and': x and y, 'or': x or y, 'imp': (not x) or y}[f[0]]
    def ty(f, T):
        if f[0] == 'atom': return T[f[1]]
        if f[0] == 'not': return ~ty(f[1], T)
        x, y = ty(f[1], T), ty(f[2], T); return x & y if f[0] == 'and' else (x | y if f[0] == 'or' else rm.implies(x, y))
    def state(pos, k):
        T, known = [], []
        for i, p in enumerate(pos):
            hit = p is not None and p < k; t = np.array([-1.0 if hit else k / (k + 2.0)])
            T.append(rm.Refutable(t) if KIND[i] == 'R' else rm.Verifiable(t)); known.append((KIND[i] == 'V') if hit else None)
        return T, known
    def settled(f, known):
        free = [i for i, v in enumerate(known) if v is None]; vals = set()
        for bits in itertools.product([False, True], repeat=len(free)):
            a = list(known)
            for i, b in zip(free, bits): a[i] = b
            vals.add(ev(f, a))
        return vals.pop() if len(vals) == 1 else None
    S = []
    for _ in range(120):
        pos = [rng.randrange(L) if rng.random() < 0.5 else None for _ in range(4)]
        S.append((pos, [(p is None) if KIND[i] == 'R' else (p is not None) for i, p in enumerate(pos)]))
    typed_n = 0
    for f in [gen(3) for _ in range(500)]:
        try: v0 = ty(f, state(S[0][0], 0)[0])
        except TypeError: continue
        typed_n += 1
        for pos, truth in S:
            for k in range(L + 1):
                T, known = state(pos, k); v = ty(f, T); s = settled(f, known)
                assert bool(v.reached()[0]) == (s is (v.kind == 'Verifiable')), (f, k, s)
            fin = settled(f, state(pos, L)[1]); actual = ev(f, truth)
            if v0.kind == 'Refutable': assert actual or fin is False, f
            else: assert (not actual) or fin is True, f
    assert typed_n > 50
    R = np.random.default_rng(0); N = 20000
    def r(): return np.concatenate([R.uniform(-1, 1, N - 50), -np.ones(50), [np.nextafter(1.0, 0.0)] * 50])
    for K, onside in ((rm.Refutable, 'and'), (rm.Verifiable, 'or')):
        P, Q, W = K(r()), K(r()), K(r()); e = K(-np.ones(3 * N // 3 if False else len(P.t)))
        good = (P & (Q | W)).t - ((P & Q) | (P & W)).t if onside == 'and' else (P | (Q & W)).t - ((P | Q) & (P | W)).t
        other = (P | (Q & W)).t - ((P | Q) & (P | W)).t if onside == 'and' else (P & (Q | W)).t - ((P & Q) | (P & W)).t
        assert np.max(np.abs(good)) < 1e-12 and np.max(np.abs(other)) > 0.5, K
        assert np.array_equal((~~P).t, P.t) and (~P).kind != P.kind
        absorb, unit = ((e & Q), (e | Q)) if onside == 'and' else ((e | Q), (e & Q))
        assert np.all(absorb.t == -1) and np.array_equal(unit.t, Q.t), K
        assert all(np.all(x.t < 1) for x in (P & Q, P | Q))
    for bad in (lambda: rm.Refutable(np.zeros(1)) & rm.Verifiable(np.zeros(1)), lambda: rm.implies(rm.Refutable(np.zeros(1)), rm.Refutable(np.zeros(1)))):
        try: bad(); raise AssertionError('型の誤りにならない')
        except TypeError: pass


def test_truth_signed_reading_and_statistic():
    """符号つきの読み（反証型 [−1, 0)・確証型 (0, 1]）と統計型 [0, 1)（0 は反証から; docs §7.7）。"""
    import torch
    R = np.random.default_rng(1); t = np.concatenate([R.uniform(-1, 1, 1000), [-1.0, 0.0, np.nextafter(1.0, 0.0)]])
    P, V = rm.Refutable(t), rm.Verifiable(t)
    sp, sv = P.signed(), V.signed()
    assert np.all((sp >= -1) & (sp < 0)) and np.all((sv > 0) & (sv <= 1))
    assert np.array_equal(sp == -1, P.reached()) and np.array_equal(sv == 1, V.reached())       # 届く端 ⇔ ∓1
    assert sp[-2] == -0.5 and sv[-2] == 0.5                                                       # 何も見ていない基準 = ∓1/2
    assert np.array_equal((~P).signed(), -sp) and np.array_equal((~V).signed(), -sv)              # 否定 = 符号の反転
    n = (1 + t[:-1]) / (1 - t[:-1]); assert np.allclose(sp[:-1], -1 / (1 + n))                   # s = ∓1/(1 + n)
    for X in (P, V):                                                                              # 逆: 型も座標も戻る
        Y = rm.truth_of_sign(X.as_sign()); assert Y.kind == X.kind and np.allclose(Y.t, X.t, atol=1e-15)
    for X, Q in ((P, rm.Refutable(t[::-1].copy())), (V, rm.Verifiable(t[::-1].copy()))):           # AND・OR の結果も同じ側に留まる
        for Z in (X & Q, X | Q): assert np.all(np.sign(Z.signed()) == np.sign(X.signed()[0]))
    for bad in (np.array([-0.5, 0.5]), np.array([0.0]), np.array([-1.5])):
        try: rm.truth_of_sign(bad); raise AssertionError('型の誤りにならない')
        except TypeError: pass
    tt = torch.tensor(t[:-1], requires_grad=True); rm.Verifiable(tt).signed().sum().backward()
    assert torch.allclose(tt.grad, torch.full_like(tt, -0.5))
    p = R.uniform(0.001, 0.999, 1000); S = rm.Statistic(p)
    assert np.array_equal(S.prob(), p) and np.allclose((~S).prob(), 1 - p)                   # 確率そのもの（変換なし）
    for bad in (lambda: rm.Statistic(np.array([1.0])), lambda: rm.Statistic(np.array([-0.1])), lambda: ~rm.Statistic(np.array([0.0]))):
        try: bad(); raise AssertionError('値の誤りにならない')                          # 1（必ず起こる）には届かない・決して起こらないの裏もない
        except ValueError: pass
    Z = rm.Statistic(np.array([0.0, 0.5])); assert np.array_equal(Z.never(), [True, False])     # 0（決して起こらない）は届く
    ref = rm.Refutable(np.array([-1.0, 0.3, -1.0])); E = rm.Statistic(np.array([0.2, 0.7, 0.9])).excluding(ref)
    assert np.array_equal(E.never(), [True, False, True]) and E.value()[1] == 0.7                 # 反証に届いたものだけ 0 に
    for bad in (lambda: S & S, lambda: S | P, lambda: P & S):
        try: bad(); raise AssertionError('型の誤りにならない')
        except TypeError: pass



def test_sheets_steps_glued_types():
    """一枚と貼り合わせ: 刻みの関数と逆関数, 二つの側, 角度（量 = tan(θ/2)）, 個数, π の歩み"""
    from fractions import Fraction as F
    from range_maps import sheets as S
    d = np.array([0.0, 0.01, 0.5, 1.0, 3.0, 10.0])
    for st in [S.Recip(), S.Tanh(), S.Exp(), S.Atan(), S.Root(), S.Power(2), S.step_of('power0.5')]:
        p = st.fwd(d)
        assert p[0] == 0 and (np.diff(p) > 0).all() and (p < 1).all()                           # 0 に届き, 単調, 1 に届かない
        assert np.allclose(st.inv(p), d, rtol=1e-8, atol=1e-9)                                   # 逆関数
        assert abs(st.inv(st.fwd(0.75)) - 0.75) < 1e-9                                           # 数でも
    r = S.Recip(); xs = [F(0), F(1, 3), F(5, 2), F(1000)]
    assert all(r.inv(r.fwd(x)) == x and r.fwd(x) < 1 and 1 - r.fwd(x) == 1 / (1 + x) for x in xs)   # Fraction のまま正確に
    t = S.Truth()
    for z in [F(-7, 2), F(-1), F(0), F(1, 4), F(3)]:
        up, down = t.split(z)
        assert 0 in (up, down) and 0 <= up < 1 and -1 < down <= 0                               # 片方は 0, 端には届かない
        assert t.amount(t.value(z)) == z and t.value(-z) == -t.value(z)                          # 戻る, 符号で鏡映
    assert t.split(F(3)) == (F(3, 4), 0) and t.split(F(-1)) == (0, F(-1, 2))
    h1, h2 = t.halves(np.array([-2.0, 0.0, 1.0]))
    assert np.allclose(h1, [0, 0, 0.5]) and np.allclose(h2, [2 / 3, 0, 0])
    a = S.Angle()
    for z in [F(0), F(1), F(-1), F(1, 2), F(-3, 7), F(1000)]:
        x, y = a.xy(z)
        assert x * x + y * y == 1 and a.of_xy(x, y) == z                                         # 円の上, 四則だけで往復
    assert a.xy(F(1)) == (0, 1) and a.xy(F(1, 2)) == (F(3, 5), F(4, 5))
    assert a.turn(F(1, 2), F(1, 3)) == 1                                                          # 足して四分の一回転
    assert abs(a.value(1.0) - math.pi / 2) < 1e-12 and abs(a.value(-1.0) + math.pi / 2) < 1e-12
    assert abs(a.value(1e9)) < math.pi                                                            # π には届かない
    zs = np.linspace(-0.999, 0.999, 41)
    assert (1 + zs[:, None] * zs[None, :] > 0).all()                                              # |z| < 1 どうしの回転は (−π, π) の中
    assert np.allclose(2 * np.arctan(a.between(zs[:, None], zs[None, :])), 2 * np.arctan(zs)[:, None] - 2 * np.arctan(zs)[None, :])
    lo, hi = S.pi_walk(200)
    assert lo < F(math.pi) < hi and hi - lo == F(4, 801)                                          # π を両側から
    lo2, hi2 = S.pi_walk(201)
    assert lo < lo2 and hi2 < hi
    c = S.Count(); n = F(1)
    for _ in range(30):
        assert n / n == 1 and c.before(c.next(n)) == n and 0 <= c.progress(n) < 1
        n = c.next(n)
    assert [S.stepmap(0, F(1, 4), 1, 1, F(k, 4)) for k in range(4)] == [1, 2, 3, 4]              # [0,1) の四等分 ↔ 個数
    assert [S.stepmap(1, 1, 0, F(1, 4), F(k)) for k in range(1, 5)] == [0, F(1, 4), F(1, 2), F(3, 4)]
    rl = S.Real(); assert rl.value(F(-5, 2)) == F(-5, 2) and rl.split(F(-5, 2)) == (0, F(-5, 2))
    try:
        import torch
        z = torch.randn(50, dtype=torch.float64) * 3
        for nm in ('recip', 'tanh', 'exp', 'atan', 'root', 'power2'):
            g = S.Glued(1, S.step_of(nm)); u, dn = g.halves(z)
            assert ((u >= 0) & (u < 1) & (dn >= 0) & (dn < 1) & ((u == 0) | (dn == 0))).all()
            assert torch.allclose(g.amount(g.value(z)), z, atol=1e-8)
    except ImportError:
        pass



def test_sheets_operations_on_the_sheet():
    """[0, 1) の上でそのまま足す・掛ける・割る: 量に戻して計算したものと一致, ops（[−1, 1)）とも一致"""
    from fractions import Fraction as F
    from range_maps import sheets as S, ops
    f = S.Recip().fwd
    xs = [F(0), F(1, 7), F(1), F(5, 2), F(3), F(1000)]
    for x in xs:
        for y in xs:
            a, b = f(x), f(y)
            assert S.p_add(a, b) == f(x + y) and S.p_mul(a, b) == f(x * y)                        # Fraction のまま正確に
            assert 0 <= S.p_add(a, b) < 1 and 0 <= S.p_mul(a, b) < 1
            assert S.p_div(a, b) == (f(x / y) if y != 0 else 0)                                    # 0 で割ると 0
        assert S.p_recip(f(x)) == (f(1 / x) if x != 0 else 0)
        assert S.p_add(f(x), 0) == f(x) and S.p_mul(f(x), F(1, 2)) == f(x) and S.p_mul(f(x), 0) == 0
    x, y = R.uniform(0.01, 50, 200), R.uniform(0.01, 50, 200); a, b = f(x), f(y)
    assert np.allclose(S.p_add(a, b), f(x + y)) and np.allclose(S.p_mul(a, b), f(x * y)) and np.allclose(S.p_div(a, b), f(x / y))
    t1, t2 = ops.t_of_n(x), ops.t_of_n(y); half = lambda t: (1 + t) / 2                           # a = (1 + t)/2
    assert np.allclose(S.p_add(a, b), half(ops.boxplus(t1, t2))) and np.allclose(S.p_mul(a, b), half(ops.oplus(t1, t2)))
    assert np.allclose(S.p_div(a, b), half(ops.ominus(t1, t2))) and np.allclose(S.p_recip(a), half(ops.recip(t1)))
    z = np.array([0.0, 0.5, 0.0]); assert np.array_equal(S.p_recip(z), [0, 0.5, 0]) and np.array_equal(S.p_div(np.array([0.3, 0.3, 0.0]), z), [0, 0.3, 0])


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for t in tests:
        t(); print('  ✓', t.__name__)
    print(f'\n{len(tests)}/{len(tests)} 通過')
