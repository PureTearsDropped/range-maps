# range-maps

⚠️ 生成AI使用・要検証 / AI-assisted; verify.

Map values of different ranges into one common interval, (1, e), so that every quantity —
time, magnitude, probability, data with any distribution — sits on the same scale, with the
reference ("same", "now", "undecided") at **2** and the unseen ends at **1** and **e**.

`f(n) = (1 + 1/n)^n` maps n ∈ (0, ∞) onto (1, e) with f(1) = 2. Each row below decides how a
quantity becomes n, according to its range. numpy only; every function also accepts torch
tensors (and is differentiable there).

## Three faces of one value

| face | range | role |
| --- | --- | --- |
| k | (−∞, ∞) | additive: one step = k + 1 |
| n = 2^k | (0, ∞) | multiplicative: relations compose exactly here (n·n, k + k) |
| f = (1 + 1/n)^n | (1, e) | reading: far past → 1, now → 2, far future → e |

`g = log f ∈ (0, 1)` is what the code mostly works with. The product of two f values is **not**
the composition of relations (f(2)·f(½) = 3.90 ≠ 4): compose in n/k, read in f.

## Rows (how a range becomes n)

| row | range | n | f = 2 at | f interval |
| --- | --- | --- | --- | --- |
| `RealLine` | (−∞, ∞) | 2^{s(x − c)} | c (default median; quartiles → k = ±1) | (1, e) |
| `Positive` | (0, ∞) | x / c | c (default median) | (1, e) |
| `NonNegative` | [0, ∞) | 1 + x / c | x = 0 | [2, e) |
| `Probability` | (0, 1) | p / (1 − p) | p = ½ | (1, e) |
| `Interval(a, b)` | (a, b) | (x − a)/(b − x), scaled at the median | median | (1, e) |
| `EmpiricalCDF` | data | F / (1 − F) | median | (1, e) |
| `TailCDF` | data | empirical body + generalized-Pareto tails | median | (1, e) |

Every row has `g`, `f`, `inverse_g`, `inverse_f` and `outside(x)` — how far `x` is outside the
range that row declares (0 inside). `EmpiricalCDF` sends anything beyond the seen range to the
ends; `TailCDF` estimates finite ends from the tail shape (ξ < 0) or keeps ordering beyond the
maximum when the tail is heavy (ξ ≥ 0).

`suggest(data)` picks a row with a reason (a rule of thumb from small experiments, not a law):
bounded tails → `TailCDF`; heavy right tail of a positive quantity → `Positive` (mapping by the
distribution squeezes a sparse heavy tail too much); two humps → a CDF row (any distribution
becomes one hump; with equal humps the valley lands near f = 2). `tail_shape` and `find_valley`
are the pieces. Tail-end estimates are estimates: a normal sample's 10 % tail can look bounded
(ξ ≈ −0.2), and a J-shaped lower end was estimated at −0.22 for a true 0 (see example 1).

## Targets (where log n goes)

A row turns a value into log n; a **target** turns log n into a bounded interval (or a circle).
They are chosen independently: `row.to(target, x)` / `row.from_(target, y)`. The default `f`/`g`
of every row are `Napier` / `NapierG`.

| target | map (n = e^x) | ends | self-relation (x = 0) | closed composition inside the target |
| --- | --- | --- | --- | --- |
| `Napier` | (1 + 1/n)^n | 1, e | 2 | none (f·f is not composition) |
| `NapierG` | n·log(1 + 1/n) | 0, 1 | log 2 | none |
| `ProbabilityTarget` | n/(1 + n) | 0, 1 | ½ | p ⊕ q = pq / (pq + (1−p)(1−q)) (odds product) |
| `Tanh` | (n − 1)/(n + 1) = tanh(x/2) | −1, 1 | 0 | a ⊕ b = (a + b)/(1 + ab) (velocity-addition form) |
| `Arctan` | arctan(k), k = x/ln 2 | ±π/2 | 0 | none; ends approached like 1/k (far values stay apart) |
| `HalfAngle` | 2·arctan(n) | 0, π | π/2 | θ ⊕ φ = 2·arctan(tan(θ/2)·tan(φ/2)) |
| `Cayley` | (n − i)/(n + i) = tanh x − i·sech x | −1 (n→0), +1 (n→∞), on the unit circle | −i | via n = i(1+z)/(1−z) |

"Composition" means adding x (multiplying n), i.e. chaining relations. With `ProbabilityTarget`
and `Tanh` it can be done directly in the target; with `Napier` it cannot, which is why the
Napier face reads in f and composes in n. `Cayley` turns a positive value into a phase, which is
what complex relators consume. Every target also has `conjugate(T)` (move a map on x into the
target; ends never move under translations).

**Between targets.** All targets are coordinates of the same additive group x = log n, so
`convert(y, src, dst)` always exists (back to x, then forward) and is an isomorphism: the
self-relation goes to the self-relation, ends to ends, and composition is preserved. Some pairs
have closed forms that skip x: probability ↔ tanh `y = 2p − 1`, tanh ↔ half-angle
`y = tan(θ/2 − π/4)`, half-angle ↔ Cayley `z = −e^{iθ}`. Napier has none (it goes through x).

## Complex values (`PolarMap`)

Cartesian a + ib closes under addition (two additive faces), polar r·e^{iθ} under
multiplication (the multiplicative face), and log z = log r + iθ is the additive face of
multiplication — the form complex relators use. The magnitude r ∈ (0, ∞) can be mapped to an
interval; the phase θ lives on a circle with no ends and is kept as it is. `PolarMap(row,
target)` maps z = r·e^{iθ} to w = target(row(r))·e^{iθ}: with `ProbabilityTarget` the plane goes
into the unit disk (0 → centre, ∞ → rim), with `Napier` into the annulus 1 < |w| < e. Zero has
no direction: its phase is read as 0 (the reserved `arg 0 = 0`), and in the disk it is the single
centre point. `mul` multiplies in the mapped space (magnitudes multiply, phases add); `inverse`
returns z. Only real targets whose lower end is ≥ 0 can carry a radius.

**Split-complex numbers (`SplitPolarMap`, j² = +1).** With light-cone coordinates u = a + b,
w = a − b, multiplication is componentwise — two multiplicative faces side by side; u/w = e^{2φ}
is this package's n (a squared Doppler factor) and uw = ρ² the norm. z = ρ·e^{jφ} splits into a
sector (sign u, sign w), a magnitude ρ and a rapidity φ. Unlike a complex phase, φ lives on a
line, so it maps to an interval too: the default `Tanh` target gives the velocity v = tanh φ =
b/a, with ends ±1 = light speed. Points on the light cone (u = 0 or w = 0) are zero divisors; they
go to the ends (ρ → lower end, v → ±1) and `outside` = 1. This is the 1 + 1 Lorentz boost: the
`Tanh` target's closed composition (a + b)/(1 + ab) is relativistic velocity addition.

## Quadratic algebras and their split forms (`QuadPolarMap`)

Cayley–Dickson doubling `(a,b)(c,d) = (ac + γ·d̄b, da + bc̄)` with one sign γ per step: all
γ = −1 gives ℂ/ℍ/𝕆/sedenions, a +1 somewhere gives a split form — `(1,)` split-complex,
`(−1, 1)` split-quaternions ≅ M₂(ℝ), `(−1, −1, 1)` split-octonions. (Same convention as
total-arith-cuda's `total_core.cd_prod`; no dependency — a test compares the two tables when
both are present.) For x = a + v the square v² = −q(v) is real, and the sign of q sorts the
imaginary direction into three kinds:

| q(v) | kind | same plane as | mapped as |
| --- | --- | --- | --- |
| > 0 | elliptic (rotation) | complex a + i√q | `PolarMap`: magnitude mapped, angle kept |
| < 0 | hyperbolic (boost) | split-complex a + j√\|q\| | `SplitPolarMap`: magnitude and rapidity mapped; light cone = zero divisors |
| = 0, v ≠ 0 | parabolic (null) | dual number a + ε\|v\| | magnitude \|a\| and shear \|v\|/a mapped |

The direction u is kept. Ordinary forms have only elliptic directions; split forms of dimension
≥ 4 mix elliptic and hyperbolic ones (split-complex has only j, hence only hyperbolic).
Multiplication within one plane is preserved; products of different directions generally leave
the plane.

## Directions (`polar_g`, `polar_tanh`, `Lift`, `Stereo`)

For a hypercomplex vector (last axis = components, index 0 = real part) the magnitude and the
direction can be handled without adding any small constant:

- `polar_g(z) = z·log(1 + 1/|z|)` maps the magnitude to g(|z|) = |z|·log(1 + 1/|z|) ∈ [0, 1)
  (`NapierG`) and keeps the direction. Since g(r)/r = log(1 + 1/r), neither ÷|z| nor log|z|
  appears; at z = 0 the rule a/0 = 0 gives log 1 = 0, so the output is 0. Usable as a network
  activation. For complex numbers it equals `PolarMap` with `NapierG` and scale 1. It is **not
  differentiable at z = 0**: the Jacobian grows like log(1/|z|) and the second derivative like
  1/|z|; torch returns gradient 0 at exactly z = 0, which is the convention, not the limit.
- `polar_tanh(z) = z·tanh(log|z|) = z·(|z|² − 1)/(|z|² + 1)` multiplies by t ∈ [−1, 1), which
  sends "starts at 0 (reached), reference 1, ∞ never reached" to −1, 0, 1 (t is the `Tanh` target
  of |z|²). For |z| < 1 the direction flips. It is a rational function of the components with
  denominator ≥ 1 and no square root, so it is infinitely differentiable everywhere (≈ −z near
  the origin). Because the reference |z| = 1 maps to 0, a network can tell "above or below radius
  1" without a bias term — also in networks that rotate with their input.
- `Lift` lifts an A-component vector onto the unit sphere in A + 1 dimensions (inverse
  stereographic projection from the north pole): forward(z) = (2z/(1 + |z|²), (|z|² − 1)/(|z|² + 1)).
  The height is tanh(log|z|): z = 0 → south pole −1 (reached), |z| = 1 → equator 0, ∞ → north
  pole 1 (not reached). `inverse` reads the north pole as 0 with `outside` = 1 (a/0 = 0).
  Infinitely differentiable everywhere. It is the same sphere as `Stereo.to_dir` (height = −the
  0th component of Stereo, the rest equal). Float limit: the height rounds to 1 for |z| ≳ 1e8 in
  float64 (≳ 6e3 in float32). Both are computed through w = 1/(½|z|² + ½), so even when |z|²
  overflows (up to the largest float) neither values nor gradients become NaN.
- `Stereo` keeps the direction as stereographic coordinates v ∈ ℝ^{M−1}, projected from the
  point opposite the real axis: n = ((1 − |v|²), 2v)/(1 + |v|²), denominator ≥ 1. |v| = tan(φ/2)
  with φ the angle from the real axis, and the direction of v is the rotation axis. v = 0 is φ = 0
  (reachable, f = 1); |v| = 1 is φ = π/2 (orthogonal, the self-relation, f = 2); φ = π is only at
  |v| = ∞ (unreachable, f → e). |v| is exactly the n of the `HalfAngle` target. `Stereo.g/f`
  use `g_of_n`, which now returns the ends as values (n = 0 → 0, n = ∞ → 1).
  `of_vector(z)` = Im z/(|z| + Re z) reads any vector; z = 0 gives v = 0 (as `arg 0 = 0`), and
  the negative real axis (φ = π) gives v = 0 with `outside` = 1. A network that reads its output's
  imaginary part directly as v cannot reach φ = π at all.

## Relators (relations between mapped values)

- **Self-relation normalization**: `selfnorm_relation(li, lj, e1, e2, lr)` = a(ℓ_i − ℓ_j) + ℓ_r with
  a = (e1 − e2)/2 — every node's relation to itself is the same (identity relator → n = 1, f = 2);
  the relator's own offset ℓ_r survives.
- **Moving a relation between faces is conjugation**, `T^f = φ ∘ T ∘ φ⁻¹`, so composition is kept.
  `translate_f` (k → k + a) never moves 1 or e and moves 2; `scale_f` (k → e·k) keeps 2, and
  e < 0 swaps 1 and e (negation).
- `exceed(f, lo, hi)`: how far a relator's output left the quantity's interval — a sign that the
  relator is wrong (use `lo = 2` for `NonNegative` quantities).

## Use with other tools

The rows map real values; they do not depend on any arithmetic library and compose with them.
For example, total-arith-cuda's `(value, flag)` numbers can carry the mapped values and raise
their own flags, while `outside`/`exceed` here say whether a value left its range.

```bash
python tests/test_range_maps.py        # 18 checks (… polar, split-complex, quadratic/split algebras, directions, polar_tanh/Lift, table match with total-arith-cuda if present, torch parity)
python examples/ex1_rows.py            # where median, seen ends and beyond-range values land, per distribution
python examples/ex2_faces_and_relators.py
python examples/ex3_targets.py         # the same values through every target; closed compositions
python examples/ex4_polar.py           # complex plane into the disk / annulus; multiplication kept
```

---

## これは何か（JP）

値域の違う量を、共通の区間 (1, e) に写す道具です。時刻・大きさ・確率・どんな分布のデータも同じ物差しに乗り、
基準（同じ・いま・どちらとも言えない）は **2**、見えない端は **1** と **e** に来ます。

- **三つの顔**: k（足し算）・n = 2^k（掛け算, 関係を正確に繋げるのはここ）・f = (1 + 1/n)^n（読む顔）。f の積は合成ではない。
- **値域の行**: 実数 `RealLine`・正の量 `Positive`・[0, ∞) を [2, e) に置く `NonNegative`・確率 `Probability`・区間 `Interval`・
  累積分布 `EmpiricalCDF`・裾に一般化パレートを当てて端を推定する `TailCDF`。どの行も逆写像と `outside`（値域の外への外れ）を持つ。
- **写し先** `targets`: 行（値 → log n）とは別に、log n をどの区間へ写すかを選べる。(1, e) のネイピア、(0, 1)（ネイピアの log・確率）、
  (−1, 1)（tanh）、(−π/2, π/2)（arctan, 端へ 1/k でゆっくり）、(0, π)（半角 2·arctan n）、単位円（ケーリー変換, n → 0 で −1・n → ∞ で +1・自己関係は −i）。
  自己関係の値は写し先ごとに 2・log 2・½・0・π/2・−i と違うが、どれも基準（n = 1）の像。関係を繋ぐ（n の掛け算）計算が区間の中で閉じるのは
  確率（オッズの積）・tanh（速度の足し算の形）・半角・ケーリーで、ネイピアは閉じない（だから「繋ぐのは n、読むのは f」）。
  写し先どうしは `convert(y, src, dst)` で相互に写せる。どれも x = log n の別の座標なので、写像は合成を保つ同型
  （自己関係 → 自己関係・端 → 端）。閉じた式がある組: 確率 ↔ tanh は y = 2p − 1、tanh ↔ 半角は y = tan(θ/2 − π/4)、半角 ↔ ケーリーは z = −e^{iθ}。
- **複素数の行** `PolarMap`: 直交形 a + ib は足し算で、極形式 r·e^{iθ} は掛け算で閉じ、log z = log r + iθ が複素数の k の顔（C 型の関係子が使う形）。
  大きさだけを行と写し先で写し、位相（端のない円の量）はそのまま持つ。確率の写し先なら複素平面が単位円板に（0 → 中心・∞ → 縁）、
  ネイピアなら円環 1 < |w| < e に。0 には向きがないので位相は 0 と読む（予約語 arg 0 = 0）。写した先の掛け算 `mul` と逆写像を持つ。
- **分解型複素数の行** `SplitPolarMap`（j² = +1）: 光円錐の座標 u = a + b, w = a − b で掛け算は成分ごと（n の顔が二本）。u/w = e^{2φ} が n（ドップラー因子の 2 乗）。
  扇形・大きさ ρ・ラピディティ φ に分け、φ は直線の量なので区間へ写せる（既定の tanh で速度 v = tanh φ = b/a、端 ±1 = 光速）。光円錐の上は零因子で、
  端へ写り outside = 1。tanh の写し先の閉じた合成 (a + b)/(1 + ab) は相対論の速度の足し算＝ 1 + 1 次元のローレンツ変換。
- **二次代数と分解型** `QuadPolarMap`: Cayley–Dickson の段ごとの符号 γ（全段 −1 で ℂ/ℍ/𝕆/セデニオン、+1 を混ぜると分解型）。x = a + v で v² = −q(v) は実数、
  q の符号で虚部の向きが三種類: q > 0 は楕円型（回転, 複素数の平面 → 位相はそのまま）、q < 0 は双曲型（ブースト, 分解型複素数の平面 → ラピディティを写す・光円錐は零因子）、
  q = 0 は放物型（光的, 双対数の平面）。普通の型は楕円だけ、4 次元以上の分解型は楕円と双曲が混ざる。total-arith-cuda と同じ規約（依存せず、両方あれば表の一致をテスト）。
- **向き** `polar_g`・`polar_tanh`・`Lift`・`Stereo`: 多元数のベクトル（最後の軸 = 成分）を、小さな値を足さずに大きさと向きに分ける。
  `polar_g(z) = z·log(1 + 1/|z|)` は大きさだけを g(|z|) ∈ [0, 1) に写し向きはそのまま（g(r)/r = log(1 + 1/r) なので ÷|z| も log|z| も出ない;
  z = 0 は a/0 = 0 で 0、網の活性化に使える。ただし原点では微分できない: ヤコビアンが log(1/|z|) で発散）。
  `polar_tanh(z) = z·tanh(log|z|) = z·(|z|² − 1)/(|z|² + 1)` は「0 で始まり（届く）・基準 1・∞ は限りなく続く」を −1・0・1 へ移す数を掛ける
  （|z| < 1 は向きが反転; 有理式で分母 ≥ 1・√ なしなので全域で何回でも微分できる; 基準 1 が 0 なので b なしで半径 1 の上下を作れる）。
  `Lift` は A+1 次元の単位球へ持ち上げる（高さ = tanh(log|z|): 0 → −1 届く・1 → 0・∞ → 1 届かない; 全域で滑らか; Stereo と同じ球;
  float64 で |z| ≳ 1e8・float32 で ≳ 6e3 は高さが 1 に丸まり外と読まれる; w = 1/(½|z|² + ½) で計算するので |z|² があふれても浮動小数の最大値まで値・勾配に NaN なし）。`Stereo` は向きを立体射影の座標 v で持つ（射影の中心 = 実軸の逆向き）: |v| = tan(φ/2)、
  v = 0 が φ = 0（届く, f = 1）、|v| = 1 が直交（自己関係, f = 2）、φ = π は |v| = ∞ にしかない（届かない, f → e）。|v| は写し先 HalfAngle の n そのもの。
  `g_of_n` は端も値で返す（n = 0 → 0、n = ∞ → 1）。
- **選び方の目安** `suggest`: 裾が切れる量は累積分布、重い裾の正の量は中央値で尺度を決める `Positive`、ふた山は累積分布で一山に。
  端の推定は推定でしかない（正規分布の裾が有限に見えることがある）。
- **関係子の側**: 自己関係 2 への正規化、顔を移すときの共役（端は動かない・2 は伸縮の不動点・負の伸縮は 1 と e の入れ替え = 否定）、
  関係子を通した値のはみ出し `exceed`。
- 実数の値域の写像なので、全域算術（total-arith-cuda など）には依存せず、組み合わせて使えます。

## License

0BSD — see [LICENSE](LICENSE).
