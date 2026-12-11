# range-maps

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24855182.svg)](https://doi.org/10.5281/zenodo.24855182)

⚠️ 生成AI使用・要検証 / AI-assisted; verify.

Put every quantity on one scale with three fixed points — **a start that is reached, a
reference, and an end that is never reached** — and read it on [−1, 1):

```
n ∈ [0, ∞)        0 = start (reached)    1 = reference    ∞ = end (never reached)
t = (n − 1)/(n + 1) ∈ [−1, 1)     −1                0                → 1
```

The three points are not imposed: [0, ∞) is closed under + and ×, and 0 (additive identity,
absorbing under ×), 1 (multiplicative identity) and ∞ (not reachable by finitely many + and ×)
are the points that algebra already has. Multiplication and addition of n stay rational,
bounded and infinitely differentiable on t, without clipping. numpy only; every function also
accepts torch tensors (and is differentiable there).

```
quantity x ──[rows]──▶ n ∈ [0, ∞) ──[charts]──▶ t ∈ [−1, 1) (or another chart)
                                     [ops]       × and + of n, computed on t
hypercomplex z ──[lift]──▶ (a, h): h ∈ [−1, 1) carries the size, a the direction;
                                   products and sums stay on the sphere (any Cayley–Dickson algebra)
```

The reference is chosen only at the entrance (the row); nothing downstream shifts it.

## 1. Rows: quantity → n (`rows`)

| row | range | n | reference (t = 0) | start (t = −1) |
| --- | --- | --- | --- | --- |
| `RealLine` | (−∞, ∞) | 2^{s(x − c)} | c (default median; quartiles → n = 2^{±1}) | none (beyond −∞) |
| `NonNegative` | [0, ∞) | x / c | c (default median) | x = 0, reached |
| `Probability` | [0, 1] | p / (1 − p) | p = ½ | p = 0, reached (p = 1 is the end) |
| `Interval(a, b)` | [a, b) | (x − a)/(b − x), scaled at the median | median | x = a |
| `EmpiricalCDF` | data | F / (1 − F) (t = 2F − 1) | median | below the seen minimum |
| `TailCDF` | data | empirical body + generalized-Pareto tails | median | estimated lower end |

Every row has `logn`, `n`, `t`, the inverses `x_of_logn`, `inverse_t`, `to(chart, x)` /
`from_(chart, y)` for other charts, and `outside(x)` — how far `x` is outside the declared range
(0 inside). `EmpiricalCDF` sends anything beyond the seen range to the ends; `TailCDF` estimates
finite ends from the tail shape (ξ < 0) or keeps ordering beyond the maximum (ξ ≥ 0).

`suggest(data)` picks a row with a reason (a rule of thumb, not a law): bounded tails →
`TailCDF`; heavy right tail of a positive quantity → `NonNegative` (mapping by the distribution
squeezes a sparse heavy tail too much); two humps → a CDF row (any distribution becomes one hump;
with equal humps the valley lands near t = 0). Tail-end estimates are estimates: a normal
sample's 10 % tail can look bounded (ξ ≈ −0.2).

## 2. Charts: n → a reading interval (`charts`)

Every chart is another coordinate of x = log n; `Tanh` is the default.

| chart | map | ends | reference | closed composition (× of n) |
| --- | --- | --- | --- | --- |
| `Tanh` | (n − 1)/(n + 1) | −1, 1 | 0 | a ⊕ b = (a + b)/(1 + ab) |
| `ProbabilityChart` | n/(1 + n) | 0, 1 | ½ | pq / (pq + (1−p)(1−q)) (odds product) |
| `HalfAngle` | 2·arctan(n) | 0, π | π/2 | 2·arctan(tan(θ/2)·tan(φ/2)) |
| `Cayley` | (n − i)/(n + i) | −1, +1 on the unit circle | −i | via n = i(1+z)/(1−z) |
| `Arctan` | arctan(log₂ n) | ±π/2 | 0 | none; ends approached like 1/k |
| `Napier` | (1 + 1/n)^n | 1, e | 2 | none (f·f is not composition) |
| `NapierG` | n·log(1 + 1/n) | 0, 1 | log 2 | none |

`convert(y, src, dst)` maps between charts; it is an isomorphism (reference → reference, ends →
ends, composition kept). Closed forms skip x for probability ↔ tanh (y = 2p − 1), tanh ↔
half-angle (y = tan(θ/2 − π/4)) and half-angle ↔ Cayley (z = −e^{iθ}). `chart.conjugate(T)` moves
a map on x into the chart; translations never move the ends.

## 3. Closed operations on t (`ops`)

| on n | on t | notes |
| --- | --- | --- |
| n₁·n₂ | `oplus`: (t₁ + t₂)/(1 + t₁t₂) | identity 0; −1 absorbs |
| n₁ + n₂ | `boxplus`: (1 + t₁ + t₂ − 3t₁t₂)/(3 − t₁ − t₂ − t₁t₂) | identity −1; denominator = (1−t₁)(1−t₂) + 2(1 − t₁t₂) > 0 |
| n^k, k = 1, 2, … | `tpow`: ((1+t)^k − (1−t)^k)/((1+t)^k + (1−t)^k) | positive integer k keeps it smooth at t = −1 |
| c·n, n + c | `scale(t, c)`, `shift(t, c)` | c > 0 / c ≥ 0 |
| 1/n | `recip`: −t, but −1 stays −1 | pseudo-inverse (a/0 = 0, Moore–Penrose): never produces the end 1 |
| n₁/n₂ | `ominus`: (t₁ − t₂)/(1 − t₁t₂), but t₂ = −1 gives −1 | same convention |
| n₁n₂/(n₁ + n₂) | `parallel`: (t₁ + t₂ + 3t₁t₂ − 1)/(3 + t₁ + t₂ − t₁t₂) | parallel sum; identity 1 (never reached), −1 absorbs |

With the pseudo-inverse convention, ⊕, ⊞, ⊖ and the reciprocal all stay in [−1, 1); they are
rational and infinitely differentiable except that dividing by exactly the start (t = −1) jumps
(nearby the quotient is close to 1, at −1 it is −1). Why this map: requiring t(1/n) = −t(n) and n₁n₂ ↦ t₁ ⊕ t₂ leaves
t = (n^k − 1)/(n^k + 1); smoothness at n = 0 needs a positive integer k, and k = 1 is the simplest.
Only subtraction is missing: with + and × of non-negative numbers every function is increasing in
each input.

**Read as truth values** (false −1 is reached and certain, 0 is undecided, true 1 is never reached):
AND = ⊕ (false absorbs), OR = ⊞ (false is the identity), NOT = `recip` (the negation of false is
false: refuting something does not make its negation true). ⊕ distributes over ⊞ but not the other
way round, and neither is idempotent: this is a semiring that accumulates evidence, not a Boolean
algebra. `recip` exchanges ⊞ with `parallel` (a De Morgan form) everywhere except where false enters.

**Finite precision.** Near ±1 the float spacing is constant, so t stops at the largest float below
1 for n ≳ 10⁷ in float32 (≳ 10¹⁵ in float64): overflow is traded for loss of precision at the ends.
The end is never reached, not even by rounding: every operation, chart and row stops one step before
it (the largest float below the end), ⊞ is computed from 1 − t so it does not cancel near 1, and the
pair keeps a = 1 − t above 0 (at the smallest positive float). Where a formula would cancel, the
same quantity is computed by another formula for that region: ⊞ from 1 − t when both are positive,
powers as tanh(k·atanh t) everywhere (no overflow for large k), the parallel sum as −(−t₁ ⊞ −t₂); measured against 60-digit
arithmetic, every operation stays within about twice the error that rounding the inputs alone already
causes, in the middle, near either end and across them. The pair is the edge form: the
smaller of a = 1 − t and b = 1 + t carries the value at full relative precision and tells which end
is near, so the precision limit moves from 1 − 2⁻⁵³ (t) to about 1 − 10⁻³⁰⁸ (pair, float64). Every row
gives the pair straight from the quantity without passing through t (`row.pair(x)`), and `pparallel`
completes the pair operations. Since a pair can be divided by any common number without changing its value, `padd`, `pparallel` and `ppow` divide by the larger component before forming products, so no intermediate product underflows or overflows when the result itself is representable. Lifted values follow the same rule:
the height stops at the precision limit and never reaches the north pole (∞), while the horizontal
part keeps the size, so `unlift` still reads 10³⁰ back in float32. Keeping the pair
P = (a, b) = (1 − t, 1 + t) = (2/(n + 1), 2n/(n + 1)) (a + b = 2, n = b/a) holds large n as a small a
and small n as a small b, at full relative precision. Its operations use only products and sums of
positive numbers — no subtraction, no cancellation:

| on n | on the pair |
| --- | --- |
| n₁·n₂ | `pmul`: (2a₁a₂, 2b₁b₂)/(a₁a₂ + b₁b₂) |
| n₁ + n₂ | `padd`: (2a₁a₂, 2(a₁b₂ + a₂b₁))/(a₁a₂ + a₁b₂ + a₂b₁) |
| n^k | `ppow`: (2aᵏ, 2bᵏ)/(aᵏ + bᵏ) |
| n^e, any real e | `pscale`: (a^e, b^e) renormalised; e < 0 through the reciprocal (0 stays 0); e = 0 gives 1 (0⁰ = 1); smooth at n = 0 only for e = 1 |
| n₁n₂/(n₁ + n₂) | `pparallel`: (b₁a₂ + b₂a₁, b₁b₂), renormalised |
| 1/n | `precip`: (b, a); the reciprocal of 0 stays 0, and the end is held one step before it (a = the smallest positive float) |

Multiplying by 10 forty times in float32 reads back 10⁴⁰ exactly (beyond float32's maximum, 3.4e38),
while t alone has rounded to 1 by 10¹⁰. What remains: a relative error ε per operation (it
accumulates), the collapse onto an end once a or b underflows (float32 ≈ 10^±38 with subnormals
down to 10^±45; float64 ≈ 10^±308), genuine cancellation where the problem itself cancels, and
∞ × 0 (a = 0 times b = 0): the information on how each side was approached has been rounded away,
so the value is undetermined. It is defined as 0 (the start), as in measure theory (0·∞ = 0) and in
line with a/0 = 0: the reachable point absorbs the unreachable one. The same convention applies to
`oplus` (−1 ⊕ 1), `lift_mul` (south pole × north pole, either order) and the projective (0, 0)
(also ∞ − ∞). With the exponent form in `proj` neither side ever rounds to exactly 0, so the
product is computed instead (10⁶⁰⁰ × 10⁻⁶⁰⁰ = 1 in float32).

Zero only arises in a few ways: an exact 0 input, a product with exact 0, exact cancellation, a zero
divisor — all truly 0 — or rounding of a small finite value. ∞ is never reached exactly, so it only
comes from overflow. `proj.mul_k` / `proj.add_k` treat a rounded value as a range, not a point: it
keeps its direction and sits on the boundary, with a kind tag — `ROUNDED_ZERO` (above 0, at most the
smallest normal number) and `ROUNDED_INF` (at least ≈ 1/that). Range arithmetic then decides:
a true 0 times a rounded ∞ is exactly 0 (either order); rounded ∞ + rounded ∞ is ∞ when the
directions are within 90° (|z₁ + z₂| ≥ the boundary). What stays unknown comes in two kinds:
`UNKNOWN_NONZERO` (ε to ∞: not 0, size unknown — rounded 0 × rounded ∞, nearly opposite ∞ + ∞) and
`UNKNOWN` (0 to ∞: may be 0, direction unknown — exactly opposite ∞ + ∞). Their representative value
is the reference, size 1 (the middle of t ∈ [−1, 1]), in the known direction (or the real axis).
Not ε: two large values rounded to ∞ usually differ by something large, so ε would claim a size.
`proj.inv_k` / `proj.div_k` add `CONVENTION_ZERO`: a finite value divided by a true 0 (and 0 ÷ 0)
is 0 by the a/0 = 0 convention, tagged as such and carried forward — kept apart from a 0 that the
computation really produced (0 ÷ nonzero, a zero divisor, exact cancellation). Dividing by a
rounded 0 gives a rounded ∞.
Passing `rng` (a numpy or torch Generator) samples unknown values instead — the size's t uniform on
(−1, 1) (or [−1, 1) for `UNKNOWN`), the known direction kept, an unknown direction uniform on the
sphere — like stochastic rounding: noise during training, the representative (its mean, t = 0) for
evaluation. Sampled values carry no gradient from the inputs (they were undetermined anyway).

## 4. Hypercomplex values (`hyper`)

Vectors have the components on the last axis (index 0 = real part). `cd_prod(x, y, gammas)` is
the Cayley–Dickson product `(a,b)(c,d) = (ac + γ·d̄b, da + bc̄)` with one sign per doubling (all
γ = −1: ℂ, ℍ, 𝕆, sedenions; a +1 gives a split form). Same convention as total-arith-cuda's
`total_core.cd_prod`; no dependency (a test compares the tables when both are present).

**`lift(z) = (a, h) = (2z/(1 + |z|²), (|z|² − 1)/(|z|² + 1))`** puts z on the unit sphere in
A + 1 dimensions (inverse stereographic projection from the north pole = ∞). The height h is the t
of n = |z|² — use |z|², not |z|, which is not differentiable at 0. z = 0 → south pole (h = −1,
reached), |z| = 1 → equator, ∞ → north pole (never reached). a carries the direction and vanishes
at both poles, where the direction is undefined. Rational in z: bounded, lossless and infinitely
differentiable everywhere. `unlift(L) = a/(1 − h)` (north pole read as 0 with `lift_outside` = 1).

**Finite precision.** Near the north pole h rounds to 1 (float32: |z| ≈ 10⁴), but a ≈ 2z/|z|² keeps
the size at full relative precision, and |a|² + h² = 1 gives 1 − h = |a|²/(1 + h) without
subtraction. `lift` and `unlift` never form |z|² (for |z| > 1 they work with u = z/|z| and q = 1/|z|,
measuring |z| after dividing by the largest component), so in float32 they round-trip from 10⁻³⁰ to
10³⁸, and a chain of ordinary-form products keeps the size up to there (30 products of size-10
quaternions read back 10³⁰ with relative error 1e-7, while h is exactly 1). `lift_add` and the
general `lift_mul` compute the same functions in projective form z = w/s, written differently by
region — (w, s) = (a, 1 − h) in the south (h ≤ 0) and (direction·(1 + h), |a|) in the north —
then (w₁s₂ + w₂s₁, s₁s₂) for the sum and (w₁w₂, s₁s₂) for the product, rescaled so the largest
component is 1, and back by (2ws, |w|² − s²)/(|w|² + s²). Nothing small is squared, so in float32
both stay at rounding level (relative error ≈ 1e-7) from 10⁻³⁰ to 10³⁷ (same direction, opposite,
orthogonal sums and sedenion products all measured).

Operations that stay on the sphere, without leaving the lifted coordinates:

| op | formula | equals | valid for |
| --- | --- | --- | --- |
| `lift_mul` | (a₁a₂, h₁ + h₂)/(1 + h₁h₂) | lift(z₁z₂) | A = 1, 2, 4, 8 (ordinary forms) |
| `lift_mul` (general) | D = (1−h₁)(1−h₂), p = a₁a₂: (2Dp, \|p\|² − D²)/(\|p\|² + D²) | lift(z₁z₂) | any A, split forms too; zero divisors (p = 0) land on the start |
| `lift_add` | d = ⟨a₁, a₂⟩, Q = 3 − h₁ − h₂ − h₁h₂ + 2d: h = (1 + h₁ + h₂ − 3h₁h₂ + 2d)/Q, a = 2((1−h₂)a₁ + (1−h₁)a₂)/Q | lift(z₁ + z₂) | any A |
| `lift_conj`, `lift_neg` | (ā, h), (−a, h) | lift(z̄), lift(−z) | any A |
| `lift_inv` | (ā, −h), the south pole stays | lift(z⁺) | pseudo-inverse: 0⁺ = 0 |
| `lift_div` | lift_mul(L₁, lift_inv(L₂)) (or the left side) | lift(z₁z₂⁺) | any A; solves x z₂ = z₁ only up to octonions |

Three different "divisions", kept apart: `cd_inv(z)` = z̄/|z|² (0 ↦ 0) is z's own two-sided inverse
in every Cayley–Dickson algebra; a·b⁺ equals the solution of x b = a only where the algebra is
alternative (up to octonions) — for sedenions (ab)b⁺ = 0 ≠ a when ab = 0; `cd_solve(a, b, side)`
solves x b = a (or b x = a) with the Moore–Penrose pseudo-inverse of the multiplication matrix:
the minimum-norm least-squares answer, finite even for zero divisors and b = 0.

Where |z₁z₂| = |z₁||z₂| (real, complex, quaternion, octonion — Hurwitz), the height of `lift_mul`
is exactly ⊕ from section 3 and the direction is multiplied in order (and, for octonions, in the
given bracketing): the size ignores order and bracketing, the direction carries both. For
sedenions and split forms `lift_mul` uses the general form, which keeps non-commutativity,
non-associativity and zero divisors (a zero-divisor product goes to the south pole, the start).
In `lift_add` the cross term d = ⟨a₁, a₂⟩ decides the result: two unit inputs give h = 0.6
(same direction), 1/3 (orthogonal; then h is `ops.boxplus`, the sum of |z|²), 0 (120°) and −1
(opposite: they cancel and reach the start). All formulas are rational in the lifted coordinates;
the denominators vanish only when an input is the north pole, which is never reached.

So a "product then add a constant" layer can run entirely on the sphere:
Y = lift_add(lift_mul(… lift_mul(L(z₁), L(z₂)) …), L(c)), bounded at every step without clipping.
It computes the same function as working in the algebra and lifting at the end; what changes is
that every intermediate value stays bounded, not what can be represented. Bounded values do not
mean bounded gradients: the functions are smooth where defined, but derivatives grow near the poles,
under cancellation (nearly opposite sums) and when dividing by values close to 0.

**exp, log and powers in lifted coordinates** (no overflow; every Cayley–Dickson algebra, because a
pure imaginary v has v² = −|v|² and one element's powers are associative). With z = a + v:

| op | lifted form | meaning |
| --- | --- | --- |
| `lift_exp(z)` | (sech a · (cos\|v\|, v̂ sin\|v\|), tanh a) | real part → height, imaginary part → rotation; e^z is never 0 or ∞, so the height stays in the open (−1, 1) |
| `lift_log(L)` | log\|z\| = atanh h (from 1 ± h without cancellation), plus v̂·θ with θ ∈ [0, π] | log(0) = 0 (the reserved-word convention); the north pole has no finite log |
| `lift_pow(L, p)` | height tanh(p·atanh h), direction angle × p | p > 0 keeps 0, 1 and ∞; p < 0 swaps the ends (0 on the start side by the pseudo-inverse convention); 0⁰ = 1 |

For a non-integer p the negative real axis is a branch cut; its imaginary direction is taken as e₁
(like arg 0 = 0). Checked against the exponential series, repeated products, (z^½)² = z and
p = −1 = `cd_inv`, from 1 to 16 components.

Other ways to carry a direction, for comparison:

| | bounded | smooth at 0 | note |
| --- | --- | --- | --- |
| `lift` | yes | yes | A + 1 outputs |
| `polar_tanh(z) = z(\|z\|² − 1)/(\|z\|² + 1)` | **no** (size r\|r² − 1\|/(r² + 1)) | yes | the factor is in [−1, 1), the output is not |
| `polar_g(z) = z·log(1 + 1/\|z\|)` | yes, [0, 1) | **no** (Jacobian grows like log(1/\|z\|)) | |
| `Stereo` | direction only | yes | v = Im z/(\|z\| + Re z), \|v\| = tan(φ/2); the same sphere as `lift` |

### Projective form (`proj`)

Three representations with separate jobs: z (the mathematical value) → **(w, s)** with z = w/s
(bounded internal arithmetic that keeps information) → **Lift** (smooth geometric reading,
learning). (w, s) and (λw, λs) are the same number; after every operation the pair is rescaled in
two steps — by its largest component (value unchanged, no overflow), then by √(|w|² + s²) — so that
|w|² + s² = 1 and the Lift is division-free: (a, h) = (2ws, |w|² − s²).

| op | on (w, s) |
| --- | --- |
| z₁ + z₂ (`proj.add`) | (w₁s₂ + w₂s₁, s₁s₂) |
| z₁z₂ (`proj.mul`) | (w₁w₂, s₁s₂) — Cayley–Dickson product; order, bracketing and zero divisors untouched (the denominator is real) |
| −z, z̄ | (−w, s), (w̄, s) |
| 0, 1, ∞ | (0, 1), (1, 1), (w, 0) |
| z⁺ (`proj.inv`), z₁z₂⁺ (`proj.div`) | (w̄s, \|w\|²) — division-free; 0⁺ = 0 (pseudo-inverse) |

The max-rescaling is not differentiable where the largest component switches, but every reading
(Lift, w/s) is homogeneous of degree 0 in (w, s), so the derivative along the rescaling direction
is multiplied by zero (Euler): the input-to-output function stays smooth and autograd gradients are
exact (tested at a tie). Beyond the float range, `proj_e`, `mul_e`, `add_e` keep z = (w/s)·2^E with
an integer E, moving powers of two (no rounding) when w or s gets small: float32 multiplies 10 a
thousand times and reads log₁₀|z| = 1000 (also 10⁻³³⁰). The Lift reading is pinned to a pole there;
the exponent matters where the size itself is needed (`logsize_e`, unproj).

### Calculus with ratios and products (`calculus`)

Replace differences by ratios and sums by products (non-Newtonian calculus, Grossman–Katz;
Volterra's product integral). For a positive scalar the derivative becomes the log-derivative
n′/n and the integral the product integral n(0)·exp(∫ r dx); on t this is "differentiate the
rapidity" (`log_deriv_t`, from neighbouring ⊖) and "accumulate with ⊕" (`product_integral_t`,
t ← t ⊕ tanh(r·dx/2)), which never leaves [−1, 1). Here exponentials are the straight lines.

For hypercomplex values the derivative splits into two, body ω = F⁻¹F′ and space Ω = F′F⁻¹
(`log_deriv(F, dx, side)`), and the integral is the ordered exponential (`ordered_exp(w, dx, F0,
side)`: F ← F·e^{ω dx} or e^{Ω dx}·F, midpoint rule, computed in lifted coordinates so it stays
bounded). Ring products and loops (holonomies) are discrete versions of it. Checked against a fine
RK4 solution of F′ = Fω and F′ = ΩF for a non-commuting quaternion ω (the two sides end 2.5 apart).

### Signed-basis truth vectors (`signed`)

A value with a product of its own that never leaves the box [−1, 1)^{2A}. Count the basis of a
Cayley–Dickson algebra with signs, +e₀ … +e_{A−1}, −e₀ … −e_{A−1}, and keep one truth value per
signed basis element ("how much evidence points this way"). The value it stands for is
z = Σ (n₊ₖ − n₋ₖ) eₖ (`sv_value`; `sv_of` goes back).

| operation | rule |
| --- | --- |
| product `sv_mul` | (x·y)_g = ⊞ over a·b = g of (x_a ⊕ y_b): AND along the multiplication table, OR to collect |
| sum `sv_add` | ⊞ per component |
| negation `sv_neg` | swap the + and − halves |
| conjugate `sv_conj` | swap ± of every element except e₀ |
| unit `sv_one` | 0 on +e₀, false elsewhere |

On n this uses only products and sums of non-negative numbers (the semiring algebra of the signed
basis loop), so nothing is clipped or renormalised. `sv_value(x·y)` equals the Cayley–Dickson product
of the values; the product is non-commutative, associative only up to quaternions, distributes over
the sum, and all-false absorbs. The total Σn is exactly multiplicative, so every vector splits into a
size and a direction — the distribution of its evidence over the signed basis (`sv_size`, `sv_split`).
Because the total is multiplicative there are no zero divisors inside the box: the sedenion pair
(e₁ + e₁₀)(e₄ − e₁₅) keeps four non-false components and cancels only when mapped back with
`sv_value`. Evidence for both +e and −e (neither direction refuted) is kept as it is.

The product rule itself generalizes. Any bilinear product on n, (x·y)_g = Σ C[a, b, g] n_a n_b, stays in
the box when C ≥ 0, and keeps the total exactly multiplicative when every (a, b) distributes its
weight over g (Σ_g C = 1); the number of components can be anything. When C is 0/1 and multiplying
by a fixed element from either side permutes the elements (a Latin square, i.e. a quasigroup),
vertices — one 0 and the rest −1, the basis elements — multiply to vertices and directions never
blur. Cayley–Dickson algebras are such tables (the signed loops of 8, 16, 32 elements); any group or
loop enters through `table_of(elements, mul)`. A non-vertex C is a stochastic product that mixes
directions. `sv_mul(x, y, table=...)` takes an integer table, a structure-constant tensor or a
learnable torch tensor; `table_laws` reports non-negativity, the distribution condition, Latin
square, commutativity, associativity and the unit.

Precision and cost. Because size and direction separate exactly under a distributing table, a chain
of products can stay in factored form (`sv_factor`, `sv_mul_f`, `sv_unfactor`): the size as the pair
(1 − t, 1 + t) multiplied with `pmul` at full relative precision, the direction as a distribution
that sums to 1, so no large n is formed and nothing rounds to the end. A general structure-constant
tensor has m³ entries; an integer table (a Latin square, any group or loop) needs m² and its product
is a gather-and-sum of m² terms. `sv_of(z)` splits signs with max(z, 0), which is not smooth at the
origin; `sv_of(z, beta)` uses softplus(βz)/β and softplus(−βz)/β instead — their difference is exactly
z, so `sv_value` returns z and the map is infinitely differentiable, at the price of a cancelled amount
log 2/β on both sides at the origin.

Negative coefficients. `table_signed(c)` turns real structure constants of any sign (matrices, Lie
algebras, any real algebra) into a non-negative table on twice as many components: a coefficient c of
(σe_a)(τe_b) goes as |c| to e_g on the side of sign στ·sign(c). No subtraction appears, and `sv_value`
returns the original product — cancellation happens only when mapping back. The price is the gain
s(a, b) = Σ_g |c|: unless every s is 1 (as for Cayley–Dickson algebras, groups and loops) the total is no
longer multiplicative and the size depends on the directions; `sv_mul_f` carries that factor and keeps
the direction a distribution. Two kinds of zero separate: a structural zero (s = 0, e.g. E₁₁E₂₂ in 2×2
matrices) is all-false inside the box too, while a cancelling zero (v × v in so(3), sedenion zero
divisors) keeps non-false components in the box. `table_laws` reports the gain range and structural zeros.

Logarithm and exponential. log n is two mirror-image branches joined at n = 1 (negative for t < 0,
positive for t ≥ 0, log(1/n) = −log n), so it is kept as a size and a direction: a signed vector on
±e₀ in factored form, the size |log n| = 2 atanh|t| as a pair and the direction as the sign
(`sv_log(t)`; the reciprocal swaps the two directions). `sv_log_tp` starts from the projective
three-region form and uses the distance to the end directly — log(2v − |u|) − log|u| at the ends,
log((v + u)/(v − u)) in the middle — so values far beyond what t can hold keep relative precision
(t stops at |log n| ≈ 37 in float64; from the projective form 10³⁰⁰ gives 690.78). Measured against
200-bit arithmetic the error stays within 1.8 eps in float64 and float32. `beta` splits the sign
with softplus as in `sv_of`, which makes log n infinitely differentiable at n = 1 (d log n/dt = 2
there) at the price of absolute rather than relative precision right next to n = 1. n = 0 takes
log 0 = 0, a reserved word (the series Σ(1/k)((n − 1)/n)^k gives 0 term by term under a/0 = 0), so
`sv_exp` of it returns n = 1. `sv_exp(f, pair=True)` goes back to the pair (2σ(−z), 2σ(z)), which
keeps the distance to the end even where t would round to 1. `sv_exp(f, form='tri')` returns the
three-region form instead (relative precision next to n = 1 and at both ends; the input's own rounding
grows by |z|, the condition number of exp), and `sv_log_tri` starts from it. `sv_sign_abs` gives the sign
and |n₊ − n₋| in the three-region form, and `sv_compare` orders two signed vectors by comparing sums
(n₁₊ + n₂₋ against n₂₊ + n₁₋), with no subtraction outside `tri_diff`; where the difference is within
64 eps of the sum it is decided again with exact fractions.

Boundedness. `sv_mul`, `sv_factor`, `sv_mul_f` (with the pair) and `sv_unfactor` never form n: every
value stays in [−1, 1] (the pair in [0, 2]); the unreached end 1 is reached only by rounding and nothing
turns into NaN after that (a component rounded to 1 takes the whole direction). Only
`sv_factor(x, log=True)` is unbounded, chosen when depth matters more.

Limits. The pair keeps relative precision only down to the float range (about 10^±308 in float64,
10^±38 in float32); beyond that `sv_factor(x, log=True)` keeps the size as log of the total, which
neither underflows nor overflows in deep chains but is no longer bounded. Laws of the original algebra
always hold for the values read back with `sv_value`, but not necessarily for the vectors inside the
box: they do when every (a, b) has a single target (Cayley–Dickson algebras — octonion alternativity
x(xy) = (xx)y holds in the box too — groups, loops, matrices with 0/1 constants), but an associative
algebra written in a mixed basis (2×2 matrices in a random basis) is not associative in the box, because
one value has many box vectors that differ in the cancelled amount.

### Three-region form (`tri`)

Keep the signed offset s = t − r from the nearest of the three points r ∈ {−1, 0, 1}, plus which point it is:

| region r | range of t | range of n | stored s = t − r |
| --- | --- | --- | --- |
| +1 | t ≥ ½ | n ≥ 3 | t − 1 ∈ [−½, 0) |
| 0 | \|t\| < ½ | ⅓ < n < 3 | t |
| −1 | t ≤ −½ | n ≤ ⅓ | t + 1 ∈ [0, ½] |

In every region t = r + s, the reciprocal is (s, r) → (−s, −r), and dt/ds = 1 (the gradient never flips at a boundary).

|s| never exceeds ½, so the fine resolution floats have near zero is used at all three points. t
alone keeps only absolute precision near the ends; the pair (1 − t, 1 + t) loses the reference
(1 ± t rounds to 1: t = 10⁻²⁰ comes back as 0); the three-region form keeps relative precision near
the start, the reference and the end (distance 10⁻³⁰⁰ in float64). The boundary ±½ is where 1 − t
becomes exact (Sterbenz), so crossing regions adds no rounding; in n it is 3 and ⅓. Compared with ±0.3 and
±0.7 against 1000-digit arithmetic, the operations are equally accurate (within 1.5 times the error
that rounding the inputs and the result already causes); only ±½ keeps both the exact round trip
t → three-region → t (±0.3 loses it) and the best precision of the distance to the nearest point (±0.7
holds values close to the end as t).

`tri_mul`, `tri_div`, `tri_add`, `tri_parallel`, `tri_pow` and `tri_recip` work on (s, r). The
reciprocal (−s, −r) is exact (and 0 stays 0); the parallel sum is its dual. Products, sums and powers use, for each number, the pair scaled so the larger part is 1,
so only products and sums of non-negative numbers appear; the result's region is read from that pair,
and a result in the middle is taken from the t formulas or, for opposite ends, from (B − A)/(A + B).
Conversions: `tri_of_t`, `t_of_tri`, `tri_of_n`, `n_of_tri`, `tri_of_logn`, `logn_of_tri`,
`tri_of_pair`, `pair_of_tri`, and `row.tri(x)` for every row.

`tri_diff(X, Y)` gives the sign of n₁ − n₂ and |n₁ − n₂| in the three-region form. Each component of
the pair is a linear form in (1, x) per region — start (2 − e, e), middle (1 − s, 1 + s), end (e, 2 − e) —
so D = b₁a₂ − b₂a₁ and A = a₁a₂ are expanded, x₁x₂ is split without error and the terms are summed
with compensation (the coefficient-table idea of a hardware implementation); a small e at the end is
scaled by a power of two first. Against exact fractions (30,000 pairs: small middle s, both near one end,
across a boundary, nearly equal) sign and region were always right and s stayed within 1.3 eps for
normal inputs and results. `tri_scale(T, e)` is n^e for any real e: the ends take the power of the pair
(a′^e, b′^e) (no detour through log, which would multiply the absolute error of log n by |e·log n|), and a
middle result is tanh(e·log n/2), also when an end input lands in the middle (e < 1); within 2.7 eps.

### Projective three-region form (`triproj`)

t = r + u/v keeps the offset of the three-region form as a ratio, so the operations need no division:
v is kept in [½, 1) by powers of two (an exponent shift, no rounding), each number gives its pair
(1 − t, 1 + t) up to the common factor 1/v as (|u|, 2v − |u|) at the ends and (v − u, v + u) in the
middle (no cancellation since |u| ≤ v/2), and the region of a result is decided by comparing B with
3A. `tp_mul`, `tp_add`, `tp_div`, `tp_parallel`, `tp_pow` (square-and-multiply) and `tp_recip`
((u, v, r) → (−u, v, −r)) use only products, sums, comparisons and exponent shifts; one division is
needed only to read a value out (`tri_of_tp`, `t_of_tp`). v is only scaled down when it grows past
2¹⁶ (shifting a subnormal u to the right would round it), and where a result cancels (products of
opposite ends, i.e. ratios of the same end, and ⊕ in the middle) the difference is taken inside the
formula, B − A = 2(v_end·e_start − v_start·e_end), with products split error-free (Dekker; products
and sums only). Sums whose result lands near the reference are handled the same way: the numerator
1 + t₁ + t₂ − 3t₁t₂ (also in `ops.boxplus` and the three-region sum) and, for a start-side plus a
middle value, s₁ + 4s₂ − 3s₁s₂ are summed with error-free products and compensated addition (Sum3-like: the additions that
collect the rounding errors are themselves error-free, so a strong cancellation — terms near 10⁹, result
near 0.07 — keeps full precision; additions and subtractions only). At the limit of the float format, a number whose pair has a
subnormal part is scaled up by a power of two before its products (so the smallest subnormals at both
ends multiply correctly), scaling down stops before a part would become subnormal unless v exceeds half
the exponent range, and the split constant and the limits follow the dtype (float16 included).
Before each product the two operands' scales are set together (every product is an X part times a
Y part, so only the sum of the two scales matters): raised until small parts no longer underflow, kept
below v₁v₂ ≤ 2^(maxexp − 3) (pairs satisfy a + b = 2v and |u| ≤ v/2, so every product
and sum stays within 6.75 v₁v₂). The same value written with different scales then gives the same result,
and distances far below the float range (u normal, v large) are kept. Guaranteed range: the error stays at a few eps when u is
normal and v₁v₂ ≤ 2^(maxexp − 3). At the very edge — u at the smallest subnormals (one or a few
significant bits) with v near the top of the range — a result can still lose those bits even though it is
representable, because the operands must be scaled down to keep v₁v₂ in range; like IEEE subnormals,
this band already carries little relative precision. Measured against 1000-digit arithmetic the error stays below the error that rounding
the inputs and the result already causes, in every pair of regions, in float32 and float64.

The operations are organised by the pair of input ranges, the four quarters of t: start [−1, −½],
negative middle (−½, 0), positive middle [0, ½) and end [½, 1) (the region r and the sign of u).
For each pair a 4 × 4 table (`_MUL_MID`, `_ADD_MID`) picks the formula for a middle result (opposite
ends for the product, start plus middle for the sum), and another (`_MUL_OUT`, `_ADD_OUT`) lists the
regions (start, middle, end) the result can fall in: of the 64 combinations of the four operations
and the input pair, 36 have one possible region, 24 have two neighbouring ones, and only the products of
opposite ends (equivalently, ratios of the same end) can land in any of the three. The region of the result is always the mathematically correct one: comparing the
rounded A and B is right whenever their difference exceeds the rounding bound; only within a few units
of a boundary can the roundings point the same way (A rounded up and 3B rounded down) and cancel the gap.
There, and only there, the table settles single-candidate cases, and otherwise the decision B − 3A
(A − 3B) is written as integer coefficients on the four products v₁v₂, v₁u₂, u₁v₂, u₁u₂ (as in a hardware
implementation), each product is split without error (Dekker), the coefficients are applied as powers of
two, and the sixteen terms are summed exactly (Shewchuk's grow-expansion) to read the sign. The speed is
unchanged; the values move by at most one or two units at such boundaries (the same point written in
the neighbouring region's form, or |u| held at v/2).

### Real numbers (`real`)

A real number is half-open ranges glued end to start, [−∞, −1), [−1, 0), [0, 1), [1, ∞) = [−∞, ∞): each piece is
a copy of [0, 1) (start reached, end not), so no value has two forms; −∞ is reached, +∞ is not, and the open end of
[−1, 0) (0 approached from below) is held as −ε. Negation reverses the order and so the openness: it moves to the
mirrored type (−∞, −1], (−1, 0], (0, 1], (1, ∞] (+∞ reached, +ε), and twice gives back the value. The reciprocal
swaps the insides of the pieces within the type: 0 → 0 (pseudo-inverse), ±1 → ±1, −∞ ↔ −ε. All operations run on
one common form |x| = N/D, and where an end goes follows from the formula (∞ + finite = ∞, finite − (−∞) = +∞,
−∞ + ∞, ∞·0 and ∞·ε undetermined; ε is absorbed by finite values, ε − ε = 0; undetermined is not 0 — it is
"somewhere in the range, unknown where" — so dividing by it, or dividing it by 0, stays undetermined). A value is a sign s (0 for zero), a
swap flag k and a non-negative pair (p : q), p ≤ q: inside |x| = p/q, outside the two are swapped and |x| = q/p. The ratio always lies in [0, 1], and q is brought to [½, 1) by a power
of two (no rounding), so x itself is held at relative precision everywhere: near 0 by p, near ±∞ by the
swapped p. The pair is kept with its geometric mean near 1 (p ≤ 1 ≤ q, by shifting exponents), which survives the swap, so no intermediate product of a representable result underflows
or overflows (bringing q to [½, 1) instead made D₁D₂ underflow in sums of large values — x − x of a large x
gave NaN — and pushed p to subnormal numbers near the bottom of the range; found by an outside
independent measurement). There is one rule for every operation: read |x| = N/D (inside (p, q), outside (q, p)), form the
output (N, D) with products and sums — product (N₁N₂, D₁D₂), quotient (N₁D₂, D₁N₂), sum of equal signs
(N₁D₂ + N₂D₁, D₁D₂), of opposite signs (|N₁D₂ − N₂D₁|, D₁D₂) with the difference taken by error-free
products — and store (smaller : larger) with the flag. Both sides use the same formula, so misjudging
the boundary |x| ≈ 1 changes neither the value nor its precision; no exact decision is needed. Negation
flips s, the reciprocal flips k (0 stays 0, |x| = 1 stays outside), dividing by 0 gives 0, 0 is one point,
and ∞ is never reached. Against exact fractions a single sum, difference or product is within 0.5 eps
(including near cancellation), a chain of six operations without cancellation within 1.4 eps, the
comparison never errs — also with inputs over 90 % of the exponent range of float16, float32 and
float64, where sum, difference, product and quotient stay within 0.5 eps for results in the normal
range — and it runs about ten times faster than holding |x| in the projective three-region
form (which also kept x − 1 at relative precision — the property of quantities whose reference is 1,
left to `triproj`). The ratio reaches about the square of the float range (`re_value` reads out within it). `tp_diff` takes differences in that
three-region form: the components of a pair are linear in (v, w) per region (w = u in the middle, |u| at
the ends), so D = b₁a₂ − b₂a₁ and A = a₁a₂ are integer combinations of four products, split without
error and summed with compensation (1.35 eps).

### Typed values (`typed`)

Values can carry their type — lower end, reference, upper end and which are open (§7) — and an
operation is defined only for the pairs of types it belongs to; anything else is a `TypeError`.
`Size` [0, ∞) holds the projective three-region form, `Real` [−∞, ∞) (glued pieces) the swap form, `Difference`
(−∞, ∞) (both ends open, 0 reached: two copies of [0, ∞) sharing 0, held as the two sizes n₊, n₋ and subtracted
only when read; negation swaps them and stays in the type) the pair of sizes, `Circle` the quadrant
form and `Sign` [−1, 0) ∪ (0, 1] the exponent or weight λ. The truth-value types `Refutable` [false, true) and
`Verifiable` [true, false) (§7 of the document) also read on one signed line with false = −1 and true = +1: `signed()`
gives [−1, 0) for the refutable type and (0, 1] for the verifiable type (negation flips the sign; `as_sign` and
`truth_of_sign` convert to and from `Sign`), and `Statistic` [0, 1) is a probability as it is (no change of
coordinate): 0 is "never happens", reached only from a refutation (`excluding`; a softmax or sigmoid stays inside), and 1,
"always happens", is never reached. It has no AND or OR, and only orders choices within the range the truth-value types decide. +, −, ×, ÷ work within `Size`, +, −, × within `Difference` (no ratio: dividing by 0 leaves the type), +, −, ×, ÷ within `Real`,
× and ÷ within `Circle` (rotation) and × within `Sign`; the only silent conversions are the exact embeddings
`Size` → `Difference` → `Real`, and the difference of two `Size` values is a `Difference`. Everything that changes the type is
an explicit function: `difference_to_real`, `real_to_difference` (±∞ refused), `log` (Size → Real), `exp` (Real → Size, never reaching 0), `real_abs`,
`size_to_real`, `power` (Size ** Sign), `to_circle` (radians → Circle: the reduction modulo π/2 lives
here) and `arg`. A circle plus a real number is refused. Cosine and sine are not given out alone: they
are the two coordinates of one direction, and either one by itself loses the sign that tells θ from −θ
and buries the angle near ±1 (1 − cos cancels, acos of a rounded cosine magnifies the error). Directions
are computed as circles; plain floats are a one-way exit for display — `to_float` for any type and
`to_float_xy` for a circle, which gives cos and sin together. Returning to computation goes through the
entrances (`Size.of`, `Real.of`, `to_circle`, …). In hardware the type would be a few tag bits, and a
mismatched pair would give the “unknown” word instead of an error.

### Sheets and glued types (`sheets`)

A range written as one-signed **sheets** from 0 to an open end, and a type as two sheets glued at 0.

```python
from range_maps import sheets as S
from fractions import Fraction as F

t = S.Truth()                       # confirmation [0, 1) glued with refutation [0, −1); step Δ/(1+Δ)
t.split(F(3))                       # (3/4, 0): the confirmation side; the other side is 0
t.split(F(-1))                      # (0, −1/2)
t.amount(t.value(F(-7, 2)))         # −7/2: the step function has its inverse

g = S.Glued(1, S.Tanh())            # the same two sheets with another step function
S.step_of('exp'); S.Power(2)        # Recip, Tanh, Exp, Atan, Root, Power(k): fwd and inv

a = S.Angle()                       # [0, π) glued with [0, −π); the amount is tan(θ/2)
a.xy(F(1, 2))                       # (3/5, 4/5): + − × ÷ only, exactly on the circle
a.turn(F(1, 2), F(1, 3))            # 1: the two turns add up to a quarter turn
S.pi_walk(200)                      # (lower, upper) around π as Fractions, + − × ÷ only
```

- A `Step` maps an amount Δ ∈ [0, ∞) to a progress p ∈ [0, 1): 0 is reached, 1 is not. `Sheet(end, step)`
  is [0, end); `Glued(end, step)` is [0, end) and [0, −end) with the same step. `halves(z)` gives the two
  sides of a signed amount as progress, one of them always 0 — an activation function with its inverse.
- `Truth` has both ends open. The types `Refutable` [−1, 0) and `Verifiable` (0, 1] of `typed`, whose end
  is reached, are other types and are unchanged.
- `Angle`: the half turn (−1, 0) has no amount — π is the open end, reached from neither sheet.
  `between(z1, z2)` is the turn from z2 to z1; for |z1|, |z2| < 1 it stays inside (−π, π). The angle θ
  itself (`value`) uses atan and is for display. `circle` (quadrant + pair, with its precision
  guarantees) is unchanged and remains the module for computing with directions.
- Arithmetic directly on the `Recip` sheet [0, 1), without going back to the amounts: with
  a = x/(1+x), b = y/(1+y), `p_add(a, b)` = (a + b − 2ab)/(1 − ab) is x + y, `p_mul(a, b)` =
  ab/(1 − a − b + 2ab) is x × y, `p_recip(a)` = 1 − a is 1/x and `p_div` is x/y (dividing by 0 gives 0,
  the convention of `ops`). These are ⊞, ⊕, `recip` and `ominus` of `ops` rewritten by a = (1 + t)/2;
  exact on `Fraction`s. In floats the values crowd near the end (x beyond about 1e16 in float64 cannot
  be told apart), so "the amount can be recovered" holds for exact arithmetic.
- `Count` is one sheet with its start written, [1, ∞) with next = now + 1; `stepmap` maps the k-th value
  of one list to the k-th value of another (its inverse: exchange the two).
- `Recip`, `Angle.xy` / `turn`, `Count` and `stepmap` use + − × ÷ only and are exact on `Fraction`s.
  In floats an end can be reached by rounding (tanh and exp near Δ ≈ 20–40; Recip and Atan not before
  Δ ≈ 1e16).
- Near prior work: softsign x/(1+|x|); the tangent half-angle parametrisation of the circle; activations
  that keep positive and negative parts apart (CReLU); the Madhava–Leibniz series for π.

### Directions on the circle (`circle`)

A direction θ = qπ/2 + α is kept as the quadrant q ∈ {0, 1, 2, 3} and a non-negative pair (cos α : sin α), α ∈ [0, π/2): each quadrant
is a half-open copy (it reaches its starting axis, not the next one), the four tile the circle, and the pair keeps the distance to
whichever axis is near at relative precision — the circle's version of the three-region form (two signs give 2² = 4 copies; see
`docs/types_and_operations.md` §0, §5). `qd_mul` rotates: quadrant numbers add mod 4 and the pairs multiply as complex numbers; a real
part ≤ 0 carries into the next quadrant. The real part is formed with error-free products, so right next to an axis (down to 10⁻³⁰⁰)
the carry is decided exactly and the small component stays within 0.5 eps. The carry candidates depend only on whether each α is below
π/4 — the same shape as the region candidates of the three-region product; the circle's rotation (v′ = v₁v₂ − u₁u₂) and ⊕
(v′ = v₁v₂ + u₁u₂) are the same four products with one sign changed. `qd_of_angle`, `qd_of_xy`, `qd_angle`, `qd_xy`, `qd_inv` and
`qd_t` (the t inside a quadrant, tan(α − π/4)) convert; `qd_cexp` and `qd_clog` split the complex exp and log into the size (a pair,
§4 of the document) and the direction. The direction of 0 is (0, (1 : 0)) (arg 0 = 0).

`qd_of_angle` reduces modulo π/2 with Cody–Waite (π/2 in three parts, the remainder as a sum of two
numbers) and, for |θ| ≥ 2¹⁹·π/2, with Payne–Hanek (2/π as a 1,400-bit integer, exact in Python integers);
the sign of the remainder r picks the side, and the distance to the nearer axis is formed from r itself.
Against 3,000-bit arithmetic it stays within 1.06 eps, including the double closest to a multiple of π/2
(6381956970095103·2⁷⁹⁷). In torch the value comes from this reduction and the gradient passes through θ.
`qd_cexp` gives the size in the three-region form.

### Special functions (`special`)

Library functions lose relative precision in parts of their range: log Γ near its roots x = 1, 2
(2,449 eps at x = 2.00075), and Γ formed as e^(log Γ) multiplies the absolute error of log Γ by log Γ.
The output here is the three-region form, and each region gets the formula that holds its own
deviation directly. `lgamma` uses the series of A&S 6.1.33 on [0.5, 3.5) (4.75 eps everywhere);
`tri_gamma` takes tanh(log Γ/2) in the middle and 1/Γ directly at the end (n·e^(−log Γ(1+n)) below 1,
Γ itself up to 171; 3.4 eps); Γ(0) = 0 by the pseudo-inverse, which agrees with Γ(0) = Γ(1)/0 under
a/0 = 0. `tri_rgamma` is its exact reciprocal, `sv_lgamma` the real-type log Γ. `tri_erf` takes erf(x) in
the middle (|x| < 0.4769) and erfc(|x|) — the distance to the end — at both ends, so erf(10), which rounds
to 1 in float, keeps 2.1·10⁻⁴⁵ (0.49 eps); both ends stay unreached.

## 5. Complex, split-complex and quadratic algebras (`polar`, `quad`)

- `PolarMap(row, chart)` maps z = r·e^{iθ} to chart(row(r))·e^{iθ}: the magnitude is mapped, the
  phase kept (0 has phase 0). With `ProbabilityChart` the plane goes into the unit disk, with
  `Napier` into the annulus 1 < |w| < e. `mul` multiplies in the mapped space.
- `SplitPolarMap` (j² = +1): light-cone coordinates u = a ± b make multiplication componentwise;
  z = ρ·e^{jφ} splits into a sector, ρ and the rapidity φ, which lies on a line and maps to an
  interval (default `Tanh`: v = tanh φ, ends = light speed). The light cone (zero divisors) goes
  to the ends with `outside` = 1. `Tanh`'s ⊕ is relativistic velocity addition.
- `QuadPolarMap(M, gammas)`: for x = a + v in a Cayley–Dickson algebra, v² = −q(v) is real; the
  sign of q sorts the imaginary direction into elliptic (rotation, like ℂ), hyperbolic (boost,
  like split-complex) and parabolic (null, like dual numbers). Ordinary forms are elliptic only;
  split forms of dimension ≥ 4 mix elliptic and hyperbolic directions.

## 6. Relators (`relators`)

- `selfnorm_relation(li, lj, e1, e2, lr)` = a(ℓ_i − ℓ_j) + ℓ_r with a = (e1 − e2)/2: every node's
  relation to itself is the same (identity relator → n = 1, t = 0); the offset ℓ_r survives.
- `translate(y, a, chart)` (n ↦ e^a·n; on `Tanh` it is t ⊕ tanh(a/2)) keeps the ends and moves the
  reference; `scale_chart(y, e, chart)` (n ↦ n^e) keeps the reference, and e < 0 turns towards the
  reciprocal; the start n = 0 stays exactly at the start for every e ≠ 0 (the pseudo-inverse convention of
  `recip`), and e = 0 gives 0⁰ = 1. `pscale` does the same on the pair, keeping values beyond what t can hold.
- `exceed(y, lo, hi)`: how far a value left its interval — a sign that a relator is wrong.

## 7. Types: lower end, reference, upper end, and which are open

A type is fixed by three points — lower end, reference, upper end — and by whether each is reached
(closed) or open (never reached); on the circle the two ends are the same point. How many copies of
a half-open interval a type uses, and how they are joined, follows from this table
(`docs/types_and_operations.md` §0 has the full version).

| type | lower | reference | upper | open |
| --- | --- | --- | --- | --- |
| non-negative quantity n | 0 (reached) | 1 | ∞ | upper |
| t | −1 (reached) | 0 | 1 | upper |
| probability p | 0 (reached) | ½ | 1 | upper |
| one quadrant of `circle` (α) | 0 (reached) | π/4 | π/2 | upper |
| real number, log n | −∞ | 0 (reached) | +∞ | lower and upper |
| sign-type λ (exponents, weights) | −1 (reached) | 0 | 1 (reached) | reference |
| circle (direction, angle) | 0 = 2π (one point) | the base directions 1, i, −1, −i | | none (a loop) |

Where the open points sit gives four kinds:

| open | types | copies and joins (a consequence) |
| --- | --- | --- |
| the upper end only | n, t, p, one quadrant | one half-open interval — the basic form |
| both ends (the reference reached) | real numbers, log n | two copies glued at the reached reference |
| the reference only (both ends reached) | sign-type λ | two copies facing each other at the open reference |
| none (the ends are one point) | circle | four quadrants, each end being the next one's reached start |

Each attribute decides something. A reached point can be produced by an operation, so it needs a
convention (a/0 = 0 when dividing by the reached 0, log 0 = 0). An open point never appears as an
input, so it needs none: 0 × ∞ = 0 follows from the formulas, because ∞ is never a value; a convention
is needed only where rounding really lands there. The reference is the identity and the anchor of
precision: the points near which a deviation is kept at relative precision (the three points of
`tri`, the middle π/4 of a quadrant).

The basic form, written s ∈ (0, 1] (1 reached, 0 open), is already in the library: it is half of the
pair's a = 2/(n + 1), and the pair itself is the projective form (a : b) with s = a/(a + b),
n = b/a, t = (b − a)/(a + b). The types are parts of the projective line: t and the sign-type λ =
(d₊ − d₋)/(d₊ + d₋) are the same reading of a pair and differ only in which point is open (the upper end
(1 : 0) for t, the reference (1 : 1) for λ). Each combination of signs takes one non-negative pair,
so a type with k signs uses 2^k: 1 for n, 2 for real numbers and λ, 4 quadrants for the circle,
2^A faces for the direction of an A-component hypercomplex number. Operations are bilinear in pairs:
the circle's rotation (v′ = v₁v₂ − u₁u₂) and the three-region ⊕ (v′ = v₁v₂ + u₁u₂) are the same four
products with one sign changed.

There are two different signs. The sign of a value (+1, −1) belongs to the real type, the two sides of
its reached reference; on the circle it is the base directions 1 and −1, and its product is the
rotation, which closes. The sign-type λ is a type of its own, with an open reference: its product is
the ordinary product of the basic form (it drifts towards the open 0), and it reads as the half circle
λ = sin θ (±π/2 are ±), which rotations do not close (i · i = −1). So values need no separate sign
type; λ remains the type of weighted exponents. log n (`sv_log`) is real-type: two mirror-image
branches joined at n = 1, the reciprocal swapping them. The exponent λ of n^λ (`scale_chart`,
`pscale`) is sign-type: λ = 1 (the identity) and λ = −1 (the reciprocal) are reached and are each
other's negation, λ·μ stays in the set (powers of powers), |λ| ≤ 1 never widens |log n|, and λ → 0
(after dividing by λ) is log — the limit that no finite root reaches. Sums of exponents, as when powers
of the same n are multiplied, do leave the set.

## Run

```bash
python tests/test_range_maps.py   # 64 checks (incl. sheets and glued types, arithmetic on a sheet, the difference type, glued real pieces, the gradient at the seam, the folded reading, float32 range, projective form, ∞ × 0, zero kinds, open end, region formulas, signed vectors)
python examples/ex1_rows.py       # rows: where median, seen ends and beyond-range values land on t
python examples/ex2_charts.py     # one n through every chart; closed compositions; convert
python examples/ex3_ops.py        # ⊕, ⊞, powers and the three points on t; float32: t vs the pair (a, b)
python examples/ex4_polar.py      # complex plane into the disk / annulus
python examples/ex5_lift.py       # lift; products/sums in lifted coordinates; cross term; a sedenion zero divisor
```

Version 1.0.0 is the first public release. 0.8.0 reorganized the package around this flow (old
modules `faces`, `targets`, `direction` and the f/g row methods were removed; `Positive` became
`NonNegative`, where 0 is the reached start, not the reference); 1.0.0 added the projective form,
division, exp/log/powers in lifted coordinates and the calculus module. 1.0.1 fixes values whose height
had rounded to a pole being taken for the exact pole (`lift_inv`, `lift_outside`) and an intermediate
underflow in `proj.add`. 1.1.0 adds the parallel sum, the truth-value reading of the operations and
signed-basis truth vectors (`signed`): a product inside the box for Cayley–Dickson algebras, any
group or loop (`table_of`), learnable structure constants and real algebras with negative
coefficients (`table_signed`); a factored product that keeps size and direction apart; laws of a
table (`table_laws`); and a smooth sign split (`sv_of(z, beta)`).
1.2.0 adds the three-region form (`tri`: the signed offset from the nearest of the start, the
reference and the end, relative precision near all three) and its projective version (`triproj`:
t = r + u/v, every operation without division), and a series of precision fixes: powers as
tanh(k·atanh t) everywhere, pair sums and powers scaled before products, cancellations taken inside
the formulas (ratios of the same end, sums landing near the reference) with error-free products and
Sum3-like compensated addition, subnormals and float16 handled, and the two operands' scales set
together.
1.3.0 adds real numbers as a sign, a swap flag and a non-negative pair (`real`: |x| = p/q inside the
unit interval and q/p outside, so values near 0 and near ±∞ keep relative precision), directions on
the circle as a quadrant number and a pair (`circle`: rotations, and complex exp/log split into size
and direction), special functions written per region (`special`: erf, log Γ, Γ, 1/Γ), operations that
keep precision per region (`tri_diff`, `tri_scale`, `sv_sign_abs`, `sv_compare`, `sv_log`, `sv_exp`,
angle reduction), and typed values (`typed`: `Size`, `Real`, `Circle`, `Sign`, and the truth-value
types `Refutable` [false, true) and `Verifiable` [true, false) with `implies`; operations on pairs of
types that are not defined raise a type error). `docs/types_and_operations.md` describes the types
(lower end, reference, upper end and which of them is open) and the operations on them, including
the logic section (§7). Output values beyond the float range read as ±∞ and underflow as ±0; the last
value before the never-reached end reads as ∞. Fixes: gradients through `torch.ldexp` (zero in torch
2.11) and through clamping at a boundary, NaN in sums of large reals, an overflow when renormalising
the smallest subnormals on the circle.
1.4.0 adds signed readings of the truth-value types (`signed`, `as_sign`, `truth_of_sign`: refutable
values on [−1, 0), verifiable values on (0, 1], negation flips the sign) and the statistic type
`Statistic` on (−1, 1) (both ends open, no AND/OR; it only ranks choices inside the range the
truth-value types leave), docs §7.7.
1.5.0 makes the real type half-open ranges glued end to start, [−∞, −1), [−1, 0), [0, 1), [1, ∞) (no value
has two forms: −1 now belongs to [−1, 0); −∞ is reached and the open end of [−1, 0) is held as −ε; 0 is the
single point with sign 0); negation moves a value to the mirrored type ((−∞, −1], …, (1, ∞], +∞ reached) and
twice gives it back; the reciprocal swaps the insides of the pieces (0 → 0, ±1 → ±1, −∞ ↔ −ε); ends follow
from the common form N/D (∞ + finite = ∞, finite − (−∞) = +∞, −∞ + ∞ and ∞·0 undetermined, ε − ε = 0,
dividing by ε gives ∞). The gradient at the seam 0 now follows the piece 0 belongs to (it was 0, e.g. for
x(x + 1) at x = −1 and 0). `Statistic` is now the probability itself on [0, 1): 0, "never happens", is
reached only from a refutation (`excluding`), and 1 is never reached (`of_prob` is removed). `re_folded`
reads a real as its size folded at 1.

To cite, see [CITATION.cff](CITATION.cff): DOI [10.5281/zenodo.24855182](https://doi.org/10.5281/zenodo.24855182) for all versions (always the latest), [10.5281/zenodo.24943141](https://doi.org/10.5281/zenodo.24943141) for 1.5.0, [10.5281/zenodo.24940449](https://doi.org/10.5281/zenodo.24940449) for 1.4.0, [10.5281/zenodo.24899708](https://doi.org/10.5281/zenodo.24899708) for 1.3.0, [10.5281/zenodo.24863383](https://doi.org/10.5281/zenodo.24863383) for 1.2.0, [10.5281/zenodo.24858738](https://doi.org/10.5281/zenodo.24858738) for 1.1.0, [10.5281/zenodo.24855183](https://doi.org/10.5281/zenodo.24855183) for 1.0.0.

---

## これは何か（JP）

量を「始まり（届く）・基準・終わり（届かない）」の三つの点を持つ一つの物差しに載せ、[−1, 1) で読む道具です。

```
n ∈ [0, ∞)   0 = 始まり（届く）   1 = 基準   ∞ = 終わり（届かない）
t = (n − 1)/(n + 1) ∈ [−1, 1)        −1             0          → 1
```

三つの点は外から課したものではありません。[0, ∞) は足し算と掛け算で閉じていて、0（足し算の単位元・掛けると吸い込む）、
1（掛け算の単位元）、∞（有限回の + と × では作れない）は、この代数がもともと持つ点です。n の掛け算と足し算は、t の上でも
有理式のまま閉じ、有界で、何回でも微分でき、クリップは要りません。基準合わせは入口（行）でだけ行い、その先では動かしません。

1. **行**（量 → n）: 実数 `RealLine`・[0, ∞) の量 `NonNegative`（0 が始まり）・確率 `Probability`（t = 2p − 1）・区間 `Interval`・
   累積分布 `EmpiricalCDF`（t = 2F − 1）・裾に一般化パレートを当てて端を推定する `TailCDF`。どの行も逆写像と `outside`（値域の外への外れ）を持つ。
   `suggest` は分布の形から行を選ぶ目安（決まりではない）。
2. **座標**（n → 読む区間）: 既定は `Tanh` の t。ほかに確率・半角・ケーリー（単位円）・arctan・ネイピア (1, e)。どれも x = log n の別の座標で、
   `convert` で相互に写せる（基準 → 基準・端 → 端・合成を保つ同型）。座標の中で n の掛け算が閉じるのは tanh・確率・半角・ケーリー。
3. **t の上の演算** `ops`: 掛け算 ⊕ = (t₁ + t₂)/(1 + t₁t₂)、足し算 ⊞ = (1 + t₁ + t₂ − 3t₁t₂)/(3 − t₁ − t₂ − t₁t₂)、べき（正の整数）、
   定数倍・定数足し。割り算 ⊖ = (t₁ − t₂)/(1 − t₁t₂) と逆数 −t は、0（t = −1）で割ると 0 と約束する（擬似逆 a/0 = 0、全域算術と同じ）。
   これで ⊕・⊞・⊖・逆数が全部 [−1, 1) の中で閉じる（届かない終わり 1 をどこからも作らない; 連続でないのは −1 で割る一点だけ）。
   多元数の「割り算」は三つを分ける: `cd_inv`（共役による逆元 z̄/|z|², 0 は 0; z 自身の逆元）、a·b⁺（x b = a を解くのは交代的な八元数まで;
   セデニオンでは ab = 0 なら (ab)b⁺ = 0 ≠ a）、`cd_solve`（x b = a・b x = a を掛け算の行列のムーア＝ペンローズ擬似逆で: 零因子でも最小ノルムの最小二乗解）。
   印 `CONVENTION_ZERO`（約束の 0）: 有限値 ÷ 本当の 0、0 ÷ 0 を 0 にしたことを、計算の結果として本当に 0 になったもの（0 ÷ 非零・零因子・打ち消し）と区別し、後へ引き継ぐ。
   有限精度: t は ±1 の近くで丸まる（float32 で n ≳ 10⁷）。ただし終わり 1 には丸めでも届かせない: どの演算・座標・行も「1 より小さい最大の数」で止め、⊞ は 1 − t から計算して 1 の近くで桁落ちせず、対の a = 1 − t は 0 にしない（最小の正の数で止める）。打ち消しが起きる所は、同じ意味の別の式で計算する（⊞ は両方正なら 1 − t から・べきは全域で tanh(k·atanh t)（大きな k でもあふれない）・並列は −(−t₁ ⊞ −t₂)）。60 桁の計算と比べて、どの演算も真ん中・上の端・下の端・その組で、入力の丸めだけで避けられない誤差のおよそ 2 倍以内。対は端の形でもある（a = 1 − t と b = 1 + t の小さいほうが値を相対精度で持ち、どちらの端に近いかも分かる）ので、精度の上限は t の 1 − 2⁻⁵³ から対の約 1 − 10⁻³⁰⁸（float64）に広がる。どの行も t を通さず量から直接対を出す（`row.pair(x)`）。並列の和の対の版 `pparallel`。対は共通の数で割っても値が変わらないので、`padd`・`pparallel`・`ppow` は大きいほうの成分で割ってから積を作る（結果が表せるのに途中の積がアンダーフロー・オーバーフローすることがない）。Lift の高さも同じで、精度の上限で止まり北極（∞）には届かない（横の成分が大きさを持つので float32 でも 10³⁰ を読み戻す）。補助座標の対 (a, b) = (1 − t, 1 + t)（n = b/a）で持つと、大きな n は小さな a、小さな n は
   小さな b として相対精度のまま持て、積 `pmul`・和 `padd`・べき `ppow` は正の数の掛け算と足し算だけ（引き算なし）。float32 で 10 を 40 回掛けても
   10⁴⁰ を正しく読み戻す（t だけなら 10¹⁰ で 1 の一つ手前に止まる）。残るのは演算ごとの相対誤差・表せる範囲の外での端の一つ手前へのつぶれ・問題自体の打ち消し・∞ × 0。
   ∞ × 0（丸めで両端に落ちた後だけ起きる）は 0（始まり）と約束する（測度論の 0·∞ = 0、a/0 = 0 と同じ流儀: 届く点が届かない点を吸い込む; 左右どちらでも）。
   射影座標の指数つきでは遠さが E に残るので、約束に頼らず計算で出る（float32 で 10⁶⁰⁰ × 10⁻⁶⁰⁰ = 1）。
   0 の出方は限られる（0 の入力・0 との積・ちょうどの打ち消し・零因子 = 本当の 0、丸めで落ちた = 本当は有限）、∞ は丸めでしか出ない。
   指数なしでも `proj.mul_k`・`add_k` は丸めた値を 1 点でなく範囲として持つ（向きを残して境界に置き、印: 丸めで 0 = 0 より大きく境界以下・丸めで ∞ = 境界以上）。
   範囲の計算で決まる: 本当の 0 × 丸めの ∞ はちょうど 0（左右どちらでも）、丸めの ∞ + 丸めの ∞ は向きが 90° 以内なら ∞。
   不明は二種類: ε〜∞（0 ではないが大きさ不明 = 丸めの 0 × 丸めの ∞・ほぼ逆向きの ∞ + ∞）と 0〜∞（0 かもしれず向きも不明 = ちょうど逆向きの ∞ + ∞）。
   代表値は基準 = 大きさ 1（t ∈ [−1, 1] の真ん中）、向きは分かればその向き。ε にしないのは、∞ に丸まった二つの差は普通は大きいから。
   rng を渡すと不明を乱数で引く（大きさの t を一様に・分かる向きは保ち・不明な向きは球の上で一様に）= 確率的丸めと同じ考え方:
   学習中は揺らぎ、評価では代表値（乱数の平均 t = 0）。乱数で埋めた値に入力からの勾配は流れない。「1/n で符号が反転」「掛け算が ⊕ に閉じる」を満たすのは
   (n^k − 1)/(n^k + 1) で、n = 0 でも滑らかなのは k が正の整数のとき（いちばん素直なのが k = 1）。足りないのは引き算だけ。
4. **多元数** `hyper`: ケイリー＝ディクソンの積 `cd_prod`（段ごとの符号 γ, total-arith-cuda と同じ規約・依存なし）。
   `lift(z) = (2z/(1 + |z|²), (|z|² − 1)/(|z|² + 1))` は A+1 次元の単位球へ。高さ h は n = |z|² の t（|z| ではなく |z|²: |z| は原点で微分できない）、
   横 a は向きで、向きの決まらない両極で自然に 0。有界・情報を失わない・全域で何回でも微分できる。
   Lift の座標のまま: 積 `lift_mul` は実数・複素数・四元数・八元数（|z₁z₂| = |z₁||z₂|, フルヴィッツ）なら (a₁a₂, h₁ + h₂)/(1 + h₁h₂)
   （高さは ⊕、横は積を割るだけ）、セデニオンと分解型は一般形 (2Dp, |p|² − D²)/(|p|² + D²)（非可換・非結合・零因子を保ち、零因子の積は始まりへ）。
   和 `lift_add` は向きの交差項 d = ⟨a₁, a₂⟩ が入る: 大きさ 1 の二つで h = 0.6（同じ向き）・1/3（直交, このとき ops.boxplus）・0（120°）・−1（逆向き, 打ち消して始まりへ）。
   共役・符号反転・逆元（逆元は始まりと終わりを入れ替える）。大きさの部分は順番にも括り方にもよらず、向きの部分が両方を持つ。
   「掛けてから定数を足す」層は全部 球の上で計算でき、どの途中の値も有界（クリップなし）。ただし計算する関数は「代数で計算して最後に lift」と同じで、
   変わるのは途中が有界になることで、表せる関数ではない。値が有界でも勾配が有界とは限らない（定義された所では滑らかだが、極の近く・打ち消し・0 に近い値での割り算で大きくなる）。
   有限精度: 北極の近くで h は 1 に丸まるが、横 a が大きさを持ち、1 − h = |a|²/(1 + h) で引き算なしに出せる。lift・unlift は |z|² を作らないので
   float32 で 10⁻³⁰〜10³⁸ を往復し、普通の型の積を重ねてもそこまで大きさを保つ。和と一般形の積は同じ関数を射影座標 z = w/s で計算し、
   場所で書き方を変える（南側 (a, 1 − h)・北側 (向き·(1 + h), |a|)）。小さな数を 2 乗しないので float32 の 10⁻³⁰〜10³⁷ で丸め誤差（1e-7）のまま。
   exp・log・べき（Lift の座標で、あふれない）: `lift_exp` = (sech a · (cos|v|, v̂ sin|v|), tanh a)（実部 → 高さ、虚部 → 回転; 高さは開いた (−1, 1)）、
   `lift_log`（log|z| = atanh h、角度 θ ∈ [0, π]、log(0) = 0 の約束）、`lift_pow(L, p)`（高さはラピディティを p 倍、向きは角度を p 倍; p > 0 は 0・1・∞ を動かさず、
   p < 0 は端を入れ替え 0 の側は擬似逆で 0、0⁰ = 1; 整数でない p の負の実軸は枝の切れ目で e₁ の向きと約束）。どの代数でも成り立つ（純虚の v² = −|v|²、べき結合性）。
   比べのため: `polar_tanh` は掛ける数が [−1, 1) だが出力は有界でない、`polar_g` は有界だが原点で微分できない、`Stereo` は向きだけを立体射影の座標で持つ（lift と同じ球）。
   **射影座標** `proj`: 三つの表し方の分担 — z（元の値）→ (w, s)（z = w/s, 有界な内部の計算・情報の保持）→ Lift（滑らかな読み取り・学習）。
   演算のたびに最大成分 → √(|w|² + s²) の 2 段で割り直すので、Lift は割り算なしの (2ws, |w|² − s²)。和 (w₁s₂ + w₂s₁, s₁s₂)・積 (w₁w₂, s₁s₂)
   （分母が実数なので非可換・非結合・零因子に干渉しない）。最大成分の割り直しは微分できない所があるが、読み取りは 0 次同次なので関数は滑らかで勾配も正しい。
   指数つき z = (w/s)·2^E で float の範囲の外へも（float32 で 10 を 1000 回掛けて log₁₀|z| = 1000）。
   **掛け算の世界の微分・積分** `calculus`（差を比に、和を積に = 非ニュートン微積分・Volterra の積の積分）: スカラーは対数微分 n′/n と積の積分
   （t では「ラピディティの微分」と「⊕ で足し続ける」、[−1, 1) から出ない; この世界の直線は指数関数）。多元数は微分が左右に分かれ（体の側 F⁻¹F′・外の側 F′F⁻¹）、
   積分は順序つきの指数（F ← F e^{ω dx} か e^{Ω dx} F、Lift の座標で有界）。円環の積・ループ（ホロノミー）はこの離散版。非可換な ω で細かい RK4 と照合（左右で 2.5 違う）。
   **真偽値として読む**: 偽 = −1（確定して届く）・どちらとも言えない = 0・真 → 1（開いた向き, 届かない; 間は未決定, docs §7.1）。AND = ⊕（偽は吸い込む）、OR = ⊞（偽は単位元）、
   否定 = `recip`（偽の否定は偽 = 反証されたものの裏は真ではない）。⊕ は ⊞ の上で分配し逆は成り立たず、どちらも冪等でない（証拠を積む半環で、ブール代数ではない）。
   `parallel`（並列の和 n₁n₂/(n₁ + n₂)）と ⊞ は recip で入れ替わる（ド・モルガンの形）が、偽が入った所でだけ崩れる。
   **符号つき基底の真偽値ベクトル** `signed`: ケイリー＝ディクソン代数の基底を ±e_k と符号つきで別々に数え、それぞれに真偽値（その向きの証拠）を持つ（2A 成分）。
   積 (x·y)_g = ⊞_{a·b=g}(x_a ⊕ y_b)（積の表に従って AND で掛け OR で集める）・和は成分ごとの ⊞・符号反転は ± の入れ替え。n では正の数の積と和だけなので
   箱 [−1, 1) から出ない。元の多元数 Σ(n₊ − n₋)e_k に写すと積は元の積と一致し、非可換・結合は四元数まで・分配する。総量 Σn は積でちょうど掛け算になるので、
   大きさ（総量）と向き（符号つき基底の上の配分）に分かれ（`sv_split`）、箱の中には零因子がない（セデニオンの零因子も箱では成分が残り、写したときに初めて打ち消す）。
   +e と −e の両方に証拠がある状態もそのまま持てる。
   積の決まり自体も一般化できる: n の上の双線形な積 Σ C[a, b, g] n_a n_b は C ≥ 0 なら箱から出ず、各 (a, b) で Σ_g C = 1 なら総量がちょうど掛け算（成分は何個でもよい）。
   C が 0/1 のラテン方陣（準群）なら頂点（0 が一つ・残り −1 = 基底）どうしの積が頂点で向きがぼやけない。ケイリー＝ディクソン代数はその特別な場合で、任意の群・ループも
   `table_of` で入る。頂点でない配分は確率的な積で向きを混ぜる。`sv_mul(x, y, table=...)` は整数の表・構造定数・学習する torch の重みを受け、`table_laws` が法則を調べる。
   精度と費用: 配分の表なら大きさと向きは積でちょうど分かれるので、分けた形（`sv_factor`・`sv_mul_f`・`sv_unfactor`: 大きさは補助座標の対を `pmul` で、向きは和 1 の配分）の
   まま掛ければ、大きな n を作らず終わりに丸まらない。一般の構造定数は m³ 個、整数の表（ラテン方陣・群・ループ）は m² 個で積も m² 項を集めて足すだけ。
   log と exp: log n は n = 1 でつながった鏡像の 2 本（t < 0 で負・t ≥ 0 で正, log(1/n) = −log n）なので、大きさ |log n| = 2 atanh|t|（対）と向き（符号）の組 =
   ±e₀ の符号つきベクトルの分けた形で持つ（`sv_log`; 逆数は向きの入れ替え）。`sv_log_tp` は射影の 3 領域の形から端までの距離を直接使い（端 log(2v − |u|) − log|u|・
   真ん中 log((v + u)/(v − u))）、t では持てない遠い値も相対精度のまま（float64 の t は |log n| ≈ 37 で頭打ち、射影の形なら 10³⁰⁰ で 690.78; 200 ビットの計算と比べて
   float64・float32 とも 1.8 eps 以内）。`beta` は `sv_of` と同じ softplus の分け方で n = 1 でも何回でも微分できる（そこで d log n/dt = 2）代わりに、n = 1 のすぐそばは
   相対精度でなく絶対精度。n = 0 は予約語 log 0 = 0（級数 Σ(1/k)((n − 1)/n)^k が a/0 = 0 で項ごとに 0）なので `sv_exp` で戻すと n = 1。
   `sv_exp(f, pair=True)` は対 (2σ(−z), 2σ(z)) で戻し、t なら 1 に丸まる所でも端までの距離を保つ。`sv_exp(f, form='tri')` は 3 領域の形で返し（n ≈ 1 のそばも両端も相対精度;
   入力 z 自身の丸めは exp の条件数 |z| 倍）、`sv_log_tri` はそこから戻す。`sv_sign_abs` は符号と |n₊ − n₋|（3 領域の形）、`sv_compare` は和どうしの比較
   （n₁₊ + n₂₋ と n₂₊ + n₁₋; 引き算は tri_diff の中だけ, 差が和の 64 eps 以内は正確な分数で比べ直す）で大小を返す。
   `sv_of(z)` は max(z, 0) で分けるので原点で滑らかでない。`sv_of(z, beta)` は softplus(βz)/β と softplus(−βz)/β で分け、差がちょうど z なので値を保ち何回でも微分できる
   （代わりに原点で両側に log 2/β の打ち消される分が残る）。
   負の係数: `table_signed(c)` は符号まちまちの実数の構造定数（行列・リー代数・任意の実代数）を、成分を 2 倍にした負でない表にする（(σe_a)(τe_b) の係数 c は
   符号 στ·sign(c) の側の e_g へ |c|）。引き算は出ず、`sv_value` に写すと元の積（打ち消しは写すときに初めて起きる）。払うのは増幅 s(a, b) = Σ_g |c|（掛けたとき総量が何倍になるかが
   向きの組で変わる）: 全部 1（ケイリー＝ディクソン・群・ループ）でないと総量は掛け算でなく、大きさが向きに依存する（`sv_mul_f` はその倍率も扱い、向きは配分のまま）。
   0 は 2 種類に分かれる: 構造の 0（s = 0, 行列の E₁₁E₂₂）は箱の中でも全部偽、打ち消しの 0（so(3) の v × v・セデニオンの零因子）は箱に成分が残る。
   有界性: `sv_mul`・`sv_factor`・`sv_mul_f`（対）・`sv_unfactor` は途中で n を作らず、どの値も [−1, 1]（対は [0, 2]）に収まる。届かない終わり 1 には丸めでだけ届き、
   その先も NaN にならない（丸めで 1 の成分があれば向きはそこだけに）。有界でないのは `sv_factor(x, log=True)` だけ（深さを優先するときに選ぶ）。
   限界: 補助座標の対は float の範囲（float64 で 10^±308）で尽きる。その先は `sv_factor(x, log=True)`（大きさを log 総量で, 有界ではないが深い鎖でもあふれない）。
   元の代数の法則は `sv_value` で写した値では必ず成り立つが、箱の中のベクトルでも成り立つとは限らない: 各 (a, b) の行き先が一つの表（ケイリー＝ディクソン — 八元数の交代性も
   箱の中で成り立つ —・群・ループ・係数 0/1 の行列）では保たれ、基底を混ぜた結合的な代数（乱数の基底の 2×2 行列）は箱の中では結合しない（同じ値に、打ち消された分の違う箱のベクトルが複数ある）。
   **3 領域の形** `tri`: 三つの点 r ∈ {−1, 0, 1}（始まり・基準・終わり）のうち最も近い点からの符号つきのずれ s = t − r と、印 r を持つ（t ≥ ½ は t − 1、|t| < ½ は t、t ≤ −½ は t + 1）。
   どの領域でも t = r + s、逆数は (s, r) → (−s, −r)、dt/ds = 1（境目で勾配の向きが反転しない）。
   |s| はいつも ½ 以下で、浮動小数点が 0 の近くで持つ細かさを三つの点すべてで使える: t だけだと端の近くは絶対精度だけ、対は基準の近くで 1 ± t が 1 に丸まり失う
   （t = 10⁻²⁰ が 0 に戻る）。3 領域なら始まり・基準・終わりのどの近くも相対精度（float64 で距離 10⁻³⁰⁰ まで）。境界 ±½ は 1 − t が正確になる所（Sterbenz）で、
   領域を行き来しても丸めが入らない（n では 3 と ⅓）。±0.3・±0.7 と 1000 桁の計算で比べると、演算の精度は同じ（入力と結果の丸めで避けられない誤差の 1.5 倍以内）で、t → 3 領域 → t がちょうど戻ることと最も近い点からの距離の精度の両方を満たすのは ±½ だけ。演算 `tri_mul`・`tri_div`・`tri_add`・`tri_parallel`・`tri_pow`・`tri_recip`: 逆数 (−s, −r) は正確
   （0 は 0 のまま）、並列は逆数の双対。積・和・べきは大きいほうが 1 の対で正の数の積と和だけ、真ん中の結果は t の式か反対の端どうしの比 (B − A)/(A + B)。行は `row.tri(x)`。
   `tri_diff(X, Y)` は n₁ − n₂ の符号と |n₁ − n₂|（3 領域の形）: 対の成分を領域ごとの (1, x) の一次式（始まり (2 − e, e)・真ん中 (1 − s, 1 + s)・終わり (e, 2 − e)）で書き、
   D = b₁a₂ − b₂a₁ と A = a₁a₂ を展開して x₁x₂ を誤差なしに分け、補正つきで足す（回路の係数の表と同じ考え方; 終わりの小さな e は 2 のべきで大きくしてから）。正確な分数と
   比べて 3 万組で符号と領域の誤り 0・1.3 eps 以内（正規数の範囲）。`tri_scale(T, e)` は実数のべき: 端は対のべき (a′^e, b′^e)（log を経由すると log n の絶対誤差が
   |e·log n| 倍に増える）、真ん中の出力は tanh(e·log n/2)（端の入力が真ん中に来る e < 1 も）; 2.7 eps 以内。
   **射影化した 3 領域の形** `triproj`（ユーザ案）: t = r + u/v として 3 領域のずれを比のまま持ち、演算に割り算を使わない。v は 2 のべきで [½, 1) に割り直す（指数をずらすだけ）。
   対は共通因子 1/v を払った (|u|, 2v − |u|)・(v − u, v + u)、結果の領域は B と 3A の比較だけで決める。`tp_mul`・`tp_add`・`tp_div`・`tp_parallel`・`tp_pow`（2 進のべき乗）・
   `tp_recip`（(u, v, r) → (−u, v, −r)）は積・和・比較・指数のずらしだけで、割り算は読み出し（`tri_of_tp`・`t_of_tp`）の 1 回だけ。v を縮めるのは 2¹⁶ を超えたときだけ（非正規数の u を右にずらすと丸まるため）。
   打ち消しの起きる所（反対の端どうしの積 = 同じ端どうしの比、真ん中の ⊕）は展開して差を式の中で取り（B − A = 2(v_終わり·e_始まり − v_始まり·e_終わり)）、積は Dekker の方法で誤差なしに分ける。
   演算は入力の範囲（t の 4 つの区切り: 始まり [−1, −½]・真ん中の負 (−½, 0)・真ん中の正 [0, ½)・終わり [½, 1)）の組み合わせで分ける: 4 × 4 の表で真ん中の結果の式を選び、出力が入りうる領域も表にした（4 演算 × 組み合わせの 64 通りのうち、出力の領域（始まり・真ん中・終わり）の候補が一つは 36・隣り合う二つは 24・三つ全部は反対の端どうしの積（= 同じ端どうしの比）の 4 通りだけ）。結果の領域はいつも数学的に正しい: 丸めた A・B の差が丸めの上限より大きければ比較が正しく、境目から数単位以内（A を上・3B を下に丸めると差が消える）だけ、候補が一つなら表で、二つ以上なら判定式 B − 3A（A − 3B）を 4 つの積 v₁v₂・v₁u₂・u₁v₂・u₁u₂ の整数係数の和に書き（回路と同じ）、積を誤差なしに分け（Dekker）、係数は 2 のべきで、16 項を誤差なしに足し重ねて（Shewchuk の grow-expansion）符号を読む。速さは変わらず、値が動くのは境目で 1〜2 単位まで（隣の領域の形で同じ点を書く・|u| を v/2 に収める）。
   和の結果が基準に近いときも同じ: 分子 1 + t₁ + t₂ − 3t₁t₂（`ops.boxplus`・3 領域の和も）と、始まり側＋真ん中の s₁ + 4s₂ − 3s₁s₂ を、誤差なしの積と補正つきの和で（Sum3 相当: 誤差を集める足し算の丸めも拾う; 項が 10⁹ で結果が 0.07 のような強い打ち消しでも精度が残る; 加減算だけ）。
   float の限界では: 対の小さいほうが非正規数の数は、積の前に 2 のべきで大きくする（両端の最小の非正規数どうしの積も正しく）、縮めるのは数が非正規数に落ちない所まで（v が指数の範囲の半分を超えるときを除く）、誤差なしの積の分割定数と上限は型から（float16 も）。
   積の前に二つの数の倍率をまとめて決める（積はどれも X の成分 × Y の成分なので合計だけが効く）: 小さい成分どうしの積がアンダーフローしない所まで上げ、v₁v₂ ≤ 2^(maxexp − 3) は守る（対は a + b = 2v・|u| ≤ v/2 なので、どの積と和も 6.75v₁v₂ 以下）。同じ値を違う倍率で表した数を掛けても結果が同じになり、float の範囲よりずっと小さい距離（u は正規数・v が大きい）も保てる。
   保証する範囲: u が正規数で v₁v₂ ≤ 2^(maxexp − 3) のとき誤差は eps の数倍以内。いちばん端（u が最小の非正規数で有効なビットが 1〜数個・v が範囲の上限近く）では、結果が表せても v₁v₂ を範囲に収めるため縮めた分のビットを失うことがある（IEEE の非正規数と同じく、もともと相対精度の少ない帯）。
   1000 桁の計算と比べ、どの領域の組でも入力と結果の丸めで避けられない誤差より小さい（float32・float64）。
   **実数** `real`: 型は半開の値域の張り合わせ [−∞, −1)・[−1, 0)・[0, 1)・[1, ∞)（どれも [0, 1) の写し; 同じ値は 1 通り; −∞ に届き +∞ は開く; [−1, 0) の開いた終わりは −ε）。符号反転は順序を逆にするので型の向きも逆（+∞ に届き +ε を持つ型へ; 2 回で元に戻る）、逆数は型の中で区間の中身の入れ替え（0 → 0・±1 → ±1・−∞ ↔ −ε）、計算は共通の形 N/D で端の行き先は式から（−∞ + ∞・∞·0 は未決定）。符号 s・入れ替えの印 k・0 以上の対 (p : q)（p ≤ q）で持つ: 内側 |x| < 1 は |x| = p/q、外側 |x| ≥ 1 は入れ替えて
   |x| = q/p。比はいつも [0, 1] で、対は保存するときに 2 のべきで幾何平均を 1 の近く（p ≤ 1 ≤ q）にそろえる（入れ替えても変わらない; 回路なら指数の差 1 つと仮数 2 つで持てて処理はいらない）ので、表せる結果の途中の積はアンダーフローもオーバーフローもしない
   （q を [½, 1) にそろえる形だと大きな値どうしの和で D₁D₂ がアンダーフローして x − x が NaN に、下の端で p が非正規数に落ちていた: 外部の独立測定の指摘）。x 自身をどこでも相対精度で持つ。
   演算規則は一つ: |x| = N/D と読み（内側 (p, q)・外側 (q, p)）、積 (N₁N₂, D₁D₂)・比 (N₁D₂, D₁N₂)・同じ符号の和 (N₁D₂ + N₂D₁, D₁D₂)・違う符号の和
   (|N₁D₂ − N₂D₁|, D₁D₂)（差は誤差なしの積で）を作り、(小さい方 : 大きい方) と印で持つ。内側と外側で式が同じなので、境目 |x| ≈ 1 の判定を誤っても値も精度も
   変わらない（正確な判定はいらない）。符号反転は s・逆数は k の反転・0 で割ると 0・0 は 1 点（s = 0）。正確な分数と比べて
   1 回の和・差・積は 0.5 eps 以内（打ち消しのそばも; float16・32・64 の指数の範囲の 90% まで広げても, 正規数の結果で和・差・積・比とも 0.5 eps 以内）、打ち消しのない
   6 回の演算の連なりで 1.4 eps 以内、大小の誤り 0、|x| を射影の 3 領域の形で持つ版より約 10 倍速い
   （その版は x − 1 も相対精度で持ったが、それは 1 が基準の量の性質で triproj に任せる）。比は float の範囲のほぼ 2 乗まで（読み出しは float の範囲）。`tp_diff` はその 3 領域の形の差（対の成分は (v, w) の
   一次式なので D・A は 4 つの積の整数係数の和; 誤差なしに分けて補正つきで足す, 1.35 eps）。
   **一枚と貼り合わせ** `sheets`: 値域を「0 から開いた端までの、符号が一つの一枚」に分け、型を二枚の 0 での貼り合わせとして書く。`Step`（刻みの関数と逆関数: 量 Δ ∈ [0, ∞) → 進み具合 [0, 1); `Recip`・`Tanh`・`Exp`・`Atan`・`Root`・`Power`）・`Sheet`・`Glued`（符号つきの量を二つの側に分ける; `halves` は逆関数つきの活性化関数）・`Truth`（確証 [0, 1) と反証 [0, −1), 両端とも開。`typed` の `Refutable`・`Verifiable` は端に届く別の型で、変えていない）・`Angle`（[0, π) と [0, −π), 量 = tan(θ/2); 向きと回転の合成は四則だけ; π は開いた端）・`Count`・`pi_walk`・`stepmap`・`p_add` / `p_mul` / `p_recip` / `p_div`（Recip の一枚 [0, 1) の上でそのまま行う四則; x + y ↦ (a + b − 2ab)/(1 − ab), x × y ↦ ab/(1 − a − b + 2ab); `ops` の ⊞・⊕ を a = (1 + t)/2 で書き換えたもの）。四則だけの部分は Fraction のまま正確。`circle` は変えていない。
   **型つきの値** `typed`: 値と一緒に型（下限・基準・上限と開閉, 7）を持ち、型の組が定義されていない演算は TypeError。`Size`（[0, ∞), 射影の 3 領域の形）・
   `Real`（[−∞, ∞) の張り合わせ, 入れ替えの形）・`Difference`（差の型 (−∞, ∞): 両端とも開・0 に届く; [0, ∞) の 2 本が 0 を共有し、2 つの大きさ n₊・n₋ で持って引き算は読むときだけ; 符号反転は 2 本の入れ替えで型は変わらない; 比はない）・`Circle`（象限の形）・`Sign`（[−1, 0) ∪ (0, 1], 指数・重み）。真偽値の型 `Refutable`・`Verifiable`（7）は、偽 = −1・真 = +1 の一本の線でも読める: `signed()` で反証型は [−1, 0)、確証型は (0, 1]（否定は符号の反転; `as_sign`・`truth_of_sign` で `Sign` と行き来）。`Statistic`（[0, 1), 確率そのもの; 座標の変換なし）は確からしさの度合いで、0 は「決して起こらない」（反証から `excluding` で置いたときだけ届く; softmax・シグモイドの出力は中に留まる）、1 の「必ず起こる」には届かない。AND・OR を持たず、真偽値の型が決めた範囲の中で選ぶ順位だけを与える。+ − × ÷ は Size どうし・Real どうし、+ − × は Difference どうし（比は 0 で割ると型の外なのでなし）、× ÷ は Circle どうし（回転）、× は Sign
   どうしだけ。黙って変換するのはちょうど埋め込める Size → Difference → Real だけ（Size の差は Difference）。型を変えるのは関数で明示: `difference_to_real`・`real_to_difference`（±∞ は差の型にないので ValueError）・`log`・`exp`（0 に届かない）・`real_abs`・
   `size_to_real`・`power`（Size ** Sign）・`to_circle`（ラジアン → 円: 縮小はここ）・`arg`。円 + 実数は止める。cos・sin は単独では出さない: 一つの向きの 2 つの座標で、
   片方だけだと θ と −θ の区別が消え、±1 のそばでは角度のずれが値に埋もれる（1 − cos の打ち消し・丸めた cos からの acos）。向きは円のまま計算し、普通の float は
   表示用の一方通行の出口だけ（`to_float`、円は `to_float_xy` で cos と sin を 2 つ一緒に）。計算に戻すときは入口（`Size.of`・`Real.of`・`to_circle` …）を通す。
   回路なら型は数ビットの印で、合わない組は「不明」の語。
   **円の上の向き** `circle`: θ = qπ/2 + α を象限の番号 q と 0 以上の対 (cos α : sin α) で持つ（各象限は次の軸に届かない半開区間, 4 本で輪; 対は近い軸からの
   距離を相対精度で持つ = 3 領域の形の円版; 符号 2 つで 2² = 4 本）。`qd_mul` は番号の足し算と対の複素数の積で、実部 ≤ 0 なら次の象限へ繰り上がる
   （実部は誤差なしの積で, 軸のすぐそば 10⁻³⁰⁰ でも判定はちょうど・小さい成分は 0.5 eps 以内）。繰り上がりの候補は各 α が π/4 より小さいかだけで決まり、
   3 領域の積の候補と同じ形（円の回転と ⊕ は u₁u₂ の符号だけ違う 4 つの積）。`qd_of_angle`・`qd_of_xy`・`qd_angle`・`qd_xy`・`qd_inv`・`qd_t`、
   複素数の exp・log は大きさ（対）と向きに分けて `qd_cexp`・`qd_clog`。0 の向きは (0, (1 : 0))（arg 0 = 0）。
   `qd_of_angle` は π/2 を法に Cody–Waite（π/2 を 3 つに分けた定数, 余りを本体 + 誤差で）、|θ| ≥ 2¹⁹·π/2 は Payne–Hanek（2/π を 1,400 ビットの整数で、Python の整数でちょうど）で縮め、
   余り r の符号で側を選んで近い軸からの距離を r から直接作る（3,000 ビットの計算と比べて π/2 の倍数にいちばん近い double を含めて 1.06 eps 以内; torch では勾配が θ を通る）。
   `qd_cexp` の大きさは 3 領域の形。
   **特殊関数** `special`: 標準の関数は値の領域によって相対精度を失う（log Γ は根 x = 1, 2 のそばで桁違い・x = 2.00075 で 2,449 eps; e^(log Γ) で作る Γ は log Γ の
   絶対誤差を log Γ 倍に増やす）。出力を 3 領域の形にし、領域ごとに「その領域のずれを直接持つ式」を選ぶ: `lgamma` は [0.5, 3.5) で A&S 6.1.33 の級数（どこでも 4.75 eps）、
   `tri_gamma` は真ん中 tanh(log Γ/2)・終わりは 1/Γ を直接（1 未満は n·e^(−log Γ(1+n))・171 までは Γ を直接; 3.4 eps）、Γ(0) = 0（擬似逆 = 漸化式 Γ(1)/0 を a/0 = 0 で）。
   `tri_rgamma` はその逆数（正確）、`sv_lgamma` は実数型の log Γ。`tri_erf` は真ん中（|x| < 0.4769）erf(x)・両端 erfc(|x|) = 端までの距離（float で 1 に丸まる erf(10) でも
   2.1·10⁻⁴⁵ が残る; 0.49 eps）、両端には届かない。
5. **複素数・分解型・二次代数** `PolarMap`・`SplitPolarMap`・`QuadPolarMap`: 大きさを行と座標で写し、位相はそのまま（分解型のラピディティは直線なので区間へ;
   光円錐 = 零因子は端へ）。二次代数の虚部は q の符号で楕円・双曲・放物に分かれる。
6. **関係子** `relators`: 自己関係の正規化、座標の上の平行移動（端は動かず基準が動く; Tanh では t ⊕ tanh(a/2)）と伸縮 `scale_chart`（n^e; 負は逆数の向き。始まり 0 はどの e ≠ 0 でも始まりのまま = `recip` と同じ擬似逆、0⁰ = 1; 対の上の実数のべきは `pscale`）、はみ出し `exceed`。
7. **型の決め方**: 型は 3 つの点（下限・基準・上限）と、それぞれが届く（閉じている）か開いている（届かない）かで決まる（円だけは下限と上限が同じ点 = 輪）。
   0 以上の量 n = 0（届く）・1・∞、t = −1（届く）・0・1、確率 = 0（届く）・½・1、`circle` の象限 1 本 = 0（届く）・π/4・π/2 は上限だけ開いている（半開区間 1 本 = 一番基本の形）。
   実数と log n = −∞・0（届く）・+∞ は両端が開いている（2 本を届く基準で貼り合わせる）。符号型 λ（指数・重み）= −1（届く）・0・1（届く）は基準だけ開いている
   （2 本を開いた基準で向かい合わせる）。円 = 両端が同じ点で開いた点なし（象限 4 本を、次の区間の届く始点につないで輪にする）。写しの本数とつなぎ方はこの表の結果。
   届く点は演算が出しうるので約束が要り（a/0 = 0・log 0 = 0）、開いた点は入力に現れないので要らない（0 × ∞ = 0 は式から出る）。基準は単位元で、精度の目印（ずれを相対精度で持つ点）。
   一番基本の形 s ∈ (0, 1] は対の a = 2/(n + 1) の半分で、対そのものが射影の形 (a : b)（s = a/(a + b)・n = b/a・t = (b − a)/(a + b)）。t と符号型 λ = (d₊ − d₋)/(d₊ + d₋) は
   同じ読み方で、開いている点（t は上限 (1 : 0)・λ は基準 (1 : 1)）だけが違う。符号の組み合わせごとに 0 以上の対が 1 つなので、符号 k 個の型は 2^k 個（n は 1・実数と λ は 2・円は象限 4）。
   円の回転（v′ = v₁v₂ − u₁u₂）と 3 領域の ⊕（v′ = v₁v₂ + u₁u₂）は、同じ 4 つの積で符号一つだけが違う。
   「符号」は 2 種類: 値の符号（+1・−1）は実数型の基準の両側で、円では基準方向 1 と −1、積は回転で閉じる（値の符号のために別の型は要らない）。符号型 λ は基準が開いた別の型で、
   積は基本の形の普通の掛け算（開いた 0 へ寄る）、円では半円 λ = sin θ（±π/2 が ±; 回転では閉じない i · i = −1）。log n（`sv_log`）は実数型（n = 1 でつながった鏡像の 2 本、
   逆数で入れ替わる）。n^λ（`scale_chart`・`pscale`）の指数 λ は符号型: λ = 1（恒等）と λ = −1（逆数）に届き互いの符号反転、λ·μ はこの集まりに留まり（べきのべき）、
   |λ| ≤ 1 は |log n| を広げず、λ → 0（λ で割って）が log = 有限の根では届かない極限。指数の和（同じ n のべきの積）は集まりから出る。詳しくは `docs/types_and_operations.md`。

1.0.0 が最初の公開版です。0.8.0 でこの流れに沿って整理し（`faces`・`targets`・`direction` と行の f・g を廃止、`Positive` は 0 を始まりとする `NonNegative` に）、
1.0.0 で射影座標・割り算・Lift の座標での exp/log/べき・微分積分を足しました。1.1.0 で並列の和・演算の真偽値としての読み・符号つき基底の真偽値ベクトル（`signed`: ケイリー＝ディクソン・任意の群やループ・学習する構造定数・負の係数の実代数の積を箱の中で, 大きさと向きを分けた形の積, 表の法則, 滑らかな符号の分け方）を足しました。1.2.0 で 3 領域の形（`tri`: 始まり・基準・終わりのうち最も近い点からの符号つきのずれ, 三つの点すべての近くで相対精度）とその射影版（`triproj`: t = r + u/v, 演算に割り算を使わない）を足し、精度の修正（べきを全域 tanh(k·atanh t) に・対の和とべきを縮めてから・同じ端どうしの比や基準に近い和の打ち消しを式の中で済ませ誤差なしの積と Sum3 相当の補正つきの和で・非正規数と float16・二つの数の倍率をまとめて決める）を入れました。1.3.0 で実数（`real`: 符号・入れ替えの印・0 以上の対, 0 と ±∞ のそばで相対精度）・円の上の向き（`circle`: 象限の番号と対, 複素数の exp・log を大きさと向きに分けて）・領域ごとの式の特殊関数（`special`: erf・log Γ・Γ・1/Γ）・領域ごとに精度の出る演算（`tri_diff`・`tri_scale`・`sv_sign_abs`・`sv_compare`・`sv_log`・`sv_exp`・角度の縮小）・型つきの値（`typed`: `Size`・`Real`・`Circle`・`Sign` と真偽値の型 `Refutable` [偽, 真)・`Verifiable` [真, 偽)・`implies`; 定義されていない型の組の演算は型の誤り）を足し、型と演算の整理 `docs/types_and_operations.md`（論理は §7）を入れました。float の範囲を超える出力は ±∞・下にこぼれたら ±0、届かない終わりの一つ手前は ∞ と読みます。修正: `torch.ldexp` を通る勾配（torch 2.11 で 0 になっていた）・境目ちょうどでの勾配・大きな実数の和の NaN・円の上で最小の非正規数を割り直すときのあふれ。1.4.0 で真偽値の型の符号つきの読み（`signed`・`as_sign`・`truth_of_sign`: 反証型は [−1, 0)・確証型は (0, 1]、否定は符号の反転）と統計型 `Statistic`（(−1, 1), 両端とも開・AND/OR なし・真偽値の型が決めた範囲の中で選ぶ順位だけ; docs §7.7）を足しました。1.5.0 で実数の型を半開の値域の張り合わせ [−∞, −1)・[−1, 0)・[0, 1)・[1, ∞) にしました（同じ値は 1 通り: −1 は [−1, 0) に入る・−∞ に届き [−1, 0) の開いた終わりは −ε・0 は符号 0 の 1 点; 符号反転は向きの逆な型 (−∞, −1]・…・(1, ∞] へ移り 2 回で戻る; 逆数は区間の中身の入れ替え 0 → 0・±1 → ±1・−∞ ↔ −ε; 端は共通の形 N/D から: ∞ + 有限 = ∞・有限 − (−∞) = +∞・−∞ + ∞ と ∞·0 は未決定・ε − ε = 0・ε で割ると ∞）。継ぎ目 0 での勾配は 0 が属する区間の側の傾きに（x(x + 1) の x = −1・0 で 0 になっていた）。統計型 `Statistic` は確率そのもの [0, 1) に（0 =「決して起こらない」は反証から `excluding` で置いたときだけ・1 には届かない; `of_prob` は外した）。`re_folded` は実数を 1 で折り返した大きさで読む。引用は [CITATION.cff](CITATION.cff) を見てください（全部の版の DOI: [10.5281/zenodo.24855182](https://doi.org/10.5281/zenodo.24855182)、1.5.0 の DOI: [10.5281/zenodo.24943141](https://doi.org/10.5281/zenodo.24943141)、1.4.0 の DOI: [10.5281/zenodo.24940449](https://doi.org/10.5281/zenodo.24940449)、1.3.0 の DOI: [10.5281/zenodo.24899708](https://doi.org/10.5281/zenodo.24899708)、1.2.0 の DOI: [10.5281/zenodo.24863383](https://doi.org/10.5281/zenodo.24863383)、1.1.0 の DOI: [10.5281/zenodo.24858738](https://doi.org/10.5281/zenodo.24858738)、1.0.0 の DOI: [10.5281/zenodo.24855183](https://doi.org/10.5281/zenodo.24855183)）。

## License

0BSD — see [LICENSE](LICENSE).
