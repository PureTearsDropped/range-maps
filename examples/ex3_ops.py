# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""例 3: t ∈ [−1, 1) の上で閉じた演算。n の掛け算 ⊕・足し算 ⊞・べき・逆数。三つの点は代数そのものから出る。"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import range_maps as rm

n1, n2 = np.array([0.0, 0.5, 1.0, 3.0, 1e6]), np.array([2.0, 0.0, 1.0, 3.0, 1e6])
t1, t2 = rm.t_of_n(n1), rm.t_of_n(n2)
print('n₁ =', n1, '  t₁ =', np.round(t1, 6)); print('n₂ =', n2, '  t₂ =', np.round(t2, 6), '\n')
print('t₁ ⊕ t₂ =', np.round(rm.oplus(t1, t2), 6), '   t(n₁·n₂) =', np.round(rm.t_of_n(n1 * n2), 6))
print('t₁ ⊞ t₂ =', np.round(rm.boxplus(t1, t2), 6), '   t(n₁+n₂) =', np.round(rm.t_of_n(n1 + n2), 6))
print('t₁ の 3 乗（n³）=', np.round(rm.tpow(t1, 3), 6))
print('逆数 1/n = −t:', np.round(rm.recip(t1), 6), '  ← 0 の逆数は 0（擬似逆: 始まり −1 は −1 のまま, 届かない終わり 1 を作らない）')
print('どの結果も 1 には届かない（表示は 6 桁で丸めている）: いちばん大きい ⊕ の値 =', repr(float(rm.oplus(t1, t2).max())), '< 1\n')
print('三つの点: −1 ⊕ t = −1（0 は掛けると吸い込む）:', rm.oplus(-1.0, 0.4), '  −1 ⊞ t = t（0 は足し算の単位元）:', rm.boxplus(-1.0, 0.4),
      '  0 ⊕ t = t（1 は掛け算の単位元）:', rm.oplus(0.0, 0.4))
print('掛けて足す（Π の後に +c）も [−1, 1) から出ない: shift(t₁ ⊕ t₂, 0.5) =', np.round(rm.shift(rm.oplus(t1, t2), 0.5), 6))

print('\nfloat32 で 10 を k 回掛ける: t（⊕）と補助座標の対 (a, b) = (1 − t, 1 + t)（pmul）から読み戻した log₁₀ n')
f = np.float32; t, P = f(0), rm.pair_of_n(np.array(1.0, dtype=f)); t10, P10 = f(9 / 11), rm.pair_of_n(np.array(10.0, dtype=f))
for k in range(1, 41):
    t = rm.oplus(t, t10); P = rm.pmul(P, P10)
    if k in (1, 6, 8, 10, 20, 38, 40):
        lt = np.log10((1 + float(t)) / (1 - float(t))) if t < 1 else float('inf')
        print(f'  k = {k:2d}   t = {t:.8f}   t から {lt:8.4f}   対から {float(rm.logn_of_pair(P.astype(np.float64))) / np.log(10):8.4f}')
