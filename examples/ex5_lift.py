# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""例 5: 多元数を lift で単位球へ。Lift の座標のまま掛ける・足す（八元数まで）。セデニオンで掛け算の式が崩れる。"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import range_maps as rm

rng = np.random.default_rng(0)
z = np.array([[0.0, 0, 0, 0], [0.5, 0, 0, 0], [0.0, 0.6, 0.8, 0], [3.0, 4.0, 0, 0]])
for v, L in zip(z, rm.lift(z)):
    print(f'|z| = {np.linalg.norm(v):4.2f}  →  高さ h = {L[-1]:+.3f}   横 a = {np.round(L[:-1], 3)}')
print('  ← 0 は h = −1 に届く・|z| = 1 で h = 0・遠いほど h → 1\n')

for M, name in [(4, '四元数'), (8, '八元数'), (16, 'セデニオン')]:
    z1, z2 = rng.normal(size=(1000, M)), rng.normal(size=(1000, M)); L1, L2 = rm.lift(z1), rm.lift(z2)
    add_err = np.abs(rm.lift_add(L1, L2) - rm.lift(z1 + z2)).max()
    if M in rm.NORMED:
        mul_err = np.abs(rm.lift_mul(L1, L2) - rm.lift(rm.cd_prod(z1, z2))).max(); msg = f'{mul_err:.1e}'
    else:
        a1, h1, a2, h2 = L1[:, :-1], L1[:, -1:], L2[:, :-1], L2[:, -1:]
        guess = np.concatenate([rm.cd_prod(a1, a2), h1 + h2], -1) / (1 + h1 * h2)
        msg = f'式を当てはめると {np.abs(guess - rm.lift(rm.cd_prod(z1, z2))).max():.2f} ずれる（|pq| ≠ |p||q|）→ lift_mul は ValueError'
    print(f'{name:6s} 和のずれ {add_err:.1e}   積のずれ {msg}')
