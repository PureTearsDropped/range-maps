# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""例 5: 多元数を lift で単位球へ。Lift の座標のまま掛ける・足す。簡単な積の形は八元数まで、セデニオンは一般形で。向きの交差項と零因子。"""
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
    mul_err = np.abs(rm.lift_mul(L1, L2) - rm.lift(rm.cd_prod(z1, z2))).max()
    a1, h1, a2, h2 = L1[:, :-1], L1[:, -1:], L2[:, :-1], L2[:, -1:]
    simple = np.concatenate([rm.cd_prod(a1, a2), h1 + h2], -1) / (1 + h1 * h2)              # 簡単な形 (a₁a₂, h₁ + h₂)/(1 + h₁h₂)
    msg = f'{mul_err:.1e}（簡単な形のずれ {np.abs(simple - rm.lift(rm.cd_prod(z1, z2))).max():.1e}）'
    print(f'{name:6s} 和のずれ {add_err:.1e}   積のずれ {msg}')

print('\n大きさ 1 の二つを角度だけ変えて足す（向きの交差項 d = ⟨a₁, a₂⟩）:')
for th in (0, 90, 120, 180):
    a = np.radians(th); s = rm.lift_add(rm.lift(np.array([[1.0, 0]])), rm.lift(np.array([[np.cos(a), np.sin(a)]])))
    print(f'  {th:3d}°  |z₁ + z₂| = {np.linalg.norm([1 + np.cos(a), np.sin(a)]):.3f}   h = {s[0, -1]:+.4f}')
E = np.eye(16); x, y = (E[1] + E[10])[None], (E[4] - E[15])[None]
print('セデニオンの零因子 (e1 + e10)(e4 − e15) = 0 → Lift の座標の積の高さ', rm.lift_mul(rm.lift(x), rm.lift(y))[0, -1], '（始まり）')
