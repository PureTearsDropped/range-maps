# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""例 4: 複素数の行 — 大きさだけを写し、位相はそのまま。複素平面を円板や円環へ。"""
import os, sys, math
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import range_maps as rm
from range_maps import targets as T

rng = np.random.default_rng(0)
data = rng.normal(0, 3, 5000) + 1j * rng.normal(0, 3, 5000)
probe = np.array([0, 1e-6, 1, 3j, -10, 1e6 * np.exp(0.7j)])
for name, tgt in [('円板（大きさ → (0, 1)）', T.Probability()), ('円環（大きさ → (1, e)）', T.Napier())]:
    m = rm.PolarMap(target=tgt).fit(data); w = m.forward(probe)
    print(name)
    for z, v in zip(probe, w):
        print(f'   z = {complex(z):>22.6g}   →   |w| = {abs(v):.5f}   arg w = {np.angle(v):+.4f}')
    a, b = probe[2], probe[3]
    print(f'   掛け算を保つ: inverse(mul(w(1), w(3i))) = {complex(m.inverse(m.mul(w[2:3], w[3:4]))[0]):.6g}  （z の積 {a * b:.6g}）\n')
