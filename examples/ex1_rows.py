# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""例 1: 分布の形で行を選び、中央値・見た端・見た範囲の外がどこへ写るかを見る。"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import range_maps as rm

rng = np.random.default_rng(0)
data = {
    '一様 [0.5, 5]': rng.uniform(0.5, 5, 20000),
    'パレート α=1.5（重い裾）': rng.pareto(1.5, 20000) + 0.5,
    'J 字形（端へ積み上がる）': 5 * rng.random(20000) ** (1 / 3),
    'ふた山（半々）': np.concatenate([rng.normal(1, 0.3, 10000), rng.normal(4, 0.3, 10000)]),
}
for name, d in data.items():
    m, why = rm.suggest(d)
    probe = np.array([np.median(d), d.min(), d.max(), 10 * d.max()])
    f = m.f(probe)
    print(f'{name}\n  選んだ行: {type(m).__name__} — {why}')
    print(f'  f(中央値) = {f[0]:.3f}   f(見た最小) = {f[1]:.3f}   f(見た最大) = {f[2]:.3f}   f(見た最大 × 10) = {f[3]:.4f}')
    print(f'  見た最大 × 10 の outside = {float(m.outside(probe[3:])[0]):.3g}\n')
