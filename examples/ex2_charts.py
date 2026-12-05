# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""例 2: 同じ n を座標だけ変えて並べる。端・基準の値・座標の中で閉じた合成・座標どうしの写像。"""
import os, sys, math
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import range_maps as rm
from range_maps import charts as C

n = np.array([2.0 ** -30, 1 / 16, 1 / 2, 1, 2, 16, 2.0 ** 30]); x = np.log(n)
print('n =', n, '\n')
for c in C.ALL:
    y = c.forward(x)
    show = np.round(y, 4) if not np.iscomplexobj(y) else [f'{v.real:+.3f}{v.imag:+.3f}i' for v in y]
    print(f'{c.name:22s} 端 {c.ends}  基準 {c.self_value}  閉じた合成 {"あり" if c.closed else "なし"}')
    print('   ', show)

print('\n関係を繋ぐ（n の掛け算 2 × 2 = 4）を座標の中で:')
for c in [C.Tanh(), C.Probability(), C.HalfAngle(), C.Cayley()]:
    a = c.forward(np.array(math.log(2))); print(f'  {c.name:22s} compose(y(2), y(2)) = {np.round(c.compose(a, a), 6)}   y(4) = {np.round(c.forward(np.array(math.log(4))), 6)}')
f2 = C.Napier().forward(np.array(math.log(2)))
print('  Napier には閉じた式がない: f(2)·f(2) =', round(float(f2 ** 2), 4), '≠ f(4) =', round(float(C.Napier().forward(np.array(math.log(4)))), 4))

y = C.Probability().forward(np.log(np.array([1.0, 2.0, 8.0])))
print('\n座標どうしの写像（基準 → 基準, 合成を保つ）: 確率', np.round(y, 4), '→ t', np.round(rm.convert(y, C.Probability(), C.Tanh()), 4),
      '→ 半角', np.round(rm.convert(rm.convert(y, C.Probability(), C.Tanh()), C.Tanh(), C.HalfAngle()), 4),
      '→ ネイピア', np.round(rm.convert(y, C.Probability(), C.Napier()), 4))
