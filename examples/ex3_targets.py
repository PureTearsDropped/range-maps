# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""例 3: 同じ値を写し先だけ変えて並べる。端・自己関係の値・区間の中で閉じた合成。"""
import os, sys, math
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import range_maps as rm
from range_maps import targets as T

k = np.array([-30.0, -4, -1, 0, 1, 4, 30])                      # k の顔（n = 2^k）
x = k * math.log(2)                                             # log n
print('k =', k, '\n')
for t in T.ALL:
    y = t.forward(x)
    show = np.round(y, 4) if not np.iscomplexobj(y) else [f'{v.real:+.3f}{v.imag:+.3f}i' for v in y]
    print(f'{t.name:22s} 端 {t.ends}  自己関係 {t.self_value}  閉じた合成 {"あり" if t.closed else "なし"}')
    print('   ', show)

print('\n関係を繋ぐ（k の足し算 1 + 1 = 2）を写し先の中で:')
for t in [T.Probability(), T.Tanh(), T.HalfAngle(), T.Cayley()]:
    a = t.forward(np.array(math.log(2))); c = t.compose(a, a); d = t.forward(np.array(2 * math.log(2)))
    print(f'  {t.name:22s} compose(y(1), y(1)) = {np.round(c, 6)}   y(2) = {np.round(d, 6)}')
print('  Napier には閉じた式がない: f(1)·f(1) =', round(float(T.Napier().forward(np.array(math.log(2))) ** 2), 4),
      '≠ f(2) =', round(float(T.Napier().forward(np.array(2 * math.log(2)))), 4))

print('\n重い裾の値を、端への近づき方の違う写し先で（Positive の行で log n にしてから）:')
p = np.random.default_rng(0).pareto(1.5, 20000) + 0.5; m = rm.Positive().fit(p)
probe = np.array([np.median(p), p.max(), 10 * p.max(), 100 * p.max()])
for t in [T.Tanh(), T.Arctan()]:
    y = m.to(t, probe); print(f'  {t.name:22s} 中央値 / 見た最大 / ×10 / ×100 →', np.round(y, 5), '  端までの残り', np.round(t.ends[1] - y[1:], 5))

print('\n写し先どうしの写像（同型: 自己関係 → 自己関係, 合成を保つ）:')
y = T.Probability().forward(np.array([0.0, math.log(2), math.log(8)]))
print('  確率', np.round(y, 4), '→ tanh', np.round(rm.convert(y, T.Probability(), T.Tanh()), 4),
      '→ 半角', np.round(rm.convert(rm.convert(y, T.Probability(), T.Tanh()), T.Tanh(), T.HalfAngle()), 4),
      '→ ネイピア', np.round(rm.convert(y, T.Probability(), T.Napier()), 4))
