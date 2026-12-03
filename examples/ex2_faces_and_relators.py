# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""例 2: k・n・f の三つの顔と、顔を移したときの関係子（共役）。"""
import os, sys, math
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import range_maps as rm

k = np.array([-20.0, -3, -1, 0, 1, 3, 20])
print('k      :', k)
print('n = 2^k:', np.round(rm.n_of_k(k), 6))
print('f      :', np.round(rm.f_of_k(k), 4), '  ← 遠い過去は 1、いまは 2、遠い未来は e\n')

print('f の積は関係の合成ではない: f(2)·f(1/2) =', round(float(rm.f_of_n(np.array(2.0)) * rm.f_of_n(np.array(0.5))), 4), '（f(1)² = 4）')
print('繋ぐのは n: n(1)·n(1) = n(2) →', rm.n_of_k(np.array(1.0)) * rm.n_of_k(np.array(1.0)), '=', rm.n_of_k(np.array(2.0)), '\n')

f = np.array([1.0 + 1e-12, 1.5, 2.0, 2.5, math.e - 1e-12])
print('f              :', np.round(f, 4))
print('「1 歩」の共役  :', np.round(rm.translate_f(f, 1.0), 4), '  ← 端は動かず、2 が動く')
print('「×3」の共役    :', np.round(rm.scale_f(f, 3.0), 4), '  ← 2 は動かない')
print('「×(−1)」= 否定 :', np.round(rm.scale_f(f, -1.0), 4), '  ← 1 と e が入れ替わる\n')

li = np.array([0.3, -1.2, 2.0])
print('自己関係の正規化（e1 = 1.3, e2 = 0.4）: 自分との関係 =', rm.selfnorm_relation(li, li, 1.3, 0.4, lr=0.0), '（値に依らず同じ）')
print('はみ出し: exceed([0.9, 2.0, 2.9]) =', np.round(rm.exceed(np.array([0.9, 2.0, 2.9])), 4),
      ' / 正の量の区間 [2, e) で exceed(1.9) =', np.round(rm.exceed(np.array([1.9]), lo=2.0), 4))
