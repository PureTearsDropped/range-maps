# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""range_maps — 量を「始まり 0（届く）・基準 1・終わり ∞（届かない）」の n にし、t = (n − 1)/(n + 1) ∈ [−1, 1) で読む道具。

  入口  rows     量 x → n ∈ [0, ∞)（値域ごとの行。基準合わせはここだけ）
  座標  charts   n → t ∈ [−1, 1)（既定 Tanh）, ほかに確率・半角・ケーリー・arctan・ネイピア (1, e)。convert で相互に
  演算  ops      t の上で閉じた n の掛け算 ⊕・足し算 ⊞・べき・定数倍・定数足し; 有限精度で両端まで保つ補助座標の対 (1 − t, 1 + t)
  多元数 hyper    ケイリー＝ディクソンの積, lift（向きつきで [−1, 1) の高さを持つ単位球）と Lift の座標のまま閉じた積・和
        calculus 掛け算の世界の微分・積分（対数微分・積の積分・左右の対数微分・順序つきの指数）
        proj     射影座標 z = w/s（内部の計算を有界に; 2 段の割り直し; Lift へ割り算なし; 指数つきで float の範囲の外へも）
        signed   符号つき基底の真偽値ベクトル（多元数の積を持ち [−1, 1) の箱から出ない半環代数, 大きさ = 総量と向き = 配分に分かれる）
        tri      3 領域の形（三つの点のうち最も近い点からの距離 ＋ 領域の印; 始まり・基準・終わりの近くすべてで相対精度）
        triproj  射影化した 3 領域の形 t = r + u/v（3 領域の精度のまま演算に割り算を使わない）
        real     実数 = 符号 + 入れ替えの印 + 0 以上の対（|x| < 1 は p/q・|x| ≥ 1 は q/p; 和・差は打ち消しを誤差なしに; 0 と ±∞ のそばで相対精度）
        typed    型つきの値（Size・Real・Circle・Sign）: 型の組が定義されていない演算は型の誤り、型を変えるのは関数で明示（log・exp・to_circle…）、float は表示用の出口だけ
        special  特殊関数を値域の領域ごとの式で（erf・log Γ・Γ・1/Γ; 出力は 3 領域の形）
        circle   円の上の向き = 象限の番号と象限の中の 0 以上の対（回転は繰り上がりつきの 4 つの積; 複素数の exp・log を大きさと向きに分けて）
        polar / quad   複素数・分解型・二次代数の極形式の行
        sheets   一枚と貼り合わせ（符号が一つの一枚 [0, 端) と刻みの関数・逆関数 Step; 二枚の 0 での貼り合わせ Glued; Truth・Angle・Real・Count）
  道具  choose（行の選び方・端の推定）, relators（自己関係・共役・はみ出し）
"""
from . import rows, charts, ops, hyper, proj, calculus, signed, tri, triproj, real, circle, special, typed, polar, quad, choose, relators, sheets
from .rows import RangeMap, RealLine, NonNegative, Probability, Interval, EmpiricalCDF, TailCDF, gpd_pwm
from .charts import (Chart, Tanh, HalfAngle, Cayley, Arctan, Napier, NapierG, convert, LOG2,
                     g_of_logn, logn_of_g, dg_dlogn)
from .charts import Probability as ProbabilityChart
from .ops import (t_of_n, n_of_t, oplus, boxplus, ominus, tpow, recip, parallel, scale, shift,
                  pair_of_n, pair_of_t, t_of_pair, logn_of_pair, pmul, padd, pdiv, ppow, pscale, precip, pparallel)
from .hyper import (NORMED, cd_prod, cd_conj, basis_squares, lift, lift_height, unlift, lift_outside,
                    lift_mul, lift_add, lift_conj, lift_neg, lift_inv, lift_div, cd_inv, cd_solve, lift_exp, lift_log, lift_pow, polar_tanh, polar_g, g_of_n, Stereo)
from .signed import signed_table, table_of, table_tensor, table_signed, table_laws, sv_of, sv_value, sv_mul, sv_add, sv_neg, sv_conj, sv_one, sv_size, sv_split, sv_factor, sv_mul_f, sv_unfactor, sv_log, sv_log_tp, sv_log_tri, sv_exp, sv_sign_abs, sv_compare
from .tri import (tri_diff, tri_scale, tri_of_t, t_of_tri, tri_of_n, n_of_tri, tri_of_logn, logn_of_tri, tri_of_pair, pair_of_tri,
                  tri_mul, tri_div, tri_add, tri_parallel, tri_pow, tri_recip)
from .triproj import tp_of_tri, tri_of_tp, t_of_tp, tp_of_t, tp_of_n, tp_mul, tp_add, tp_recip, tp_div, tp_parallel, tp_pow, tp_diff
from .real import re_of, re_value, re_folded, re_neg, re_abs, re_recip, re_mul, re_div, re_add, re_sub, re_compare
from .typed import Size, Real, Difference, difference_to_real, real_to_difference, Circle, Sign, to_float, to_float_xy, Refutable, Verifiable, implies, Statistic, truth_of_sign
from .special import lgamma, tri_gamma, tri_rgamma, sv_lgamma, tri_erf
from .circle import qd_of_xy, qd_of_angle, qd_angle, qd_xy, qd_t, qd_mul, qd_inv, qd_cexp, qd_clog
from .calculus import log_deriv_t, product_integral_t, log_deriv, ordered_exp
from .polar import PolarMap, SplitPolarMap, split_mul
from .quad import QuadPolarMap
from .choose import tail_shape, find_valley, suggest
from .relators import selfnorm_exponents, selfnorm_relation, translate, exceed
from .relators import scale as scale_chart

__version__ = "1.5.0"
