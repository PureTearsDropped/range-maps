# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""range_maps — 値域ごとに値を区間 (1, e) へ写す道具（k・n・f の三つの顔、値域の行、分布の扱い、関係子の側）。"""
from .faces import (LOG2, E, g_of_logn, logn_of_g, dg_dlogn, n_of_k, k_of_n, g_of_n, f_of_n,
                    g_of_k, f_of_k, n_of_f, k_of_f)
from .rows import (RangeMap, RealLine, Positive, NonNegative, Probability, Interval,
                   EmpiricalCDF, TailCDF, gpd_pwm)
from .choose import tail_shape, find_valley, suggest
from . import targets
from .targets import Target, Napier, NapierG, Tanh, Arctan, HalfAngle, Cayley, convert
from .targets import Probability as ProbabilityTarget
from .polar import PolarMap, SplitPolarMap, split_mul
from .direction import polar_g, polar_tanh, Lift, Stereo
from .quad import QuadPolarMap, cd_prod, basis_squares
from .relators import (selfnorm_exponents, selfnorm_relation, conjugate, translate_f, scale_f, exceed)

__version__ = "0.7.0"
