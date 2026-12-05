# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""分布を見て行を選ぶ手がかり — 裾の形（端があるか）と、山の数。

経験（玩具の課題での比較）からの目安:
  ・裾が切れる量（一様・J 字形・山の頂上）→ 累積分布（EmpiricalCDF / TailCDF）がよい
  ・重い裾の量（パレート・新記録が出続ける）→ 分布で写すと疎な裾を押し縮めすぎる。中央値だけで尺度を決める NonNegative がよい
  ・ふた山 → 累積分布で写すと一山になり、山が半々なら谷が基準 t = 0（どちらとも言えない）に来る
これは決まりではなく目安。suggest は理由も返す。
"""
import numpy as np
from .rows import gpd_pwm, NonNegative, TailCDF, EmpiricalCDF, RealLine


def tail_shape(data, side='hi', tail=0.1):
    """裾の形の母数 ξ と端の推定。ξ < 0: 有限の端, ξ ≈ 0: 指数的に細る, ξ > 0: 重い裾（端は ∞）。"""
    d = np.sort(np.asarray(data, dtype=np.float64).ravel())
    if side == 'hi':
        u = np.quantile(d, 1 - tail); xi, sg = gpd_pwm(d[d > u] - u); end = u - sg / xi if xi < 0 else np.inf
    else:
        u = np.quantile(d, tail); xi, sg = gpd_pwm(u - d[d < u]); end = u + sg / xi if xi < 0 else -np.inf
    return dict(xi=float(xi), sigma=float(sg), threshold=float(u), end=float(end))


def find_valley(data, bins=60, smooth=5, min_depth=0.5):
    """二つの大きな山のあいだの谷。山が一つ（または谷が浅い: 谷の高さ > min_depth × 低い方の山）なら None。"""
    d = np.asarray(data, dtype=np.float64).ravel()
    h, ed = np.histogram(d, bins=bins); hs = np.convolve(h, np.ones(smooth) / smooth, 'same')
    pk = [i for i in range(1, bins - 1) if hs[i] >= hs[i - 1] and hs[i] >= hs[i + 1] and hs[i] > 0]
    if len(pk) < 2: return None
    p1, p2 = sorted(sorted(pk, key=lambda i: -hs[i])[:2])
    v = p1 + int(np.argmin(hs[p1:p2 + 1]))
    if hs[v] > min_depth * min(hs[p1], hs[p2]): return None
    return float((ed[v] + ed[v + 1]) / 2)


def suggest(data):
    """行の候補と理由を返す（目安）。"""
    d = np.asarray(data, dtype=np.float64).ravel()
    hi, lo = tail_shape(d, 'hi'), tail_shape(d, 'lo')
    valley = find_valley(d)
    if d.min() > 0 and hi['xi'] > 0.1:
        return NonNegative().fit(d), f"正の量で上の裾が重い（ξ = {hi['xi']:.2f} > 0, 端は ∞）→ 中央値で尺度を決める NonNegative"
    if hi['xi'] < 0 and lo['xi'] < 0:
        why = f"両側の裾が切れる（ξ 上 {hi['xi']:.2f}, 下 {lo['xi']:.2f}, 推定した端 [{lo['end']:.3g}, {hi['end']:.3g}]）→ TailCDF"
        if valley is not None: why += f"。ふた山（谷 ≈ {valley:.3g}）: 累積分布で一山になる"
        return TailCDF().fit(d), why
    if valley is not None:
        return EmpiricalCDF().fit(d), f"ふた山（谷 ≈ {valley:.3g}）→ 累積分布で一山に"
    return RealLine().fit(d), f"裾は切れず重くもない（ξ 上 {hi['xi']:.2f}, 下 {lo['xi']:.2f}）→ RealLine（中央値と四分位）"
