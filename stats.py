"""统一统计口径：回测显著性一次算清楚（2026-12-09 复盘后抽出来）。

为什么单独一个模块：之前不同脚本对「按日聚类 t」有两种算法，同一个策略会得出
相反结论——
  * `t_daymean`：每天先算平均 R，再对天取平均。回答的是「典型一天赚不赚」，
    但信号密度低的日子被放大，在标的少、信号稀疏时极不稳定；
  * `t_daysum` ：每天把 R 加总（= 账户当天的真实盈亏口径），再对天做 t 检验。
    这才是「这个策略每天到底赚不赚钱」的正确问法。
2026-12-09 实测同一批数据：TRUMP 的 votes6 信号 t_daymean=-4.1、t_daysum=+2.8。
所以新回测一律同时输出三个口径（逐笔 / 日汇总 / 日平均），不再只报一个数。

用法：
    from stats import stats
    r = stats(rs, days)          # rs: 每笔的 R；days: 每笔所属日（可选）
    # {"n","R","win","h1","h2","t_trade","t_daysum","t_daymean"}
"""
import numpy as np

__all__ = ["tstat", "stats"]


def _clean(x):
    x = np.asarray(x, dtype=float)
    return x[np.isfinite(x)]


def tstat(x):
    """普通 t 值（均值 / 标准误），样本不足返回 0.0。"""
    x = _clean(x)
    if len(x) < 3:
        return 0.0
    sd = float(np.std(x, ddof=1))
    if sd <= 0:
        return 0.0
    return float(np.mean(x) / (sd / np.sqrt(len(x))))


def stats(rs, days=None):
    """汇总一组交易的盈亏与显著性。

    rs   : 每笔的 R（按时间顺序，h1/h2 按这个顺序切前后半段）
    days : 每笔所属的「日」编号（0,1,2...）；给了才输出日汇总/日平均 t。
    """
    r = _clean(rs)
    out = {"n": int(len(r)), "R": float(r.mean()) if len(r) else 0.0,
           "win": float((r > 0).mean()) if len(r) else 0.0,
           "t_trade": tstat(r), "h1": 0.0, "h2": 0.0,
           "t_daysum": 0.0, "t_daymean": 0.0, "ndays": 0}
    if len(r) < 2:
        return out
    mid = len(r) // 2
    out["h1"], out["h2"] = float(r[:mid].mean()), float(r[mid:].mean())
    if days is None:
        return out
    d = np.asarray(days, dtype=float)
    if len(d) != len(np.asarray(rs, dtype=float)):
        return out
    keep = np.isfinite(np.asarray(rs, dtype=float))      # 和 _clean 对齐
    d, rr = d[keep], np.asarray(rs, dtype=float)[keep]
    g = {}
    for di, ri in zip(d, rr):
        g.setdefault(int(di), []).append(float(ri))
    if len(g) < 3:
        return out
    sums = np.array([sum(v) for v in g.values()])
    means = np.array([np.mean(v) for v in g.values()])
    signs = np.array([np.mean(v) for v in g.values()])
    out["ndays"] = int(len(g))
    out["t_daysum"] = tstat(sums)
    out["t_daymean"] = tstat(means)
    out["day_win"] = float((sums > 0).mean())       # 赚钱的天数占比
    out["day_R"] = float(np.mean(sums))             # 平均一天的 R 合计
    return out
