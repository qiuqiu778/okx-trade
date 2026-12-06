"""对参数平原里跑出来的最优组做细查：EMA24/72、持 48h。

要回答三件事：
  1. 半年切片是不是稳定（还是靠一两个季度撑起来的）
  2. 多空两端各自的表现（如果只有多头赚，那它就是牛市贝塔的伪装）
  3. 和「6 币等权买入持有」比，到底有没有超额

用法：python3 b_detail.py [--fast 24] [--slow 72] [--hold 48]
"""
import argparse

import numpy as np
import pandas as pd

import portfolio_sim as ps

SYMS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "XRPUSDT", "BNBUSDT"]
DATA = "data"
COST = ps.COST["taker"]
MAXPOS = 6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", type=int, default=24)
    ap.add_argument("--slow", type=int, default=72)
    ap.add_argument("--hold", type=int, default=48)
    a = ap.parse_args()

    lab, _ = ps.try_import_lab()
    ld1 = lab.load_1h if lab else ps._load_1h_local
    d1 = {}
    for s in SYMS:
        df, note = ld1(s, DATA)
        if df is None or "open" not in df.columns:
            print(f"跳过 {s}: {note}")
            continue
        d1[s] = df[["open", "close"]].copy()
    syms = [s for s in SYMS if s in d1]
    P, _ = ps.build_prices(d1, syms)

    ps.B_FAST, ps.B_SLOW, ps.B_HOLD = a.fast, a.slow, a.hold
    ps.B_WARMUP_BARS = 2 * a.slow
    acts, info = ps.build_B(d1, P, syms, 0, MAXPOS)
    sim = ps.simulate(P, acts, COST)

    print(f"[配置] EMA{a.fast}/{a.slow} 持 {a.hold}h，{len(syms)} 币，成本 taker {COST:.2f}% 来回")
    print(f"[事件] {info['note']}")
    for name, st, en in ps.PERIODS:
        m = ps.metrics(sim, st, en)
        if not m:
            print(f"  {name}: 数据不足")
            continue
        print(f"  {name} {st}~{en}: 年化 {m['ann']*100:+.1f}% 夏普 {m['sharpe']:.2f} "
              f"回撤 {m['mdd']*100:.1f}% 日胜率 {m['win']:.1f}% "
              f"空仓 {m['flat']:.0f}% 均敞口 {m['avg_gross']*100:.1f}%")

    # ---- 半年切片 ----
    eq = sim["eq"].resample("1D").last().dropna()
    print("\n[半年切片] 按半年统计年化收益 / 夏普：")
    idx = eq.index
    start = idx[0]
    edges = pd.date_range(start, idx[-1], freq="6MS")
    edges = sorted(set([start] + list(edges) + [idx[-1]]))
    bad = 0
    for i in range(len(edges) - 1):
        s0, e0 = edges[i], edges[i + 1]
        seg = eq.loc[s0:e0]
        if len(seg) < 60:
            continue
        r = seg.pct_change().dropna().to_numpy(float)
        if len(r) < 20 or np.std(r) == 0:
            continue
        ann = float(np.prod(1 + r) ** (365.0 / len(r)) - 1)
        sh = float(np.mean(r) / np.std(r, ddof=1) * np.sqrt(365))
        flag = ""
        if ann < 0:
            bad += 1
            flag = "  <- 负"
        print(f"  {s0:%Y-%m-%d} ~ {e0:%Y-%m-%d}  年化 {ann*100:+7.1f}%  夏普 {sh:+.2f}{flag}")
    print(f"  负半年 {bad} 个")

    # ---- 多空拆分 ----
    print("\n[多空拆分] 逐笔口径（含 0.14% 来回成本）：")
    for pname, st, en in ps.PERIODS:
        for d, dname in ((1, "只多"), (-1, "只空"), (0, "合计")):
            t = ps.trade_stats_B(P, info["trades"], syms, COST,
                                 pd.Timestamp(st, tz='UTC'), pd.Timestamp(en, tz='UTC'), d)
            if not t:
                print(f"  {pname} {dname}: 样本不足")
                continue
            print(f"  {pname} {dname}: {t['n']:>4} 笔 均值 {t['mean']:+.2f}% "
                  f"胜率 {t['win']:.0f}% t {t['t']:+.2f}")

    # ---- 对照基准 ----
    print("\n[对照] 6 币等权买入持有（同样的成本口径）：")
    for pname, st, en in ps.PERIODS:
        b = ps.bench_6ew(P, syms, st, en, COST)
        if b:
            print(f"  {pname}: 年化 {b['ann']*100:+.1f}% 夏普 {b['sharpe']:.2f} 回撤 {b['mdd']*100:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
