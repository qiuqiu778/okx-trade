"""策略 B 的参数平原检验：换一组 EMA 参数，结论还成立吗？

为什么需要这一步：`portfolio_sim.py` 只验证了 EMA48/144 + 持有 24h 这一组。
如果只有这一组好看，说明它可能是巧合；如果周围一圈参数都成立，才更像真的边际。

用法：python3 b_sweep.py
输出：每个 (EMA快线, EMA慢线, 持有小时) 组合的样本内/样本外年化、夏普、最大回撤。
"""
import numpy as np

import portfolio_sim as ps

SYMS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "XRPUSDT", "BNBUSDT"]
DATA = "data"
LAG = 0
MAXPOS = 6
COST = ps.COST["taker"]          # 0.14% 来回
GRID = [(24, 72), (36, 108), (48, 144), (60, 180), (72, 216)]
HOLDS = [12, 24, 48]


def load():
    lab, why = ps.try_import_lab()
    ld1 = lab.load_1h if lab else ps._load_1h_local
    d1 = {}
    for s in SYMS:
        df, note = ld1(s, DATA)
        if df is None or "open" not in df.columns:
            print(f"  跳过 {s}: {note}")
            continue
        d1[s] = df[["open", "close"]].copy()
    syms = [s for s in SYMS if s in d1]
    P, _ = ps.build_prices(d1, syms)
    return d1, P, syms


def run_one(d1, P, syms, fast, slow, hold):
    ps.B_FAST, ps.B_SLOW, ps.B_HOLD = fast, slow, hold
    ps.B_WARMUP_BARS = 2 * slow
    acts, info = ps.build_B(d1, P, syms, LAG, MAXPOS)
    if not acts:
        return None
    sim = ps.simulate(P, acts, COST)
    mi = ps.metrics(sim, ps.PERIODS[0][1], ps.PERIODS[0][2])
    mo = ps.metrics(sim, ps.PERIODS[1][1], ps.PERIODS[1][2])
    return {"trades": info["events"], "is": mi, "oos": mo}


def main():
    d1, P, syms = load()
    if len(syms) < 2:
        print("币不足")
        return 1
    print(f"[B 参数平原] {len(syms)} 币，1h 网格 {P.index[0]:%Y-%m-%d}~{P.index[-1]:%Y-%m-%d}，"
          f"成本 taker {COST:.2f}% 来回，最多 {MAXPOS} 仓")
    print(f"{'EMA':>10} {'持有':>4} {'事件':>6} | {'样本内年化':>10} {'夏普':>6} | "
          f"{'样本外年化':>10} {'夏普':>6} {'回撤':>7}")
    print("-" * 78)
    good = []
    for fast, slow in GRID:
        for hold in HOLDS:
            r = run_one(d1, P, syms, fast, slow, hold)
            if not r or not r["is"] or not r["oos"]:
                print(f"{fast:>4}/{slow:<5} {hold:>4}h {r['trades'] if r else 0:>6}"
                      f" |    数据不足，跳过")
                continue
            i, o = r["is"], r["oos"]
            flag = ""
            # 「同一套配置在两个区间都为正 + 样本外夏普 >= 1」才算复现
            if i["ann"] > 0 and o["ann"] > 0 and o["sharpe"] >= 1.0:
                flag = "  <= 复现"
                good.append((fast, slow, hold, i, o))
            print(f"{fast:>4}/{slow:<5} {hold:>4}h {r['trades']:>6} | "
                  f"{i['ann']*100:>9.1f}% {i['sharpe']:>6.2f} | "
                  f"{o['ann']*100:>9.1f}% {o['sharpe']:>6.2f} {o['mdd']*100:>6.1f}%{flag}")
    print("-" * 78)
    if good:
        print(f"复现的组合共 {len(good)}/{len(GRID)*len(HOLDS)} 个：")
        for fast, slow, hold, i, o in good:
            print(f"  EMA{fast}/{slow} 持 {hold}h → 样本内 {i['ann']*100:+.1f}%/夏普 {i['sharpe']:.2f}，"
                  f"样本外 {o['ann']*100:+.1f}%/夏普 {o['sharpe']:.2f}")
        print("结论：如果复现的是一整片而不是孤立的点，才说明这个信号有真实边际。")
    else:
        print("没有任何一组能复现（样本内外同号 + 样本外夏普 ≥ 1）。")
        print("结论：EMA48/144 那一组的表现不能排除是巧合，不该据此放行。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
