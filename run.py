"""跑回测：网格 / 均线信号 / 买入持有，样本内 + 样本外分开看。"""
import json
import os
import sys

import numpy as np
import pandas as pd

import data
from engine import Broker, BuyHold, run, metrics
from strategies import Grid, EMACross

CASH = 10_000.0
OUT = "out"


def evaluate(df, funding, factory, label):
    broker = Broker(cash=CASH)
    strat = factory()
    res = run(df, strat, broker, funding)
    res.name = label
    return res


def row(res, rf=0.02):
    s = res.stats
    win = 0.0
    if len(res.realized):
        win = float((res.realized > 0).mean())
    return {
        "策略": res.name,
        "总收益": f"{s['total_return']:+.1%}",
        "年化": f"{s['cagr']:+.1%}",
        "最大回撤": f"{s['max_dd']:.1%}",
        "Sharpe": f"{s['sharpe']:.2f}",
        "Calmar": f"{s['calmar']:.2f}",
        "交易笔数": res.fills,
        "平仓胜率": f"{win:.0%}" if len(res.realized) else "-",
        "手续费": f"{res.fee:,.0f}",
        "资金费": f"{res.funding:+,.0f}",
        "期末权益": f"{s['final_equity']:,.0f}",
    }


def build(sym):
    df = data.load_klines(sym)
    fund = data.load_funding(sym)
    # 不 ffill：只保留真实结算点，交给引擎按时间戳精确匹配
    return df, fund


def main():
    os.makedirs(OUT, exist_ok=True)
    out = {}
    for sym in ["BTCUSDT", "ETHUSDT"]:
        df, fund = build(sym)
        print(f"\n{'='*72}\n{sym}  1h  {df.index[0]:%Y-%m-%d} → {df.index[-1]:%Y-%m-%d}  "
              f"{len(df)} bars  价 {df['close'].iloc[-1]:,.0f}\n{'='*72}")

        splits = {
            "全样本": (df.index[0], df.index[-1]),
            "样本内 23-24": (df.index[0], pd.Timestamp("2024-12-31 23:00", tz="UTC")),
            "样本外 25-26": (pd.Timestamp("2025-01-01", tz="UTC"), df.index[-1]),
        }
        rows = []
        store = {}
        for tag, (a, b) in splits.items():
            sub = df.loc[a:b]
            fsub = fund.loc[a:b]
            if len(sub) < 500:
                continue
            res = [
                evaluate(sub, fsub, lambda: BuyHold(), f"{tag} | 买入持有"),
                evaluate(sub, fsub, lambda: Grid(n_grids=24, warmup=24*30, init_frac=0.5,
                                                stop_breakout=0.15), f"{tag} | 网格 24档 15%止损"),
                evaluate(sub, fsub, lambda: Grid(n_grids=40, warmup=24*30, init_frac=0.3,
                                                stop_breakout=0.20), f"{tag} | 网格 40档 20%止损"),
                evaluate(sub, fsub, lambda: EMACross(fast=24, slow=96, band=0.002),
                         f"{tag} | 均线 24/96 多空"),
                evaluate(sub, fsub, lambda: EMACross(fast=12, slow=48, band=0.003,
                                                    atr_n=14, atr_mult=2.0),
                         f"{tag} | 均线 12/48 +2ATR止损"),
            ]
            for r in res:
                print(f"  {r!r:60s} 交易{r.fills:>4}")
                rows.append(row(r))
            store[tag] = {r.name: r for r in res}

        pd.DataFrame(rows).to_csv(f"{OUT}/{sym}_summary.csv", index=False)
        out[sym] = {
            "period": [str(df.index[0].date()), str(df.index[-1].date())],
            "close": {"first": float(df["close"].iloc[0]), "last": float(df["close"].iloc[-1])},
            "rows": rows,
        }

        # 给前端画图：全样本三条权益曲线按周降采样 + 月度收益
        if "全样本" in store:
            eqs = {k: v.equity for k, v in store["全样本"].items()}
            monthly = {}
            for k, v in store["全样本"].items():
                e = v.equity.resample("MS").last()
                monthly[k] = (e.pct_change().dropna() * 100).round(2)
            out[sym]["monthly"] = {k: {str(i.date()): float(x) for i, x in v.items()}
                                   for k, v in monthly.items()}

    with open(f"{OUT}/results.json", "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=str)
    print(f"\n已写出 {OUT}/results.json")


if __name__ == "__main__":
    main()
