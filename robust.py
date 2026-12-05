"""稳健性检验：参数邻域 + 多币种。

如果收益只在一组特定参数上出现，就是过拟合；如果周围一片都不错，
才说明信号本身有效。
"""
import pandas as pd

import data
from engine import Broker, run
from strategies import EMACross
from sweep import resample

CASH = 10_000.0
SYMS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT"]
PARAMS = [(36, 108), (48, 144), (60, 180), (72, 216), (96, 288)]


def table():
    rows = []
    for sym in SYMS:
        df = resample(data.load_klines(sym), "4h")
        fund = data.load_funding(sym)
        for fast, slow in PARAMS:
            x = run(df, EMACross(fast=fast, slow=slow, band=0.0, delay=True),
                    Broker(cash=CASH), fund)
            rows.append({
                "sym": sym, "fast": fast, "slow": slow,
                "total": x.stats["total_return"],
                "mdd": x.stats["max_dd"],
                "sharpe": x.stats["sharpe"],
                "fills": x.fills,
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    t = table()
    print("=== 各币种 × 各参数：全样本总收益 ===")
    p = t.pivot_table(index="sym", columns=["fast", "slow"], values="total")
    with pd.option_context("display.width", 200, "display.float_format", "{:+.1%}".format):
        print(p)

    print("\n=== 同一参数跨币种 ===")
    q = t.pivot_table(index=["fast", "slow"], values=["total", "sharpe"], aggfunc="median")
    with pd.option_context("display.float_format", "{:+.2f}".format):
        print(q)

    print("\n=== 各策略在几个币种上都为正的比例 ===")
    for (f, s), g in t.groupby(["fast", "slow"]):
        pos = (g["total"] > 0).sum()
        print(f"  {f:>3}/{s:<3}  正收益 {pos}/{len(g)}  中位收益 {g['total'].median():+.1%}")
