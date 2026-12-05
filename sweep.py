"""参数扫描：按样本外表现选参，重点看两个币种是否都成立。

排序原则：先看 25-26 样本外（两个币种都要能打），再看全样本，
最后才参考样本内——样本内挑出来的最优参数通常就是过拟合。
"""
import itertools

import pandas as pd

import data
from engine import Broker, run
from strategies import Grid, EMACross

CASH = 10_000.0
IS_END = pd.Timestamp("2024-12-31 23:00", tz="UTC")
OOS_ST = pd.Timestamp("2025-01-01", tz="UTC")


def resample(df, rule):
    return df.resample(rule).agg({
        "open": "first", "high": "max", "low": "min",
        "close": "last", "volume": "sum", "quote_volume": "sum",
    }).dropna()


def go(df, fund, factory):
    broker = Broker(cash=CASH)
    return run(df, factory(), broker, fund)


def slice3(df, fund):
    return {
        "full": (df, fund),
        "is": (df.loc[:IS_END], fund.loc[:IS_END]),
        "oos": (df.loc[OOS_ST:], fund.loc[OOS_ST:]),
    }


def main():
    cache = {}
    for sym in ["BTCUSDT", "ETHUSDT"]:
        df = data.load_klines(sym)
        fund = data.load_funding(sym)
        cache[sym] = {"1h": (df, fund), "4h": (resample(df, "4h"), fund)}

    # ---------- 网格 ----------
    rows = []
    for sym in cache:
        for n, warm_d, stop in itertools.product([12, 24, 40], [30], [0.10, 0.15, 0.30]):
            df, fund = cache[sym]["1h"]
            segs = slice3(df, fund)
            r = {}
            for tag, (d, f) in segs.items():
                x = go(d, f, lambda: Grid(n_grids=n, warmup=int(warm_d*24),
                                          init_frac=0.5, stop_breakout=stop,
                                          reanchor=True, cooldown=24*5))
                r[tag] = x
            rows.append({
                "sym": sym, "n": n, "stop": stop,
                "is": r["is"].stats["total_return"], "oos": r["oos"].stats["total_return"],
                "full": r["full"].stats["total_return"],
                "oos_mdd": r["oos"].stats["max_dd"],
                "full_mdd": r["full"].stats["max_dd"],
                "fills": r["full"].fills,
            })
    g = pd.DataFrame(rows)
    piv = g.pivot_table(index=["n", "stop"], columns="sym",
                        values=["is", "oos", "full"], aggfunc="first")
    print("\n=== 网格：BTC / ETH 各期收益 ===")
    with pd.option_context("display.width", 160, "display.float_format", "{:+.1%}".format):
        print(piv)

    # 稳健性：两币种 OOS 都为正
    ok = g.pivot_table(index=["n", "stop"], columns="sym", values="oos", aggfunc="first")
    both = ok.dropna()
    both = both[(both > 0).all(axis=1)]
    print("\n两币种样本外都为正的网格参数:", list(both.index) or "无")

    # ---------- 均线 4h ----------
    print("\n=== 均线（4h，降低噪音） ===")
    rows = []
    for sym in cache:
        df, fund = cache[sym]["4h"]
        segs = slice3(df, fund)
        for fast, slow, band in itertools.product([12, 24, 48], [72, 144], [0.0, 0.01]):
            if fast >= slow:
                continue
            r = {tag: go(d, f, lambda: EMACross(fast=fast, slow=slow, band=band))
                 for tag, (d, f) in segs.items()}
            rows.append({"sym": sym, "fast": fast, "slow": slow, "band": band,
                         "is": r["is"].stats["total_return"],
                         "oos": r["oos"].stats["total_return"],
                         "full": r["full"].stats["total_return"],
                         "full_mdd": r["full"].stats["max_dd"]})
    e = pd.DataFrame(rows)
    with pd.option_context("display.width", 160, "display.float_format", "{:+.1%}".format):
        print(e.pivot_table(index=["fast", "slow", "band"], columns="sym",
                            values=["oos", "full"], aggfunc="first"))


if __name__ == "__main__":
    main()
