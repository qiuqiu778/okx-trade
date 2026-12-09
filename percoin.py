#!/usr/bin/env python3
"""percoin.py —— 同一个现役信号（votes6 + TP3R）在不同币上的期望差多少。

回答「不同币是不是该配不同策略」：先看单币是否有稳定边际，
再看按币种属性（波动/流动性/趋势性）分组有没有差。
"""
import numpy as np
import pandas as pd

from m15_lab import SYMS_MAJOR, SYMS_ALT, load15, indicators
from exit_lab import votes6, entries, one


def run():
    rule = {"tp_r": 3.0}
    rows = []
    for sym in SYMS_MAJOR + SYMS_ALT:
        df = load15(sym)
        if df is None or len(df) < 3000:
            continue
        f = indicators(df)
        sig = votes6(f)
        ent = entries(f, sig)
        Rs, days = [], []
        for i, s in ent:
            out = one(f, i, s, rule)
            if out:
                Rs.append(out[0])
                days.append(i // 96)
        R = np.array(Rs)
        if len(R) < 100:
            continue
        d = pd.Series(R).groupby(days).mean()
        t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 2 and d.std() > 0 else 0
        mid = len(R) // 2
        atr = np.nanmedian(f["atr_pct"].values)
        rows.append({
            "sym": sym, "n": len(R),
            "R": R.mean(), "t_day": t, "win": (R > 0).mean(),
            "h1": R[:mid].mean(), "h2": R[mid:].mean(),
            "atr%": atr * 100,
        })
    out = pd.DataFrame(rows).sort_values("R", ascending=False)
    print("=== 同一个信号（votes6, TP3R, 1R 止损）逐币期望：12 币 × 2 年 15m，扣 9bp ===")
    print(out.to_string(index=False, float_format=lambda x: f"{x:+.3f}"))
    both = out[(out.h1 > 0) & (out.h2 > 0)]
    print(f"\n前后两段都为正的币: {list(both.sym)}")


if __name__ == "__main__":
    run()
