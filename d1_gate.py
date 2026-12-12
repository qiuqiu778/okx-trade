#!/usr/bin/env python3
"""d1_gate.py —— 给同步信号加「日线大方向」闸门，检验是否提升同出场下的胜率/期望。

背景：2024-12→2026-12 这段行情 BTC -57%、ETH -64%（熊市），现役 sync15 只看 1H/4H
同向，多单经常是熊市反弹 → 胜率被拖低。这里用日线 EMA20/EMA50 方向（只用已收线日线）
做闸门：side 必须和日线方向一致，否则不入场。

用 out/entry_audit.csv 的逐笔特征（59139 笔）合并日线方向后重算：
  * 全样本 / 前半段 / 后半段 的 n、胜率(TP2.5R)、R、按日 t；线上规则胜率/R/t
  * 分多空看闸门效果
输出 out/d1_gate.csv
"""
import gzip
import numpy as np
import pandas as pd

from m15_lab import SYMS_MAJOR, SYMS_ALT
from stats import stats

df = pd.read_csv("out/entry_audit.csv")
df["d1"] = np.nan
for sym in df.sym.unique():
    p = f"data15x/{sym}_15m.csv.gz"
    with gzip.open(p, "rt") as fh:
        lines = fh.read().strip().splitlines()
    rows = [ln.split(",")[:6] for ln in lines[1:] if ln.strip()]
    d = pd.DataFrame(rows, columns=["ts", "o", "h", "l", "c", "v"]).astype(float)
    d["t"] = pd.to_datetime(d["ts"].astype("int64"), unit="ms", utc=True)
    d = d.set_index("t").sort_index()
    day = d["c"].resample("1D").last().dropna()
    ema = lambda s, n: s.ewm(span=n, adjust=False).mean()
    dir1 = np.sign(ema(day, 20) - ema(day, 50)).shift(1)      # 昨天收盘算的日线方向
    dir1 = dir1.reindex(d.index, method="ffill")
    m = df.sym == sym
    ts = pd.to_datetime(df.loc[m, "ts"], unit="s", utc=True)
    df.loc[m, "d1"] = dir1.reindex(ts).values
df = df.dropna(subset=["d1"])

mid = df.ts.median()
def agg(g, label):
    if len(g) < 100:
        return None
    a = stats(g["r_tp25"].values, g["day"].values)
    b = stats(g["r_live"].values, g["day"].values)
    return dict(组=label, n=len(g), 胜率25=(g.hit_tp25 == 1).mean(),
                R25=g.r_tp25.mean(), t25=a["t_daysum"],
                胜率L=(g.r_live > 0).mean(), RL=g.r_live.mean(), tL=b["t_daysum"])

rows = []
for label, mask in [
    ("全部", df.index == df.index),
    ("日线同向", df.side * df.d1 > 0),
    ("日线反向", df.side * df.d1 < 0),
    ("日线同向+多", (df.side * df.d1 > 0) & (df.side > 0)),
    ("日线同向+空", (df.side * df.d1 > 0) & (df.side < 0)),
]:
    g = df[mask]
    rows.append(agg(g, label))
    rows.append(agg(g[g.ts < mid], label + "|前半"))
    rows.append(agg(g[g.ts >= mid], label + "|后半"))
out = pd.DataFrame([r for r in rows if r])
out.to_csv("out/d1_gate.csv", index=False)
pd.set_option("display.width", 200)
print(out.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
