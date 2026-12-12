#!/usr/bin/env python3
"""combined_gate.py —— 日线方向闸门 × 时段 × 量能的组合检验 + walk-forward。

用 out/entry_audit.csv + d1_gate 算出的日线方向：
  1) 单闸门/组合 的全样本、前后半段指标
  2) walk-forward：前半段选「好时段」→ 后半段验证
  3) 日线闸门的逐币一致性
输出 out/combined_gate.csv
"""
import numpy as np
import pandas as pd

from stats import stats

df = pd.read_csv("out/entry_audit.csv")
df["d1"] = np.nan
import gzip
for sym in df.sym.unique():
    with gzip.open(f"data15x/{sym}_15m.csv.gz", "rt") as fh:
        lines = fh.read().strip().splitlines()
    rows = [ln.split(",")[:6] for ln in lines[1:] if ln.strip()]
    d = pd.DataFrame(rows, columns=["ts", "o", "h", "l", "c", "v"]).astype(float)
    d["t"] = pd.to_datetime(d["ts"].astype("int64"), unit="ms", utc=True)
    d = d.set_index("t").sort_index()
    day = d["c"].resample("1D").last().dropna()
    ema = lambda s, n: s.ewm(span=n, adjust=False).mean()
    dir1 = np.sign(ema(day, 20) - ema(day, 50)).shift(1).reindex(d.index, method="ffill")
    m = df.sym == sym
    ts = pd.to_datetime(df.loc[m, "ts"], unit="s", utc=True)
    df.loc[m, "d1"] = dir1.reindex(ts).values
df = df.dropna(subset=["d1"])
df["qbb"] = np.where(df.side > 0, df.bbp, 1 - df.bbp)
mid = df.ts.median()

def agg(g):
    if len(g) < 100:
        return None
    a = stats(g.r_tp25.values, g.day.values)
    b = stats(g.r_live.values, g.day.values)
    return dict(n=len(g), win25=(g.hit_tp25 == 1).mean(), R25=g.r_tp25.mean(),
                t25=a["t_daysum"], winL=(g.r_live > 0).mean(), RL=g.r_live.mean(),
                tL=b["t_daysum"])

def show(name, mask):
    g = df[mask]
    a = agg(g); h1 = agg(df[mask & (df.ts < mid)]); h2 = agg(df[mask & (df.ts >= mid)])
    if not a:
        print(name, "样本不足"); return None
    r = {"gate": name, **{f"full_{k}": v for k, v in a.items()},
         **{f"h1_{k}": v for k, v in (h1 or {}).items()},
         **{f"h2_{k}": v for k, v in (h2 or {}).items()}}
    print(f"{name:34} n={a['n']:6d} win25={a['win25']:.1%} R25={a['R25']:+.3f} "
          f"t25={a['t25']:+.2f} | winL={a['winL']:.1%} RL={a['RL']:+.3f} tL={a['tL']:+.2f}"
          f" | h1R={r.get('h1_R25', float('nan')):+.3f} h2R={r.get('h2_R25', float('nan')):+.3f}")
    return r

rows = []
base = df.index == df.index
rows.append(show("基线", base))
d1 = df.side * df.d1 > 0
rows.append(show("日线同向", d1))
rows.append(show("日线同向+跳过8-10/18-20", d1 & ~df.hour.isin([8, 9, 10, 18, 19, 20])))
rows.append(show("日线同向+只做4-7/11-12/21", d1 & df.hour.isin([4, 5, 6, 7, 11, 12, 21])))
rows.append(show("日线同向+量比>1", d1 & (df.vol_r > 1.0)))
rows.append(show("日线同向+布林<0.9", d1 & (df.qbb < 0.9)))
rows.append(show("日线同向+跳过8-10/18-20+量比>1",
                 d1 & ~df.hour.isin([8, 9, 10, 18, 19, 20]) & (df.vol_r > 1.0)))
rows.append(show("日线同向+4-7/11-12/21+量比>1",
                 d1 & df.hour.isin([4, 5, 6, 7, 11, 12, 21]) & (df.vol_r > 1.0)))

# walk-forward 时段：前半段按小时 R25 排名选前 12 小时，后半段验证
h1h = df[df.ts < mid].groupby("hour").r_tp25.agg(["size", "mean"])
good_hours = h1h[h1h["size"] > 300].sort_values("mean", ascending=False).head(12).index.tolist()
print("\n前半段选出的时段:", sorted(good_hours))
rows.append(show("日线同向+WF时段", d1 & df.hour.isin(good_hours)))

# 逐币日线闸门一致性
print("\n-- 日线同向 逐币 --")
for sym, g in df.groupby("sym"):
    a = agg(g[d1.loc[g.index]]); b = agg(g)
    if a and b:
        print(f"{sym:9} n={a['n']:5d} win25={a['win25']:.1%} R25={a['R25']:+.3f} "
              f"(基线R25={b['R25']:+.3f}, winL={a['winL']:.1%} RL={a['RL']:+.3f})")

pd.DataFrame([r for r in rows if r]).to_csv("out/combined_gate.csv", index=False)
