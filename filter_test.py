#!/usr/bin/env python3
"""filter_test.py —— 用 entry_audit 的逐笔特征表测「入场过滤规则」，前后半段样本外检验。

用户 2026-12-12：「胜率低就是信号/入场的问题」。entry_audit 证明同一出场下不同入场
确实有差别（方向、时段、离慢均线距离、布林位置、量能）。这里把候选规则逐个测：
全样本 + 前后半段 + 三档止盈（1R/2R/2.5R）下的胜率与期望，只有两段都同向的才采纳。

用法：python3 filter_test.py
"""
import numpy as np
import pandas as pd

from stats import stats

df = pd.read_csv("out/entry_audit.csv")
df["qbb"] = np.where(df["side"] > 0, df["bbp"], 1 - df["bbp"])   # 方向调整后布林位置
df["qrange"] = np.where(df["side"] > 0, df["q20"], 1 - df["q20"])
day_mid = df["day"].quantile(0.5)


def agg(g):
    if len(g) < 100:
        return None
    s25 = stats(g["r_tp25"].values, g["day"].values)
    s10 = stats(g["r_tp10"].values, g["day"].values)
    sl = stats(g["r_live"].values, g["day"].values)
    return dict(n=len(g), win25=float((g["hit_tp25"] == 1).mean()),
                R25=float(g["r_tp25"].mean()), t25=s25["t_daysum"],
                win10=float((g["hit_tp10"] == 1).mean()), R10=float(g["r_tp10"].mean()),
                winL=float(g["win_live"].mean()), RL=float(g["r_live"].mean()),
                tL=sl["t_daysum"])


GATES = {
    "基线": lambda d: d.index == d.index,
    "慢均线同向 ext48>0": lambda d: d["ext48"] > 0,
    "慢均线同向 ext48>0.5": lambda d: d["ext48"] > 0.5,
    "布林不追极端 qbb<0.9": lambda d: d["qbb"] < 0.9,
    "布林不追极端 qbb<0.85": lambda d: d["qbb"] < 0.85,
    "量比>1.0": lambda d: d["vol_r"] > 1.0,
    "量比>1.2": lambda d: d["vol_r"] > 1.2,
    "跳过 8-10/18-20 点": lambda d: ~d["hour"].isin([8, 9, 10, 18, 19, 20]),
    "只做 4-7/11-12/21 点": lambda d: d["hour"].isin([4, 5, 6, 7, 11, 12, 21]),
    "跳过周一/周二": lambda d: ~d["wd"].isin([0, 2]),
    "只做空": lambda d: d["side"] < 0,
    "只做多": lambda d: d["side"] > 0,
    "comb1 慢均线+布林": lambda d: (d["ext48"] > 0) & (d["qbb"] < 0.9),
    "comb2 +量比": lambda d: (d["ext48"] > 0) & (d["qbb"] < 0.9) & (d["vol_r"] > 1.0),
    "comb3 +时段": lambda d: (d["ext48"] > 0) & (d["qbb"] < 0.9) & (d["vol_r"] > 1.0)
                            & (~d["hour"].isin([8, 9, 10, 18, 19, 20])),
    "comb4 +跳过周一周二": lambda d: (d["ext48"] > 0) & (d["qbb"] < 0.9) & (d["vol_r"] > 1.0)
                                  & (~d["hour"].isin([8, 9, 10, 18, 19, 20]))
                                  & (~d["wd"].isin([0, 2])),
    "多单comb2": lambda d: (d["ext48"] > 0) & (d["qbb"] < 0.9) & (d["vol_r"] > 1.0) & (d["side"] > 0),
    "空单comb2": lambda d: (d["ext48"] > 0) & (d["qbb"] < 0.9) & (d["vol_r"] > 1.0) & (d["side"] < 0),
    "多单+时段": lambda d: (d["ext48"] > 0) & (d["qbb"] < 0.9) & (d["side"] > 0)
                          & (~d["hour"].isin([8, 9, 10, 18, 19, 20])),
    "空单+时段": lambda d: (d["ext48"] > 0) & (d["qbb"] < 0.9) & (d["side"] < 0)
                          & (~d["hour"].isin([8, 9, 10, 18, 19, 20])),
}

rows = []
for name, fn in GATES.items():
    m = fn(df)
    g = df[m]
    a = agg(g)
    if a is None:
        print(f"{name}: 样本不足 {len(g)}")
        continue
    h1 = agg(df[m & (df["day"] < day_mid)])
    h2 = agg(df[m & (df["day"] >= day_mid)])
    rows.append({"gate": name, **{f"full_{k}": v for k, v in a.items()},
                 **{f"h1_{k}": v for k, v in (h1 or {}).items()},
                 **{f"h2_{k}": v for k, v in (h2 or {}).items()}})

rep = pd.DataFrame(rows)
rep.to_csv("out/filter_test.csv", index=False)
pd.set_option("display.width", 250)
cols = ["gate", "full_n", "full_win25", "full_R25", "full_t25",
        "full_winL", "full_RL", "full_tL",
        "h1_R25", "h2_R25", "h1_winL", "h2_winL", "h1_RL", "h2_RL"]
print(rep[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
