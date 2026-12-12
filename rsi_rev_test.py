#!/usr/bin/env python3
"""rsi_rev_test.py —— 要不要「RSI 超卖做多 / 超买做空」？用数据回答。

现役 sync15 是趋势跟随：RSI 只做「不追高/不杀低」的门（多单 RSI>72 挡、空单 RSI<28 挡）。
用户问的「超卖做多、超买做空」是均值回归，方向相反，必须单独验证。

三个口径（同一批 12 币 × 2 年 15m、成本 9bp、按日聚类 t）：
  A 纯反转：RSI 上穿 30 做多 / 下穿 70 做空（跌深买、涨高卖）
  B 顺势抄底：A + 1H/4H/日线同向 + ADX≥12 + 时段白名单（趋势里买回踩）
  C 现役基线（sync15 need5/6 + 新闸门），作对照
出场统一：止损 3.5×ATR clamp[0.6%,3%]、TP 1R/1.5R/2R、持满 96 根。
"""
import gzip
import numpy as np
import pandas as pd

import m15_sig as S
import sync15_lab as LAB
from m15_lab import SYMS_MAJOR, SYMS_ALT, load15
from stats import stats

START = 240
HOLD = 96
CFG = {**S.P, **LAB.GATES, "signal_set": "sync15", "sync15_need": 5,
       "sync15_min_valid": 5, "htf_mode": "both",
       "hours_skip": (22, 23, 1, 13, 9, 10, 17, 18, 19, 20)}


def _daily_dir(sym, d):
    day = d["close"].resample("1D").last().dropna()
    ema = lambda s, n: s.ewm(span=n, adjust=False).mean()
    return np.sign(ema(day, 20) - ema(day, 50)).shift(1).reindex(d.index, method="ffill")


def tp_run(o, h, l, c, j, side, p0, sl_pct, tp_r):
    n = len(o)
    sl_p = p0 * (1 - side * sl_pct)
    tp_p = p0 * (1 + side * sl_pct * tp_r)
    cost = 0.0009 / sl_pct
    for k in range(j, min(j + HOLD, n)):
        if side > 0:
            if l[k] <= sl_p:
                return ((min(o[k], sl_p) / p0 - 1) / sl_pct - cost, -1)
            if h[k] >= tp_p:
                return ((max(o[k], tp_p) / p0 - 1) / sl_pct - cost, 1)
        else:
            if h[k] >= sl_p:
                return ((1 - max(o[k], sl_p) / p0) / sl_pct - cost, -1)
            if l[k] <= tp_p:
                return ((1 - min(o[k], tp_p) / p0) / sl_pct - cost, 1)
    k = min(j + HOLD, n) - 1
    return (side * (c[k] / p0 - 1) / sl_pct - cost, 0)


def run(ncoins=12):
    syms = (SYMS_MAJOR + SYMS_ALT)[:ncoins]
    rows = []
    for sym in syms:
        df = load15(sym)
        if df is None or len(df) < 3000:
            continue
        d = df.rename(columns={"o": "open", "h": "high", "l": "low",
                               "c": "close", "v": "volume"})
        d = d[["open", "high", "low", "close", "volume"]]
        f = S.build(d)
        o, h, l, c = (f[k].values for k in ("o", "h", "l", "c"))
        ap = f["atr_pct"].values
        rsi = f["rsi"].values
        adx = f["adx"].values
        h1, h4 = f["htf"].values, f["htf4"].values
        hr = f.index.hour.values
        d1 = _daily_dir(sym, d).values
        ts = (f.index - pd.Timestamp("1970-01-01", tz="UTC")).total_seconds().values
        side_base = LAB.side_of(f, CFG)
        n = len(f)
        allowed_h = ~np.isin(hr, list(CFG["hours_skip"]))
        for i in range(START, n - 2):
            sl_pct = min(max(3.5 * ap[i], 0.006), 0.030)
            if not np.isfinite(sl_pct) or sl_pct <= 0:
                continue
            # A 纯反转：RSI 上穿 30 / 下穿 70
            sigs = {}
            if rsi[i - 1] < 30 <= rsi[i]:
                sigs["A纯反转"] = 1
            if rsi[i - 1] > 70 >= rsi[i]:
                sigs["A纯反转"] = -1
            # B 顺势抄底：A + 1H/4H/日线同向 + ADX + 时段
            if sigs.get("A纯反转"):
                sd = sigs["A纯反转"]
                if (h1[i] * sd > 0 and h4[i] * sd > 0 and np.isfinite(d1[i])
                        and d1[i] * sd > 0 and adx[i] >= 12 and allowed_h[i]):
                    sigs["B顺势抄底"] = sd
            # C 基线：现役信号（用于对照同一段行情）
            if side_base[i] != 0:
                sigs["C基线"] = int(side_base[i])
            for name, sd in sigs.items():
                for tp in (1.0, 1.5, 2.0, 2.5):
                    R, hit = tp_run(o, h, l, c, i + 1, sd, o[i + 1], sl_pct, tp)
                    rows.append({"sym": sym, "ts": ts[i], "day": int(ts[i] // 86400),
                                 "variant": name, "side": sd, "tp": tp,
                                 "r": R, "hit": hit})
        print(f"  {sym:9} 完成", flush=True)
    return pd.DataFrame(rows)


def main():
    df = run()
    df.to_csv("out/rsi_rev_test.csv", index=False)
    mid = df.ts.median()
    rep = []
    for (v, tp), g in df.groupby(["variant", "tp"]):
        a = stats(g["r"].values, g["day"].values)
        h1 = stats(g[g.ts < mid]["r"].values, g[g.ts < mid]["day"].values)
        h2 = stats(g[g.ts >= mid]["r"].values, g[g.ts >= mid]["day"].values)
        rep.append({"方案": v, "TP": tp, "n": len(g),
                    "胜率": (g["r"] > 0).mean(), "每笔R": g["r"].mean(),
                    "t": a["t_daysum"],
                    "前半R": h1["R"] if len(g[g.ts < mid]) else 0,
                    "后半R": h2["R"] if len(g[g.ts >= mid]) else 0})
    out = pd.DataFrame(rep)
    pd.set_option("display.width", 220)
    print(out.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
