#!/usr/bin/env python3
"""bt_alt.py —— 「推翻现有体系」候选：三种和 15m 多指标共振完全不同的做法。

用户 2026-12-13 晚：「你应该查看更好的交易策略，必要可以推翻现在的体系」。
现有体系的短板：15m 单币择时，扣 9bp 后只剩 +0.1R 级的微弱优势，且笔数受门槛限制。
这里测三种不同结构：

  S1 横截面动量（市场中性）：12 币按过去 L 小时涨幅排名，做多前 K、做空后 K，
     每 H 小时轮换。多空对冲掉大盘方向，收益来自「强的继续强」。
     成本按每腿每次轮换 9bp 往返扣。
  S2 布林挤压突破：布林带宽处于近 96 根最低 20% 分位（能量压缩）后，
     收盘突破上/下轨 → 顺势入场，3R 止盈、3.5×ATR 止损。
  S3 1H 趋势（EMA20/50）：把周期抬到 1H，用同一套止损/止盈口径，看降频换质量值不值。

口径：12 币 2 年 15m 数据（S1/S3 重采样到 1H），信号只用已收线 bar，扣 9bp。
输出：out/bt_alt.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import exit_lab as CL
from m15_lab import SYMS_ALT, SYMS_MAJOR, load15
from stats import stats

COST = 0.0009


def load_all():
    out = {}
    for sym in SYMS_MAJOR + SYMS_ALT:
        df = load15(sym)
        if df is not None and len(df) > 3000:
            out[sym] = df
    return out


def to1h(df):
    d = df.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
    return d.resample("1h").agg({"open": "first", "high": "max",
                                 "low": "min", "close": "last", "volume": "sum"}).dropna()


# ---------------------------------------------------------------- S1 横截面动量
def cs_momentum(data):
    closes = pd.DataFrame({s: to1h(df)["close"] for s, df in data.items()}).dropna()
    ret = closes.pct_change()
    rows = []
    for L in (12, 24, 72):
        for H in (4, 12, 24):
            for K in (2, 3):
                score = closes.pct_change(L)
                periods = []
                for i in range(L, len(closes) - H, H):
                    sc = score.iloc[i].dropna()
                    if len(sc) < 8:
                        continue
                    top = sc.nlargest(K).index
                    bot = sc.nsmallest(K).index
                    if len(top) < K or len(bot) < K:
                        continue
                    fwd = closes.iloc[i + H] / closes.iloc[i] - 1.0
                    long_r = float(fwd[top].mean())
                    short_r = float(fwd[bot].mean())
                    periods.append((long_r - short_r - COST, i))
                if len(periods) < 30:
                    continue
                r = np.array([p[0] for p in periods])
                t = r.mean() / (r.std(ddof=1) / np.sqrt(len(r))) if r.std(ddof=1) > 0 else 0.0
                rows.append(dict(cfg=f"CS L{L}h H{H}h K{K}", n=len(r),
                                 win=round(float((r > 0).mean()), 3),
                                 mean_pct=round(float(r.mean()) * 100, 4),
                                 t=round(float(t), 2),
                                 h1=round(float(r[:len(r)//2].mean()) * 100, 4),
                                 h2=round(float(r[len(r)//2:].mean()) * 100, 4)))
    return rows


# ---------------------------------------------------------------- S2 布林挤压突破
def squeeze_sides(df):
    d = df.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
    c = d["close"]
    mid = c.rolling(20).mean()
    sd = c.rolling(20).std()
    up, lo = mid + 2 * sd, mid - 2 * sd
    width = (up - lo) / mid
    pct = width.rolling(96).rank(pct=True)
    squeeze = pct < 0.2
    side = np.zeros(len(d))
    long = squeeze.shift(1) & (c > up.shift(1))
    short = squeeze.shift(1) & (c < lo.shift(1))
    side[np.asarray(long)] = 1.0
    side[np.asarray(short)] = -1.0
    return d, side


def sim(d, side, rule):
    f = d.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"}).copy()
    tr = pd.concat([f["high"] - f["low"],
                    (f["high"] - f["close"].shift()).abs(),
                    (f["low"] - f["close"].shift()).abs()], axis=1).max(axis=1)
    f["atr_pct"] = tr.ewm(alpha=1 / 14, adjust=False).mean() / f["close"]
    f["ema12"] = f["close"].ewm(span=12, adjust=False).mean()
    f["ema48"] = f["close"].ewm(span=48, adjust=False).mean()
    f["rsi"] = 50.0
    idx = f.index
    rows = []
    i = 240
    while i < len(side) - 2:
        s = side[i]
        ap = f["atr_pct"].values[i]
        if s == 0 or not np.isfinite(ap) or ap <= 0 or ap > 0.05:
            i += 1
            continue
        r = CL.one(f, i, int(s), rule)
        if r is not None:
            rows.append((r[0], int((idx[i] - idx[0]).total_seconds() // 86400), int(s)))
        i += 1
    return rows


# ---------------------------------------------------------------- S3 1H 趋势
def h1_trend_sides(df):
    d = to1h(df)
    c = d["close"]
    e20 = c.ewm(span=20, adjust=False).mean()
    e50 = c.ewm(span=50, adjust=False).mean()
    side = np.zeros(len(d))
    side[np.asarray((e20 > e50) & (e20.shift() <= e50.shift()))] = 1.0
    side[np.asarray((e20 < e50) & (e20.shift() >= e50.shift()))] = -1.0
    return d, side


def main():
    data = load_all()
    out = []
    print("=== S1 横截面动量（市场中性，多空各 K 币）===")
    for r in cs_momentum(data):
        out.append(r)
        print(f"{r['cfg']:18s} n={r['n']:5d} 胜率={r['win']*100:5.1f}% "
              f"每期={r['mean_pct']:+.4f}% t={r['t']:+.2f} 前={r['h1']:+.4f} 后={r['h2']:+.4f}")
    acc = {"S2 squeeze": [], "S3 1h trend": []}
    for sym, df in data.items():
        d, side = squeeze_sides(df)
        acc["S2 squeeze"] += sim(d, side, dict(tp_r=3.0))
        d, side = h1_trend_sides(df)
        acc["S3 1h trend"] += sim(d, side, dict(tp_r=2.5))
    print("\n=== S2/S3（同止损 3.5×ATR、扣 9bp）===")
    for name, rows in acc.items():
        if not rows:
            continue
        R = np.array([r[0] for r in rows])
        days = np.array([r[1] for r in rows])
        s = np.array([r[2] for r in rows])
        st = stats(R, days)
        rec = dict(cfg=name, n=st["n"], win=round(st["win"], 3), mean_pct=round(st["R"], 4),
                   t=round(st["t_daysum"], 2), h1=round(st["h1"], 4), h2=round(st["h2"], 4))
        out.append(rec)
        print(f"{name:18s} n={st['n']:5d} 胜率={st['win']*100:5.1f}% R={st['R']:+.4f} "
              f"t={st['t_daysum']:+.2f} 前={st['h1']:+.4f} 后={st['h2']:+.4f}")
    pd.DataFrame(out).to_csv("out/bt_alt.csv", index=False)


if __name__ == "__main__":
    main()
