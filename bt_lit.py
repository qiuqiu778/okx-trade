#!/usr/bin/env python3
"""bt_lit.py —— 把公开文献里「高胜率」的经典策略搬到本仓库的 15m 数据上验证。

用户 2026-12-13：「信号不是很优秀，正常应该开单又多、正确率也高，你可以查找优秀的交易策略」。
本脚本只做一件事：把外面流传的几种经典策略按**同一口径**（12 币 2 年 15m、下一根开盘入场、
往返 9bp、3.5×ATR clamp[0.6%,2%] 止损、按日汇总 t）回测一遍，看哪些能直接搬。

策略（规则来自公开资料，实现按 15m 改写）：
  A  Connors RSI(2) 回调买入：价格 > EMA200 时 RSI(2)<10 买；RSI(2)>65 或收盘>MA5 平。
     镜像做空：价格 < EMA200 且 RSI(2)>90 空。
     参考：backtrader 策略汇编（Connors RSI2 / Double 7s）、OKX Orbit 文章。
  B  「恐慌/亢奋」均值回归（15m 版）：RSI(19)<20 且收盘跌破布林下轨(20,1.5σ) 买；
     RSI(19)>80 且收盘突破上轨 空；RSI(19) 回到 50 平。
     参考：TradingView「RSI Mean Reversion — Crypto 15m」策略说明（walk-forward 61% 窗口盈利）。
  C  Double 7（15m 版）：收盘创 7 根新低且收盘 > EMA200 买；创 7 根新高且收盘 < EMA200 空；
     反向触发平仓。
  D  资金费率均值回归（仅 6 个有费率数据的币）：费率极端为负（空头付费）且价格在 EMA 下方 → 多；
     镜像做空。费率数据 8 小时一条，按 ffill 对齐到 15m。

输出：out/bt_lit.csv，并打印每组的 n / 胜率 / R / t / 前后半段 / 多空分拆。
用法：python3 bt_lit.py [--coins 12]
"""
from __future__ import annotations

import argparse
import gzip
import os

import numpy as np
import pandas as pd

from m15_lab import SYMS_ALT, SYMS_MAJOR, load15
from stats import stats

RT_COST = 0.0009
SL_MULT, SL_LO, SL_HI = 3.5, 0.006, 0.020
HOLD = 96


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(c, n):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def features(df):
    c, h, l = df["c"], df["h"], df["l"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    f = pd.DataFrame(index=df.index)
    f["o"], f["h"], f["l"], f["c"] = df["o"], h, l, c
    f["atr_pct"] = tr.ewm(alpha=1 / 14, adjust=False).mean() / c
    f["ema200"] = ema(c, 200)
    f["ema5"] = ema(c, 5)
    f["rsi2"] = rsi(c, 2)
    f["rsi19"] = rsi(c, 19)
    mid = c.rolling(20).mean()
    sd = c.rolling(20).std()
    f["bb_lo"] = mid - 1.5 * sd
    f["bb_up"] = mid + 1.5 * sd
    f["low7"] = l.rolling(7).min().shift(1)
    f["high7"] = h.rolling(7).max().shift(1)
    f["low28"] = l.rolling(28).min().shift(1)
    f["high28"] = h.rolling(28).max().shift(1)
    return f


def sides(f, name):
    """返回每根 bar 的入场方向（只用已收线数据）。"""
    side = np.zeros(len(f))
    with np.errstate(invalid="ignore"):
        if name == "A rsi2":
            long = (f["c"] > f["ema200"]) & (f["rsi2"] < 10)
            short = (f["c"] < f["ema200"]) & (f["rsi2"] > 90)
        elif name == "B panic19":
            long = (f["rsi19"] < 20) & (f["c"] < f["bb_lo"])
            short = (f["rsi19"] > 80) & (f["c"] > f["bb_up"])
        elif name == "C double7":
            long = (f["c"] <= f["low7"]) & (f["c"] > f["ema200"])
            short = (f["c"] >= f["high7"]) & (f["c"] < f["ema200"])
        elif name == "C2 double28":
            long = (f["c"] <= f["low28"]) & (f["c"] > f["ema200"])
            short = (f["c"] >= f["high28"]) & (f["c"] < f["ema200"])
        else:
            raise KeyError(name)
    side[np.asarray(long)] = 1.0
    side[np.asarray(short)] = -1.0
    return side


def exit_now(f, k, side, name):
    """持有期内是否触发「反向信号」平仓（按收盘价判，下一根开盘成交）。"""
    c = float(f["c"].iloc[k])
    if name == "A rsi2":
        r2 = float(f["rsi2"].iloc[k])
        e5 = float(f["ema5"].iloc[k])
        return (side > 0 and (r2 > 65 or c > e5)) or (side < 0 and (r2 < 35 or c < e5))
    if name == "B panic19":
        r19 = float(f["rsi19"].iloc[k])
        return (side > 0 and r19 > 50) or (side < 0 and r19 < 50)
    if name.startswith("C"):
        i = k
        if side > 0:
            return c >= float(f["high7"].iloc[i]) if name == "C double7" else c >= float(f["high28"].iloc[i])
        return c <= float(f["low7"].iloc[i]) if name == "C double7" else c <= float(f["low28"].iloc[i])
    return False


def one(f, i, side, name):
    o, h, l, c = (f[k].values for k in ("o", "h", "l", "c"))
    ap = f["atr_pct"].values
    j = i + 1
    if not np.isfinite(ap[i]) or ap[i] <= 0 or ap[i] > 0.03:
        return None
    p0 = o[j]
    if not np.isfinite(p0) or p0 <= 0:
        return None
    sl_pct = min(max(SL_MULT * ap[i], SL_LO), SL_HI)
    sl_p = p0 * (1 - side * sl_pct)
    cost = RT_COST / sl_pct
    n = len(o)
    for k in range(j, min(j + HOLD, n)):
        if side > 0 and l[k] <= sl_p:
            ex = o[k] if o[k] < sl_p else sl_p
            return (ex / p0 - 1) / sl_pct - cost, k - j + 1
        if side < 0 and h[k] >= sl_p:
            ex = o[k] if o[k] > sl_p else sl_p
            return ((1 - ex / p0) / sl_pct) - cost, k - j + 1
        if k > j and exit_now(f, k, side, name):
            if k + 1 < n:
                ex = o[k + 1]
                return side * (ex / p0 - 1) / sl_pct - cost, k - j + 2
    k = min(j + HOLD, n) - 1
    return side * (c[k] / p0 - 1) / sl_pct - cost, k - j + 1


def run(f, side, name):
    idx = f.index
    rows = []
    i = 240
    while i < len(side) - 2:
        s = side[i]
        if s == 0:
            i += 1
            continue
        r = one(f, i, int(s), name)
        if r:
            rows.append((r[0], int((idx[i] - idx[0]).total_seconds() // 86400), int(s)))
        i += 1
    return rows


def summ(rows, label, out):
    if len(rows) < 30:
        return
    R = np.array([r[0] for r in rows])
    d = np.array([r[1] for r in rows])
    s = np.array([r[2] for r in rows])
    st = stats(R, d)
    rec = dict(cfg=label, n=st["n"], win=round(st["win"], 4), R=round(st["R"], 4),
               t=round(st["t_daysum"], 2), h1=round(st["h1"], 4), h2=round(st["h2"], 4),
               longR=round(float(R[s > 0].mean()), 4) if (s > 0).sum() > 20 else 0.0,
               shortR=round(float(R[s < 0].mean()), 4) if (s < 0).sum() > 20 else 0.0)
    out.append(rec)
    print(f"{label:24s} n={rec['n']:6d} 胜率={rec['win']*100:5.1f}% R={rec['R']:+.4f} "
          f"t={rec['t']:+.2f} 前={rec['h1']:+.4f} 后={rec['h2']:+.4f} "
          f"多={rec['longR']:+.4f} 空={rec['shortR']:+.4f}", flush=True)


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--coins", type=int, default=0)
    args = ap_.parse_args()
    syms = SYMS_MAJOR + SYMS_ALT
    if args.coins:
        syms = syms[:args.coins]
    acc = {}
    for sym in syms:
        df = load15(sym)
        if df is None or len(df) < 3000:
            continue
        f = features(df)
        for name in ("A rsi2", "B panic19", "C double7", "C2 double28"):
            side = sides(f, name)
            acc.setdefault(name, []).extend(run(f, side, name))
        print(f"[{sym}] ok", flush=True)
    out = []
    print("\n=== 经典策略（12 币 2 年 15m，同口径）===")
    for name, rows in acc.items():
        summ(rows, name, out)
    pd.DataFrame(out).to_csv("out/bt_lit.csv", index=False)


if __name__ == "__main__":
    main()
