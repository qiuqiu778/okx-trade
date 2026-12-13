#!/usr/bin/env python3
"""rev_lab.py —— 只做「反转单」的入场回测（用户 2026-12-13：修改开单逻辑只做反转单）。

口径与仓库既有回测一致（bt_sig15b / sync15_lab）：
  * 12 币 × 2 年 15m（data15x/），信号只用已收线 bar，入场下一根 open
  * 出场复用 exit_lab.one()：止损 3.5×ATR clamp[0.6%, 2%]、持满 96 根、往返 9bp
  * 统计走 stats.stats（逐笔 t / 按日汇总 t / 前后半段）

反转候选（多空镜像，都是「超跌/超涨 + 结构反转确认」）：
  bb      收盘从布林带外回到带内 + 24h 偏离超阈值
  rsi     RSI 从超卖区（<28）回升穿过 30 + 24h 偏离超阈值
  wick    创 24 根新低但收盘回到 bar 上半部（长下影拒绝）
  stretch 相对 EMA48 乖离 ≥ 阈值 + 当根收阳（乖离回归）
对照组：现役 sync15 5/6（同出场、同时段）作为基线。

用法：python3 rev_lab.py [--coins N]
输出：out/rev_lab.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import exit_lab as CL
import m15_sig as S
from m15_lab import SYMS_ALT, SYMS_MAJOR, load15
from stats import stats

SKIP = (22, 23, 1, 13, 9, 10, 17, 18, 19, 20)   # 线上跟随时段（对照用）

RULES = {
    "live": dict(tp_r=2.5, be_r=1.0),    # 现役：1R 平一半+保本，余仓 2.5R/追踪
    "quick": dict(tp_r=1.0, be_r=0.5),   # 反转快进快出
}

CANDS = [
    ("bb", dict(stretch=0.02)),
    ("bb", dict(stretch=0.03)),
    ("rsi", dict(stretch=0.015, lo=28.0, hi=72.0)),
    ("rsi", dict(stretch=0.025, lo=25.0, hi=75.0)),
    ("wick", dict(stretch=0.02)),
    ("wick", dict(stretch=0.03)),
    ("stretch", dict(stretch=0.02)),
    ("stretch", dict(stretch=0.03)),
    ("xcross", dict(stretch=0.02)),
    ("xcross", dict(stretch=0.03)),
    ("mrev", dict(stretch=0.02)),
]


def rev_side(f, kind, p):
    """返回每根 bar 的反转方向数组（+1 抄底 / -1 摸顶 / 0 无）。"""
    c = f["c"].values
    h = f["h"].values
    l = f["l"].values
    bb = f["bb_pos"].values
    rsi = f["rsi"].values
    ema48 = f["ema48"].values
    n = len(c)
    ret96 = np.full(n, np.nan)
    ret96[96:] = c[96:] / c[:-96] - 1.0
    lo24 = np.full(n, np.nan)
    hi24 = np.full(n, np.nan)
    for k in range(24, n):
        lo24[k] = l[k - 24:k].min()
        hi24[k] = h[k - 24:k].max()
    rng = np.where(h - l > 0, h - l, np.nan)
    pos_in = (c - l) / rng
    st = float(p["stretch"])
    side = np.zeros(n)
    with np.errstate(invalid="ignore"):
        if kind == "bb":
            long = (bb[:-1] < 0) & (bb[1:] > 0) & (ret96[1:] < -st)
            short = (bb[:-1] > 1) & (bb[1:] < 1) & (ret96[1:] > st)
        elif kind == "rsi":
            lo, hi = float(p["lo"]), float(p["hi"])
            long = (rsi[:-1] < lo) & (rsi[1:] >= lo) & (ret96[1:] < -st)
            short = (rsi[:-1] > hi) & (rsi[1:] <= hi) & (ret96[1:] > st)
        elif kind == "wick":
            long = (l[1:] <= lo24[1:]) & (pos_in[1:] > 0.6) & (ret96[1:] < -st) & (c[1:] < c[:-1])
            short = (h[1:] >= hi24[1:]) & (pos_in[1:] < 0.4) & (ret96[1:] > st) & (c[1:] > c[:-1])
        elif kind in ("xcross", "mrev"):
            e12 = f["ema12"].values
            e48 = ema48
            up = (e12[1:] > e48[1:]) & (e12[:-1] <= e48[:-1])
            dn = (e12[1:] < e48[1:]) & (e12[:-1] >= e48[:-1])
            if kind == "xcross":
                long = up & (ret96[1:] < -st)
                short = dn & (ret96[1:] > st)
            else:  # mrev: RSI 从超卖回升 + EMA 也已金叉（反转确认）
                long = up & (rsi[:-1] < 32) & (rsi[1:] >= 32) & (ret96[1:] < -st * 0.6)
                short = dn & (rsi[:-1] > 68) & (rsi[1:] <= 68) & (ret96[1:] > st * 0.6)
        else:  # stretch
            dev = c / ema48 - 1.0
            long = (dev[1:] <= -st) & (c[1:] > c[:-1])
            short = (dev[1:] >= st) & (c[1:] < c[:-1])
        side[1:][long] = 1.0
        side[1:][short] = -1.0
    return side


def run_side(f, side, rule, adx_max=None):
    """跑一个方向数组：返回 [(R, day, side), ...]。"""
    f = f.rename(columns={"o": "open", "h": "high", "l": "low",
                          "c": "close", "v": "volume"})
    ap = f["atr_pct"].values
    adx = f["adx"].values
    idx = f.index
    ok = np.isfinite(ap) & (ap > 0) & (ap <= 0.03)
    if adx_max is not None:
        ok &= adx < adx_max
    out = []
    i = 240
    n = len(side)
    while i < n - 2:
        s = side[i]
        if s == 0 or not ok[i]:
            i += 1
            continue
        r = CL.one(f, i, int(s), rule)
        if r is not None:
            day = int((idx[i] - idx[0]).total_seconds() // 86400)
            out.append((r[0], day, int(s)))
        i += 1
    return out


def summarize(rows, label, cols):
    if not rows:
        return None
    R = np.array([r[0] for r in rows])
    days = np.array([r[1] for r in rows])
    sides = np.array([r[2] for r in rows])
    s = stats(R, days)
    d = dict(strategy=label, n=s["n"], win=s["win"], R=s["R"], t=s["t_daysum"],
             h1=s["h1"], h2=s["h2"],
             longR=float(R[sides > 0].mean()) if (sides > 0).sum() > 20 else 0.0,
             shortR=float(R[sides < 0].mean()) if (sides < 0).sum() > 20 else 0.0)
    cols.append(d)
    print(f"{label:30s} n={s['n']:6d} 胜率={s['win']*100:5.1f}% "
          f"R={s['R']:+.4f} t={s['t_daysum']:+.2f} 前={s['h1']:+.4f} 后={s['h2']:+.4f} "
          f"多={d['longR']:+.4f} 空={d['shortR']:+.4f}", flush=True)
    return d


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--coins", type=int, default=0)
    args = ap_.parse_args()
    syms = SYMS_MAJOR + SYMS_ALT
    if args.coins:
        syms = syms[:args.coins]
    import sync15_lab as LAB
    acc = {}          # label -> rows
    base_rows = []
    for sym in syms:
        df = load15(sym)
        if df is None or len(df) < 3000:
            print(f"跳过 {sym}", flush=True)
            continue
        d = df.rename(columns={"o": "open", "h": "high", "l": "low",
                               "c": "close", "v": "volume"})
        f = S.build(d[["open", "high", "low", "close", "volume"]])
        cfg = {**S.P, "signal_set": "sync15", "sync15_need": 5, "sync15_min_valid": 5,
               "htf_mode": "both", "adx_min": 12.0, "vol_min": 1.2,
               "hours_skip": SKIP, "rsi_long_min": 55.0, "rsi_short_max": 45.0}
        bs = LAB.side_of(f, {**LAB.GATES, **cfg})
        base_rows += run_side(f, bs, RULES["live"])
        nrev = {}
        for kind, p in CANDS:
            side = rev_side(f, kind, p)
            for rname in RULES:
                lab = f"{kind}{p['stretch']:g}|{rname}|adx<25"
                acc.setdefault(lab, []).extend(run_side(f, side, RULES[rname], adx_max=25.0))
            nrev[kind] = int((side != 0).sum())
        print(f"[{sym}] {f.index[0]:%Y-%m-%d}→{f.index[-1]:%Y-%m-%d} 反转信号 bar {nrev}",
              flush=True)
    cols = []
    print("\n=== 反转候选（adx<25 才做，同出场口径）===", flush=True)
    for lab in acc:
        summarize(acc[lab], lab, cols)
    print("\n=== 对照 ===", flush=True)
    summarize(base_rows, "基线 sync15 5/6 + live出场", cols)
    pd.DataFrame(cols).to_csv("out/rev_lab.csv", index=False)
    print("写出 out/rev_lab.csv", flush=True)


if __name__ == "__main__":
    main()
