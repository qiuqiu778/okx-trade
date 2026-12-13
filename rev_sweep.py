#!/usr/bin/env python3
"""rev_sweep.py —— 反转单参数扫描：找「开单多 + 胜率高 + 期望不亏」的组合。

背景（2026-12-13 用户）：反转单上线后信号太少、胜率不高，用户要求「开单多、正确率也高」。
rev_lab.py 只测了 4 种形态 × 2 种出场，这里扩展成网格：
  形态  ：bb 回带 / wick 影线 / stretch 乖离 / rsi 极值 / xcross 确认
  附加  ：rsi 位置过滤（多 rsi<40、空 rsi>60，只在极端区接）
  出场  ：live（2.5R + 1R 平半保本）/ quick（1R + 0.5R 平半）/ quick4h（同 quick，持 16 根）
  环境  ：ADX<25 / 不限制
口径同 rev_lab：12 币 × 2 年 15m、下一根开盘入场、往返 9bp、按日汇总 t。

用法：python3 rev_sweep.py [--min-n 1500]
输出：out/rev_sweep.csv（按 R 降序）
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import exit_lab as CL
import m15_sig as S
import rev_lab as R
from m15_lab import SYMS_ALT, SYMS_MAJOR, load15
from stats import stats

EXITS = {
    "live": dict(tp_r=2.5, be_r=1.0),
    "quick": dict(tp_r=1.0, be_r=0.5),
    "quick4h": dict(tp_r=1.0, be_r=0.5, hold=16),
}

SIDESETS = [
    ("bb@1.2%", "bb", dict(stretch=0.012), None),
    ("bb@2%", "bb", dict(stretch=0.02), None),
    ("bb@1.5%+rsi", "bb", dict(stretch=0.015), "rsi"),
    ("wick@1.5%", "wick", dict(stretch=0.015), None),
    ("wick@2%+rsi", "wick", dict(stretch=0.02), "rsi"),
    ("stretch@1.5%", "stretch", dict(stretch=0.015), None),
    ("stretch@2%", "stretch", dict(stretch=0.02), None),
    ("rsi@1.5%", "rsi", dict(stretch=0.015, lo=28.0, hi=72.0), None),
]


def apply_qual(f, side, qual):
    if qual != "rsi":
        return side
    rsi = f["rsi"].values
    out = side.copy()
    out[(side > 0) & ~(rsi < 40.0)] = 0.0
    out[(side < 0) & ~(rsi > 60.0)] = 0.0
    return out


def simulate(f, side, rule, adx_max):
    f2 = f.rename(columns={"o": "open", "h": "high", "l": "low",
                           "c": "close", "v": "volume"})
    ap, adx = f2["atr_pct"].values, f2["adx"].values
    idx = f2.index
    ok = np.isfinite(ap) & (ap > 0) & (ap <= 0.03)
    if adx_max is not None:
        ok &= adx < adx_max
    rows = []
    i = 240
    n = len(side)
    while i < n - 2:
        s = side[i]
        if s == 0 or not ok[i]:
            i += 1
            continue
        r = CL.one(f2, i, int(s), rule)
        if r is not None:
            rows.append((r[0], int((idx[i] - idx[0]).total_seconds() // 86400), int(s)))
        i += 1
    return rows


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--min-n", type=int, default=1200)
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
        d = df.rename(columns={"o": "open", "h": "high", "l": "low",
                               "c": "close", "v": "volume"})
        f = S.build(d[["open", "high", "low", "close", "volume"]])
        for name, kind, p, qual in SIDESETS:
            side = apply_qual(f, R.rev_side(f, kind, p), qual)
            for ename, rule in EXITS.items():
                for adx_max in (25.0, None):
                    lab = f"{name}|{ename}|adx{'25' if adx_max else 'off'}"
                    acc.setdefault(lab, []).extend(simulate(f, side, rule, adx_max))
        print(f"[{sym}] ok", flush=True)
    rows = []
    for lab, rs in acc.items():
        if len(rs) < args.min_n:
            continue
        Rr = np.array([r[0] for r in rs])
        days = np.array([r[1] for r in rs])
        sides = np.array([r[2] for r in rs])
        st = stats(Rr, days)
        rows.append(dict(cfg=lab, n=st["n"], win=round(st["win"], 4),
                         R=round(st["R"], 4), t=round(st["t_daysum"], 2),
                         h1=round(st["h1"], 4), h2=round(st["h2"], 4),
                         longR=round(float(Rr[sides > 0].mean()), 4) if (sides > 0).sum() > 20 else 0.0,
                         shortR=round(float(Rr[sides < 0].mean()), 4) if (sides < 0).sum() > 20 else 0.0))
    out = pd.DataFrame(rows).sort_values("R", ascending=False)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False))
    out.to_csv("out/rev_sweep.csv", index=False)


if __name__ == "__main__":
    main()
