#!/usr/bin/env python3
"""trail_sim.py —— 分批止盈之后，余仓到底该怎么跑？用逐笔回测比几种移动止盈。

用户 2026-12-12 23:04：「分批止盈为什么会止损？应该是止盈一半另外的移动止盈止损」。
线上影子账本旧逻辑：+0.5R 平一半后，余仓止损只移到保本（不动），价格回头就打掉，
成交里显示「止损」（实际是保本 + 手续费），看起来像「止盈完又亏」。

这里固定同一批入场（现役 sync15 信号，和前几轮口径一致），只换余仓出场：
  v0 保本不动（旧逻辑）
  v1 余仓移动止盈：止损 = 持仓期峰值 − 0.5R（只抬不降，最低保本）
  v2 同上，回撤 0.75R
  v3 同上，回撤 1.0R
  v4 阶梯：每 +0.5R 把止损抬到前一个 0.5R 位置（棘轮）
止损全仓 1R、分批 +0.5R 平半、硬止盈 2.5R、持满 96 根；成本 9bp（影子账本同口径）。
输出：out/trail_sim.csv + 终端表（胜率按「整笔 R>0」算，按日聚类 t）。

用法：python3 trail_sim.py [--coins 12]
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

import m15_sig as S
import sync15_lab as LAB
from m15_lab import SYMS_MAJOR, SYMS_ALT, load15
from stats import stats

START = 240
HOLD = 96
RT_COST = 0.0009
SLIP_BPS = 1.0
CFG = {**S.P, **LAB.GATES, "signal_set": "sync15", "sync15_need": 5,
       "sync15_min_valid": 5, "htf_mode": "both"}
# 2026-12-12 上线的新闸门，口径对齐
CFG["hours_skip"] = (22, 23, 1, 13, 9, 10, 17, 18, 19, 20)


def _sim(o, h, l, c, j, side, sl_pct, kind, k=0.5, tp_r=2.5, hold=HOLD):
    """返回 (R, why)。kind: be / trail / ratchet。"""
    n = len(o)
    p0 = o[j]
    entry = p0
    Rpx = entry * sl_pct                    # 1R 的价格距离
    tp_px = entry * (1 + side * tp_r * sl_pct)
    part_px = entry * (1 + side * 0.5 * sl_pct)
    fee = RT_COST / sl_pct
    sl_px = entry * (1 - side * sl_pct)
    size, realized, partial = 1.0, 0.0, False
    peak = entry

    def close_remainder(px, why):
        R = ((px / entry - 1) if side > 0 else (1 - px / entry)) / sl_pct
        return (realized + R * size - fee * size, why)

    for kk in range(j, min(j + hold, n)):
        op = o[kk]
        hi, lo = h[kk], l[kk]
        # 1) 止损优先（同根双触发按止损，保守；跳空按开盘价成交）
        hit_sl = (lo <= sl_px) if side > 0 else (hi >= sl_px)
        if hit_sl:
            if not partial:
                px = min(op, sl_px) if side > 0 else max(op, sl_px)
                px = px * (1 - side * SLIP_BPS / 1e4)
                R = ((px / entry - 1) if side > 0 else (1 - px / entry)) / sl_pct
                return (R - fee, "止损")
            px = min(op, sl_px) if side > 0 else max(op, sl_px)
            why = "移动止盈" if (sl_px - entry) * side > 1e-12 else "保本"
            return close_remainder(px, why)
        # 2) 硬止盈
        if (hi >= tp_px) if side > 0 else (lo <= tp_px):
            R = ((tp_px / entry - 1) if side > 0 else (1 - tp_px / entry)) / sl_pct
            return (realized + R * size - fee * size, "止盈" if partial else "止盈")
        # 3) 分批止盈
        if not partial and ((hi >= part_px) if side > 0 else (lo <= part_px)):
            R_part = ((part_px / entry - 1) if side > 0 else (1 - part_px / entry)) / sl_pct
            realized += R_part * 0.5 - fee * 0.5
            size, partial = 0.5, True
            sl_px = entry                      # 余仓先到保本
            peak = max(entry, hi) if side > 0 else min(entry, lo)
        else:
            # 4) 更新峰值/移动止损（用本根 bar 的极值，下一根才生效，不看未来）
            peak = max(peak, hi) if side > 0 else min(peak, lo)
            if partial:
                if kind == "be":
                    pass
                elif kind == "trail":
                    cand = peak - side * k * Rpx
                    sl_px = max(sl_px, cand) if side > 0 else min(sl_px, cand)
                elif kind == "trail_late":
                    gate, kk2 = k
                    fav = (peak - entry) * side / Rpx
                    if fav >= gate:
                        cand = peak - side * kk2 * Rpx
                        sl_px = max(sl_px, cand) if side > 0 else min(sl_px, cand)
                elif kind == "ratchet":
                    # 每 +0.5R 抬一档：锁住 floor((peak-entry)/0.5R)*0.5R - 0.5R
                    fav = (peak - entry) * side / Rpx
                    if fav >= 1.0:
                        lock_r = (np.floor(fav / 0.5) - 0.5) * 0.5
                        cand = entry * (1 + side * lock_r * sl_pct)
                        sl_px = max(sl_px, cand) if side > 0 else min(sl_px, cand)
    kk = min(j + hold, n) - 1
    R = ((c[kk] / entry - 1) if side > 0 else (1 - c[kk] / entry)) / sl_pct
    return (realized + R * size - fee * size, "时间平仓")


VARIANTS = [("v0 保本 TP2.5", "be", 0.0, 2.5),
            ("v5 回撤1.5R TP2.5", "trail", 1.5, 2.5),
            ("t0 保本 TP6", "be", 0.0, 6.0),
            ("t1 回撤1R TP6", "trail", 1.0, 6.0),
            ("t2 峰值1.5R后回撤0.75 TP6", "trail_late", (1.5, 0.75), 6.0),
            ("t3 峰值2R后回撤1R TP6", "trail_late", (2.0, 1.0), 6.0),
            ("t4 峰值1.5R后回撤1R TP6", "trail_late", (1.5, 1.0), 6.0)]


def run(ncoins):
    syms = (SYMS_MAJOR + SYMS_ALT)[:ncoins]
    rows = []
    for sym in syms:
        df = load15(sym)
        if df is None or len(df) < 3000:
            continue
        d = df.rename(columns={"o": "open", "h": "high", "l": "low",
                               "c": "close", "v": "volume"})
        f = S.build(d[["open", "high", "low", "close", "volume"]])
        side_arr = LAB.side_of(f, CFG)
        o, h, l, c = (f[k].values for k in ("o", "h", "l", "c"))
        ap = f["atr_pct"].values
        ts = (f.index - pd.Timestamp("1970-01-01", tz="UTC")).total_seconds().values
        n = len(f)
        idx = np.flatnonzero(side_arr[START:n - 2]) + START
        for i in idx:
            s = int(side_arr[i])
            if s == 0:
                continue
            sl_pct = min(max(3.5 * ap[i], 0.006), 0.020)
            for name, kind, k, tpr in VARIANTS:
                R, why = _sim(o, h, l, c, i + 1, s, sl_pct, kind, k, tp_r=tpr)
                rows.append({"sym": sym, "ts": ts[i], "day": int(ts[i] // 86400),
                             "side": s, "variant": name, "r": R, "why": why})
        print(f"  {sym:9} signals={len(idx)}", flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coins", type=int, default=12)
    args = ap.parse_args()
    os.makedirs("out", exist_ok=True)
    df = run(args.coins)
    df.to_csv("out/trail_sim.csv", index=False)
    rep = []
    for name, g in df.groupby("variant"):
        st = stats(g["r"].values, g["day"].values)
        w = g["why"].value_counts(normalize=True)
        rep.append({"变体": name, "n": len(g),
                    "胜率": (g["r"] > 0).mean(), "每笔R": g["r"].mean(),
                    "t": st["t_daysum"],
                    "止损%": w.get("止损", 0), "保本%": w.get("保本", 0),
                    "移动止盈%": w.get("移动止盈", 0), "止盈%": w.get("止盈", 0),
                    "时间%": w.get("时间平仓", 0)})
    out = pd.DataFrame(rep)
    out.to_csv("out/trail_sim_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print("\n" + out.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
