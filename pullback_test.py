#!/usr/bin/env python3
"""pullback_test.py —— 同一批 sync15 信号，只换「入场价」：追当根开盘 vs 回踩均线挂单。

用户 2026-12-12：「胜率低是信号和入场的问题」。前面 entry_audit 已证明固定出场下
入场特征分桶有差别；这里测最直接的入场改进——等回踩再进，能不能把胜率/期望抬起来。

三个入场变体（信号完全一样，只是成交价和是否成交不同）：
  A 追单：信号下一根开盘价成交（线上现状，也��回测口径）
  B 回踩 EMA12：信号 bar 的 EMA12 挂限价，信号后 1~4 根内最低价触及即成交；
                下一根开盘已低于/高于挂单价时按开盘价成交（跳空顺着成交，不偷价）
  C 回踩 EMA48：同上，挂更深的位置
止损/止盈以「实际成交价」为基准重新算（sl_pct 不变），持满 96 根；
出场两套口径：纯 TP2.5R、线上「+0.5R 平半+保本+TP2.5R」。

用法：python3 pullback_test.py [--coins 12]
输出：out/pullback_test.csv + 终端对比表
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


def _tp_only(o, h, l, c, j, side, p0, sl_pct, tp_r, hold=HOLD):
    n = len(o)
    sl_p = p0 * (1 - side * sl_pct)
    tp_p = p0 * (1 + side * sl_pct * tp_r)
    cost = RT_COST / sl_pct
    for k in range(j, min(j + hold, n)):
        if side > 0:
            if l[k] <= sl_p:
                px = min(o[k], sl_p)
                return ((px / p0 - 1) / sl_pct - cost, -1)
            if h[k] >= tp_p:
                px = max(o[k], tp_p)
                return ((px / p0 - 1) / sl_pct - cost, 1)
        else:
            if h[k] >= sl_p:
                px = max(o[k], sl_p)
                return ((1 - px / p0) / sl_pct - cost, -1)
            if l[k] <= tp_p:
                px = min(o[k], tp_p)
                return ((1 - px / p0) / sl_pct - cost, 1)
    k = min(j + hold, n) - 1
    return (side * (c[k] / p0 - 1) / sl_pct - cost, 0)


def _sim_live(o, h, l, c, j, side, p0, sl_pct, tp_r=2.5, part_r=0.5, hold=HOLD):
    n = len(o)
    sl_p = p0 * (1 - side * sl_pct)
    tp_p = p0 * (1 + side * sl_pct * tp_r)
    part_p = p0 * (1 + side * part_r * sl_pct)
    fee = RT_COST / sl_pct
    size, realized, partial = 1.0, 0.0, False
    for k in range(j, min(j + hold, n)):
        if (l[k] <= sl_p) if side > 0 else (h[k] >= sl_p):
            px = min(o[k], sl_p) if side > 0 else max(o[k], sl_p)
            if not partial:                                  # 全仓止损，含 1bp 滑点
                px = sl_p * (1 - side * SLIP_BPS / 1e4)
                R = ((px / p0 - 1) if side > 0 else (1 - px / p0)) / sl_pct
                return (R - fee, -1)
            return (realized - fee * size, 0)                # 保本止损
        if (h[k] >= tp_p) if side > 0 else (l[k] <= tp_p):
            R = ((tp_p / p0 - 1) if side > 0 else (1 - tp_p / p0)) / sl_pct
            return (realized + R * size - fee * size, 1)
        if not partial and ((h[k] >= part_p) if side > 0 else (l[k] <= part_p)):
            R = ((part_p / p0 - 1) if side > 0 else (1 - part_p / p0)) / sl_pct
            realized += R * 0.5 - fee * 0.5
            size, partial = 0.5, True
            sl_p = p0
    k = min(j + hold, n) - 1
    R = ((c[k] / p0 - 1) if side > 0 else (1 - c[k] / p0)) / sl_pct
    return (realized + R * size - fee * size, 0)


def _limit_entry(o, h, l, side, j, target, wait=4):
    """限价挂单成交：返回 (成交下标, 成交价) 或 None。"""
    n = len(o)
    # 下一根开盘已越过挂单价（顺向跳空）→ 按开盘价成交
    if (side > 0 and o[j] <= target) or (side < 0 and o[j] >= target):
        return j, float(o[j])
    for k in range(j, min(j + wait, n)):
        if (side > 0 and l[k] <= target) or (side < 0 and h[k] >= target):
            return k, float(target)
    return None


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
        side_arr, score, valid, M = None, None, None, None
        # 直接用 sync15_lab 的 side_of（和 entry_audit 的数组版等价）
        side_arr = LAB.side_of(f, CFG)
        o, h, l, c = (f[k].values for k in ("o", "h", "l", "c"))
        e12, e48, ap = f["ema12"].values, f["ema48"].values, f["atr_pct"].values
        ts = (f.index - pd.Timestamp("1970-01-01", tz="UTC")).total_seconds().values
        n = len(f)
        idx = np.flatnonzero(side_arr[START:n - 2]) + START
        for i in idx:
            s = int(side_arr[i])
            if s == 0:
                continue
            sl_pct = min(max(3.5 * ap[i], 0.006), 0.020)
            variants = {"A追单": (i + 1, float(o[i + 1]))}
            for name, tgt in (("B回踩EMA12", e12[i]), ("C回踩EMA48", e48[i])):
                if not np.isfinite(tgt) or tgt <= 0:
                    continue
                got = _limit_entry(o, h, l, s, i + 1, float(tgt))
                if got:
                    variants[name] = got
            # D 突破确认：挂信号 bar 的极值上方/下方，触及才进（2 根内）
            if np.isfinite(h[i]) and np.isfinite(l[i]):
                tgt = h[i] * (1 + 1e-5) if s > 0 else l[i] * (1 - 1e-5)
                got = _limit_entry(o, h, l, s, i + 1, float(tgt), wait=2)
                if got:
                    variants["D突破确认"] = got
            # E 下一根收盘同向再进（等一根确认，不追信号 bar 的瞬间）
            k = i + 1
            if k < n - 2 and np.isfinite(c[k]) and np.isfinite(o[k + 1]):
                if (s > 0 and c[k] > c[i]) or (s < 0 and c[k] < c[i]):
                    variants["E收盘确认"] = (k + 1, float(o[k + 1]))
            # F 纯延迟一根（对照 E，拆出「等确认」和「推迟一根」各自贡献）
            if i + 2 < n - 2 and np.isfinite(o[i + 2]):
                variants["F延迟一根"] = (i + 2, float(o[i + 2]))
            for name, (j, p0) in variants.items():
                if not np.isfinite(p0) or p0 <= 0 or j >= n - 2:
                    continue
                rec = {"sym": sym, "ts": ts[i], "day": int(ts[i] // 86400),
                       "side": s, "variant": name, "sl_pct": float(sl_pct),
                       "wait": int(j - i)}
                R25, hit25 = _tp_only(o, h, l, c, j, s, p0, sl_pct, 2.5)
                rec.update({"r_tp25": R25, "hit_tp25": hit25})
                Rl, hl = _sim_live(o, h, l, c, j, s, p0, sl_pct)
                rec.update({"r_live": Rl, "win_live": int(Rl > 0)})
                rows.append(rec)
        print(f"  {sym:9} signals={len(idx)}", flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coins", type=int, default=12)
    args = ap.parse_args()
    os.makedirs("out", exist_ok=True)
    df = run(args.coins)
    df.to_csv("out/pullback_test.csv", index=False)
    rep = []
    for (v, s), g in df.groupby(["variant", "side"]):
        a = stats(g["r_tp25"].values, g["day"].values)
        b = stats(g["r_live"].values, g["day"].values)
        rep.append({"变体": v, "方向": "空" if s < 0 else "多", "n": len(g),
                    "胜率2.5R": (g["hit_tp25"] == 1).mean(),
                    "R2.5": g["r_tp25"].mean(), "t2.5": a["t_daysum"],
                    "胜率live": g["win_live"].mean(), "Rlive": g["r_live"].mean(),
                    "tlive": b["t_daysum"]})
    for v, g in df.groupby("variant"):
        a = stats(g["r_tp25"].values, g["day"].values)
        b = stats(g["r_live"].values, g["day"].values)
        rep.append({"变体": v, "方向": "全部", "n": len(g),
                    "胜率2.5R": (g["hit_tp25"] == 1).mean(),
                    "R2.5": g["r_tp25"].mean(), "t2.5": a["t_daysum"],
                    "胜率live": g["win_live"].mean(), "Rlive": g["r_live"].mean(),
                    "tlive": b["t_daysum"]})
    out = pd.DataFrame(rep)
    out.to_csv("out/pullback_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    # 成交率：A 全部成交；B/C 只有部分信号能等到回踩
    print("\n信号总数(A 成交数):", int((df.variant == "A追单").sum()))


if __name__ == "__main__":
    main()
