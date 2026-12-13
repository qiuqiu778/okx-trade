#!/usr/bin/env python3
"""stop_cost_test.py —— 止损到底能不能用挂单（maker）省手续费？

用户 2026-12-13：「止损用挂单平仓不行吗？」
四种止损实现，同一批现役信号（新闸门：ADX/ATR/1H4H/日线/时段/RSI位置）、
止损 3.5×ATR clamp[0.6%,2%]、TP 2.5R、持满 96 根：

  A 市价止损（现役）：触发即 taker 市价（5bp + 1bp 滑点）
  B 止损限价（缓冲 0.15%）：触发后在止损价再往外 0.15% 挂限价（仍是 taker，
      但把滑点封顶；行情直接穿过挂不上就按收盘市价）
  C 等回抽挂单（maker）：触发后在止损价挂 post_only 等回抽，
      2 根 bar 内价格回到止损价 → 2bp maker 成交；没回来 → 第 3 根收盘市价
  D 宽止损 5×ATR（仓位按同样风险缩放）：止损次数更少，但每笔风险价距更宽

成本：入场统一 maker 2bp；出场按上面；R 用该笔止损距离归一化。
输出 out/stop_cost_test.csv
"""
import numpy as np
import pandas as pd

import m15_sig as S
import sync15_lab as LAB
from m15_lab import SYMS_MAJOR, SYMS_ALT, load15
from stats import stats

START, HOLD = 240, 96
HOURS_SKIP = (22, 23, 1, 13, 9, 10, 17, 18, 19, 20)
BASE = {**S.P, **LAB.GATES, "signal_set": "sync15", "sync15_need": 5,
        "sync15_min_valid": 5, "htf_mode": "both"}
BASE["hours_skip"] = HOURS_SKIP


def _run(o, h, l, c, j, side, sl_pct, kind, tp_r=2.5):
    """返回 (R, why)。"""
    n = len(o)
    p0 = o[j]
    sl_p = p0 * (1 - side * sl_pct)
    tp_p = p0 * (1 + side * tp_r * sl_pct)
    entry_fee = 0.0002 / sl_pct          # 2bp maker 入场
    stop_hits = 0
    for k in range(j, min(j + HOLD, n)):
        hit = (l[k] <= sl_p) if side > 0 else (h[k] >= sl_p)
        if hit:
            stop_hits += 1
            if kind == "market":
                px = min(o[k], sl_p) if side > 0 else max(o[k], sl_p)
                px = px * (1 - side * 0.0001)          # 1bp 滑点
                R = ((px / p0 - 1) if side > 0 else (1 - px / p0)) / sl_pct
                return (R - 0.0005 / sl_pct - entry_fee, "止损")
            if kind == "stop_limit":
                buf = 0.0015
                lim = sl_p * (1 - side * buf)
                if (l[k] <= lim) if side > 0 else (h[k] >= lim):
                    px = lim
                    R = ((px / p0 - 1) if side > 0 else (1 - px / p0)) / sl_pct
                    return (R - 0.0005 / sl_pct - entry_fee, "止损限价")
                # 没成交 → 等 1 根后按收盘市价
                k2 = min(k + 1, min(j + HOLD, n) - 1)
                px = c[k2]
                R = ((px / p0 - 1) if side > 0 else (1 - px / p0)) / sl_pct
                return (R - 0.0005 / sl_pct - entry_fee, "止损限价逃单")
            if kind == "maker_wait":
                # 2 根内回抽到止损价 → maker 成交；否则第 3 根收盘市价
                for k2 in range(k + 1, min(k + 3, min(j + HOLD, n))):
                    back = (h[k2] >= sl_p) if side > 0 else (l[k2] <= sl_p)
                    if back:
                        R = ((sl_p / p0 - 1) if side > 0 else (1 - sl_p / p0)) / sl_pct
                        return (R - 0.0002 / sl_pct - entry_fee, "等回抽成交")
                k2 = min(k + 3, min(j + HOLD, n) - 1)
                px = c[k2]
                R = ((px / p0 - 1) if side > 0 else (1 - px / p0)) / sl_pct
                return (R - 0.0005 / sl_pct - entry_fee, "等回抽失败")
        if (h[k] >= tp_p) if side > 0 else (l[k] <= tp_p):
            R = ((tp_p / p0 - 1) if side > 0 else (1 - tp_p / p0)) / sl_pct
            return (R - 0.0005 / sl_pct - entry_fee, "止盈")   # 止盈单 taker 视作保守
    k = min(j + HOLD, n) - 1
    R = ((c[k] / p0 - 1) if side > 0 else (1 - c[k] / p0)) / sl_pct
    return (R - 0.0005 / sl_pct - entry_fee, "时间平仓")


def main():
    rows = []
    for sym in (SYMS_MAJOR + SYMS_ALT):
        df = load15(sym)
        if df is None or len(df) < 3000:
            continue
        d = df.rename(columns={"o": "open", "h": "high", "l": "low",
                               "c": "close", "v": "volume"})[
            ["open", "high", "low", "close", "volume"]]
        f = S.build(d)
        day_c = d["close"].resample("1D").last().dropna()
        ema = lambda s, n: s.ewm(span=n, adjust=False).mean()
        d1 = np.sign(ema(day_c, 20) - ema(day_c, 50)).shift(1) \
            .reindex(d.index, method="ffill").values
        side_arr = LAB.side_of(f, BASE)
        rsi = f["rsi"].values
        # 新 RSI 位置过滤
        side_arr = np.where((side_arr > 0) & (rsi < 55), 0, side_arr)
        side_arr = np.where((side_arr < 0) & (rsi > 45), 0, side_arr)
        side_arr = np.where(np.nan_to_num(d1, nan=0.0) * side_arr > 0, side_arr, 0)
        o, h, l, c = (f[k].values for k in ("o", "h", "l", "c"))
        ap = f["atr_pct"].values
        ts = (f.index - pd.Timestamp("1970-01-01", tz="UTC")).total_seconds().values
        n = len(f)
        for i in range(START, n - 2):
            sd = int(side_arr[i])
            if sd == 0:
                continue
            for kind, mult in (("market", 3.5), ("stop_limit", 3.5),
                               ("maker_wait", 3.5), ("wide", 5.0)):
                sl_pct = min(max(mult * ap[i], 0.006), 0.020 if mult < 4 else 0.030)
                R, why = _run(o, h, l, c, i + 1, sd, sl_pct, kind if kind != "wide" else "market")
                rows.append({"sym": sym, "ts": ts[i], "day": int(ts[i] // 86400),
                             "variant": kind, "r": R, "why": why})
        print(f"  {sym:9} 完成", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv("out/stop_cost_test.csv", index=False)
    rep = []
    for name, g in df.groupby("variant"):
        st = stats(g.r.values, g.day.values)
        w = g.why.value_counts(normalize=True)
        rep.append({"止损实现": name, "n": len(g), "胜率": (g.r > 0).mean(),
                    "每笔R": g.r.mean(), "t": st["t_daysum"],
                    "止损%": w.get("止损", 0),
                    "止损限价逃单%": w.get("止损限价逃单", 0),
                    "等回抽失败%": w.get("等回抽失败", 0)})
    out = pd.DataFrame(rep)
    pd.set_option("display.width", 240)
    print("\n" + out.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
