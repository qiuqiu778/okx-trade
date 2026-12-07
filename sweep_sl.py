#!/usr/bin/env python3
"""止损宽度扫描：把 m15 现网参数（7 票 / 门槛 6 / vol_min 1.2 / ADX≥12 / 1H或4H）
在 12 币 2 年数据上跑一遍，看「止损放宽」到底变好还是变差。

用户 2026-12-07 反馈「止损要放宽一点，要不然容易被波动扫掉」。现网止损 =
clamp(2.5×ATR, 0.4%, 1.2%)，1.2% 的上限经常先撞上（15m ATR 0.5~1% × 2.5 = 1.25~2.5%），
所以实际几乎总是 1.2% 固定止损。这里扫 sl_mult × sl_hi，按固定风险（R）比较：

  R = (毛利 − 往返成本) / 止损距离
  往返成本 0.09% 名义（maker 进 + taker 出 + 滑点），和 m15_lab 口径一致

同时要求前后两段同号，避免只靠某一段行情。
"""
import time

import numpy as np
import pandas as pd

import m15_sig as S
from m15_lab import RT_COST, SYMS_ALT, SYMS_MAJOR, load15

SKIP_HOURS = (22, 23, 1, 13)    # 现网小时黑名单
COOL = 2                         # 平仓后冷却几根 bar 才能再进


def sim(f, score, valid, sl_mult, sl_hi, sl_lo, tp_r, hold, need=6,
        adx_min=12.0, max_atr=0.03):
    """逐 bar 模拟；返回每笔 R 列表。保守口径：同一根 bar 两边都打到 → 先算止损。"""
    o, h, l, c = (f[k].values for k in ("o", "h", "l", "c"))
    a, ap = f["atr"].values, f["atr_pct"].values
    adx = f["adx"].values
    hours = np.array([t.hour for t in f.index])
    n = len(o)
    out = []
    i = 250
    while i < n - 2:
        side = 0
        if score[i] >= need and valid[i] >= need:
            side = 1
        elif score[i] <= -need and valid[i] >= need:
            side = -1
        if side == 0 or adx[i] <= adx_min or not np.isfinite(ap[i]) \
                or ap[i] <= 0 or ap[i] > max_atr or hours[i] in SKIP_HOURS:
            i += 1
            continue
        j = i + 1
        p0 = o[j]
        if not np.isfinite(p0) or p0 <= 0:
            i += 1
            continue
        sl_pct = min(max(sl_mult * ap[i], sl_lo), sl_hi)
        if side > 0:
            sl_p, tp_p = p0 * (1 - sl_pct), p0 * (1 + sl_pct * tp_r)
        else:
            sl_p, tp_p = p0 * (1 + sl_pct), p0 * (1 - sl_pct * tp_r)
        exit_p, bars, typ = None, 0, "time"
        for k in range(j, min(j + hold, n)):
            bars = k - j + 1
            if side > 0:
                if l[k] <= sl_p:
                    exit_p, typ = (o[k] if o[k] < sl_p else sl_p), "sl"
                    break
                if h[k] >= tp_p:
                    exit_p, typ = (o[k] if o[k] > tp_p else tp_p), "tp"
                    break
            else:
                if h[k] >= sl_p:
                    exit_p, typ = (o[k] if o[k] > sl_p else sl_p), "sl"
                    break
                if l[k] <= tp_p:
                    exit_p, typ = (o[k] if o[k] < tp_p else tp_p), "tp"
                    break
        if exit_p is None:
            k = min(j + hold, n) - 1
            exit_p, bars = c[k], k - j + 1
        gross = side * (exit_p / p0 - 1)
        out.append({"net_r": (gross - RT_COST) / sl_pct, "i": j, "bars": bars, "typ": typ})
        i = j + bars + COOL
    return out


def stats(trades):
    if not trades:
        return None
    r = np.array([t["net_r"] for t in trades])
    n = len(r)
    mean, sd = r.mean(), r.std(ddof=1) if n > 1 else 0.0
    t = mean / (sd / np.sqrt(n)) if sd > 0 else 0.0
    mid = n // 2
    h1 = r[:mid].mean() if mid else 0.0
    h2 = r[mid:].mean() if n - mid else 0.0
    return {"n": n, "mean_r": mean, "win": (r > 0).mean(), "t": t,
            "h1": h1, "h2": h2,
            "sl_rate": np.mean([t["typ"] == "sl" for t in trades]),
            "tp_rate": np.mean([t["typ"] == "tp" for t in trades]),
            "time_rate": np.mean([t["typ"] == "time" for t in trades])}


def main():
    t0 = time.time()
    frames = []
    for sym in SYMS_MAJOR + SYMS_ALT:
        df = load15(sym)
        if df is None or len(df) < 3000:
            print(f"跳过 {sym}（数据不足）")
            continue
        f = S.build(df)
        M = S.vote_matrix(f, vol_min=1.2, adx_vote=25.0)
        score = np.nansum(M, axis=0)
        valid = (np.nan_to_num(M) != 0).sum(axis=0)
        frames.append({"sym": sym, "f": f, "score": score, "valid": valid})
        print(f"{sym}: {len(df)} 根 {df.index[0]:%Y-%m-%d} → {df.index[-1]:%Y-%m-%d}")
    print(f"\n数据 {len(frames)} 币，{time.time()-t0:.0f}s\n")

    rows = []
    for sl_mult in (2.0, 2.5, 3.0, 3.5, 4.0):
        for sl_hi in (0.012, 0.016, 0.020, 0.024):
            for tp_r in (3.0, 2.5):
                allt = []
                for d in frames:
                    allt += sim(d["f"], d["score"], d["valid"],
                                sl_mult=sl_mult, sl_hi=sl_hi, sl_lo=0.004,
                                tp_r=tp_r, hold=96)
                st = stats(allt)
                if st:
                    rows.append({"sl_mult": sl_mult, "sl_hi": sl_hi, "tp_r": tp_r, **st})
    df = pd.DataFrame(rows)
    out = "out/sweep_sl.csv"
    import os
    os.makedirs("out", exist_ok=True)
    df.to_csv(out, index=False)
    show = ["sl_mult", "sl_hi", "tp_r", "n", "mean_r", "win", "t", "h1", "h2",
            "sl_rate", "tp_rate"]
    df["both_pos"] = (df["h1"] > 0) & (df["h2"] > 0)
    good = df[df["both_pos"]].sort_values("mean_r", ascending=False)
    print("=== 前后两段都为正（按净 R 排序） ===")
    print(good[show].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\n=== 全部按净 R 排序（前 15） ===")
    print(df.sort_values("mean_r", ascending=False)[show].head(15)
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\n结果 → {out}，{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
