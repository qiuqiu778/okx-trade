#!/usr/bin/env python3
"""sync15_lab.py —— 同周期信号（sync15）vs 现役 7 票：同一批币、统一 t 口径。

背景（2026-12-09 用户指出的两个不足）：
  1. 交易用 15m，但 7 票里有「1H 方向」参与票数 —— 跨周期票把入场拖到行情后段；
  2. 7 票里 4 票本质同一个趋势、RSI 又是均值回归口径，混在一起自相矛盾。
sync15 把票全部放回 15m（EMA200 斜率替代 1H 方向票）、RSI 改成「不追高/不杀低」门、
1H/4H 只做方向放行的闸门（不计票）。这里回答：这样做期望变好还是变坏。

口径：只用已收线 bar、入场下一根开盘、同根 bar 两边都到按止损算、往返 9bp、
止损 3.5×ATR clamp [0.6%, 2%]、持满 96 根、TP 3R、按日汇总 t（stats.py 统一口径）。
逐段给出 4 个半年折叠的结果，用来判断是不是只在某段行情里成立。
"""
import numpy as np
import pandas as pd

import m15_sig as S
from exit_lab import one
from m15_lab import SYMS_MAJOR, SYMS_ALT, load15
from stats import stats

GATES = {"adx_min": 12.0, "adx_vote": 25.0, "vol_min": 1.2,
         "htf_mode": "either", "hours": (0, 24), "hours_skip": (22, 23, 1, 13),
         "sync15_rsi_max": 72.0, "sync15_rsi_min": 28.0}

CONFIGS = {
    "现役7票 6/6": {"signal_set": "m15", "need": 6, "min_valid": 6},
    "sync15 4/6": {"signal_set": "sync15", "sync15_need": 4, "sync15_min_valid": 4},
    "sync15 5/6": {"signal_set": "sync15", "sync15_need": 5, "sync15_min_valid": 5},
    "sync15 5/6 +HTF双向": {"signal_set": "sync15", "sync15_need": 5,
                          "sync15_min_valid": 5, "htf_mode": "both"},
}


def side_of(f, cfg):
    M, names, need, minv = S._votes_of(f, cfg)
    score = np.nansum(M, axis=0)
    valid = (np.nan_to_num(M) != 0).sum(axis=0)
    side = np.where((score >= need) & (valid >= minv), 1.0,
                    np.where((score <= -need) & (valid >= minv), -1.0, 0.0))
    adx, ap = f["adx"].values, f["atr_pct"].values
    hr = f.index.hour.values
    h1, h4 = f["htf"].values, f["htf4"].values
    ok = np.isfinite(ap) & (ap > 0) & (ap <= 0.03) & (adx > float(cfg["adx_min"]))
    mode = str(cfg.get("htf_mode") or "either")
    if mode == "either":
        ok &= (h1 * side > 0) | (h4 * side > 0)
    elif mode == "both":
        ok &= (h1 * side > 0) & (h4 * side > 0)
    else:
        ok &= (h4 * side > 0)
    if str(cfg.get("signal_set")) == "sync15":
        rsi = f["rsi"].values
        ok &= ~((side > 0) & (rsi > float(cfg["sync15_rsi_max"])))
        ok &= ~((side < 0) & (rsi < float(cfg["sync15_rsi_min"])))
    if cfg.get("hours_skip"):
        ok &= ~np.isin(hr, list(cfg["hours_skip"]))
    side[~ok] = 0.0
    return side


def run():
    data = []
    for sym in SYMS_MAJOR + SYMS_ALT:
        df = load15(sym)
        if df is None or len(df) < 3000:
            continue
        d = df.rename(columns={"o": "open", "h": "high", "l": "low",
                               "c": "close", "v": "volume"})
        f = S.build(d[["open", "high", "low", "close", "volume"]])
        f2 = f.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close"})
        data.append((sym, f, f2))
        print(f"{sym}: {len(f)} 根", flush=True)
    rows = []
    for name, extra in CONFIGS.items():
        cfg = {**S.P, **GATES, **extra}
        Rs, days = [], []
        for sym, f, f2 in data:
            side = side_of(f, cfg)
            sig = np.sign(side)
            n = len(f)
            for i in range(240, n - 2):
                if sig[i] == 0:
                    continue
                out = one(f2, i, int(sig[i]), {"tp_r": 3.0})
                if out is None:
                    continue
                Rs.append(out[0])
                days.append(int(f.index[i].value // 86400e9))
        conf_rows = list(zip(Rs, days))
        st = stats(Rs, days)
        # 4 个半年折叠：看是不是只在某一段成立
        d0 = min(days)
        span = max(days) - d0 + 1
        folds = []
        for k in range(4):
            lo, hi = d0 + span * k // 4, d0 + span * (k + 1) // 4
            sub = [(r, d) for r, d in conf_rows if lo <= d < hi]
            fs = stats([r for r, _ in sub], [d for _, d in sub])
            folds.append((fs["n"], fs["R"], fs["t_daysum"]))
        rows.append({
            "set": name, "n": st["n"], "R": st["R"], "win": st["win"],
            "t_daysum": st["t_daysum"], "t_daymean": st["t_daymean"],
            "h1": st["h1"], "h2": st["h2"],
            **{f"f{k+1}_R": v[1] for k, v in enumerate(folds)},
            **{f"f{k+1}_t": v[2] for k, v in enumerate(folds)},
        })
        print(f"  {name}: n={st['n']} R={st['R']:+.3f} "
              f"t_daysum={st['t_daysum']:+.2f} t_daymean={st['t_daymean']:+.2f}", flush=True)
    out = pd.DataFrame(rows)
    print("\n=== 同周期信号 vs 现役（12 币 × 2 年，扣 9bp，TP 3R / 1R 止损）===")
    print(out.to_string(index=False, float_format=lambda x: f"{x:+.3f}"))
    out.to_csv("out/sync15_lab.csv", index=False)
    print("\n判据：R 更高、t_daysum 更高、且 h1/h2、f1~f4 大多同号 → 才换引擎。")


if __name__ == "__main__":
    run()
