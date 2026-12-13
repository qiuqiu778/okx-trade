#!/usr/bin/env python3
"""exit_lab.py —— 同一批入场信号，只换出场规则，看「提前止盈 / 反转出场」能不能救。

用户的问题：信号差，而且**信号反转前没止盈**（浮盈回吐、最后打成止损）。
这里用现役 votes6 信号（12 币 × 2 年 15m，扣 9bp）逐笔统计：

  1. MFE（最大有利偏移，按 R 计）分布：多少笔曾经到过 +0.5R / +1R，最后却亏？
  2. 各种出场规则的净期望（R）：
     - 固定止盈 0.5R / 1R / 1.5R / 2R / 3R（止损统一 1R，持满 96 根）
     - 1R 平一半 + 剩余保本（分批止盈）
     - 反转出场：浮盈 ≥0.3R 后，15m EMA12 下穿 EMA48（多单）/ 上穿（空单）→ 下一根开盘平
     - RSI 反转出场：浮盈 ≥0.3R 后 RSI 穿过 50 → 平
  3. 每笔都给「按日聚类」的 t（同一天多币触发不重复计数）。

口径和 m15_lab 一致：信号只用已收线 bar，入场下一根 open，同根 bar 两边都到按止损算。
"""
import numpy as np
import pandas as pd

from m15_lab import SYMS_MAJOR, SYMS_ALT, load15, indicators

RT_COST = 0.0009


def votes6(f):
    t = np.sign(f["ema12"] - f["ema48"])
    macd = np.sign(f["macd_hist"])
    rsi = np.where(f["rsi"] > 52, 1.0, np.where(f["rsi"] < 48, -1.0, 0.0))
    adx_s = np.where(f["adx"] > 22, np.sign(f["pdi"] - f["mdi"]), 0.0)
    bb = np.sign(f["bb_pos"] - 0.5)
    htf = np.nan_to_num(f["htf_dir"].values, nan=0.0)
    vol = np.where(f["vol_ratio"] > 1.1, np.sign(f["ret1"]), 0.0)
    score = np.nansum(np.vstack([t, macd, rsi, adx_s, bb, htf, vol]), axis=0)
    out = np.zeros(len(f))
    out[score >= 6] = 1
    out[score <= -6] = -1
    return out


def entries(f, sig):
    """返回入场下标列表（j = 信号下一根，作为入场 bar）。"""
    ap = f["atr_pct"].values
    out = []
    i = 240
    n = len(sig)
    while i < n - 2:
        s = int(sig[i])
        if s == 0 or not np.isfinite(ap[i]) or ap[i] <= 0 or ap[i] > 0.035:
            i += 1
            continue
        out.append((i, s))
        i += 1
    return out


def one(f, i, side, rule):
    """模拟一笔。rule: dict(kind=..., tp_r=..., be_r=...)。返回 (R, bars, mfe_R, hit)"""
    o, h, l, c = (f[k].values for k in ("open", "high", "low", "close"))
    ap = f["atr_pct"].values
    e12, e48 = f["ema12"].values, f["ema48"].values
    rsi = f["rsi"].values
    n = len(o)
    j = i + 1
    p0 = o[j]
    if not np.isfinite(p0) or p0 <= 0:
        return None
    sl_pct = min(max(3.5 * ap[i], 0.006), 0.020)
    sl_p = p0 * (1 - side * sl_pct)
    hold = int(rule.get("hold") or 96)   # 反转快打可以缩短持有期
    tp_r = rule.get("tp_r")
    tp_p = p0 * (1 + side * sl_pct * tp_r) if tp_r else None
    be_r = rule.get("be_r")
    rev = rule.get("reversal")
    mfe = 0.0
    moved_be = False
    half_done = False
    realized = 0.0
    size = 1.0
    cost = RT_COST / sl_pct
    for k in range(j, min(j + hold, n)):
        # 同根先判止损（保守）
        if side > 0:
            if l[k] <= sl_p:
                exit_p = o[k] if o[k] < sl_p else sl_p
                R = (exit_p / p0 - 1) / sl_pct
                return (realized + size * R - cost, k - j + 1, mfe, -1)
            fav = (h[k] - p0) / p0 / sl_pct
            if tp_p and h[k] >= tp_p:
                exit_p = o[k] if o[k] > tp_p else tp_p
                R = (exit_p / p0 - 1) / sl_pct
                return (realized + size * R - cost, k - j + 1, max(mfe, fav), 1)
        else:
            if h[k] >= sl_p:
                exit_p = o[k] if o[k] > sl_p else sl_p
                R = (1 - exit_p / p0) / sl_pct
                return (realized + size * R - cost, k - j + 1, mfe, -1)
            fav = (p0 - l[k]) / p0 / sl_pct
            if tp_p and l[k] <= tp_p:
                exit_p = o[k] if o[k] < tp_p else tp_p
                R = (1 - exit_p / p0) / sl_pct
                return (realized + size * R - cost, k - j + 1, max(mfe, fav), 1)
        mfe = max(mfe, fav)
        # 保本 1R：浮盈到 1R 把整仓止损移到开仓价（不平仓，不锁利）
        if rule.get("be_full_r") and fav >= float(rule["be_full_r"]):
            sl_p = max(sl_p, p0) if side > 0 else min(sl_p, p0)
        # Chandelier 追踪：止损 = 持仓期峰值 − N×ATR（只抬不降）
        if rule.get("chand"):
            n_atr = float(rule["chand"]) * float(ap[i])
            if side > 0:
                sl_p = max(sl_p, p0 * (1 + mfe * sl_pct) - n_atr)
            else:
                sl_p = min(sl_p, p0 * (1 - mfe * sl_pct) + n_atr)
        # 分批止盈：到 be_r 平一半，剩余止损移到开仓价
        if be_r and not half_done and fav >= be_r:
            half_done = True
            realized += 0.5 * be_r
            size = 0.5
            sl_p = p0
            continue
        # 反转出场：浮盈 ≥0.3R 后反向信号 → 下一根开盘平（这里按当前 bar 收盘价近似）
        if rev and mfe >= 0.3:
            if k + 1 < n:
                flip = ((side > 0 and e12[k] < e48[k] and e12[k - 1] >= e48[k - 1]) or
                        (side < 0 and e12[k] > e48[k] and e12[k - 1] <= e48[k - 1]))
                rsi_flip = ((side > 0 and rsi[k] < 50 <= rsi[k - 1]) or
                            (side < 0 and rsi[k] > 50 >= rsi[k - 1]))
                if (rev == "ema" and flip) or (rev == "rsi" and rsi_flip) or rev == "both" and (flip or rsi_flip):
                    exit_p = o[k + 1]
                    R = side * (exit_p / p0 - 1) / sl_pct
                    return (realized + size * R - cost, k - j + 2, mfe, 0)
    k = min(j + hold, n) - 1
    R = side * (c[k] / p0 - 1) / sl_pct
    return (realized + size * R - cost, k - j + 1, mfe, 0)


def agg(rows, name):
    """汇总一组出场规则：R、三个 t 口径、回吐率。口径统一走 stats.py。"""
    from stats import stats
    R = np.array([r[0] for r in rows])
    mfe = np.array([r[2] for r in rows])
    days = [int(r[1]) // 96 for r in rows]
    st = stats(R, days)
    return {"rule": name, "n": st["n"], "R": st["R"],
            "t_trade": st["t_trade"], "t_daysum": st["t_daysum"],
            "t_daymean": st["t_daymean"], "h1": st["h1"], "h2": st["h2"],
            "win": st["win"],
            "mfe>=0.5R": (mfe >= 0.5).mean(), "mfe>=1R": (mfe >= 1).mean(),
            "gave_back": ((mfe >= 0.5) & (R < 0)).mean()}


def main():
    rules = {
        "TP0.5R": {"tp_r": 0.5}, "TP1R": {"tp_r": 1.0}, "TP1.5R": {"tp_r": 1.5},
        "TP2R": {"tp_r": 2.0}, "TP3R(现役)": {"tp_r": 3.0},
        "1R平半+保本": {"tp_r": 4.0, "be_r": 1.0},
        "保本1R": {"tp_r": 3.0, "be_full_r": 1.0},
        "2ATR追踪": {"tp_r": 3.0, "chand": 2.0},
        "3ATR追踪": {"tp_r": 3.0, "chand": 3.0},
        "反转ema": {"tp_r": 3.0, "reversal": "ema"},
        "反转rsi": {"tp_r": 3.0, "reversal": "rsi"},
    }
    data = []
    for sym in SYMS_MAJOR + SYMS_ALT:
        df = load15(sym)
        if df is None or len(df) < 3000:
            continue
        f = indicators(df)
        sig = votes6(f)
        ent = entries(f, sig)
        data.append((sym, f, ent))
        print(f"{sym}: {len(ent)} 个入场点", flush=True)
    rows = {k: [] for k in rules}
    for sym, f, ent in data:
        for i, s in ent:
            for k, r in rules.items():
                out = one(f, i, s, r)
                if out:
                    rows[k].append((out[0], i, out[2], out[3]))
    res = [agg(v, k) for k, v in rows.items()]
    df = pd.DataFrame(res).sort_values("R", ascending=False)
    print("\n=== 同一批入场信号，换出场规则（12 币 × 2 年，扣 9bp）===")
    print(df.to_string(index=False, float_format=lambda x: f"{x:+.3f}"))
    df.to_csv("out/exit_lab.csv", index=False)


if __name__ == "__main__":
    main()
