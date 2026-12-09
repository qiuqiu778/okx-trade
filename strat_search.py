#!/usr/bin/env python3
"""strat_search.py —— 换「底层开仓逻辑」的对照实验（只读本地 15m 数据，不联网下单）。

为什么要有它：实盘那套「7 因子 ≥6 票」在 55 笔真实成交上期望 -0.40R，
旧研究也证明它扣费后负期望。现在要找的是**不同的入场逻辑**，不是继续调阈值。

口径（和 m15_lab 一致，不偷看未来）：
  * 只用已收线 bar：第 i 根收盘出信号 → 入场 = 第 i+1 根 open
  * 止损/止盈按 bar 内 high/low 判断；同根 bar 两边都到 → 先算止损（保守）
  * 成本：往返 9bp（实盘实测 maker 26% / taker 74% ≈ 6.2bp，这里按 9bp 更保守）
  * 同时只持一个仓/币，平仓后冷却 cool 根
  * R = 这笔净盈亏 ÷ 开仓时止损距离（价格百分比），和实盘 analysis 的 R 口径一致

用法: python3 strat_search.py [--exit 0,1,2] [--only 名称]

输出：每个「信号族 × 出场」的 笔数 / 平均 R / 胜率 / t / 前后两段 / 逐币正期望数 /
      按日聚类的 t（去掉「同一天 12 币一起触发被算成 12 笔」的假象）。
"""
import argparse
import time

import numpy as np
import pandas as pd

from m15_lab import SYMS_MAJOR, SYMS_ALT, load15, indicators

RT_COST = 0.0009


# ---------------- 额外特征 ----------------
def enrich(f, df):
    c, h, l, v = f["close"], f["high"], f["low"], f["v"] if "v" in f else df["v"]
    for n in (48, 144, 288):
        f[f"ema{n}"] = c.ewm(span=n, adjust=False).mean()
    f["don20_hi"] = h.rolling(20).max().shift(1)
    f["don20_lo"] = l.rolling(20).min().shift(1)
    f["don50_hi"] = h.rolling(50).max().shift(1)
    f["don50_lo"] = l.rolling(50).min().shift(1)
    mid = c.rolling(20).mean()
    sd = c.rolling(20).std()
    f["bb_up"] = mid + 2 * sd
    f["bb_dn"] = mid - 2 * sd
    f["bb_width"] = (4 * sd / mid).replace(0, np.nan)
    f["bw_pct"] = f["bb_width"].rolling(300).rank(pct=True)
    # 4H 趋势（用 15m 合成，shift(1) 只用已收线）
    o4 = df.resample("4h").agg({"o": "first", "h": "max", "l": "min",
                                "c": "last", "v": "sum"}).dropna()
    e12 = o4["c"].ewm(span=12, adjust=False).mean()
    e48 = o4["c"].ewm(span=48, adjust=False).mean()
    f["h4_dir"] = np.sign(e12 - e48).shift(1).reindex(f.index, method="ffill")
    # 1H EMT 方向（m15_lab 的 htf_dir 就是 1H ema20/50，shift 过）
    f["rsi_prev"] = f["rsi"].shift(1)
    f["ema20_prev"] = f["ema20"].shift(1)
    f["up3"] = (f["ret1"] > 0).astype(int) + (f["ret1"].shift(1) > 0).astype(int) \
        + (f["ret1"].shift(2) > 0).astype(int)
    return f


# ---------------- 信号族：返回数组 +1 做多 / -1 做空 / 0 不做 ----------------
def sig_votes(f, need=6):
    """实盘现在这套的复刻：7 因子投票，|score|>=need。"""
    t = np.sign(f["ema12"] - f["ema48"])
    macd = np.sign(f["macd_hist"])
    rsi = np.where(f["rsi"] > 52, 1.0, np.where(f["rsi"] < 48, -1.0, 0.0))
    adx_s = np.where(f["adx"] > 22, np.sign(f["pdi"] - f["mdi"]), 0.0)
    bb = np.sign(f["bb_pos"] - 0.5)
    htf = np.nan_to_num(f["htf_dir"].values, nan=0.0)
    vol = np.where(f["vol_ratio"] > 1.1, np.sign(f["ret1"]), 0.0)
    score = np.nansum(np.vstack([t, macd, rsi, adx_s, bb, htf, vol]), axis=0)
    out = np.zeros(len(f))
    out[score >= need] = 1
    out[score <= -need] = -1
    return out


def sig_ema_cross(f):
    """15m EMA12/48 穿越 + 1H 同向 + ADX>20（事件型，不是状态型）。"""
    e12, e48 = f["ema12"].values, f["ema48"].values
    cross_up = (e12 > e48) & (np.roll(e12, 1) <= np.roll(e48, 1))
    cross_dn = (e12 < e48) & (np.roll(e12, 1) >= np.roll(e48, 1))
    htf = np.nan_to_num(f["htf_dir"].values, nan=0.0)
    adx = f["adx"].values
    out = np.zeros(len(f))
    out[cross_up & (htf >= 0) & (adx > 20)] = 1
    out[cross_dn & (htf <= 0) & (adx > 20)] = -1
    return out


def sig_pullback(f):
    """顺势回调：1H 趋势方向 + 回落 EMA20 后重新收回 + ADX>18。"""
    c = f["close"].values
    e20 = f["ema20"].values
    e20p = f["ema20_prev"].values
    htf = np.nan_to_num(f["htf_dir"].values, nan=0.0)
    adx = f["adx"].values
    rsi = f["rsi"].values
    up = (htf > 0) & (adx > 18) & (c > e20) & (np.roll(c, 1) <= e20p)
    dn = (htf < 0) & (adx > 18) & (c < e20) & (np.roll(c, 1) >= e20p)
    # 或者 RSI 回到 45 以下再抬头（更宽松的回调定义）
    up2 = (htf > 0) & (adx > 20) & (rsi > 50) & (f["rsi_prev"].values < 46)
    dn2 = (htf < 0) & (adx > 20) & (rsi < 50) & (f["rsi_prev"].values > 54)
    out = np.zeros(len(f))
    out[up | up2] = 1
    out[dn | dn2] = -1
    return out


def sig_breakout(f):
    """区间突破：收破 20 根高/低 + 放量 1.3 倍 + ADX>25 + 1H/4H 同向。"""
    c = f["close"].values
    hi, lo = f["don20_hi"].values, f["don20_lo"].values
    vol = f["vol_ratio"].values
    adx = f["adx"].values
    htf = np.nan_to_num(f["htf_dir"].values, nan=0.0)
    h4 = np.nan_to_num(f["h4_dir"].values, nan=0.0)
    out = np.zeros(len(f))
    out[(c > hi) & (vol > 1.3) & (adx > 25) & (htf >= 0) & (h4 >= 0)] = 1
    out[(c < lo) & (vol > 1.3) & (adx > 25) & (htf <= 0) & (h4 <= 0)] = -1
    return out


def sig_rsi_rev(f):
    """顺势极端反转：1H 涨势里 RSI<30 接多；1H 跌势里 RSI>70 接空（只吃回调，不抄底）。"""
    rsi = f["rsi"].values
    htf = np.nan_to_num(f["htf_dir"].values, nan=0.0)
    out = np.zeros(len(f))
    out[(htf > 0) & (rsi < 30)] = 1
    out[(htf < 0) & (rsi > 70)] = -1
    return out


def sig_bb_rev(f):
    """布林带外侧回归：1H 涨势里跌破下轨接多（均值回归），反之。"""
    c = f["close"].values
    htf = np.nan_to_num(f["htf_dir"].values, nan=0.0)
    adx = f["adx"].values
    out = np.zeros(len(f))
    out[(htf > 0) & (c < f["bb_dn"].values) & (adx < 35)] = 1
    out[(htf < 0) & (c > f["bb_up"].values) & (adx < 35)] = -1
    return out


def sig_squeeze(f):
    """波动收缩后突破：BB 宽度在 300 根最低 25% 分位 + 收破 20 根高/低。"""
    c = f["close"].values
    bw = f["bw_pct"].values
    vol = f["vol_ratio"].values
    out = np.zeros(len(f))
    out[(bw < 0.25) & (c > f["don20_hi"].values) & (vol > 1.2)] = 1
    out[(bw < 0.25) & (c < f["don20_lo"].values) & (vol > 1.2)] = -1
    return out


def sig_mom_burst(f):
    """动量爆发：连续 3 根阳线 + 放量 + 站上 EMA50 + ADX>25。"""
    c = f["close"].values
    htf = np.nan_to_num(f["htf_dir"].values, nan=0.0)
    out = np.zeros(len(f))
    out[(f["up3"].values == 3) & (f["vol_ratio"].values > 1.4) & (c > f["ema50"].values)
        & (f["adx"].values > 25) & (htf > 0)] = 1
    out[(f["up3"].values == 0) & (f["vol_ratio"].values > 1.4) & (c < f["ema50"].values)
        & (f["adx"].values > 25) & (htf < 0)] = -1
    return out


def sig_h4_trend(f):
    """4H EMA12/48 方向 + 15m 回踩 EMA48 不破（低价买趋势）。"""
    c = f["close"].values
    h4 = np.nan_to_num(f["h4_dir"].values, nan=0.0)
    e48 = f["ema48"].values
    out = np.zeros(len(f))
    out[(h4 > 0) & (c > e48 * 1.002) & (c < e48 * 1.02) & (f["rsi"].values < 60)] = 1
    out[(h4 < 0) & (c < e48 * 0.998) & (c > e48 * 0.98) & (f["rsi"].values > 40)] = -1
    return out


SIGS = {
    "votes6": lambda f: sig_votes(f, 6),
    "votes7": lambda f: sig_votes(f, 7),
    "ema_cross": sig_ema_cross,
    "pullback": sig_pullback,
    "breakout": sig_breakout,
    "rsi_rev": sig_rsi_rev,
    "bb_rev": sig_bb_rev,
    "squeeze": sig_squeeze,
    "mom_burst": sig_mom_burst,
    "h4_trend": sig_h4_trend,
}

# 出场方案：(止损 ATR 倍数, 止盈 R, 最长持有 bar, 保本触发 R)
EXITS = {
    "X0_live": (3.5, 3.0, 96, None),
    "X1_tight": (2.0, 1.5, 32, None),
    "X2_be": (3.5, 3.0, 96, 1.0),
    "X3_trail": (2.5, 4.0, 96, 1.0),
}


def sim(f, sig, exit_cfg, sl_lo=0.006, sl_hi=0.020, cool=2, max_atr_pct=0.035,
        hour_skip=(), long_only=False):
    """按信号数组逐 bar 模拟；返回每笔 dict（含 net、R）。"""
    o, h, l, c = (f[k].values for k in ("open", "high", "low", "close"))
    a, ap = f["atr"].values, f["atr_pct"].values
    hours = np.asarray(f.index.hour)
    n = len(o)
    k_sl, tp_r, hold, be_r = exit_cfg
    trades = []
    i = 240
    while i < n - 2:
        side = int(sig[i])
        if side == 0:
            i += 1
            continue
        if hours[i] in hour_skip:
            i += 1
            continue
        if long_only and side < 0:
            i += 1
            continue
        if not np.isfinite(a[i]) or a[i] <= 0 or not np.isfinite(ap[i]) or ap[i] > max_atr_pct:
            i += 1
            continue
        j = i + 1
        p0 = o[j]
        if not np.isfinite(p0) or p0 <= 0:
            i += 1
            continue
        sl_pct = min(max(k_sl * ap[i], sl_lo), sl_hi)
        sl_p = p0 * (1 - side * sl_pct)
        tp_p = p0 * (1 + side * sl_pct * tp_r)
        moved_be = False
        exit_p, hit, bars = None, 0, 0
        for k in range(j, min(j + hold, n)):
            bars = k - j + 1
            # 保本/追踪：先看是否已到 1R，把止损挪到开仓价（用已收线前的 high/low 判断）
            if be_r is not None and not moved_be:
                best = (h[k] - p0) / p0 if side > 0 else (p0 - l[k]) / p0
                if best >= sl_pct * be_r:
                    moved_be = True
                    sl_p = p0
            if side > 0:
                if l[k] <= sl_p:
                    exit_p = o[k] if o[k] < sl_p else sl_p
                    hit = -1 if sl_p < p0 else 0
                    break
                if h[k] >= tp_p:
                    exit_p = o[k] if o[k] > tp_p else tp_p
                    hit = 1
                    break
            else:
                if h[k] >= sl_p:
                    exit_p = o[k] if o[k] > sl_p else sl_p
                    hit = -1 if sl_p > p0 else 0
                    break
                if l[k] <= tp_p:
                    exit_p = o[k] if o[k] < tp_p else tp_p
                    hit = 1
                    break
        if exit_p is None:
            k = min(j + hold, n) - 1
            exit_p, hit, bars = c[k], 0, k - j + 1
        gross = side * (exit_p / p0 - 1)
        net = gross - RT_COST
        trades.append({"i": j, "side": side, "net": net, "R": net / sl_pct,
                       "hit": hit, "bars": bars,
                       "day": int(f.index[j].value // 86400e9)})
        i = j + bars + cool
    return trades


def stats(trades, name):
    if len(trades) < 30:
        return None
    net = np.array([t["net"] for t in trades])
    R = np.array([t["R"] for t in trades])
    n = len(net)
    by_day = {}
    for t in trades:
        by_day.setdefault(t["day"], []).append(t["R"])
    day_R = np.array([np.mean(v) for v in by_day.values()])
    t_day = day_R.mean() / (day_R.std(ddof=1) / np.sqrt(len(day_R))) \
        if len(day_R) > 2 and day_R.std() > 0 else 0
    mid = n // 2
    return {
        "signal": name.split("|")[0], "exit": name.split("|")[1],
        "n": n, "R_mean": R.mean(), "net_mean_pct": net.mean() * 100,
        "win": (net > 0).mean(),
        "t": t_day,
        "h1_R": R[:mid].mean(), "h2_R": R[mid:].mean(),
        "tp_hit": np.mean([t["hit"] == 1 for t in trades]),
        "sl_hit": np.mean([t["hit"] == -1 for t in trades]),
        "avg_bars": np.mean([t["bars"] for t in trades]),
        "per_day": n,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--exits", default="X0_live,X1_tight,X2_be")
    ap.add_argument("--hour_skip", default="")
    ap.add_argument("--long_only", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    names = [s for s in SIGS if not args.only or s in args.only.split(",")]
    exit_names = [e for e in EXITS if e in args.exits.split(",")]
    hour_skip = tuple(int(x) for x in args.hour_skip.split(",") if x)

    data = {}
    for sym in SYMS_MAJOR + SYMS_ALT:
        df = load15(sym)
        if df is None or len(df) < 3000:
            continue
        f = enrich(indicators(df), df)
        data[sym] = f
        print(f"{sym}: {len(df)} bars {df.index[0]:%Y-%m-%d}→{df.index[-1]:%Y-%m-%d}",
              flush=True)

    rows = []
    for sname in names:
        sigs = {sym: SIGS[sname](f) for sym, f in data.items()}
        for ename in exit_names:
            allt, pos_syms, cnt = [], 0, 0
            for sym, f in data.items():
                tr = sim(f, sigs[sym], EXITS[ename], hour_skip=hour_skip,
                         long_only=args.long_only)
                allt += tr
                cnt += 1
                if len(tr) >= 15 and np.mean([t["R"] for t in tr]) > 0:
                    pos_syms += 1
            st = stats(allt, f"{sname}|{ename}")
            if st is None:
                continue
            st["pos_syms"] = f"{pos_syms}/{cnt}"
            rows.append(st)
            print(f"  {sname:12s} {ename:9s} n={st['n']:5d} "
                  f"R={st['R_mean']:+.3f} win={st['win']:.0%} "
                  f"t_day={st['t']:+.2f} h1={st['h1_R']:+.3f} h2={st['h2_R']:+.3f} "
                  f"pos={st['pos_syms']}", flush=True)

    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values("R_mean", ascending=False)
        df.to_csv("out/strat_search.csv", index=False)
        print("\n=== 按平均 R 排序 ===")
        print(df.to_string(index=False, float_format=lambda x: f"{x:+.3f}"))
        good = df[(df["R_mean"] > 0.05) & (df["h1_R"] > 0) & (df["h2_R"] > 0)]
        print(f"\n符合条件的（R>0.05、前后两段都正）: {len(good)} 组")
    print(f"\n耗时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
