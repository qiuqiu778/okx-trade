"""15m 多指标策略第二轮：换出场方式 + 换策略类型，找扣费后真正为正的组合。

第一轮结论（m15_lab.py，81 组「固定止盈止损」全为负，均值 ≈ -0.09% ≈ 成本）：
15m 上「指标共振 + 对称止盈止损」毛边际≈0，扣掉 0.09% 往返成本就是必亏。
所以这一轮换三个方向：
  A. 趋势延续 + 移动止损（让盈利跑，不死盯固定止盈）
  B. 顺势回调买入（上升趋势里买超卖，而不是追多）
  C. 放量突破
并且：
  - 全部按「多指标同向」筛选（用户红线 2）
  - 止损用 ATR 但夹在 0.4%~1.2%（用户红线 3：30~75x 杠杆下这个宽度离强平还很远）
  - 逐笔成本 0.09% 名义，另跑 0.14% 敏感性
  - 指标只用已收线 bar，入场 = 下一根开盘
"""
import gzip
import os
import time

import numpy as np
import pandas as pd

RT = 0.0009
SYMS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "XRPUSDT", "BNBUSDT",
        "ARBUSDT", "WLDUSDT", "STRKUSDT", "FILUSDT", "ZKUSDT", "TRUMPUSDT"]


def load15(sym):
    for p in (f"data15x/{sym}_15m.csv.gz", f"data15/{sym}_15m.csv"):
        if not os.path.exists(p):
            continue
        try:
            if p.endswith(".gz"):
                with gzip.open(p, "rt") as f:
                    txt = f.read()
            else:
                with open(p) as f:
                    txt = f.read()
        except Exception:
            continue           # 正在下载/写坏的半截文件，跳过
        rows = [ln.split(",")[:6] for ln in txt.strip().splitlines() if ln.strip()]
        df = pd.DataFrame(rows, columns=["ts", "o", "h", "l", "c", "v"]).astype(float)
        df["t"] = pd.to_datetime(df["ts"].astype("int64"), unit="ms", utc=True)
        df = df.set_index("t").sort_index()
        return df[~df.index.duplicated(keep="last")]
    return None


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return (100 - 100 / (1 + up / dn.replace(0, np.nan))).fillna(50)


def build(df):
    c, h, l, v = df["c"], df["h"], df["l"], df["v"]
    f = pd.DataFrame(index=df.index)
    f["o"], f["h"], f["l"], f["c"] = df["o"], h, l, c
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    f["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    f["atr_pct"] = f["atr"] / c
    f["ema12"], f["ema48"] = ema(c, 12), ema(c, 48)
    f["ema20"], f["ema50"], f["ema200"] = ema(c, 20), ema(c, 50), ema(c, 200)
    macd = ema(c, 12) - ema(c, 26)
    f["hist"] = macd - ema(macd, 9)
    f["rsi"] = rsi(c, 14)
    up, dn = h.diff(), -l.diff()
    plus = np.where((up > dn) & (up > 0), up, 0.0)
    minus = np.where((dn > up) & (dn > 0), dn, 0.0)
    atr_ = f["atr"]
    pdi = 100 * pd.Series(plus, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / atr_
    mdi = 100 * pd.Series(minus, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / atr_
    f["pdi"], f["mdi"] = pdi, mdi
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    f["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean().fillna(0)
    mid, sd = c.rolling(20).mean(), c.rolling(20).std()
    f["bb_pos"] = (c - (mid - 2 * sd)) / (4 * sd).replace(0, np.nan)
    f["vol_r"] = v / v.rolling(20).mean().replace(0, np.nan)
    f["ret1"] = c.pct_change()
    f["hi20"] = h.rolling(20).max().shift(1)
    f["lo20"] = l.rolling(20).min().shift(1)
    f["ema48_slope"] = f["ema48"].pct_change(4)
    o1 = df.resample("1h").agg({"o": "first", "h": "max", "l": "min", "c": "last", "v": "sum"}).dropna()
    d1 = np.sign(ema(o1["c"], 20) - ema(o1["c"], 50)).shift(1)
    f["htf"] = d1.reindex(f.index, method="ffill").fillna(0)
    # 4H 方向（更强过滤）
    o4 = df.resample("4h").agg({"o": "first", "h": "max", "l": "min", "c": "last", "v": "sum"}).dropna()
    d4 = np.sign(ema(o4["c"], 12) - ema(o4["c"], 48)).shift(1)
    f["htf4"] = d4.reindex(f.index, method="ffill").fillna(0)
    return f


def votes(f):
    """7 个指标各自投票，返回 (score, valid)"""
    M = []
    M.append(np.sign((f["ema12"] - f["ema48"]).values))
    M.append(np.sign(f["hist"].values))
    R = f["rsi"].values
    M.append(np.where(R > 52, 1.0, np.where(R < 48, -1.0, 0.0)))
    A = f["adx"].values
    M.append(np.where(A > 22, np.sign((f["pdi"] - f["mdi"]).values), 0.0))
    M.append(np.sign(f["bb_pos"].values - 0.5))
    M.append(f["htf"].values)
    VR = f["vol_r"].values
    M.append(np.where(VR > 1.1, np.sign(f["ret1"].values), 0.0))
    M = np.nan_to_num(np.vstack(M), nan=0.0)
    return M.sum(axis=0), (M != 0).sum(axis=0)


def make_signals(f, kind, p):
    """返回 side 数组：+1 多 / -1 空 / 0 不动"""
    c, h, l = f["c"].values, f["h"].values, f["l"].values
    score, valid = votes(f)
    htf = f["htf"].values
    htf4 = f["htf4"].values
    adx = f["adx"].values
    rsi_ = f["rsi"].values
    bbp = f["bb_pos"].values
    vr = f["vol_r"].values
    e48s = f["ema48_slope"].values
    hi20, lo20 = f["hi20"].values, f["lo20"].values
    side = np.zeros(len(c))
    if kind == "mom":                       # A: 共振顺势
        need = p["need"]
        L = (score >= need) & (valid >= p["min_valid"]) & (htf > 0)
        S = (score <= -need) & (valid >= p["min_valid"]) & (htf < 0)
        if p.get("adx_ok", True):
            L &= adx > p["adx_min"]
            S &= adx > p["adx_min"]
        side[L], side[S] = 1, -1
    elif kind == "dip":                     # B: 顺势买回调（逆着短期、顺着大周期）
        L = (htf > 0) & (htf4 >= 0) & (rsi_ < p["rsi_lo"]) & (bbp < p["bb_lo"]) & (e48s > 0)
        S = (htf < 0) & (htf4 <= 0) & (rsi_ > p["rsi_hi"]) & (bbp > p["bb_hi"]) & (e48s < 0)
        side[L], side[S] = 1, -1
    elif kind == "brk":                     # C: 放量突破
        L = (c > hi20) & (vr > p["vol_min"]) & (htf > 0) & (score >= p["need"])
        S = (c < lo20) & (vr > p["vol_min"]) & (htf < 0) & (score <= -p["need"])
        side[L], side[S] = 1, -1
    return side


def simulate(f, side, p, rt=RT):
    o, h, l, c = (f[k].values for k in ("o", "h", "l", "c"))
    atr, ap = f["atr"].values, f["atr_pct"].values
    n = len(o)
    hold, cool = p["hold"], p.get("cool", 2)
    k_sl, sl_lo, sl_hi = p["sl_mult"], 0.004, 0.012
    trail_m = p.get("trail_mult", 2.0)
    mode = p["exit"]
    tp_r = p.get("tp_r", 1.5)
    trades = []
    i, free = 250, 250
    while i < n - 2:
        if i < free:
            i += 1
            continue
        s = int(side[i])
        if s == 0 or not np.isfinite(ap[i]) or ap[i] <= 0 or ap[i] > p.get("max_atr", 0.025):
            i += 1
            continue
        j = i + 1
        if j >= n:
            break
        p0 = o[j]
        if not np.isfinite(p0) or p0 <= 0:
            i += 1
            continue
        sl_pct = min(max(k_sl * ap[i], sl_lo), sl_hi)
        R = p0 * sl_pct
        sl = p0 - s * R
        tp = p0 + s * R * tp_r
        be_moved = False
        best = p0
        hit, exit_p, bars = 0, None, 0
        for k in range(j, min(j + hold, n)):
            bars = k - j + 1
            if s > 0:
                if l[k] <= sl:                        # 保守：bar 内先判止损
                    hit, exit_p = -1, (o[k] if o[k] < sl else sl)
                    break
                if mode in ("fixed", "be") and h[k] >= tp:
                    hit, exit_p = 1, (o[k] if o[k] > tp else tp)
                    break
                best = max(best, h[k])
                if mode == "be" and not be_moved and best >= p0 + R:
                    sl, be_moved = p0, True
                if mode in ("trail", "be"):
                    t_sl = best - trail_m * atr[i]
                    if t_sl > sl and (mode == "trail" or be_moved):
                        sl = t_sl
            else:
                if h[k] >= sl:
                    hit, exit_p = -1, (o[k] if o[k] > sl else sl)
                    break
                if mode in ("fixed", "be") and l[k] <= tp:
                    hit, exit_p = 1, (o[k] if o[k] < tp else tp)
                    break
                best = min(best, l[k])
                if mode == "be" and not be_moved and best <= p0 - R:
                    sl, be_moved = p0, True
                if mode in ("trail", "be"):
                    t_sl = best + trail_m * atr[i]
                    if t_sl < sl and (mode == "trail" or be_moved):
                        sl = t_sl
        if exit_p is None:
            k = min(j + hold, n) - 1
            exit_p, hit, bars = c[k], 0, k - j + 1
        net = s * (exit_p / p0 - 1) - rt
        trades.append({"ts": f.index[j], "side": s, "net": net, "hit": hit, "bars": bars})
        free = j + bars + cool
        i = free
    return trades


def stats(trades, days):
    if len(trades) < 20:
        return None
    tr = sorted(trades, key=lambda x: x["ts"])
    net = np.array([t["net"] for t in tr])
    mid_t = tr[0]["ts"] + (tr[-1]["ts"] - tr[0]["ts"]) / 2
    a = np.array([t["net"] for t in tr if t["ts"] <= mid_t])
    b = np.array([t["net"] for t in tr if t["ts"] > mid_t])
    sd = net.std(ddof=1)
    return {"n": len(net), "mean": net.mean(), "win": (net > 0).mean(),
            "t": net.mean() / (sd / np.sqrt(len(net))) if sd > 0 else 0,
            "h1": a.mean() if len(a) else 0, "h2": b.mean() if len(b) else 0,
            "h1n": len(a), "h2n": len(b),
            "ex5": np.sort(net)[:-5].mean() if len(net) > 10 else net.mean(),
            "per_day": len(net) / max(days, 1), "bars": np.mean([t["bars"] for t in tr]),
            "wr_l": (net[[t["side"] > 0 for t in tr]] > 0).mean() if any(t["side"] > 0 for t in tr) else 0,
            "n_l": sum(1 for t in tr if t["side"] > 0), "n_s": sum(1 for t in tr if t["side"] < 0),
            "mean_l": net[[t["side"] > 0 for t in tr]].mean() if any(t["side"] > 0 for t in tr) else 0,
            "mean_s": net[[t["side"] < 0 for t in tr]].mean() if any(t["side"] < 0 for t in tr) else 0}


def main():
    t0 = time.time()
    data = {}
    for sym in SYMS:
        df = load15(sym)
        if df is None or len(df) < 3000:
            continue
        f = build(df)
        days = (df.index[-1] - df.index[0]).total_seconds() / 86400
        data[sym] = (f, days)
        print(f"{sym}: {len(df)} 根 {df.index[0]:%Y-%m-%d}→{df.index[-1]:%Y-%m-%d}", flush=True)
    total_days = sum(d for _, d in data.values()) / max(len(data), 1)

    configs = []
    for kind, params in [
        ("mom", [{"need": 4, "min_valid": 5}, {"need": 5, "min_valid": 6}, {"need": 6, "min_valid": 7}]),
        ("dip", [{"rsi_lo": 35, "rsi_hi": 65, "bb_lo": 0.35, "bb_hi": 0.65},
                 {"rsi_lo": 30, "rsi_hi": 70, "bb_lo": 0.25, "bb_hi": 0.75},
                 {"rsi_lo": 40, "rsi_hi": 60, "bb_lo": 0.45, "bb_hi": 0.55}]),
        ("brk", [{"need": 4, "vol_min": 1.5}, {"need": 5, "vol_min": 1.3}, {"need": 4, "vol_min": 2.0}]),
    ]:
        for g in params:
            for exit_mode in ("fixed", "trail", "be"):
                for sl_mult, tp_r, trail_m in [(1.5, 1.5, 2.0), (2.0, 2.0, 2.5), (2.5, 3.0, 3.0)]:
                    for hold in (16, 48, 96):
                        c = {"kind": kind, "exit": exit_mode, "sl_mult": sl_mult,
                             "tp_r": tp_r, "trail_mult": trail_m, "hold": hold,
                             "cool": 2, "adx_min": 22, "adx_ok": True}
                        c.update(g)
                        configs.append(c)
    print(f"\n{len(configs)} 组配置，{len(data)} 币，平均 {total_days:.0f} 天", flush=True)

    rows = []
    for idx, c in enumerate(configs):
        allt, per = [], {}
        for sym, (f, days) in data.items():
            sd = make_signals(f, c["kind"], c)
            tr = simulate(f, sd, c)
            allt += tr
            per[sym] = tr
        m = stats(allt, total_days)
        if not m:
            continue
        pos = sum(1 for tr in per.values() if len(tr) >= 8 and np.mean([t["net"] for t in tr]) > 0)
        rows.append({**{k: v for k, v in c.items() if k != "adx_ok"}, **m, "pos_syms": pos})
        if (idx + 1) % 20 == 0:
            print(f"  {idx+1}/{len(configs)}  {time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv("out/m15_lab2.csv", index=False)
    show = ["kind", "exit", "need", "rsi_lo", "sl_mult", "tp_r", "trail_mult", "hold",
            "n", "mean", "win", "t", "h1", "h2", "ex5", "per_day", "pos_syms", "mean_l", "mean_s"]
    for k in show:
        if k not in df:
            df[k] = np.nan
    good = df[(df["mean"] > 0.001) & (df["h1"] > 0) & (df["h2"] > 0)
              & (df["ex5"] > 0) & (df["n"] >= 200) & (df["t"] > 2)]
    print(f"\n=== 通过全部门槛（净均值>0.10%、两段正、去最好5笔仍正、t>2、≥200笔）: {len(good)} 组 ===")
    print(good.sort_values("t", ascending=False)[show].head(20).to_string(
        index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== 净期望前 15 ===")
    print(df.sort_values("mean", ascending=False)[show].head(15).to_string(
        index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\n{time.time()-t0:.0f}s → out/m15_lab2.csv", flush=True)


if __name__ == "__main__":
    main()
