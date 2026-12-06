"""部署前最终验证：直接调用 m15_sig（实盘用的同一份代码）跑一遍全历史。

回答三个问题：
1. 这套「15m 多指标共振 + 2.5ATR 止损 + 3R 止盈 + 24h 时间止损」扣费后是正是负？
2. 三种执行口径下差多少？maker 开 + maker 止盈（0.045%）/ maker 开 + taker 平（0.09%）/
   taker 开平 + 滑点（0.14%）
3. 把每笔按「止损 = 权益 0.6%」换算成权益曲线，最长连亏和月收益是多少？
"""
import gzip
import os
import time

import numpy as np
import pandas as pd

import m15_sig as S

SYMS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "XRPUSDT", "BNBUSDT",
        "ARBUSDT", "WLDUSDT", "STRKUSDT", "FILUSDT", "ZKUSDT", "TRUMPUSDT"]
COSTS = {"maker+maker": 0.00045, "maker+taker": 0.0009, "taker+taker+slippage": 0.0014}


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
        df = df[~df.index.duplicated(keep="last")].rename(
            columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
        return df
    return None


def signals(f, cfg):
    """用 m15_sig 的投票/过滤逻辑，逐 bar 生成 side 数组（不含未来数据）。"""
    M = S.vote_matrix(f)
    score = M.sum(axis=0)
    valid = (M != 0).sum(axis=0)
    adx = f["adx"].values
    h4 = f["htf4"].values
    ap = f["atr_pct"].values
    n = len(score)
    side = np.zeros(n)
    need, mv = cfg["need"], cfg["min_valid"]
    L = (score >= need) & (valid >= mv) & (adx > cfg["adx_min"])
    Sh = (score <= -need) & (valid >= mv) & (adx > cfg["adx_min"])
    if cfg["htf4_align"]:
        L &= h4 > 0
        Sh &= h4 < 0
    ok = np.isfinite(ap) & (ap > 0) & (ap <= cfg["max_atr_pct"])
    if cfg.get("hours"):
        hr = f.index.hour.values
        ok &= (hr >= cfg["hours"][0]) & (hr < cfg["hours"][1])
    side[L & ok] = 1
    side[Sh & ok] = -1
    return side


def simulate(f, side, cfg, cost):
    o, h, l, c = (f[k].values for k in ("o", "h", "l", "c"))   # S.build 把列名改成 o/h/l/c
    atr, ap = f["atr"].values, f["atr_pct"].values
    n = len(o)
    trades = []
    i, free = 250, 250
    while i < n - 2:
        if i < free:
            i += 1
            continue
        s = int(side[i])
        if s == 0:
            i += 1
            continue
        j = i + 1
        if j >= n:
            break
        p0 = o[j]
        if not np.isfinite(p0) or p0 <= 0:
            i += 1
            continue
        sl_pct = min(max(cfg["sl_mult"] * ap[i], cfg["sl_lo"]), cfg["sl_hi"])
        tp_pct = cfg["tp_r"] * sl_pct
        sl = p0 - s * p0 * sl_pct
        tp = p0 + s * p0 * tp_pct
        hit, exit_p, bars = 0, None, 0
        for k in range(j, min(j + cfg["hold_bars"], n)):
            bars = k - j + 1
            if s > 0:
                if l[k] <= sl:
                    hit, exit_p = -1, (o[k] if o[k] < sl else sl)
                    break
                if h[k] >= tp:
                    hit, exit_p = 1, (o[k] if o[k] > tp else tp)
                    break
            else:
                if h[k] >= sl:
                    hit, exit_p = -1, (o[k] if o[k] > sl else sl)
                    break
                if l[k] <= tp:
                    hit, exit_p = 1, (o[k] if o[k] < tp else tp)
                    break
        if exit_p is None:
            k = min(j + cfg["hold_bars"], n) - 1
            exit_p, hit, bars = c[k], 0, k - j + 1
        net = s * (exit_p / p0 - 1) - cost
        trades.append({"ts": f.index[j], "side": s, "net": net, "hit": hit,
                       "bars": bars, "sl_pct": sl_pct})
        free = j + bars + 2
        i = free
    return trades


def metrics(trades, days, label=""):
    if len(trades) < 10:
        return None
    tr = sorted(trades, key=lambda x: x["ts"])
    net = np.array([t["net"] for t in tr])
    mid = tr[0]["ts"] + (tr[-1]["ts"] - tr[0]["ts"]) / 2
    a = np.array([t["net"] for t in tr if t["ts"] <= mid])
    b = np.array([t["net"] for t in tr if t["ts"] > mid])
    sd = net.std(ddof=1)
    tstat = net.mean() / (sd / np.sqrt(len(net))) if sd > 0 else 0
    # 按「止损 = 权益 0.6%」换算成权益百分比，并compound
    eq, peak, dd, curve = 1.0, 1.0, 0.0, []
    for tp in tr:
        r = tp["net"] / tp["sl_pct"] * 0.006     # 每笔盈亏 / 止损距离 × 单笔风险
        eq *= (1 + r)
        peak = max(peak, eq)
        dd = min(dd, eq / peak - 1)
        curve.append((tp["ts"], eq))
    mon = {}
    for t, e in curve:
        mon[str(t)[:7]] = e
    months = sorted(mon)
    rets = []
    prev = 1.0
    for m in months:
        rets.append(mon[m] / prev - 1)
        prev = mon[m]
    return {"label": label, "n": len(net), "mean": net.mean(), "win": (net > 0).mean(),
            "t": tstat, "h1": a.mean() if len(a) else 0, "h2": b.mean() if len(b) else 0,
            "per_day": len(net) / max(days, 1), "TP": (net > 0).mean(),
            "eq": eq - 1, "dd": dd, "months": len(rets),
            "mon_pos": sum(1 for r in rets if r > 0),
            "worst_mon": min(rets) if rets else 0}


def main():
    t0 = time.time()
    data = {}
    for sym in SYMS:
        df = load15(sym)
        if df is None or len(df) < 3000:
            continue
        f = S.build(df)
        days = (df.index[-1] - df.index[0]).total_seconds() / 86400
        data[sym] = (f, days)
        print(f"{sym}: {len(df)} 根 {df.index[0]:%Y-%m-%d}→{df.index[-1]:%Y-%m-%d}", flush=True)
    if not data:
        print("没有数据"); return
    avg_days = sum(d for _, d in data.values()) / len(data)

    base = {**S.P, "max_atr_pct": 0.03}
    variants = [
        ("部署版 need5 htf4 TP3R hold24h", {}),
        ("need4（更频繁）", {"need": 4, "min_valid": 4}),
        ("need6（更严）", {"need": 6, "min_valid": 6}),
        ("不要 4H 对齐", {"htf4_align": False}),
        ("TP 2R", {"tp_r": 2.0}),
        ("hold 48 根=12h", {"hold_bars": 48}),
    ]
    rows = []
    for name, over in variants:
        cfg = {**base, **over}
        sig = {sym: signals(f, cfg) for sym, (f, _) in data.items()}
        for cname, cost in COSTS.items():
            allt = []
            for sym, (f, _) in data.items():
                allt += simulate(f, sig[sym], cfg, cost)
            m = metrics(allt, avg_days, f"{name} | {cname}")
            if m:
                rows.append(m)
    df = pd.DataFrame(rows)
    df.to_csv("out/m15_final.csv", index=False)
    cols = ["label", "n", "mean", "win", "t", "h1", "h2", "per_day",
            "eq", "dd", "mon_pos", "months", "worst_mon"]
    print("\n=== 部署验证（按止损=权益0.6%换算的权益曲线）===")
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    # 逐币（部署版 maker+taker）
    cfg = base
    sig = {sym: signals(f, cfg) for sym, (f, _) in data.items()}
    print("\n=== 逐币（maker+taker 0.09%）===")
    for sym, (f, days) in data.items():
        tr = simulate(f, sig[sym], cfg, COSTS["maker+taker"])
        if len(tr) < 5:
            print(f"{sym:10} 笔数太少({len(tr)})")
            continue
        net = np.array([t["net"] for t in tr])
        print(f"{sym:10} {len(tr):5d} 笔  均值 {net.mean()*100:+.3f}%  胜率 {np.mean(net>0):.1%}")
    print(f"\n{time.time()-t0:.0f}s → out/m15_final.csv")


if __name__ == "__main__":
    main()
