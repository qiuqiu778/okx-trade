"""15 分钟多指标共振策略的回测（用户红线：15m + 多指标同时满足 + 30~75x + 必须有止盈止损）。

为什么重做：原来的 4H EMA 单指标交叉是「一天一两次」的信号，扣费后边际很薄，
而且用户明确要求 15m + 多指标。这里用 12 个币 × 2 年真实 15m 数据，
把「几个指标同向才算数」「止损多宽」「止盈几倍 R」「最多持多久」全部跑一遍，
只看扣费后的净期望，并且要求前后两段同号（防止只靠某一段行情）。

口径（不允许有偷看未来的地方）：
- 信号只用「已收线」的 15m bar，入场价 = 下一根 bar 的开盘价
- 止损/止盈按 bar 内 high/low 判断；同一根 bar 同时打到两边时，按「先打止损」算（保守）
- 成本：开仓 maker 0.02% + 平仓 taker 0.05% + 滑点 0.02% ≈ 每次往返 0.09% 名义
- 同时只持一个仓/币；平仓后冷却 k 根 bar 才允许再进
"""
import glob
import gzip
import json
import os
import sys
import time

import numpy as np
import pandas as pd

COLS = ["ts", "o", "h", "l", "c", "v"]
RT_COST = 0.0009          # 往返成本（占名义）

SYMS_MAJOR = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "XRPUSDT", "BNBUSDT"]
SYMS_ALT = ["ARBUSDT", "WLDUSDT", "STRKUSDT", "FILUSDT", "ZKUSDT", "TRUMPUSDT"]


# ---------------- 数据 ----------------
def load15(sym):
    for p in (f"data15x/{sym}_15m.csv.gz", f"data15/{sym}_15m.csv"):
        if not os.path.exists(p):
            continue
        if p.endswith(".gz"):
            with gzip.open(p, "rt") as f:
                txt = f.read()
        else:
            with open(p) as f:
                txt = f.read()
        rows = [ln.split(",")[:6] for ln in txt.strip().splitlines() if ln.strip()]
        df = pd.DataFrame(rows, columns=COLS).astype(float)
        df["t"] = pd.to_datetime(df["ts"].astype("int64"), unit="ms", utc=True)
        df = df.set_index("t").sort_index()
        df = df[~df.index.duplicated(keep="last")]
        return df
    return None


# ---------------- 指标（全部只用已收线 bar） ----------------
def rsi(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def atr(df, n=14):
    h, l, c = df["h"], df["l"], df["c"]
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def adx(df, n=14):
    h, l, c = df["h"], df["l"], df["c"]
    up = h.diff()
    dn = -l.diff()
    plus = np.where((up > dn) & (up > 0), up, 0.0)
    minus = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr_ = tr.ewm(alpha=1 / n, adjust=False).mean()
    pdi = 100 * pd.Series(plus, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / atr_
    mdi = 100 * pd.Series(minus, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / atr_
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean().fillna(0), pdi.fillna(0), mdi.fillna(0)


def indicators(df):
    c, h, l, v = df["c"], df["h"], df["l"], df["v"]
    f = pd.DataFrame(index=df.index)
    f["close"] = c
    f["open"] = df["o"]
    f["high"] = h
    f["low"] = l
    f["atr"] = atr(df, 14)
    f["atr_pct"] = f["atr"] / c
    f["ema12"] = c.ewm(span=12, adjust=False).mean()
    f["ema48"] = c.ewm(span=48, adjust=False).mean()
    f["ema20"] = c.ewm(span=20, adjust=False).mean()
    f["ema50"] = c.ewm(span=50, adjust=False).mean()
    f["ema200"] = c.ewm(span=200, adjust=False).mean()
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    f["macd_hist"] = macd - macd.ewm(span=9, adjust=False).mean()
    f["rsi"] = rsi(c, 14)
    f["adx"], f["pdi"], f["mdi"] = adx(df, 14)
    mid = c.rolling(20).mean()
    sd = c.rolling(20).std()
    f["bb_pos"] = (c - (mid - 2 * sd)) / (4 * sd).replace(0, np.nan)
    f["vol_ratio"] = v / v.rolling(20).mean().replace(0, np.nan)
    f["ret1"] = c.pct_change()
    # 更高周期：把 15m 合成 1H，只用「已收线」的 1H（shift 1 避免用到当前这根）
    o1 = df.resample("1h").agg({"o": "first", "h": "max", "l": "min", "c": "last", "v": "sum"}).dropna()
    h1_fast = o1["c"].ewm(span=20, adjust=False).mean()
    h1_slow = o1["c"].ewm(span=50, adjust=False).mean()
    h1_dir = np.sign(h1_fast - h1_slow).shift(1)
    f["htf_dir"] = h1_dir.reindex(f.index, method="ffill")
    return f


# ---------------- 投票：每个指标只投 多(+1)/空(-1)/弃权(0) ----------------
def votes(f, cfg):
    """返回 (score, n_valid, votes_detail)"""
    v = {}
    v["trend"] = np.sign(f["ema12"] - f["ema48"])
    v["macd"] = np.sign(f["macd_hist"])
    v["rsi"] = np.where(f["rsi"] > 52, 1.0, np.where(f["rsi"] < 48, -1.0, 0.0))
    adx_ok = f["adx"] > cfg["adx_min"]
    v["adx"] = np.where(adx_ok, np.sign(f["pdi"] - f["mdi"]), 0.0)
    v["bb"] = np.sign(f["bb_pos"] - 0.5)
    v["htf"] = f["htf_dir"].fillna(0).values
    vol_ok = f["vol_ratio"] > cfg["vol_min"]
    v["vol"] = np.where(vol_ok, np.sign(f["ret1"]), 0.0)
    names = list(v.keys())
    M = np.vstack([np.nan_to_num(v[k], nan=0.0) for k in names])
    score = M.sum(axis=0)
    valid = (M != 0).sum(axis=0)
    return score, valid, names, M


# ---------------- 回测 ----------------
def sim(f, score, need, cfg):
    """逐 bar 模拟。返回每笔交易 dict 列表。"""
    o = f["open"].values
    h = f["high"].values
    l = f["low"].values
    c = f["close"].values
    a = f["atr"].values
    ap = f["atr_pct"].values
    n = len(o)
    hold = cfg["hold"]
    k_sl = cfg["sl_mult"]
    tp_r = cfg["tp_r"]
    cool = cfg["cool"]
    sl_lo, sl_hi = cfg["sl_lo"], cfg["sl_hi"]
    allow_long = cfg["allow_long"]
    allow_short = cfg["allow_short"]

    trades = []
    i = 240                      # 预热
    next_free = 240
    while i < n - 2:
        if i < next_free:
            i += 1
            continue
        s = score[i]
        side = 0
        if s >= need and allow_long:
            side = 1
        elif s <= -need and allow_short:
            side = -1
        if side == 0:
            i += 1
            continue
        if not np.isfinite(a[i]) or a[i] <= 0 or not np.isfinite(ap[i]) or ap[i] > cfg["max_atr_pct"]:
            i += 1
            continue
        j = i + 1                # 下一根开盘入场
        if j >= n:
            break
        p0 = o[j]
        if not np.isfinite(p0) or p0 <= 0:
            i += 1
            continue
        sl_pct = min(max(k_sl * ap[i], sl_lo), sl_hi)
        if side > 0:
            sl_p, tp_p = p0 * (1 - sl_pct), p0 * (1 + sl_pct * tp_r)
        else:
            sl_p, tp_p = p0 * (1 + sl_pct), p0 * (1 - sl_pct * tp_r)
        hit, exit_p, bars = 0, None, 0
        for k in range(j, min(j + hold, n)):
            bars = k - j + 1
            if side > 0:
                if l[k] <= sl_p:              # 保守：先判止损
                    hit, exit_p = -1, (o[k] if o[k] < sl_p else sl_p)
                    break
                if h[k] >= tp_p:
                    hit, exit_p = 1, (o[k] if o[k] > tp_p else tp_p)
                    break
            else:
                if h[k] >= sl_p:
                    hit, exit_p = -1, (o[k] if o[k] > sl_p else sl_p)
                    break
                if l[k] <= tp_p:
                    hit, exit_p = 1, (o[k] if o[k] < tp_p else tp_p)
                    break
        if exit_p is None:
            k = min(j + hold, n) - 1
            exit_p, hit, bars = c[k], 0, k - j + 1
        gross = side * (exit_p / p0 - 1)
        net = gross - RT_COST
        trades.append({"i": j, "side": side, "net": net, "hit": hit, "bars": bars})
        next_free = j + bars + cool
        i = j + bars + cool
    return trades


def metrics(trades, days):
    if not trades:
        return None
    net = np.array([t["net"] for t in trades])
    n = len(net)
    # 前后两段
    mid = n // 2
    h1, h2 = net[:mid], net[mid:]
    out = {
        "n": n, "mean": net.mean(), "win": (net > 0).mean(),
        "sum": net.sum(), "per_day": n / max(days, 1),
        "h1": h1.mean() if len(h1) else 0, "h2": h2.mean() if len(h2) else 0,
        "h1n": len(h1), "h2n": len(h2),
        "t": net.mean() / (net.std(ddof=1) / np.sqrt(n)) if n > 2 and net.std() > 0 else 0,
        "tp_hit": np.mean([t["hit"] == 1 for t in trades]),
        "sl_hit": np.mean([t["hit"] == -1 for t in trades]),
        "avg_bars": np.mean([t["bars"] for t in trades]),
    }
    # 去掉最好 3 笔后是否还正（尾部依赖检查）
    s = np.sort(net)
    out["ex_top3"] = s[:-3].mean() if n > 6 else 0
    return out


def main():
    t0 = time.time()
    base = {"adx_min": 22, "vol_min": 1.1, "max_atr_pct": 0.03,
            "cool": 2, "sl_lo": 0.004, "sl_hi": 0.012,
            "allow_long": True, "allow_short": True}
    grids = []
    for need in (3, 4, 5):
        for sl_mult in (1.0, 1.5, 2.0):
            for tp_r in (1.0, 1.5, 2.0):
                for hold in (8, 16, 32):
                    c = dict(base)
                    c.update({"need": need, "sl_mult": sl_mult, "tp_r": tp_r, "hold": hold})
                    grids.append(c)

    data = {}
    for sym in SYMS_MAJOR + SYMS_ALT:
        df = load15(sym)
        if df is None or len(df) < 3000:
            print(f"跳过 {sym}（数据不足）", flush=True)
            continue
        f = indicators(df)
        score, valid, names, M = votes(f, {"adx_min": 22.0, "vol_min": 1.1})
        days = (df.index[-1] - df.index[0]).total_seconds() / 86400
        data[sym] = {"f": f, "score": score, "days": days}
        print(f"{sym}: {len(df)} 根  {df.index[0]:%Y-%m-%d} → {df.index[-1]:%Y-%m-%d} "
              f"({days:.0f} 天)", flush=True)

    rows = []
    for c in grids:
        allt, per_sym = [], {}
        for sym, d in data.items():
            tr = sim(d["f"], d["score"], c["need"], c)
            allt += tr
            per_sym[sym] = tr
        m = metrics(allt, sum(d["days"] for d in data.values()) / len(data))
        if not m:
            continue
        # 逐币：正期望的币数
        pos_syms = 0
        for sym, tr in per_sym.items():
            if len(tr) >= 10 and np.mean([t["net"] for t in tr]) > 0:
                pos_syms += 1
        rows.append({**c, **m, "pos_syms": pos_syms})
    df = pd.DataFrame(rows)
    df.to_csv("out/m15_grid.csv", index=False)
    print(f"\n网格 {len(df)} 组，{time.time()-t0:.0f}s，结果 → out/m15_grid.csv", flush=True)

    good = df[(df["mean"] > 0) & (df["h1"] > 0) & (df["h2"] > 0)
              & (df["ex_top3"] > 0) & (df["n"] >= 300)].copy()
    good = good.sort_values("mean", ascending=False)
    show = ["need", "sl_mult", "tp_r", "hold", "n", "mean", "win", "t",
            "h1", "h2", "ex_top3", "per_day", "pos_syms", "tp_hit", "sl_hit"]
    print("\n=== 前后两段都为正、去掉最好3笔仍为正、≥300笔 ===")
    print(good[show].head(25).to_string(index=False,
          float_format=lambda x: f"{x:.3f}"))
    print("\n=== 全部按净期望排序（前 12）===")
    print(df.sort_values("mean", ascending=False)[show].head(12).to_string(
        index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
