"""指标策略回测：12 币 × 2 年真实 15m，扣手续费后还有没有边际。

和 m15_final.py 用同一套撮合口径（下一根开盘进、bar 内先止损后止盈、持有上限），
只是信号换成了 plugins/indicators.py 的可配置投票。

用法：
  python3 ind_backtest.py                # 默认几组配置对比
  python3 ind_backtest.py --grid         # 多组门槛/指标集对比
  python3 ind_backtest.py --symbols BTCUSDT,ETHUSDT
"""
import argparse
import gzip
import os
import sys
import time

import numpy as np
import pandas as pd

import m15_final as MF
import plugins.indicators as I

COSTS = {"maker+maker": 0.00045, "maker+市价平": 0.0009, "全部市价+滑点": 0.0014}


def load15(sym):
    p = f"data15x/{sym}_15m.csv.gz"
    if not os.path.exists(p):
        return None
    txt = gzip.open(p, "rt").read()
    rows = [ln.split(",")[:6] for ln in txt.strip().splitlines() if ln.strip()]
    df = pd.DataFrame(rows, columns=["ts", "o", "h", "l", "c", "v"]).astype(float)
    df["t"] = pd.to_datetime(df["ts"].astype("int64"), unit="ms", utc=True)
    df = df.set_index("t").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df.rename(columns={"o": "open", "h": "high", "l": "low",
                              "c": "close", "v": "volume"})[
        ["open", "high", "low", "close", "volume"]]


def simulate(F, side, cfg, cost):
    """和 m15_final.simulate 同口径；额外记录 hold 与 MAE。"""
    o, h, l, c = (np.asarray(F[k]) for k in ("o", "h", "l", "c"))
    ap = np.asarray(F["atr_pct"])
    n = len(o)
    trades = []
    i = 250
    while i < n - 2:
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
        trades.append({"ts": F["c"].index[j], "side": s, "net": net, "hit": hit,
                       "bars": bars, "sl_pct": sl_pct})
        i = j + bars + 2
    return trades


def metrics(trades, label=""):
    if len(trades) < 10:
        return {"label": label, "n": len(trades), "verdict": "样本不足"}
    ts = [t["ts"] for t in trades]
    net = np.array([t["net"] for t in trades])
    days = max(1, (max(ts) - min(ts)).days)
    mid = min(ts) + (max(ts) - min(ts)) / 2
    a = np.array([t["net"] for t in trades if t["ts"] <= mid])
    b = np.array([t["net"] for t in trades if t["ts"] > mid])
    sd = net.std(ddof=1)
    tstat = net.mean() / (sd / np.sqrt(len(net))) if sd > 0 else 0
    wins = int((net > 0).sum())
    return {"label": label, "n": len(net), "win": wins / len(net),
            "mean_bp": net.mean() * 1e4, "t": tstat,
            "first_bp": a.mean() * 1e4 if len(a) > 5 else None,
            "second_bp": b.mean() * 1e4 if len(b) > 5 else None,
            "per_day": len(net) / days,
            "pf": (net[net > 0].sum() / abs(net[net < 0].sum())
                   if (net < 0).any() else None)}


def run_one(sym, cfg, cost, F=None):
    df = load15(sym)
    if df is None:
        return None
    F = F if F is not None else I.build(df)
    side = I.side_array(F, cfg)
    return metrics(simulate(F, side, cfg, cost), f"{sym}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default="")
    ap.add_argument("--grid", action="store_true", help="扫门槛/指标集对比")
    ap.add_argument("--cost", default="maker+市价平")
    args = ap.parse_args()
    syms = ([s.strip() for s in args.symbols.split(",") if s.strip()]
            or sorted(os.path.basename(p).split("_")[0]
                      for p in os.listdir("data15x") if p.endswith(".csv.gz")))
    cost = COSTS.get(args.cost, 0.0009)
    base = dict(I.DEFAULT_CFG)
    exec_cfg = {"sl_mult": 2.5, "tp_r": 3.0, "hold_bars": 96,
                "sl_lo": 0.004, "sl_hi": 0.012}
    print(f"币种 {len(syms)} 个 | 成本 {args.cost} = {cost*1e4:.0f}bp 名义 | "
          f"止损 {exec_cfg['sl_mult']}ATR 止盈 {exec_cfg['tp_r']}R 持有 {exec_cfg['hold_bars']} 根")

    # 预构建指标表（每个币一次，约 1.5~2 秒）
    t0 = time.time()
    tables = {}
    for s in syms:
        df = load15(s)
        if df is not None:
            tables[s] = I.build(df)
    print(f"指标表构建完成 {time.time()-t0:.0f}s\n")

    def eval_set(name, cfg):
        rows = []
        for s, F in tables.items():
            r = run_one(s, {**cfg, **exec_cfg}, cost, F=F)
            if r and r.get("n", 0) >= 10:
                rows.append(r)
        allt = []
        for s, F in tables.items():
            side = I.side_array(F, {**cfg, **exec_cfg})
            allt += simulate(F, side, {**cfg, **exec_cfg}, cost)
        m = metrics(allt, name)
        if m["n"] < 10:
            print(f"{name:<28} 样本不足")
            return None
        pc = [r["mean_bp"] for r in rows]
        pos = sum(1 for x in pc if x > 0)
        print(f"{name:<28} 笔数 {m['n']:5d}  胜率 {m['win']*100:4.1f}%  "
              f"均值 {m['mean_bp']:+6.2f}bp  t={m['t']:+5.2f}  "
              f"前半 {fmt(m['first_bp'])} 后半 {fmt(m['second_bp'])}  "
              f"{pos}/{len(pc)} 币为正")
        return m

    if not args.grid:
        eval_set("默认（趋势+动量+量能）", base)
        eval_set("只趋势组", {**base, "enabled": ["ema_cross", "st", "donchian", "sar",
                                               "vwap", "slope"]})
        eval_set("趋势+动量", {**base, "enabled": ["ema_cross", "st", "donchian", "sar",
                                              "macd", "pmo", "tsi", "qqe", "rci"]})
        eval_set("全部指标", {**base, "enabled": list(I.VOTES.keys()), "min_votes": 12})
        eval_set("门槛 0.6", {**base, "score_thr": 0.6})
        eval_set("门槛 0.7", {**base, "score_thr": 0.7})
        eval_set("不设 4H 过滤", {**base, "htf4_align": False})
        eval_set("不限时段", {**base, "hours": None})
        eval_set("ADX>20", {**base, "adx_min": 20})
        eval_set("ADX>30", {**base, "adx_min": 30})
    else:
        for thr in (0.4, 0.5, 0.6, 0.7):
            for mv in (3, 5, 7):
                eval_set(f"thr={thr} min_votes={mv}",
                         {**base, "score_thr": thr, "min_votes": mv})

    # 老 m15 七因子做对照
    print("\n—— 对照：老 7 因子 m15 信号（m15_sig） ——")
    import m15_sig as S
    trades = []
    for s in syms:
        df = load15(s)
        if df is None:
            continue
        f = S.build(df)
        M = S.vote_matrix(f)
        sc, valid = M.sum(axis=0), (M != 0).sum(axis=0)
        adx = f["adx"].values
        ap = f["atr_pct"].values
        h4 = f["htf4"].values
        hr = f.index.hour.values
        side = np.zeros(len(f))
        # 用 m15_sig 的当前默认（adx_min=12 入场过滤、adx_vote=25 投票）
        ok = (np.isfinite(ap) & (ap > 0) & (ap <= 0.03) & (adx > S.P["adx_min"])
              & (hr >= 12) & (hr < 22))
        side[ok & (sc >= 6) & (valid >= 6) & (h4 > 0)] = 1
        side[ok & (sc <= -6) & (valid >= 6) & (h4 < 0)] = -1
        FF = {"o": np.asarray(f["o"]), "h": np.asarray(f["h"]),
              "l": np.asarray(f["l"]),
              "c": pd.Series(np.asarray(f["c"]), index=f.index), "atr_pct": ap}
        tr = simulate(FF, side, exec_cfg, cost)
        trades += tr
    m = metrics(trades, "老 7 因子")
    if m["n"] >= 10:
        print(f"{'老 7 因子':<28} 笔数 {m['n']:5d}  胜率 {m['win']*100:4.1f}%  "
              f"均值 {m['mean_bp']:+6.2f}bp  t={m['t']:+5.2f}  "
              f"前半 {fmt(m['first_bp'])} 后半 {fmt(m['second_bp'])}")


def fmt(x):
    return "  —  " if x is None else f"{x:+6.2f}"


if __name__ == "__main__":
    main()
