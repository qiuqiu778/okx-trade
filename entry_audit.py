#!/usr/bin/env python3
"""entry_audit.py —— 把现役 sync15 信号的每一笔入场按「入场质量特征」拆开，
看同一套出场规则下，哪些入场条件的胜率/期望真的更高。

用户 2026-12-12 的判断：「胜率低就是信号和入场的问题」。
之前的对比都换了止盈倍数（0.5R/1R/2.5R），胜率差异被止盈主导，确实没回答
「同一个止盈下，入场好坏有没有差别」。这里固定出场、只拆入场：

  * 信号/闸门完全复用线上 sync15（6 票 need5、HTF both、ADX/时段/RSI 门、cost 9bp）
  * 出场两套口径同时给：
      A. 纯 TP nR（n=1.0/1.5/2.0/2.5），止损 1R，持满 96 根 → win = 打到 TP
      B. 线上「赚1亏2」影子规则：止损 1R、+0.5R 平半、剩余保本、TP 2.5R 兜底
  * 每笔记录入场特征：票数 score、ADX、ATR%、RSI、离 EMA12/48 的距离（用 ATR 归一）、
    布林位置、20 根区间位置、bar 实体/振幅、量比、1H/4H 方向、小时、币种
  * 按特征分桶（4 分位 / 枚举）算：n、胜率、每笔 R、按日聚类 t

用法：
    python3 entry_audit.py                # 12 币全量，跑完写 out/entry_audit*.csv
    python3 entry_audit.py --coins 6      # 快跑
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
RT_COST = 0.0009          # 往返 9bp（和回测同口径）
SLIP_BPS = 1.0

# 线上 m15 配置（与 trader.py CFG["m15"] 一致）
CFG = {**S.P, **LAB.GATES,
       "signal_set": "sync15", "sync15_need": 5, "sync15_min_valid": 5,
       "htf_mode": "both"}


# ---------------------------------------------------------------------------
# 信号（严格复刻 sync15_lab.side_of，但把「卡在哪道门」也展开记下来）
# ---------------------------------------------------------------------------
def signal_arrays(f, cfg):
    M, names, need, minv = S._votes_of(f, cfg)
    score = np.nansum(M, axis=0)
    valid = (np.nan_to_num(M) != 0).sum(axis=0)
    side = np.where((score >= need) & (valid >= minv), 1.0,
                    np.where((score <= -need) & (valid >= minv), -1.0, 0.0))
    adx, ap = f["adx"].values, f["atr_pct"].values
    hr = f.index.hour.values
    h1, h4 = f["htf"].values, f["htf4"].values
    ok = np.isfinite(ap) & (ap > 0) & (ap <= 0.03) & (adx > float(cfg["adx_min"]))
    ok &= (h1 * side > 0) & (h4 * side > 0)
    rsi = f["rsi"].values
    ok &= ~((side > 0) & (rsi > float(cfg["sync15_rsi_max"])))
    ok &= ~((side < 0) & (rsi < float(cfg["sync15_rsi_min"])))
    if cfg.get("hours_skip"):
        ok &= ~np.isin(hr, list(cfg["hours_skip"]))
    side = np.where(ok, side, 0.0)
    return side, score, valid, M


# ---------------------------------------------------------------------------
# 出场模拟
# ---------------------------------------------------------------------------
def _tp_only(o, h, l, c, j, side, sl_pct, tp_r, hold=HOLD):
    """纯 TP nR：止损 1R，打 TP 算赢。返回 (R, hit, bars, mfe_R)。"""
    n = len(o)
    p0 = o[j]
    sl_p = p0 * (1 - side * sl_pct)
    tp_p = p0 * (1 + side * sl_pct * tp_r)
    cost = RT_COST / sl_pct
    mfe = 0.0
    for k in range(j, min(j + hold, n)):
        if side > 0:
            if l[k] <= sl_p:
                px = min(o[k], sl_p)
                return ((px / p0 - 1) / sl_pct - cost, -1, k - j + 1, mfe)
            fav = (h[k] - p0) / p0 / sl_pct
            if h[k] >= tp_p:
                px = max(o[k], tp_p)
                return ((px / p0 - 1) / sl_pct - cost, 1, k - j + 1, max(mfe, fav))
        else:
            if h[k] >= sl_p:
                px = max(o[k], sl_p)
                return ((1 - px / p0) / sl_pct - cost, -1, k - j + 1, mfe)
            fav = (p0 - l[k]) / p0 / sl_pct
            if l[k] <= tp_p:
                px = min(o[k], tp_p)
                return ((1 - px / p0) / sl_pct - cost, 1, k - j + 1, max(mfe, fav))
        mfe = max(mfe, fav)
    k = min(j + hold, n) - 1
    return (side * (c[k] / p0 - 1) / sl_pct - cost, 0, k - j + 1, mfe)


def _sim_live(o, h, l, c, j, side, sl_pct, tp_r=2.5, part_r=0.5, hold=HOLD):
    """线上影子规则：止损 1R、+0.5R 平半、剩余止损移保本、TP 2.5R 兜底。

    返回 (R_total, why, bars, mfe_R)。why: sl/tp/part_be/part_trail/time。
    """
    n = len(o)
    p0 = o[j]
    sl_p = p0 * (1 - side * sl_pct)
    tp_p = p0 * (1 + side * sl_pct * tp_r)
    part_p = p0 * (1 + side * part_r * sl_pct)
    fee = RT_COST / sl_pct            # 全仓往返成本（R 单位）
    size = 1.0
    realized = 0.0
    partial = False
    why = "time"
    mfe = 0.0
    bars = 0
    for k in range(j, min(j + hold, n)):
        bars = k - j + 1
        fav = (h[k] - p0) / p0 / sl_pct if side > 0 else (p0 - l[k]) / p0 / sl_pct
        mfe = max(mfe, fav)
        # 1) 止损优先（同根双触发保守）
        hit_sl = (l[k] <= sl_p) if side > 0 else (h[k] >= sl_p)
        if hit_sl:
            px = min(o[k], sl_p) if side > 0 else max(o[k], sl_p)
            R = ((px / p0 - 1) if side > 0 else (1 - px / p0)) / sl_pct
            exit_px = sl_p * (1 - side * SLIP_BPS / 1e4) if not partial else p0
            if not partial:
                R = ((exit_px / p0 - 1) if side > 0 else (1 - exit_px / p0)) / sl_pct
            R = R * size
            return (realized + R - fee * size, "sl" if not partial else "part_be", bars, mfe)
        # 2) 硬止盈
        hit_tp = (h[k] >= tp_p) if side > 0 else (l[k] <= tp_p)
        if hit_tp:
            R = ((tp_p / p0 - 1) if side > 0 else (1 - tp_p / p0)) / sl_pct
            return (realized + R * size - fee * size, "tp", bars, mfe)
        # 3) 分批止盈
        if not partial:
            hit_part = (h[k] >= part_p) if side > 0 else (l[k] <= part_p)
            if hit_part:
                R_part = ((part_p / p0 - 1) if side > 0 else (1 - part_p / p0)) / sl_pct
                realized += R_part * 0.5 - fee * 0.5
                size = 0.5
                partial = True
                sl_p = p0
    k = min(j + hold, n) - 1
    px = c[k]
    R = ((px / p0 - 1) if side > 0 else (1 - px / p0)) / sl_pct
    return (realized + R * size - fee * size, "part_trail" if partial else "time", bars, mfe)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def run(ncoins):
    syms = (SYMS_MAJOR + SYMS_ALT)[:ncoins]
    rows = []
    for sym in syms:
        df = load15(sym)
        if df is None or len(df) < 3000:
            print(f"  ! {sym} 数据缺失", flush=True)
            continue
        d = df.rename(columns={"o": "open", "h": "high", "l": "low",
                               "c": "close", "v": "volume"})
        f = S.build(d[["open", "high", "low", "close", "volume"]])
        side, score, valid, M = signal_arrays(f, CFG)
        o, h, l, c = (f[k].values for k in ("o", "h", "l", "c"))
        atr, ap = f["atr"].values, f["atr_pct"].values
        e12, e48 = f["ema12"].values, f["ema48"].values
        rsi = f["rsi"].values
        bbp = f["bb_pos"].values
        volr = f["vol_r"].values
        ret1 = f["ret1"].values
        slope = f["slope200"].values
        n = len(f)
        # 20 根区间位置
        hi20 = f["h"].rolling(20).max().values
        lo20 = f["l"].rolling(20).min().values
        ts = (f.index - pd.Timestamp("1970-01-01", tz="UTC")).total_seconds().values.astype(float)
        hours = f.index.hour.values
        wd = f.index.dayofweek.values
        idx = np.flatnonzero(side[START:n - 2]) + START
        for i in idx:
            s = int(side[i])
            if s == 0:
                continue
            j = i + 1
            p0 = o[j]
            if not np.isfinite(p0) or p0 <= 0:
                continue
            sl_pct = min(max(3.5 * ap[i], 0.006), 0.020)
            rng = (hi20[i] - lo20[i])
            pos20 = (c[i] - lo20[i]) / rng if np.isfinite(rng) and rng > 0 else 0.5
            q20 = pos20 if s > 0 else 1 - pos20     # 1 = 追在区间顶（多）/底（空）
            rec = {
                "sym": sym, "ts": ts[i], "day": int(ts[i] // 86400), "hour": int(hours[i]),
                "wd": int(wd[i]), "side": s,
                "score": float(score[i]), "valid": float(valid[i]),
                "adx": float(f["adx"].values[i]), "atr_pct": float(ap[i]),
                "rsi": float(rsi[i]), "vol_r": float(volr[i]),
                "ext12": float(s * (c[i] - e12[i]) / atr[i]),
                "ext48": float(s * (c[i] - e48[i]) / atr[i]),
                "bbp": float(bbp[i]), "q20": float(q20),
                "body": float(s * (c[i] - o[i]) / atr[i]),
                "range": float((h[i] - l[i]) / atr[i]),
                "ret1": float(ret1[i]),
                "slope200": float(np.sign(slope[i])),
                "htf": float(f["htf"].values[i]), "htf4": float(f["htf4"].values[i]),
                "sl_pct": float(sl_pct),
            }
            r_live, why, bars, mfe = _sim_live(o, h, l, c, j, s, sl_pct)
            rec.update({"r_live": r_live, "win_live": int(r_live > 0),
                        "why": why, "bars": bars, "mfe": mfe})
            for n_r in (1.0, 1.5, 2.0, 2.5):
                R, hit, bars2, mfe2 = _tp_only(o, h, l, c, j, s, sl_pct, n_r)
                rec[f"r_tp{str(n_r).replace('.', '')}"] = R
                rec[f"hit_tp{str(n_r).replace('.', '')}"] = hit
            rows.append(rec)
        print(f"  {sym:9} bars={n} signals={len(idx)}", flush=True)
    df = pd.DataFrame(rows)
    print(f"\n总计 {len(df)} 笔入场", flush=True)
    return df


def _agg(g):
    if len(g) < 20:
        return None
    st = stats(g["r_tp25"].values, g["day"].values)
    live = stats(g["r_live"].values, g["day"].values)
    return {"n": len(g), "win_tp25": float((g["hit_tp25"] == 1).mean()),
            "R_tp25": float(g["r_tp25"].mean()), "t_tp25": st["t_daysum"],
            "win_tp1": float((g["hit_tp10"] == 1).mean()),
            "R_tp1": float(g["r_tp10"].mean()),
            "win_live": float(g["win_live"].mean()), "R_live": float(g["r_live"].mean()),
            "t_live": live["t_daysum"], "mfe": float(g["mfe"].mean())}


def bucket_report(df, feat, q=4, name=None):
    name = name or feat
    out = []
    if q:
        try:
            lab = pd.qcut(df[feat], q, labels=[f"Q{i+1}" for i in range(q)],
                          duplicates="drop")
        except Exception:
            return []
        for k, g in df.groupby(lab, observed=True):
            a = _agg(g)
            if a:
                a.update({"feat": name, "bucket": str(k)})
                out.append(a)
    else:
        for k, g in df.groupby(df[feat].astype(int)):
            a = _agg(g)
            if a:
                a.update({"feat": name, "bucket": str(k)})
                out.append(a)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coins", type=int, default=12)
    args = ap.parse_args()
    os.makedirs("out", exist_ok=True)
    df = run(args.coins)
    df.to_csv("out/entry_audit.csv", index=False)
    print(f"逐笔已存 out/entry_audit.csv  ({len(df)} 行)", flush=True)

    # 整体基线
    base = _agg(df)
    print("\n=== 基线（全部入场） ===")
    print(f"n={base['n']}  win(TP2.5R)={base['win_tp25']:.1%} R={base['R_tp25']:+.4f} "
          f"t={base['t_tp25']:+.2f} | 线上规则 win={base['win_live']:.1%} "
          f"R={base['R_live']:+.4f} t={base['t_live']:+.2f}", flush=True)

    rows = []
    for feat, q in [("score", 0), ("adx", 4), ("atr_pct", 4), ("rsi", 4),
                    ("ext12", 4), ("ext48", 4), ("bbp", 4), ("q20", 4),
                    ("body", 4), ("range", 4), ("vol_r", 4), ("ret1", 4),
                    ("hour", 0), ("sym", None), ("side", 0), ("wd", 0)]:
        if feat == "sym":
            for k, g in df.groupby("sym"):
                a = _agg(g)
                if a:
                    a.update({"feat": "sym", "bucket": k})
                    rows.append(a)
            continue
        rows.extend(bucket_report(df, feat, q))
    rep = pd.DataFrame(rows)
    rep.to_csv("out/entry_audit_buckets.csv", index=False)
    print("\n=== 分桶（胜率 / 期望，t 为按日聚类） ===", flush=True)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 300)
    for feat in ["score", "adx", "atr_pct", "rsi", "ext12", "ext48", "bbp",
                 "q20", "body", "range", "vol_r", "ret1", "hour", "side", "wd"]:
        sub = rep[rep["feat"] == feat]
        if len(sub):
            print(f"\n-- {feat} --")
            print(sub[["bucket", "n", "win_tp25", "R_tp25", "t_tp25",
                       "win_live", "R_live", "t_live"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
