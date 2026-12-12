#!/usr/bin/env python3
"""sig_combo_lab.py —— 信号「组合 + 权重 + 门槛」联合回测（不是单指标单测）。

用户 2026-12-13 01:0x：「你应该是拟合的信号一起测，不是单测一个 RSI；
会不会之前的信号也有这种问题？优化开仓信号组合和具体信号数据配比。」

做法：
  1) 12 币 2 年 15m，每根 bar 预先算好「做多 / 做空」两种方向的固定出场结果
     （止损 3.5×ATR clamp[0.6%,2%]、TP 2.5R、持满 96 根、成本 9bp），
     之后任何信号配置只是选边，避免重复模拟。
  2) 每个配置 = 投票集合 + 每票权重 + 门槛（权重和 ≥ 门槛）。
     闸门固定：ADX>12、ATR≤3%、1H+4H 同向、日线 EMA20/50 同向、时段黑名单、
     多单 RSI≤72 / 空单 RSI≥28（现役的「不追高不杀低」门）。
  3) 防过拟合：按天四等分，前两折（Q1+Q2）选配置 → 后两折（Q3+Q4）验证；
     同时给逐币 R，要求不是靠一两个币。
输出 out/sig_combo_lab.csv
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import m15_sig as S
from m15_lab import SYMS_MAJOR, SYMS_ALT, load15
from stats import stats

START = 240
HOLD = 96
COST = 0.0009
HOURS_SKIP = (22, 23, 1, 13, 9, 10, 17, 18, 19, 20)


def _outcomes(o, h, l, c, ap, side):
    """预先算每根 bar 的下单结果（R / 是否 TP）。side 数组 ±1，0 跳过。"""
    n = len(o)
    R = np.full(n, np.nan)
    HIT = np.zeros(n, dtype=np.int8)
    for i in range(START, n - 2):
        sd = int(side[i])
        if sd == 0:
            continue
        sl_pct = min(max(3.5 * ap[i], 0.006), 0.020)
        if not np.isfinite(sl_pct) or sl_pct <= 0:
            continue
        p0 = o[i + 1]
        if not np.isfinite(p0) or p0 <= 0:
            continue
        sl_p = p0 * (1 - sd * sl_pct)
        tp_p = p0 * (1 + sd * 2.5 * sl_pct)
        cost = COST / sl_pct
        rr, hit = np.nan, 0
        for k in range(i + 1, min(i + 1 + HOLD, n)):
            if sd > 0:
                if l[k] <= sl_p:
                    rr = (min(o[k], sl_p) / p0 - 1) / sl_pct - cost
                    hit = -1
                    break
                if h[k] >= tp_p:
                    rr = (max(o[k], tp_p) / p0 - 1) / sl_pct - cost
                    hit = 1
                    break
            else:
                if h[k] >= sl_p:
                    rr = (1 - max(o[k], sl_p) / p0) / sl_pct - cost
                    hit = -1
                    break
                if l[k] <= tp_p:
                    rr = (1 - min(o[k], tp_p) / p0) / sl_pct - cost
                    hit = 1
                    break
        if np.isnan(rr):
            k = min(i + HOLD, n) - 1
            rr = sd * (c[k] / p0 - 1) / sl_pct - cost
            hit = 0
        R[i], HIT[i] = rr, hit
    return R, HIT


def _load():
    data = []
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
        Rl, Hl = _outcomes(f["o"].values, f["h"].values, f["l"].values,
                           f["c"].values, f["atr_pct"].values,
                           np.ones(len(f)))
        Rs, Hs = _outcomes(f["o"].values, f["h"].values, f["l"].values,
                           f["c"].values, f["atr_pct"].values,
                           -np.ones(len(f)))
        ts = (f.index - pd.Timestamp("1970-01-01", tz="UTC")).total_seconds().values
        # 各票（向量）
        v = {}
        v["ema"] = np.sign(f["ema12"].values - f["ema48"].values)
        v["macd"] = np.sign(f["hist"].values)
        v["adx"] = np.where(f["adx"].values > 25,
                            np.sign(f["pdi"].values - f["mdi"].values), 0.0)
        v["bb"] = np.sign(f["bb_pos"].values - 0.5)
        v["slope"] = np.sign(f["slope200"].values)
        v["vol"] = np.where(f["vol_r"].values > 1.2, np.sign(f["ret1"].values), 0.0)
        v["rsi"] = np.where(f["rsi"].values > 55, 1.0,
                            np.where(f["rsi"].values < 45, -1.0, 0.0))
        # 新票：20 根突破、动量 8 根、价格 vs EMA200
        hi20 = f["h"].rolling(20).max().shift(1).values
        lo20 = f["l"].rolling(20).min().shift(1).values
        v["donch"] = np.where(f["c"].values > hi20, 1.0,
                              np.where(f["c"].values < lo20, -1.0, 0.0))
        v["mom8"] = np.sign(f["c"].values - f["c"].shift(8).values)
        v["pos200"] = np.sign(f["c"].values - f["ema200"].values)
        # 闸门
        adx = f["adx"].values
        apv = f["atr_pct"].values
        hr = f.index.hour.values
        h1, h4 = f["htf"].values, f["htf4"].values
        rsi = f["rsi"].values
        okbase = (np.isfinite(apv) & (apv > 0) & (apv <= 0.03)
                  & (adx > 12) & ~np.isin(hr, list(HOURS_SKIP)))
        ok1 = okbase & np.isfinite(d1)
        d = dict(sym=sym, n=len(f), Rl=Rl, Rs=Rs, Hl=Hl, Hs=Hs, ts=ts,
                 day=(ts // 86400).astype(int), V=v, base=ok1, h1=h1, h4=h4,
                 rsi=rsi, d1=np.nan_to_num(d1, nan=0.0))
        data.append(d)
        print(f"  {sym:9} {len(f)} 根", flush=True)
    return data


def side_of(d, cfg):
    """配置 → 方向数组。cfg: votes[(name, weight, dir)], need。"""
    n = d["n"]
    score = np.zeros(n)
    valid = np.zeros(n)
    for name, w, _ in cfg["votes"]:
        x = d["V"][name]
        score += w * x
        valid += (x != 0)
    need = cfg["need"]
    side = np.where((score >= need) & (valid >= cfg.get("minv", 0)), 1.0,
                    np.where((score <= -need) & (valid >= cfg.get("minv", 0)), -1.0, 0.0))
    ok = d["base"] & (d["h1"] * side > 0) & (d["h4"] * side > 0) & (d["d1"] * side > 0)
    rsi = d["rsi"]
    ok &= ~((side > 0) & (rsi > 72.0))
    ok &= ~((side < 0) & (rsi < 28.0))
    if cfg.get("rsi_filter"):
        lo, hi = cfg["rsi_filter"]
        ok &= ~((side > 0) & (rsi < lo))
        ok &= ~((side < 0) & (rsi > hi))
    side = np.where(ok, side, 0.0)
    return side


def evaluate(data, cfg):
    Rs, days, tss, syms, hits = [], [], [], [], []
    for d in data:
        side = side_of(d, cfg)
        m = side != 0
        idx = np.flatnonzero(m)
        r = np.where(side[idx] > 0, d["Rl"][idx], d["Rs"][idx])
        hit = np.where(side[idx] > 0, d["Hl"][idx], d["Hs"][idx])
        keep = np.isfinite(r)
        Rs.append(r[keep]); days.append(d["day"][idx][keep])
        tss.append(d["ts"][idx][keep]); syms.append(np.full(keep.sum(), d["sym"]))
        hits.append(hit[keep])
    R = np.concatenate(Rs); day = np.concatenate(days)
    ts = np.concatenate(tss); sym = np.concatenate(syms)
    hit = np.concatenate(hits)
    if len(R) < 50:
        return None
    st = stats(R, day)
    q = np.quantile(ts, [0.25, 0.5, 0.75])
    per_coin = {}
    for s in np.unique(sym):
        m = sym == s
        if m.sum() >= 100:
            per_coin[s] = float(R[m].mean())
    folds = []
    for lo, hi in ((0, q[0]), (q[0], q[1]), (q[1], q[2]), (q[2], 1e19)):
        m = (ts >= lo) & (ts < hi)
        folds.append(float(R[m].mean()) if m.sum() >= 50 else float("nan"))
    return dict(n=len(R), win=float((R > 0).mean()), R=float(R.mean()),
                t=st["t_daysum"], fold=folds,
                tp_share=float((hit == 1).mean()),
                per_coin=per_coin, per_coin_pos=int(sum(1 for v in per_coin.values() if v > 0)),
                per_coin_n=len(per_coin))


def main():
    data = _load()
    all_names = ["ema", "macd", "adx", "bb", "slope", "vol", "rsi", "donch", "mom8", "pos200"]
    cfgs = {}
    def add(name, votes, need, minv=0, **kw):
        cfgs[name] = dict(votes=[(n, w, 1) for n, w in votes], need=need,
                          minv=minv, **kw)
    six = [("ema", 1), ("macd", 1), ("adx", 1), ("bb", 1), ("slope", 1), ("vol", 1)]
    add("A 现役6票 need5", six, 5)
    add("A2 6票 need6", six, 6)
    add("A3 6票 need4", six, 4)
    seven = six + [("rsi", 1)]
    add("B 7票+RSI need5", seven, 5)
    add("B2 7票+RSI need6", seven, 6)
    add("B3 7票+RSI need4", seven, 4)
    w = [("ema", 2), ("macd", 2), ("adx", 2), ("bb", 1), ("slope", 2), ("vol", 1)]
    add("C 趋势票×2 need7", w, 7)
    add("C2 趋势票×2 need8", w, 8)
    add("D 去vol 5票 need4", [x for x in six if x[0] != "vol"], 4)
    add("D2 去vol 5票 need5", [x for x in six if x[0] != "vol"], 5)
    add("E 去bb 5票 need4", [x for x in six if x[0] != "bb"], 4)
    add("E2 去bb 5票 need5", [x for x in six if x[0] != "bb"], 5)
    add("F 6票+突破 7票 need5", six + [("donch", 1)], 5)
    add("F2 6票+突破 7票 need6", six + [("donch", 1)], 6)
    add("G 6票+动量8 7票 need5", six + [("mom8", 1)], 5)
    add("H 6票 need5 +多RSI≥55/空≤45", six, 5, rsi_filter=(55, 45))
    add("H2 6票 need4 +多RSI≥55/空≤45", six, 4, rsi_filter=(55, 45))
    add("I 纯趋势4票 need3", [("ema", 1), ("macd", 1), ("adx", 1), ("slope", 1)], 3)
    add("I2 纯趋势4票 need4", [("ema", 1), ("macd", 1), ("adx", 1), ("slope", 1)], 4)
    add("J 趋势+突破+动量 6票 need4",
        [("ema", 1), ("macd", 1), ("adx", 1), ("slope", 1), ("donch", 1), ("mom8", 1)], 4)
    add("J2 趋势+突破+动量 6票 need5",
        [("ema", 1), ("macd", 1), ("adx", 1), ("slope", 1), ("donch", 1), ("mom8", 1)], 5)

    rows = []
    for name, cfg in cfgs.items():
        r = evaluate(data, cfg)
        if not r:
            print(f"{name}: 样本不足", flush=True)
            continue
        r["cfg"] = name
        rows.append(r)
        f = r["fold"]
        print(f"{name:30} n={r['n']:6d} win={r['win']:.1%} R={r['R']:+.4f} "
              f"t={r['t']:+.2f} 四折={['%+.3f' % x for x in f]} "
              f"逐币正={r['per_coin_pos']}/{r['per_coin_n']} tp={r['tp_share']:.1%}",
              flush=True)
    # 时间外选择：按 Q1+Q2 平均 R 排序，报 Q3+Q4
    rep = []
    for r in rows:
        q12 = np.nanmean(r["fold"][:2])
        q34 = np.nanmean(r["fold"][2:])
        rep.append({"配置": r["cfg"], "n": r["n"], "胜率": r["win"], "每笔R": r["R"],
                    "t": r["t"], "Q1": r["fold"][0], "Q2": r["fold"][1],
                    "Q3": r["fold"][2], "Q4": r["fold"][3],
                    "训练Q12": q12, "验证Q34": q34,
                    "逐币正": f"{r['per_coin_pos']}/{r['per_coin_n']}",
                    "TP率": r["tp_share"]})
    out = pd.DataFrame(rep).sort_values("训练Q12", ascending=False)
    out.to_csv("out/sig_combo_lab.csv", index=False)
    pd.set_option("display.width", 260)
    print("\n=== 按训练段(Q1+Q2)排序，看验证段(Q3+Q4) ===")
    print(out.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
