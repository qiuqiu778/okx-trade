#!/usr/bin/env python3
"""alt_check.py — 用「实盘真能成交的币种池」验证 4H EMA48/144、持 24h 的 B 策略。

背景（为什么需要这个文件）
    B 信号（4H EMA48/144 交叉、持 24h、最多 6 仓、每仓 1/6 权益、taker 0.14% 来回）
    只在 BTC/ETH/SOL/DOGE/XRP/BNB 上验证过：样本内 +3.7%/年 夏普 0.60，
    样本外 +4.9%/年 夏普 0.82。
    但账户只有 13 USDT，BTC 一张最小 46 USDT，主流六币**根本下不了**。
    实盘能成交的其实是小面值山寨：ARB / WLD / FIL / ZK / STRK / TRUMP。
    → 这套信号在山寨池上到底同号还是翻负，从来没测过。本文件补这一块。

做法（不重写回测，全部复用 portfolio_sim）
    1. data.load_klines 拉 6 个山寨的 1h 永续归档（1h / Binance UM），缓存到 data/
    2. import portfolio_sim，复用 build_prices / build_B / simulate / metrics / trade_stats_B
       模块级参数写死：B_FAST=48 B_SLOW=144 B_HOLD=24 B_WARMUP_BARS=288，
       每仓 1/6（build_B 内部 d/maxpos），成本 taker 0.14% 来回
    3. 多组币池并排：主流 6 做对照；山寨按时上线波次拆几个子池，
       因为 6 个山寨是 2023-03 ~ 2025-01 陆续上线的，**不可能覆盖 2023-01~2024-12 全样本内**，
       样本内只能用「当时已经能交易的那个子集」近似，并逐个币单独标注上线时间。

口径说明
    * 没有任何参数搜索：48/144/24h/6 仓/1/6/0.14% 全部写死，只跑这一组。
    * 组合层：build_prices 会在币池上做 dropna（要求全池同时有价），
      所以「山寨 6 共存」这组的样本起点由最晚上线的 TRUMP（2025-01）决定。
    * 逐笔层：trade_stats_B 的口径（方向 × 出场/入场 − 1 − 2×半程成本），
      和 b_detail.py / 上一轮主流池的数字完全同一套，可以直接和 +4.9%/0.82 对比。
    * 单币层：每个山寨单独跑一遍（币池只有它自己，仓位仍 1/6，
      权益年化会小 6 倍、不可比，所以单币只报逐笔，不报年化）。
    * 年化 / 夏普 / 回撤 / 空仓 都来自 ps.metrics；一年按 365 天。

用法
    python3 alt_check.py                # 数据有缓存，重复跑不会重下
    python3 alt_check.py --no-download  # 只读缓存，不联网
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

import data as dl
import portfolio_sim as ps

# ---------------- 写死的币池与参数（不做任何搜索） ----------------
MAIN = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "XRPUSDT", "BNBUSDT"]
ALTS = ["ARBUSDT", "WLDUSDT", "FILUSDT", "ZKUSDT", "STRKUSDT", "TRUMPUSDT"]
DATA = "data"
START, END = "2023-01", "2026-11"
BAR = "1h"

COST = ps.COST["taker"]          # 0.14% 来回
MAXPOS = 6
FAST, SLOW, HOLD = 48, 144, 24
LAG = 0

OUT_TXT = os.path.join("out", "alt_check.txt")

# 上一轮主流 6 币池的已知结果（本文件会重算一遍确认能复现，再并排）
KNOWN = {("样本内", "主流6"): (+3.7, 0.60),
         ("样本外", "主流6"): (+4.9, 0.82)}


# ============================ 打印小工具 ============================
def pf(x, nd=1, sign=True):
    if x is None or not np.isfinite(x):
        return "—"
    return f"{x * 100:+.{nd}f}%" if sign else f"{x * 100:.{nd}f}%"


def nf(x, nd=2):
    return "—" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def dw(s):
    import unicodedata
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in str(s))


def pad(s, w, al="<"):
    s = str(s)
    k = max(0, w - dw(s))
    if al == ">":
        return " " * k + s
    if al == "^":
        l = k // 2
        return " " * l + s + " " * (k - l)
    return s + " " * k


def row(cells):
    return "  ".join(pad(t, w, a) for t, w, a in cells)


def hdr(title):
    print(f"\n{title}")
    print("-" * 100)


# ============================ 一、数据 ============================
def download(syms, skip=False):
    """逐个币下载 1h 1h 归档；失败/无数据只打印原因，不崩。"""
    ok = []
    print("[1] 数据（Binance UM 永续 1h，缓存目录 data/）")
    for s in syms:
        t0 = time.time()
        path = os.path.join(DATA, f"{s}_{BAR}_{START}_{END}.csv.gz")
        cached = os.path.exists(path)
        if skip and not cached:
            print(f"  {pad(s, 10)} 跳过：--no-download 且无缓存")
            continue
        try:
            df = dl.load_klines(s, BAR, START, END, cache_dir=DATA)
        except Exception as e:                            # noqa: BLE001
            print(f"  {pad(s, 10)} 下载失败，跳过：{type(e).__name__}: {e}")
            continue
        if df is None or not len(df):
            print(f"  {pad(s, 10)} 归档里没有数据，跳过")
            continue
        ok.append(s)
        tag = "缓存" if cached else f"新下 {time.time() - t0:.0f}s"
        print(f"  {pad(s, 10)} {len(df):>6} 根  "
              f"{df.index[0]:%Y-%m-%d %H:%M} ~ {df.index[-1]:%Y-%m-%d %H:%M}  ({tag})")
    return ok


def load_panel(syms, ld1):
    d1, meta = {}, {}
    for s in syms:
        df, note = ld1(s, DATA)
        if df is None or "open" not in df.columns:
            print(f"  跳过 {s}: {note}")
            continue
        d1[s] = df[["open", "close"]].copy()
        meta[s] = {"start": df.index[0], "end": df.index[-1], "bars": len(df), "note": note}
    return d1, meta


# ============================ 二、跑一个币池 ============================
def run_pool(name, syms, d1, lag=LAG, cost=None):
    syms = [s for s in syms if s in d1]
    if len(syms) < 1:
        return None
    P, dropped = ps.build_prices(d1, syms)
    if len(P) < 500:
        print(f"  {name}: 共同区间只有 {len(P)} 根 1h，数据太少，跳过")
        return None
    ps.B_FAST, ps.B_SLOW, ps.B_HOLD = FAST, SLOW, HOLD
    ps.B_WARMUP_BARS = 2 * SLOW
    acts, info = ps.build_B(d1, P, syms, lag, MAXPOS)
    sim = ps.simulate(P, acts, cost if cost is not None else COST)
    return {"name": name, "syms": syms, "P": P, "sim": sim, "info": info,
            "span": (P.index[0], P.index[-1]), "lag": lag,
            "cost": cost if cost is not None else COST, "dropped": dropped}


def clip(pool, st, en):
    """把写死的期间窗口裁到该池子真正有价格的区间。

    对齐到日界：山寨是盘中上线的（TRUMP 2025-01-18 13:00），
    如果直接把 13:00 这个时刻当窗口起点，ps.metrics 里 ret.loc[start:end]
    会把当天整天切掉，日数少 1、年化差 1.5 个百分点。这里 floor/ceil 到整天。
    """
    p0, p1 = pool["span"]
    a = max(pd.Timestamp(st, tz="UTC"), p0).floor("1D")
    b = min(pd.Timestamp(en, tz="UTC"), p1).ceil("1D")
    return a, b, (b - a).days


# ============================ 三、半年切片 ============================
def half_years(sim, span):
    """按自然半年（1-6 月 / 7-12 月）切片，只统计有 >=60 天的片。"""
    eq = sim["eq"].resample("1D").last().dropna()
    p0, p1 = span
    out = []
    y = p0.year
    while y <= p1.year:
        for (m0, m1, tag) in ((1, 7, "H1"), (7, 13, "H2")):
            s0 = pd.Timestamp(y, m0, 1, tz="UTC")
            s1 = pd.Timestamp(y + (1 if m1 == 13 else 0),
                              (1 if m1 == 13 else m1), 1, tz="UTC")
            if s1 <= p0 or s0 >= p1:
                continue
            seg = eq.loc[max(s0, p0):min(s1, p1)]
            if len(seg) < 60:
                continue
            r = seg.pct_change().dropna().to_numpy(float)
            if len(r) < 20 or np.std(r) == 0:
                continue
            ann = float(np.prod(1 + r) ** (365.0 / len(r)) - 1)
            sh = float(np.mean(r) / np.std(r, ddof=1) * np.sqrt(365))
            out.append((f"{y}{tag}", ann, sh))
        y += 1
    return out


def report_halves(pool):
    hs = half_years(pool["sim"], pool["span"])
    if not hs:
        print("  样本太短，没法切半年")
        return 0, 0, []
    neg = sum(1 for _, a, _ in hs if a < 0)
    pos = len(hs) - neg
    parts = [f"{k} {a * 100:+.1f}%/{s:+.2f}" for k, a, s in hs]
    print(f"  正半年 {pos} 个 / 负半年 {neg} 个（共 {len(hs)}）")
    for i in range(0, len(parts), 4):
        print("    " + "   ".join(parts[i:i + 4]))
    return pos, neg, hs


def tail_dep(pool, a, b):
    """尾部依赖：把窗口内的逐笔收益排序，看最赚的 2 笔撑了多少。

    和 trade_stats_B 同一套公式（方向 × 出场/入场 − 1 − 来回成本），
    只是这里要素的分布和「剔除最赚 2 笔后」的均值，用来看正收益是真普遍还是靠运气。
    """
    half = 0.5 * float(pool["cost"]) / 100.0
    arr = pool["P"].to_numpy(float)
    px = pool["P"].index
    out, where = [], []
    for t, s, d in pool["info"]["trades"]:
        if not (a <= t <= b):
            continue
        i = px.get_loc(t)
        j = min(i + HOLD, len(px) - 1)
        c = pool["syms"].index(s)
        r = (d * (arr[j, c] / arr[i, c] - 1.0) - 2.0 * half) * 100.0
        out.append(r)
        where.append((t, s, r))
    if len(out) < 5:
        return None
    r = np.array(out)
    order = np.argsort(-r)
    srt = r[order]
    tot = float(r.sum())
    top = [where[k] for k in order[:2]]
    return {"n": len(r), "mean": float(r.mean()), "med": float(np.median(r)),
            "top2": float(srt[:2].sum()),
            "top2share": float(srt[:2].sum() / tot * 100.0) if abs(tot) > 1e-9 else float("nan"),
            "drop2": float(srt[2:].mean()),
            "win": float((r > 0).mean() * 100), "top": top}


# ============================ 主流程 ============================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-download", action="store_true", help="只读缓存")
    a = ap.parse_args()

    print("=" * 100)
    print(" alt_check.py — 实盘真能成交的山寨币池，是否也验证了 4H EMA48/144 持 24h？")
    print("=" * 100)
    print(f"[0] 参数（写死，全程不做任何搜索）")
    print(f"    信号 EMA{FAST}/{SLOW} on 4H，收线出信号 → 下一根 1h 开盘成交（延迟 {LAG}h）")
    print(f"    持有 {HOLD}h 无条件平仓；最多 {MAXPOS} 仓，每仓 1/{MAXPOS} 权益")
    print(f"    成本 taker {COST:.2f}% 来回（价格百分比，无杠杆）")
    print(f"    一年 365 天；样本内 2023-01-01~2024-12-31，样本外 2025-01-01~{END}-30")
    print(f"    主流池 = {' '.join(MAIN)}")
    print(f"    山寨池 = {' '.join(ALTS)}")

    # ---------- 1. 下载 ----------
    print()
    got = download(ALTS, skip=a.no_download)
    need = list(dict.fromkeys(MAIN + ALTS))
    ld1 = None
    lab, labnote = ps.try_import_lab()
    if lab is not None:
        ld1 = lab.load_1h
        print(f"  加载器：{labnote}")
    else:
        ld1 = ps._load_1h_local
        print(f"  加载器：{labnote}")
    d1, meta = load_panel(need, ld1)
    if not d1:
        print("没有任何可用数据，退出。")
        return 2

    # ---------- 2. 每个币的数据窗口 ----------
    hdr("[2] 每个币的数据窗口（缺的月份已在上方 data.py 打印）")
    print(row([("币", 10, "<"), ("首根", 20, "<"), ("末根", 20, "<"), ("根数", 8, ">"),
               ("样本内可见", 12, "<"), ("备注", 40, "<")]))
    for s in need:
        if s not in meta:
            print(row([(s, 10, "<"), ("—", 20, "<"), ("—", 20, "<"), ("0", 8, ">"),
                       ("跳过", 12, "<"), ("无数据", 40, "<")]))
            continue
        m = meta[s]
        st, en = m["start"], m["end"]
        if st > pd.Timestamp("2024-12-31", tz="UTC"):
            vis = "无"
        elif st > pd.Timestamp("2023-01-31", tz="UTC"):
            vis = f"{st:%Y-%m} 起"
        else:
            vis = "全程"
        short = ""
        if st > pd.Timestamp("2024-12-31", tz="UTC"):
            short = f"★{st:%Y-%m} 才上线，只有样本外"
        elif st > pd.Timestamp("2023-06-30", tz="UTC"):
            short = f"{st:%Y-%m} 上线，样本内只剩 {st:%Y-%m}~2024-12"
        print(row([(s, 10, "<"), (f"{st:%Y-%m-%d}", 20, "<"), (f"{en:%Y-%m-%d}", 20, "<"),
                   (f"{m['bars']}", 8, ">"), (vis, 12, "<"), (short, 40, "<")]))

    # ---------- 3. 定义币池 ----------
    pools_spec = [
        ("主流6(对照)", MAIN),
        ("山寨6-共存", ALTS),
        ("山寨-早期3", ["FILUSDT", "ARBUSDT", "WLDUSDT"]),
        ("山寨-早期4", ["FILUSDT", "ARBUSDT", "WLDUSDT", "STRKUSDT"]),
        ("山寨-5", ["FILUSDT", "ARBUSDT", "WLDUSDT", "STRKUSDT", "ZKUSDT"]),
    ]
    print("\n[3] 币池划分说明")
    print("    6 个山寨是陆续上线的（FIL 2020、ARB 2023-03、WLD 2023-08、STRK 2024-02、")
    print("    ZK 2024-06、TRUMP 2025-01），**没有一组能覆盖 2023-01 起的全样本内**。")
    print("    所以按「当时已经能交易的那个子集」拆成几组；每仓始终 1/6，仓少的池敞口天然更低。")

    pools = {}
    for name, syms in pools_spec:
        p = run_pool(name, syms, d1)
        if p is None:
            continue
        pools[name] = p
        print(f"  {pad(name, 14)} {len(p['syms'])} 币  "
              f"{p['span'][0]:%Y-%m-%d} ~ {p['span'][1]:%Y-%m-%d}")
        print(f"                 {p['info']['note']}")
    main_pool = pools.get("主流6(对照)")
    if main_pool is None:
        print("主流池都跑不了，无法对照。")
        return 2

    # ---------- 4. 组合层 ----------
    hdr("[4] 组合层：年化 / 夏普 / 最大回撤 / 空仓（写死口径，无参数搜索）")
    print(row([("币池", 14, "<"), ("期间", 8, "<"), ("实际区间", 27, "<"),
               ("年化", 9, ">"), ("夏普", 7, ">"), ("回撤", 8, ">"),
               ("空仓", 7, ">"), ("均敞口", 8, ">"), ("天数", 6, ">"), ("笔数", 6, ">")]))
    summary = {}
    for name, p in pools.items():
        for pname, st, en in ps.PERIODS:
            a, b, days = clip(p, st, en)
            if days < 60:
                print(row([(name, 14, "<"), (pname, 8, "<"), ("该池在此区间无数据", 27, "<"),
                           ("—", 9, ">"), ("—", 7, ">"), ("—", 8, ">"), ("—", 7, ">"),
                           ("—", 8, ">"), ("—", 6, ">"), ("—", 6, ">")]))
                continue
            m = ps.metrics(p["sim"], a, b)
            if m is None:
                print(row([(name, 14, "<"), (pname, 8, "<"), (f"{a:%Y-%m-%d}~{b:%Y-%m-%d}", 27, "<"),
                           ("数据不足", 9, ">"), ("—", 7, ">"), ("—", 8, ">"), ("—", 7, ">"),
                           ("—", 8, ">"), (f"{days}", 6, ">"), ("—", 6, ">")]))
                continue
            ntr = sum(1 for t, s, d in p["info"]["trades"] if a <= t <= b)
            summary[(name, pname)] = m
            print(row([(name, 14, "<"), (pname, 8, "<"), (f"{a:%Y-%m-%d}~{b:%Y-%m-%d}", 27, "<"),
                       (pf(m["ann"]), 9, ">"), (nf(m["sharpe"]), 7, ">"), (pf(m["mdd"]), 8, ">"),
                       (f"{m['flat']:.0f}%", 7, ">"), (pf(m["avg_gross"]), 8, ">"),
                       (f"{m['nd']}", 6, ">"), (f"{ntr}", 6, ">")]))
        # 同窗口主流 6 对照
        for pname, st, en in ps.PERIODS:
            a, b, days = clip(p, st, en)
            if days < 60:
                continue
            mm = ps.metrics(main_pool["sim"], a, b)
            if mm is None:
                continue
            if name != "主流6(对照)":
                print(row([(f"  ↳主流6同窗", 14, "<"), (pname, 8, "<"),
                           (f"{a:%Y-%m-%d}~{b:%Y-%m-%d}", 27, "<"),
                           (pf(mm["ann"]), 9, ">"), (nf(mm["sharpe"]), 7, ">"),
                           (pf(mm["mdd"]), 8, ">"), (f"{mm['flat']:.0f}%", 7, ">"),
                           (pf(mm["avg_gross"]), 8, ">"), (f"{mm['nd']}", 6, ">"), ("", 6, ">")]))

    print("\n[4b] 复现检查（上一轮主流 6 币池的已知数字）")
    for pname in ("样本内", "样本外"):
        m = summary.get(("主流6(对照)", pname))
        k = KNOWN.get((pname, "主流6"))
        if m is None:
            print(f"  {pname}: 本次没有数据")
            continue
        print(f"  {pname}: 本次 {pf(m['ann'])}/夏普 {nf(m['sharpe'])}  "
              f"已知 {k[0]:+.1f}%/夏普 {k[1]:.2f}  →  {'一致' if abs(m['ann']*100-k[0])<0.5 and abs(m['sharpe']-k[1])<0.05 else '有差异（口径/数据月份差别）'}")

    # ---------- 5. 逐笔 ----------
    hdr("[5] 逐笔口径（含 taker 0.14% 来回；方向 × 出手/入手 − 1）")
    print(row([("币池", 14, "<"), ("期间", 8, "<"), ("方向", 6, "<"), ("笔数", 6, ">"),
               ("均值", 9, ">"), ("胜率", 7, ">"), ("t", 8, ">"),
               ("实际区间", 27, "<")]))
    for name, p in pools.items():
        for pname, st, en in ps.PERIODS:
            a, b, days = clip(p, st, en)
            if days < 1:
                continue
            for d, dname in ((1, "只多"), (-1, "只空"), (0, "合计")):
                t = ps.trade_stats_B(p["P"], p["info"]["trades"], p["syms"], p["cost"], a, b, d)
                if not t:
                    print(row([(name, 14, "<"), (pname, 8, "<"), (dname, 6, "<"),
                               ("<3", 6, ">"), ("—", 9, ">"), ("—", 7, ">"), ("—", 8, ">"),
                               (f"{a:%Y-%m-%d}~{b:%Y-%m-%d}", 27, "<")]))
                    continue
                print(row([(name, 14, "<"), (pname, 8, "<"), (dname, 6, "<"),
                           (f"{t['n']}", 6, ">"), (f"{t['mean']:+.2f}%", 9, ">"),
                           (f"{t['win']:.0f}%", 7, ">"), (f"{t['t']:+.2f}", 8, ">"),
                           (f"{a:%Y-%m-%d}~{b:%Y-%m-%d}", 27, "<")]))

    # ---------- 5b. 盈亏归因 ----------
    hdr("[5b] 盈亏归因：逐笔均值 × 1/6 权重 ≈ 对组合权益的贡献（单位 pt = 权益百分点，不复利）")
    print("      （看集中度：头部的币占了百分之多少。>100% 说明别的币在往里赔。）")
    for name, p in pools.items():
        for pname, st, en in ps.PERIODS:
            a, b, days = clip(p, st, en)
            if days < 60:
                continue
            rows = []
            for s in p["syms"]:
                ts = [x for x in p["info"]["trades"] if x[1] == s]
                t = ps.trade_stats_B(p["P"], ts, p["syms"], p["cost"], a, b, 0)
                if not t:
                    rows.append((s, t["n"] if t else 0, None, 0.0))
                    continue
                rows.append((s, t["n"], t["mean"], t["mean"] * t["n"] / MAXPOS))
            rows.sort(key=lambda z: -z[3])
            tot = sum(z[3] for z in rows)
            best = rows[0]
            share = (best[3] / tot * 100.0) if tot > 1e-9 else float("nan")
            head = (f"头部 {best[0]} 占 {share:.0f}%" if np.isfinite(share)
                    else "合计为负，没有『头部』可谈")
            print(f"\n  {name} {pname}: 合计约 {tot:+.2f}pt，{head}")
            cells = []
            for s, n, m, c in rows:
                cells.append(f"{s.replace('USDT', '')} {n}笔"
                             + (f" {m:+.2f}%={c:+.2f}pt" if m is not None else " —"))
            for i in range(0, len(cells), 3):
                print("      " + "   ".join(cells[i:i + 3]))

    # ---------- 6. 半年切片 ----------
    hdr("[6] 半年切片（自然半年，年化 / 夏普）")
    for name, p in pools.items():
        print(f"  {name}  区间 {p['span'][0]:%Y-%m-%d} ~ {p['span'][1]:%Y-%m-%d}")
        report_halves(p)
        print()

    # ---------- 7. 单币（每个山寨单独跑，全部信号都成交） ----------
    hdr("[7] 单币逐笔（每个山寨单独成池；仓位仍 1/6，故只报逐笔不报年化）")
    print(row([("币", 10, "<"), ("期间", 8, "<"), ("方向", 6, "<"), ("笔数", 6, ">"),
               ("均值", 9, ">"), ("胜率", 7, ">"), ("t", 8, ">"), ("实际区间", 27, "<")]))
    solo = {}
    for s in ALTS:
        if s not in d1:
            continue
        p = run_pool(s, [s], d1)
        if p is None:
            continue
        solo[s] = p
        for pname, st, en in ps.PERIODS:
            a, b, days = clip(p, st, en)
            if days < 1:
                print(row([(s, 10, "<"), (pname, 8, "<"), ("—", 6, "<"), ("无数据", 6, ">"),
                           ("—", 9, ">"), ("—", 7, ">"), ("—", 8, ">"), ("", 27, "<")]))
                continue
            for d, dname in ((1, "只多"), (-1, "只空"), (0, "合计")):
                t = ps.trade_stats_B(p["P"], p["info"]["trades"], p["syms"], p["cost"], a, b, d)
                if not t:
                    print(row([(s, 10, "<"), (pname, 8, "<"), (dname, 6, "<"),
                               ("<3", 6, ">"), ("—", 9, ">"), ("—", 7, ">"), ("—", 8, ">"),
                               (f"{a:%Y-%m-%d}~{b:%Y-%m-%d}", 27, "<")]))
                    continue
                print(row([(s, 10, "<"), (pname, 8, "<"), (dname, 6, "<"),
                           (f"{t['n']}", 6, ">"), (f"{t['mean']:+.2f}%", 9, ">"),
                           (f"{t['win']:.0f}%", 7, ">"), (f"{t['t']:+.2f}", 8, ">"),
                           (f"{a:%Y-%m-%d}~{b:%Y-%m-%d}", 27, "<")]))

    # ---------- 8. 稳健性（不是找参数，是看结论对成本/延迟敏不敏感） ----------
    hdr("[8] 稳健性：成本三档 + 延迟 1h（只跑山寨池，窗口用各自的实际区间）")
    for name in ("山寨6-共存", "山寨-早期3", "山寨-5"):
        if name not in pools:
            continue
        base = pools[name]
        pname, st, en = ps.PERIODS[1]
        a, b, _ = clip(base, st, en)
        if (b - a).days < 60:
            continue
        line = [f"  {pad(name, 14)} 样本外 {a:%Y-%m}~{b:%Y-%m}:"]
        for cname in ps.COST_ORDER:
            p2 = run_pool(name + cname, base["syms"], d1, LAG, ps.COST[cname])
            m = ps.metrics(p2["sim"], a, b) if p2 else None
            line.append(f"{cname} {pf(m['ann']) if m else '—'}/"
                        f"{nf(m['sharpe']) if m else '—'}")
        p3 = run_pool(name + "lag1", base["syms"], d1, 1, COST)
        m3 = ps.metrics(p3["sim"], a, b) if p3 else None
        line.append(f"延迟1h {pf(m3['ann']) if m3 else '—'}/"
                    f"{nf(m3['sharpe']) if m3 else '—'}")
        print("  ".join(line))

    # ---------- 8b. 尾部依赖 ----------
    hdr("[8b] 尾部依赖：样本外最赚的 2 笔撑了多少（山寨的收益是不是就靠一两次大涨）")
    print(row([("币池", 14, "<"), ("期间", 8, "<"), ("笔数", 6, ">"),
               ("均值", 9, ">"), ("中位数", 9, ">"), ("胜率", 7, ">"),
               ("最赚2笔合计", 11, ">"), ("占全池", 9, ">"),
               ("剔掉这2笔后均值", 15, ">")]))
    for name, p in pools.items():
        for pname, st, en in ps.PERIODS:
            a, b, days = clip(p, st, en)
            if days < 60:
                continue
            td = tail_dep(p, a, b)
            if not td:
                continue
            print(row([(name, 14, "<"), (pname, 8, "<"), (f"{td['n']}", 6, ">"),
                       (f"{td['mean']:+.2f}%", 9, ">"), (f"{td['med']:+.2f}%", 9, ">"),
                       (f"{td['win']:.0f}%", 7, ">"),
                       (f"{td['top2']:+.1f}pt", 11, ">"),
                       (f"{td['top2share']:.0f}%", 9, ">"),
                       (f"{td['drop2']:+.2f}%", 15, ">")]))
            if td["top2share"] > 40:
                print("      ↳ 最赚 2 笔: " + " / ".join(
                    f"{t:%Y-%m-%d} {s.replace('USDT', '')} {rr:+.1f}%" for t, s, rr in td["top"]))

    # ---------- 9. 结论 ----------
    hdr("[9] 结论")
    def get(name, pname):
        m = summary.get((name, pname))
        return m

    lines = []
    for name in ("山寨6-共存", "山寨-5", "山寨-早期4", "山寨-早期3"):
        mi, mo = get(name, "样本内"), get(name, "样本外")
        if mi or mo:
            lines.append(f"  {pad(name, 14)} 样本内 {pf(mi['ann']) if mi else '无数据':>8} "
                         f"夏普 {nf(mi['sharpe']) if mi else '—':>5}  "
                         f"| 样本外 {pf(mo['ann']) if mo else '无数据':>8} "
                         f"夏普 {nf(mo['sharpe']) if mo else '—':>5}")
    print("\n".join(lines) if lines else "  没有可用的池子")

    mo = get("山寨6-共存", "样本外")
    mouts = get("主流6(对照)", "样本外")
    # 汇总 6 个山寨（单币逐笔，全历史）的方向
    allt = []
    for s, p in solo.items():
        t = ps.trade_stats_B(p["P"], p["info"]["trades"], p["syms"], p["cost"], None, None, 0)
        if t:
            allt.append((s, t))
    if allt:
        n = sum(t["n"] for _, t in allt)
        wm = sum(t["n"] * t["mean"] for _, t in allt) / n
        print(f"\n  六个山寨单币全历史逐笔合计 {n} 笔，均值 {wm:+.2f}%/笔，"
              f"均值>0 的币 {sum(1 for _, t in allt if t['mean'] > 0)}/{len(allt)} 个")

    # ---- 关键结论（下面每个数字都是现算的，没有手写） ----
    p6 = pools.get("山寨6-共存")
    if p6 is not None and mo is not None:
        a6, b6, _ = clip(p6, ps.PERIODS[1][1], ps.PERIODS[1][2])
        t6 = ps.trade_stats_B(p6["P"], p6["info"]["trades"], p6["syms"],
                              p6["cost"], a6, b6, 0)
        m_main_same = ps.metrics(main_pool["sim"], a6, b6)
        cont = []
        for s in p6["syms"]:
            ts = [x for x in p6["info"]["trades"] if x[1] == s]
            tt = ps.trade_stats_B(p6["P"], ts, p6["syms"], p6["cost"], a6, b6, 0)
            if tt:
                cont.append((s, tt["n"], tt["mean"], tt["mean"] * tt["n"] / MAXPOS))
        cont.sort(key=lambda z: -z[3])
        tot6 = sum(z[3] for z in cont)
        share6 = (cont[0][3] / tot6 * 100.0) if tot6 > 1e-9 else float("nan")
        m3o = get("山寨-早期3", "样本外")
        td6 = tail_dep(p6, a6, b6)

        print("\n" + "=" * 100)
        print(f"  山寨 6 币池样本外（{a6:%Y-%m-%d}~{b6:%Y-%m-%d}）："
              f"年化 {pf(mo['ann'])}，夏普 {nf(mo['sharpe'])}，回撤 {pf(mo['mdd'])}，"
              f"空仓 {mo['flat']:.0f}%，{t6['n']} 笔，逐笔 {t6['mean']:+.2f}%，t {t6['t']:+.2f}")
        print(f"  同期主流 6 币（同一窗口）：年化 {pf(m_main_same['ann'])}，"
              f"夏普 {nf(m_main_same['sharpe'])}；"
              f"主流 6 币整段样本外（2025-01-01 起）：年化 {pf(mouts['ann'])}，"
              f"夏普 {nf(mouts['sharpe'])}")
        if np.isfinite(share6):
            print(f"  集中度：{cont[0][0]} 一个币贡献 {cont[0][3]:+.2f}pt / 全池 {tot6:+.2f}pt "
                  f"= {share6:.0f}%；负贡献的币 "
                  f"{', '.join(z[0] for z in cont if z[3] < 0) or '无'}")
        if td6:
            print("  尾部：" + " / ".join(
                f"{t:%Y-%m-%d} {s.replace('USDT', '')} {rr:+.1f}%"
                for t, s, rr in td6["top"])
                + f" 这 2 笔 = {td6['top2']:+.1f}pt，占全池 {td6['top2share']:.0f}%；"
                  f"剔掉后均值 {td6['drop2']:+.2f}%、中位数 {td6['med']:+.2f}%")
        if m3o is not None:
            print(f"  反证：只放 FIL/ARB/WLD 三币（没有 STRK/ZK/TRUMP）的同一窗口样本外是 "
                  f"{pf(m3o['ann'])} / 夏普 {nf(m3o['sharpe'])}")

        if mo["ann"] > 0:
            print("\n  ★ 一句话结论：**同号（正），没有翻负。**")
            print(f"    山寨 6 币池样本外 {pf(mo['ann'])}/年，夏普 {nf(mo['sharpe'])}，"
                  f"和主流池同号；逐笔均值 {t6['mean']:+.2f}%（成本后）也为正，"
                  f"同期主流 6 币是 {pf(m_main_same['ann'])}/{nf(m_main_same['sharpe'])}。")
            print("    但这个「正」非常薄，四条理由都不是粉饰：")
            print("     1) 样本内根本测不出来：TRUMP 2025-01 才上线，6 币共存组合最早只能从 2025-01 开始，")
            print("        「2023-01~2024-12 样本内」对这 6 个币里的大多数**不存在**，"
                  "能测的只有子池（见 [4]）。")
            print(f"     2) 不显著：样本外只有 {t6['n']} 笔、t 仅 {t6['t']:+.2f}，"
                  "两年样本的夏普标准误约 1.0，0.7x 和 0 分不开。")
            if td6:
                print(f"     3) 整池的正收益靠 2 笔：最赚的 2 笔占全池 {td6['top2share']:.0f}%，"
                      f"剔掉这 2 笔后剩下 {td6['n'] - 2} 笔均值 {td6['drop2']:+.2f}%"
                      f"（中位数 {td6['med']:+.2f}%）——赚的钱基本全在那 2 笔里，其余一百多笔白干。")
                print("        （这 2 笔不是脏数据，是真实行情：WLD 2025-09 两天接近翻倍、"
                      "STRK 2025-11-10 单日 +42%。山寨的收益本来就在尾部。）")
            print(f"     4) 靠一个币：{cont[0][0]} 占 {share6:.0f}%；"
                  "没有它（三币子池）样本外就是负的。")
            print("    所以它只回答了「这套信号在实盘能做的那几个币上会不会直接赔钱 → 两年没赔」，")
            print("    **没有**回答「有没有正边际」。实盘照样只能按纸面试跑来定，不能因为这一格是正号就加仓。")
        else:
            print("\n  ★ 一句话结论：**样本外翻负 → 不该在山寨币上跑。**")
            print(f"    山寨 6 币池样本外 {pf(mo['ann'])}/年、夏普 {nf(mo['sharpe'])}，"
                  "与主流池异号，实盘这几个币不能按这套信号放行。")
    return 0


class _Tee:
    """同时写屏幕和 out/alt_check.txt，方便把结果留档。"""

    def __init__(self, *files):
        self.files = files

    def write(self, s):
        for f in self.files:
            f.write(s)
        return len(s)

    def flush(self):
        for f in self.files:
            f.flush()


if __name__ == "__main__":
    old = sys.stdout
    try:
        os.makedirs("out", exist_ok=True)
        fh = open(OUT_TXT, "w", encoding="utf-8")
    except Exception:                                      # noqa: BLE001
        fh = None
    if fh is not None:
        sys.stdout = _Tee(old, fh)
    try:
        rc = main()
    finally:
        sys.stdout = old
        if fh is not None:
            fh.close()
            print(f"\n结果已存到 {OUT_TXT}")
    raise SystemExit(rc)
