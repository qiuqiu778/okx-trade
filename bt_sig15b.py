#!/usr/bin/env python3
"""bt_sig15b.py —— sig15b（策略信号库 v2）回测：和现役 sync15 同一口径对比。

口径（全部沿用仓库既有回测，保证和 out/sync15_lab.csv 可比）：
  * 12 币 × 2 年 15m 数据（data15x/），信号只用已收线 bar，入场在下一根 open
  * 止损 3.5×ATR clamp[0.6%, 2.0%]、止盈 TP（默认 3R，可 --tp-r 2）、持满 96 根（24h）平
  * 同根 bar 两边都到按止损算（保守）；成本按 --cost-bp（默认 4.5bp 往返）
  * 记账直接复用 exit_lab.one()（不复制引擎，只 import）
  * 显著性走 stats.py 统一口径（t_trade / t_daysum / t_daymean），并给 4 个半年折叠

统计层两个容易踩的坑（本次修过）：
  1) 「日」编号不能用 DatetimeIndex.asi8（新版 pandas 单位不一定还是 ns，会让所有 bar
     落在同一天 → 按日 t 全是 0、四折只剩最后一折）。改成 (idx - idx[0]).total_seconds()//86400，
     与单位无关。
  2) 权益回撤不能用浮点累乘：5.9 万笔 × 0.6% 风险会溢出成 inf，dd 变成 -100%。
     改成对数空间累加，再 exp 回相对峰值。

用法：
    python3 bt_sig15b.py --selftest                 # 只跑信号库自测（秒级）
    python3 bt_sig15b.py --counts --coins 12        # 只数信号 bar（秒级，用来定 need 档）
    python3 bt_sig15b.py --only "A 现役" --cost-bp 9 --tp-r 3   # 基线单跑，验口径
    python3 bt_sig15b.py --coins 6                  # 6 币快跑
    python3 bt_sig15b.py                            # 全量（TP3R + TP2R 两组都跑）
输出：out/sig15b_results.csv、out/sig15b_meta.json、（可选）out/sig15b_per_strategy.csv
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

import exit_lab as CL                     # one()：单笔记账（R/bars/hit），SL/持有期口径在它里面
import m15_lab
import m15_sig as S
import sig15b as B
import sync15_lab as LAB                  # 现役 sync15 的 side_of / 同口径闸门
from stats import stats

RISK_PCT = 0.006                          # 每笔风险 = 权益 0.6%（和 m15_final 一致）
START = 240                               # 预热 bar
SL_MULT, SL_LO, SL_HI = 3.5, 0.006, 0.020
DAY_NS = 86_400_000_000                   # 一天（毫秒基准，仅用于折算，不用来做单位假设）


# ---------------------------------------------------------------------------
# 配置集
# ---------------------------------------------------------------------------
BASE_V2 = dict(regime_mode="off", need=5, htf_mode="both", rsi_gate=True)

CONFIGS = [
    # a) 对照组：现役 sync15（need 5/6 那档，+1H&4H 双向闸门 + RSI 门）
    ("A 现役 sync15 5/6 +1H4H双向", "__baseline__", {}),
    # b) v2 共识各 need 档（19 票制：5/10 的密度 ≈ 9~10/19），分市关 / 软 / 硬
    ("B1 off  need4", "v2", {"regime_mode": "off", "need": 4}),
    ("B2 off  need6", "v2", {"regime_mode": "off", "need": 6}),
    ("B3 off  need8", "v2", {"regime_mode": "off", "need": 8}),
    ("B4 off  need10", "v2", {"regime_mode": "off", "need": 10}),
    ("B5 soft need6", "v2", {"regime_mode": "soft", "need": 6}),
    ("B6 soft need8", "v2", {"regime_mode": "soft", "need": 8}),
    ("B7 soft need10", "v2", {"regime_mode": "soft", "need": 10}),
    ("B8 hard T6/R2", "v2", {"regime_mode": "hard", "need_trend": 6, "need_range": 2}),
    ("B9 hard T8/R2", "v2", {"regime_mode": "hard", "need_trend": 8, "need_range": 2}),
    # c) 闸门开关交叉（在 B6 soft need8 上做单变量）
    ("C1 soft need8 htf=either", "v2", {"regime_mode": "soft", "need": 8, "htf_mode": "either"}),
    ("C2 soft need8 htf=off", "v2", {"regime_mode": "soft", "need": 8, "htf_mode": "off"}),
    ("C3 off  need8 htf=off", "v2", {"regime_mode": "off", "need": 8, "htf_mode": "off"}),
    ("C4 soft need8 noRSIgate", "v2", {"regime_mode": "soft", "need": 8, "rsi_gate": False}),
]

BASELINE_CFG = {**S.P, **LAB.GATES,
                "signal_set": "sync15", "sync15_need": 5, "sync15_min_valid": 5,
                "htf_mode": "both"}


# ---------------------------------------------------------------------------
# 数据
# ---------------------------------------------------------------------------
def _time_axes(index):
    """返回 (日编号 int64, 秒级时间戳 float)。与 pandas 内部时间单位无关。

    不能用 DatetimeIndex.asi8：坑过——不同 pandas 版本 / 时区下它给的不一定是 ns，
    折算出来的「日」会挤成同一天，导致按日 t 全是 0、四折只剩最后一折。
    Timedelta.total_seconds() 是绝对时间，跟单位无关，最稳。
    """
    idx = pd.DatetimeIndex(index)
    t0 = idx[0]
    try:
        sec = np.asarray((idx - t0).total_seconds(), dtype=float)
    except Exception:                                            # 老版 pandas 兜底
        sec = np.asarray(idx.astype("int64"), dtype=float) / 1e9
    days = np.floor(np.asarray(sec, dtype=float) / 86400.0).astype(np.int64)
    return days, sec


def load_coins(ncoins, verbose=True):
    syms = (m15_lab.SYMS_MAJOR + m15_lab.SYMS_ALT)[:int(ncoins)]
    out = []
    names, classes = list(B.STRAT_NAMES), list(B.STRAT_CLASSES)
    for sym in syms:
        t0 = time.time()
        df = m15_lab.load15(sym)
        if df is None or len(df) < 3000:
            if verbose:
                print(f"  ! {sym}: 数据缺失/太短，跳过", flush=True)
            continue
        full = B.build_b(df)                                  # 一次算齐全部指标
        n = len(full)
        V, names, classes = B.votes_matrix(full)              # int8 (19, n)
        regime = B.regime_of(full)
        base = np.asarray(LAB.side_of(full, BASELINE_CFG), dtype=float)
        days, ts = _time_axes(full.index)                     # 与单位无关的时间轴
        # 只保留记账需要的列（exit_lab.one 用这些），其余释放
        slim = full[["open", "high", "low", "close", "atr_pct", "ema12", "ema48", "rsi",
                     "adx", "htf", "htf4"]].copy()
        rec = {"sym": sym, "f": slim, "V": V, "regime": regime, "base": base,
               "n": n, "days": days, "ts": ts}
        out.append(rec)
        if verbose:
            print(f"  {sym:10} {n:6d} 根  {full.index[0]:%Y-%m-%d}→{full.index[-1]:%Y-%m-%d}"
                  f"  日 {int(days[0])}..{int(days[-1])}  {time.time()-t0:.1f}s", flush=True)
        del full, df
    return out, names, classes


# ---------------------------------------------------------------------------
# 单配置回放
# ---------------------------------------------------------------------------
def _side_fn(kind, over):
    """返回「给定币记录 → 整段 side 数组」的函数（基线和 v2 走同一接口）。"""
    if kind == "__baseline__":
        return lambda rec: rec["base"]
    cfg = {**B.P, **BASE_V2, **over}
    return lambda rec: B.side_from(rec["V"], rec["f"], rec["regime"], cfg)


def play(data, fn, tp_r):
    """按 side 数组逐信号入场（只在信号 bar 循环，指标全部向量化）。"""
    rows = []
    for rec in data:
        side = fn(rec)
        if side is None:
            continue
        n = rec["n"]
        f = rec["f"]
        idx = np.flatnonzero(side[START:n - 2]) + START
        if len(idx) == 0:
            continue
        rule = {"tp_r": float(tp_r)}
        for i in idx:
            out = CL.one(f, int(i), int(side[i]), rule)
            if out is None:
                continue
            R, bars, _mfe, hit = out
            rows.append((float(rec["ts"][i]), float(R), int(rec["days"][i]),
                         int(hit), int(bars), rec["sym"]))
    rows.sort(key=lambda x: x[0])
    return rows


def count_signals(data, fn):
    """只数信号 bar（不模拟），用来在跑全量前先定 need 档。"""
    tot, per = 0, {}
    for rec in data:
        side = fn(rec)
        k = len(np.flatnonzero(side[START:rec["n"] - 2]))
        per[rec["sym"]] = k
        tot += k
    return tot, per


def _curves(Rs):
    """两条权益曲线的最大回撤。

    dd      = 复利曲线（每笔风险 0.6%）对数空间回撤 —— 真实但会被「每根信号 bar 都入场」
              的重叠仓位放大，5.9 万笔累乘会溢出，所以只在 log 空间算。
    dd_add  = 加性 R 曲线回撤（equity = 1 + Σ R×0.6%）—— 标准 R 倍数口径，
              不会溢出，配置之间比较用这条更公平。
    """
    logeq, peak, dd = 0.0, 0.0, 0.0
    eq, peak2, dd_add = 1.0, 1.0, 0.0
    for R in Rs:
        r = R * RISK_PCT
        if not np.isfinite(r):
            continue
        eq += r
        if eq > peak2:
            peak2 = eq
        d = eq / peak2 - 1.0
        if d < dd_add:
            dd_add = d
        f_ = 1.0 + r
        if f_ <= 0.0:
            continue
        logeq += math.log(f_)
        if logeq > peak:
            peak = logeq
        d2 = math.exp(logeq - peak) - 1.0
        if d2 < dd:
            dd = d2
    return dd, dd_add, logeq


def summarize(name, rows, ncoins, cost_bp, tp_r):
    if len(rows) < 10:
        return None
    Rs = np.array([r[1] for r in rows], dtype=float)
    days = np.array([r[2] for r in rows], dtype=np.int64)
    hits = np.array([r[3] for r in rows], dtype=np.int64)
    bars = np.array([r[4] for r in rows], dtype=np.int64)
    st = stats(Rs, days)
    ndist = int(len(np.unique(days)))
    d0, d1 = int(days.min()), int(days.max())
    span = max(d1 - d0 + 1, 1)
    folds = []
    for k in range(4):
        lo, hi = d0 + span * k // 4, d0 + span * (k + 1) // 4
        m = (days >= lo) & (days < hi)
        if m.sum() >= 5:
            fs = stats(Rs[m], days[m])
            folds.append((fs["n"], fs["R"], fs["t_daysum"]))
        else:
            folds.append((int(m.sum()), 0.0, 0.0))
    dd, dd_add, logeq = _curves(Rs)
    row = {
        "config": name, "tp_r": float(tp_r), "coins": ncoins, "cost_bp": cost_bp,
        "n": st["n"], "R": st["R"], "win": st["win"],
        "t_trade": st["t_trade"], "t_daysum": st["t_daysum"], "t_daymean": st["t_daymean"],
        "h1": st["h1"], "h2": st["h2"], "dd": dd, "dd_add": dd_add,
        "log_eq": logeq, "eq": (math.exp(logeq) - 1.0) if logeq < 700 else float("inf"),
        "distinct_days": ndist, "day_lo": d0, "day_hi": d1,
        "per_day": st["n"] / max(ndist, 1),
        "sl_share": float((hits == -1).mean()), "tp_share": float((hits == 1).mean()),
        "hold_share": float((hits == 0).mean()), "bars_avg": float(bars.mean()),
    }
    for k, (fn, fr, ft) in enumerate(folds):
        row[f"f{k+1}_n"] = fn
        row[f"f{k+1}_R"] = fr
        row[f"f{k+1}_t"] = ft
    return row


def run(args):
    t0 = time.time()
    here = os.path.dirname(os.path.abspath(__file__))
    os.chdir(here)
    os.makedirs("out", exist_ok=True)
    if args.selftest:
        return 0 if B._selftest() else 1
    cost = float(args.cost_bp) / 10000.0
    CL.RT_COST = cost
    tp_list = [float(x) for x in str(args.tp_r).split(",") if str(x).strip()]
    if not tp_list:
        tp_list = [3.0]
    print(f"=== sig15b 回测：{args.coins} 币，成本 {args.cost_bp}bp 往返，"
          f"SL {SL_MULT}ATR clamp[{SL_LO},{SL_HI}]，TP {tp_list}，持有 96 根 ===", flush=True)
    data, names, classes = load_coins(args.coins)
    if not data:
        print("没有可用数据")
        return 1
    ndays = (max(int(r["days"][-1]) for r in data) - min(int(r["days"][0]) for r in data))
    print(f"数据就绪：{len(data)} 币，跨度约 {ndays} 天，加载耗时 {time.time()-t0:.0f}s", flush=True)

    keep = None
    if args.only:
        keys = [k.strip() for k in args.only.split(",") if k.strip()]
        keep = [c for c in CONFIGS if any(k in c[0] for k in keys)]
        if not keep:
            print(f"--only 没匹配到配置：{keys}")
            return 1
    todo = keep or CONFIGS
    if args.skip_baseline:
        todo = [c for c in todo if c[1] != "__baseline__"]

    if args.counts:
        print("\n=== 信号 bar 计数（不模拟，用来先定 need 档）===", flush=True)
        for name, kind, over in todo:
            tot, per = count_signals(data, _side_fn(kind, over))
            print(f"  {name:26} 信号 {tot:7d}  " +
                  " ".join(f"{k[:4]}:{v}" for k, v in list(per.items())[:6]), flush=True)
        return 0

    multi_tp = len(tp_list) > 1
    rows_out, done = [], []
    for tp_r in tp_list:
        for name, kind, over in todo:
            label = f"{name} TP{tp_r:g}R" if multi_tp else name
            t1 = time.time()
            try:
                rows = play(data, _side_fn(kind, over), tp_r)
                row = summarize(label, rows, len(data), args.cost_bp, tp_r)
            except Exception as e:                   # 单个配置出错不影响其他配置
                print(f"  !! {label} 失败：{type(e).__name__}: {e}", flush=True)
                continue
            if row is None:
                print(f"  -- {label}: 笔数不足(<10)，跳过", flush=True)
                continue
            rows_out.append(row)
            done.append(label)
            print(f"  {label:32} n={row['n']:6d} R={row['R']:+.4f} win={row['win']:.3f} "
                  f"t={row['t_daysum']:+.2f} dd={row['dd_add']:+.1%} "
                  f"SL={row['sl_share']:.1%} hold={row['bars_avg']:.0f}根 "
                  f"日{row['distinct_days']} ({time.time()-t1:.0f}s)", flush=True)
            pd.DataFrame(rows_out).to_csv("out/sig15b_results.csv", index=False)   # 增量落盘

    if not rows_out:
        print("没有成功的配置")
        return 1
    df = pd.DataFrame(rows_out)
    df.to_csv("out/sig15b_results.csv", index=False)
    meta = {"cost_bp": args.cost_bp, "coins": [r["sym"] for r in data],
            "n_bars": int(sum(r["n"] for r in data)), "days": int(ndays),
            "risk_pct": RISK_PCT, "sl": f"{SL_MULT}ATR clamp[{SL_LO},{SL_HI}]",
            "tp_r": tp_list, "hold_bars": 96, "strategies": names,
            "classes": classes, "configs": done,
            "v2_params": {k: v for k, v in B.P.items()}}
    with open("out/sig15b_meta.json", "w") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)

    cols = ["config", "n", "R", "win", "t_trade", "t_daysum", "t_daymean",
            "h1", "h2", "dd_add", "dd", "sl_share", "bars_avg",
            "f1_R", "f2_R", "f3_R", "f4_R"]
    show = df.sort_values(["tp_r", "R"], ascending=[True, False])
    print("\n=== 结果（按 TP 分组、组内按每笔期望 R 排序）===")
    print(show[[c for c in cols if c in show.columns]].to_string(
        index=False, float_format=lambda x: f"{x:+.4f}"))
    print("\n=== 按日汇总 t + 四折（判断「每天/每半年是否同号」）===")
    print(show[["config", "n", "t_daysum", "t_daymean", "f1_t", "f2_t", "f3_t", "f4_t",
                "distinct_days"]].to_string(index=False, float_format=lambda x: f"{x:+.3f}"))

    # 相对同 TP 的现役基线差值（正 = 更好）
    base_key = "A 现役 sync15 5/6 +1H4H双向"
    for tp_r in tp_list:
        sub = df[df["tp_r"] == tp_r]
        bmask = sub["config"].str.startswith(base_key)
        if not bmask.any():
            continue
        b = sub[bmask].iloc[0]
        d = sub.copy()
        for c in ("R", "t_daysum", "n", "win", "dd", "dd_add"):
            d[f"d_{c}"] = d[c] - b[c]
        d = d.sort_values("d_R", ascending=False)
        print(f"\n=== TP{tp_r:g}R 相对现役基线（R={b['R']:+.4f}, t={b['t_daysum']:+.2f}, "
              f"n={int(b['n'])}, dd_add={b['dd_add']:+.1%}）===")
        print(d[["config", "d_R", "d_t_daysum", "d_n", "d_win", "d_dd_add"]].to_string(
            index=False, float_format=lambda x: f"{x:+.4f}"))

    if args.per_strategy:
        print("\n=== 单策略期望（每策略每币最多 %d 个信号，抽样，仅供排序参考）===" % args.ps_max,
              flush=True)
        per = per_strategy(data, names, classes, args.ps_max, tp_list[-1])
        if per is not None and len(per):
            per.to_csv("out/sig15b_per_strategy.csv", index=False)
            print(per.to_string(index=False, float_format=lambda x: f"{x:+.4f}"))
    print(f"\n{time.time()-t0:.0f}s 完成 → out/sig15b_results.csv")
    return 0


def per_strategy(data, names, classes, cap, tp_r):
    """单策略边际：每个策略单独当信号源（仍走同一套闸门），抽样控制耗时。"""
    base_cfg = {**B.P, **BASE_V2, "regime_mode": "off", "need": 1}
    outs = []
    rule = {"tp_r": float(tp_r)}
    for k, nm in enumerate(names):
        rows = []
        for rec in data:
            side = np.where(rec["V"][k] != 0, rec["V"][k].astype(float), 0.0)
            side = np.where(B._gate_ok(rec["f"], side, base_cfg), side, 0.0)
            n = rec["n"]
            idx = np.flatnonzero(side[START:n - 2]) + START
            if len(idx) > cap:
                idx = idx[np.linspace(0, len(idx) - 1, cap).astype(int)]
            for i in idx:
                out = CL.one(rec["f"], int(i), int(side[i]), rule)
                if out is None:
                    continue
                rows.append((out[0], int(rec["days"][i]), out[3]))
        if len(rows) < 30:
            outs.append({"strategy": nm, "cls": classes[k], "n": len(rows),
                         "R": np.nan, "win": np.nan, "t_daysum": np.nan,
                         "sl_share": np.nan})
            continue
        Rs = np.array([r[0] for r in rows])
        ds = np.array([r[1] for r in rows])
        hs = np.array([r[2] for r in rows])
        st = stats(Rs, ds)
        outs.append({"strategy": nm, "cls": classes[k], "n": st["n"], "R": st["R"],
                     "win": st["win"], "t_daysum": st["t_daysum"],
                     "sl_share": float((hs == -1).mean())})
        print(f"  {nm:14} n={st['n']:5d} R={st['R']:+.4f} t={st['t_daysum']:+.2f}", flush=True)
    return pd.DataFrame(outs).sort_values("R", ascending=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description="sig15b 回测")
    ap.add_argument("--coins", type=int, default=12, help="用几个币（6 先验证 / 12 全量）")
    ap.add_argument("--cost-bp", type=float, default=4.5, help="往返成本，bp（默认 4.5）")
    ap.add_argument("--tp-r", type=str, default="3,2", help="止盈 R 倍数，可逗号分隔多组（默认 3,2）")
    ap.add_argument("--only", type=str, default="", help="只跑名字含这些子串的配置，逗号分隔")
    ap.add_argument("--skip-baseline", action="store_true", help="不跑现役基线")
    ap.add_argument("--counts", action="store_true", help="只数信号 bar（秒级，用来先定 need）")
    ap.add_argument("--per-strategy", action="store_true", help="额外输出单策略期望")
    ap.add_argument("--ps-max", type=int, default=1200, help="单策略每币抽样上限")
    ap.add_argument("--selftest", action="store_true", help="只跑 sig15b 自测")
    args = ap.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
