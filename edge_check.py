#!/usr/bin/env python3
"""edge_check.py — 实盘开仓信号的历史期望值检验（扣手续费后到底正不正）。

回答一个问题：「trader.py 现在这套开仓逻辑，如果原样跑在本地历史数据上，
每笔扣掉 taker 手续费 + 滑点之后，平均是赚还是亏？」

判定逻辑**逐行照抄** trader.py，不另发明一套：
  * CFG 里只取判定用到的键（min_hits / rev_entry / rev_thr / max_atr_pct / atr_n）
  * conditions()      原样复制（176-218 行）：6 个 4H/相对强度条件 + 15m 反转分，
                      凑够 min_hits 且必须含「4H趋势/动量/结构」或「反转」
  * signal_of()       原样复制（164-170 行）
  * run_once() 的大盘过滤（普涨禁空 / 普跌禁多，974-986、1012-1017 行）也照抄，
    只是把「全市场 30 个币」换成「本脚本加载到的这几个币」（样本范围差异见输出）
  * 4H ATR 超过 max_atr_pct 不开（1031-1035 行）也照抄

数据与特征：
  * 1h K 线重采样成 4H → 算 trend/momentum/structure/volume/ret30/atr/adx/strend/smomo
  * 15m K 线 → 算 triggers（smomo / EMA20 金叉死叉 / 20 根新高新低）和反转分 rev
  * 4H 特征只在**该 4H 收完之后**才可用（merge_asof 按收线时间对齐，不偷看未来）
  * 公式与 factors.py 逐位一致（启动时随机抽样自检，并对照 conditions() 标量版）

一笔交易怎么算：
  * 信号 bar 收盘出信号 → 入场价 = **下一根 15m bar 的开盘价**
  * 三重障碍：价格距离 sl_pct = sl_roi/lev、tp_pct = tp_roi/lev，
    基准 lev=40 / sl_roi=0.7 / tp_roi=0.6 → 止损 1.75%、止盈 1.50%
    同一根 bar 里止损和止盈都被碰到时按**先止损**算（保守）
  * 最长持有 max_hold 根 15m（默认 96 = 24h），到点没碰到就按收盘价平（超时）
  * 另算不看障碍的原始前瞻收益 +1h/+4h/+12h/+24h
  * 逐 bar 信号几乎每根都有、高度重叠，所以另给一张「实盘约束序列」
    （同币不重叠 + 平仓后 120 分钟冷却）的统计，累计值只在那一张上才有意义

成本（按名义，来回 0.14%）：
  * taker 0.05% 单边 + 滑点 0.02% 单边 → 一开一平 = 2 × 0.07% = 0.14%
  * 换成保证金口径再乘杠杆：0.14% × 40 = 5.6% 保证金/笔（不管赚亏都要付）
  * 不含资金费（funding），不含止损滑点恶化

用法：
  python3 edge_check.py                         # 6 个币，基准 + 敏感性
  python3 edge_check.py --syms BTCUSDT ETHUSDT  # 只跑指定币
  python3 edge_check.py --tp-roi 1.2            # 改止盈（%保证金）
  python3 edge_check.py --lev 30 --max-hold 48  # 改杠杆 / 最长持有（根 15m）
  python3 edge_check.py --start 2026-07-01 --end 2026-11-01
  python3 edge_check.py --ema-window 220          # 完全复现实盘「只喂 220 根」的口径
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

SYMS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "XRPUSDT", "BNBUSDT"]
DATA1H = "data"
DATA15 = "data15"

# ---------------------------------------------------------------------------
# 实盘配置：逐字照抄 trader.py 的 CFG 中参与「开不开仓」判定的键
# （trader.py 37-94 行；仓位/杠杆/冷却/名额等执行层参数不参与本检验）
# ---------------------------------------------------------------------------
CFG = {
    "min_hits": 3,          # 多信号组合：至少几个条件同时成立
    "rev_entry": True,      # 允许逆势反转单
    "rev_thr": 0.65,        # 反转信号门槛
    "max_atr_pct": 0.08,    # 4H ATR 超过 8% 不开
    "atr_n": 14,
    "require_1h_confirm": True,
}

# 成本：单边 taker + 滑点（默认值，可用 --fee / --slip 改）
FEE = 0.0005
SLIP = 0.0002


# ============================ 一、数据加载（健壮） ============================
def _num(df, cols):
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def load_1h(sym, data_dir=DATA1H):
    """读 1h K 线。缺文件 / 缺列 / 行数不够都返回 (None, 原因)，不抛异常。"""
    pats = sorted(glob.glob(os.path.join(data_dir, f"{sym}_1h_*.csv.gz")))
    if not pats:
        return None, f"缺文件 {data_dir}/{sym}_1h_*.csv.gz"
    path = pats[-1]
    try:
        df = pd.read_csv(path)
    except Exception as e:  # 损坏 / 编码问题
        return None, f"{os.path.basename(path)} 读失败: {type(e).__name__}: {e}"
    need = ["time", "open", "high", "low", "close", "volume"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        return None, (f"{os.path.basename(path)} 缺列 {miss}"
                      f"（实有 {list(df.columns)[:10]}，共 {df.shape[1]} 列）")
    df = df.copy()
    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    df = _num(df, ["open", "high", "low", "close", "volume"])
    df = df.dropna(subset=["time", "open", "high", "low", "close"])
    df = df[df["close"] > 0]
    if len(df) < 300:
        return None, f"{os.path.basename(path)} 只有 {len(df)} 根，样本太少"
    df = df.drop_duplicates(subset="time").sort_values("time").set_index("time")
    return df[["open", "high", "low", "close", "volume"]], ""


def load_15m(sym, data_dir=DATA15):
    """读 15m K 线（无表头 12 列，列名同 tune15.py 的 load()）。"""
    path = os.path.join(data_dir, f"{sym}_15m.csv")
    if not os.path.exists(path):
        return None, f"缺文件 {path}"
    try:
        df = pd.read_csv(path, header=None)
    except Exception as e:
        return None, f"{os.path.basename(path)} 读失败: {type(e).__name__}: {e}"
    if df.shape[1] < 6:
        return None, (f"{os.path.basename(path)} 只有 {df.shape[1]} 列，"
                      f"至少要 6 列（ts,o,h,l,c,v）")
    df = df.iloc[:, :12]
    names = ["ts", "o", "h", "l", "c", "v", "ct", "qv", "n", "tb", "tq", "ig"]
    df.columns = names[:df.shape[1]]
    df = df.copy()
    df["ts"] = pd.to_numeric(df["ts"], errors="coerce")
    df = _num(df, ["o", "h", "l", "c", "v"])
    df["t"] = pd.to_datetime(df["ts"], unit="ms", utc=True, errors="coerce")
    df = df.dropna(subset=["t", "o", "h", "l", "c", "v"])
    df = df[(df["c"] > 0) & (df["h"] >= df["l"])]
    if len(df) < 300:
        return None, f"{os.path.basename(path)} 只有 {len(df)} 根，样本太少"
    df = df.drop_duplicates(subset="t").sort_values("t").set_index("t")
    out = df[["o", "h", "l", "c", "v"]].rename(
        columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
    return out, ""


# ============================ 二、特征（照抄 factors.py） ============================
def _tr(dfm):
    h, l, c = dfm["high"], dfm["low"], dfm["close"]
    return pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()],
                     axis=1).max(axis=1)


def _rsi(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).rolling(n).mean()
    dn = (-d.clip(upper=0)).rolling(n).mean()
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def _adx(dfm, n=14):
    h, l, c = dfm["high"], dfm["low"], dfm["close"]
    up, dn = h.diff(), -l.diff()
    plus = np.where((up > dn) & (up > 0), up, 0.0)
    minus = np.where((dn > up) & (dn > 0), dn, 0.0)
    atr = _tr(dfm).rolling(n).mean()
    pdi = 100 * pd.Series(plus, index=dfm.index).rolling(n).mean() / atr
    mdi = 100 * pd.Series(minus, index=dfm.index).rolling(n).mean() / atr
    dx = (abs(pdi - mdi) / (pdi + mdi).replace(0, np.nan)) * 100
    return dx.rolling(n).mean().fillna(0)


def _ema_windowed(c, span, window):
    """只保留最近 window 根的 EMA —— 复现实盘 scan() 只喂 220 根 K 线的算法。

    实盘 factors.compute(df4) 的输入只有 220 根，EMA200 的初始种子会留下
    约 (1-2/201)^220 ≈ 11% 的权重，在 4H 上会造成 trend 约 3e-3 的系统偏差。
    这里用卷积实现截断加权（等价于逐段 ewm），window<=0 时行为与 ewm 全历史一致。
    """
    if not window or window <= 0:
        return c.ewm(span=span, adjust=False).mean()
    a = 2.0 / (span + 1.0)
    w = int(window)
    kern = np.empty(w, dtype=float)
    kern[:w - 1] = a * (1.0 - a) ** np.arange(w - 1)
    kern[w - 1] = (1.0 - a) ** (w - 1)
    vals = c.to_numpy(dtype=float)
    out = np.convolve(vals, kern, mode="full")[:len(vals)]
    return pd.Series(out, index=c.index)


def f4_series(df4, atr_n=14, ema_window=0):
    """factors.compute() + factors.short_term() 的向量化版本（逐根 4H 一行）。

    只有「最后一根」和「每根」的区别；公式逐项对应 factors.py 43-76、126-133 行。
    """
    c, h, l, v = df4["close"], df4["high"], df4["low"], df4["volume"]
    ema_f = _ema_windowed(c, 48, ema_window)
    ema_s = _ema_windowed(c, 144, ema_window)
    ema_l = _ema_windowed(c, 200, ema_window)
    trend = ema_f / ema_s - 1.0 + (c / ema_l - 1.0) * 0.5

    roc24 = c / c.shift(24) - 1.0
    r = _rsi(c, 14)
    momentum = roc24 + (r - 50) / 1000.0

    n = 55
    hh = h.rolling(n).max().shift(1)
    ll = l.rolling(n).min().shift(1)
    structure = np.clip((c - ll) / (hh - ll), 0, 1) * 2 - 1
    structure = structure.where(hh > ll, 0.0)
    adx = _adx(df4, 14)
    structure = structure * np.minimum(1.0, adx / 25.0)

    v20 = v.rolling(20).mean()
    v60 = v.rolling(60).mean()
    volume = np.log((v20 + 1e-9) / (v60 + 1e-9))
    volume = volume.where(v60 > 0, 0.0)

    atr = _tr(df4).rolling(atr_n).mean()
    ret30 = c / c.shift(30) - 1.0

    # short_term(df4)：1 小时级别均线 + 12 根动量
    strend = _ema_windowed(c, 12, ema_window) / _ema_windowed(c, 48, ema_window) - 1.0
    smomo = c / c.shift(12) - 1.0

    # run_once() 用 ret24 = 4H 收盘 / 6 根前收盘 判断大盘
    ret24 = c / c.shift(6) - 1.0

    return pd.DataFrame({
        "close4": c, "atr4": atr, "ret24": ret24, "adx": adx,
        "trend": trend, "momentum": momentum, "structure": structure,
        "volume": volume, "ret30": ret30, "strend": strend, "smomo": smomo,
    }, index=df4.index)


def rev_series(df15, atr_n=14):
    """factors.reversal() 的向量化版本（factors.py 79-118 行）。"""
    c, h, l = df15["close"], df15["high"], df15["low"]
    price = c
    r = _rsi(c, 14)
    atr = _tr(df15).rolling(atr_n).mean()

    ema = c.ewm(span=48, adjust=False).mean()
    stretch = (price - ema) / atr
    ext = np.clip(-(r - 50) / 22.0, -1, 1)
    st = np.clip(-stretch / 2.5, -1, 1)

    lo12 = l.rolling(12).min()
    hi12 = h.rolling(12).max()
    rmin = r.rolling(12).min().shift(1)
    rmax = r.rolling(12).max().shift(1)
    div = np.where((c <= lo12 + 1e-12) & (r >= rmin), 0.5,
                   np.where((c >= hi12 - 1e-12) & (r <= rmax), -0.5, 0.0))

    score = 0.55 * ext + 0.30 * st + 0.15 * pd.Series(div, index=c.index)
    score = score.where(~((atr / price) < 0.004), score * 0.5)   # 低波动打折
    score = score.where((atr > 0) & (price > 0), 0.0)
    return score.clip(-1, 1).fillna(0.0)


def trig_series(df15):
    """scan() 里的 15m 入场触发（trader.py 301-311 行），向量化。"""
    c = df15["close"]
    ema20 = c.ewm(span=20, adjust=False).mean()
    up_cross = (c > ema20) & (c.shift(1) <= ema20.shift(1))
    dn_cross = (c < ema20) & (c.shift(1) >= ema20.shift(1))
    hi20 = df15["high"].rolling(20).max().shift(1)   # iloc[-21:-1].max()
    lo20 = df15["low"].rolling(20).min().shift(1)
    smomo = c / c.shift(12) - 1.0                    # short_term(df15)["smomo"]
    return (smomo > 0) | up_cross | (c > hi20), (smomo < 0) | dn_cross | (c < lo20)


# ============================ 三、开仓判定（照抄 trader.py） ============================
def signal_of(score, cfg):
    """逐字复制 trader.py 164-170 行（mode=multi 的 min_score=0.5）。"""
    thr = cfg.get("min_score", {"multi": 0.5})["multi"]
    if score > thr:
        return 1
    if score < -thr:
        return -1
    return 0


def conditions(row, cfg):
    """逐字复制 trader.py 176-218 行（单行标量版，用于自检对照）。"""
    rev = float(row.get("rev", 0.0))
    feats = {
        "4H趋势": float(row.get("trend", 0.0)),
        "4H动量": float(row.get("momentum", 0.0)),
        "4H结构": float(row.get("structure", 0.0)),
        "4H量能": float(row.get("volume", 0.0)),
        "相对强度": float(row.get("rs_raw", 0.0)),
        "4H确认": float(row.get("smomo", 0.0)) + float(row.get("strend", 0.0)) * 0.5,
    }
    best = None
    for sig in (1, -1):
        hits = [k for k, v in feats.items() if v * sig > 0]
        rev_ok = cfg["rev_entry"] and rev * sig >= cfg["rev_thr"]
        n = len(hits) + (1 if rev_ok else 0)
        trend_ok = ("4H趋势" in hits) or ("4H动量" in hits) or ("4H结构" in hits)
        if n < cfg["min_hits"] or not (trend_ok or rev_ok):
            continue
        kind = "rev" if (rev_ok and not trend_ok) else "trend"
        score = n + (0.5 if trend_ok else 0) + (0.3 if rev_ok and not trend_ok else 0)
        if best is None or score > best[0]:
            best = (score, sig, kind, hits, rev_ok)
    if best is None:
        return 0, "", [], ""
    _sc, sig, kind, hits, rev_ok = best
    parts = list(hits) + (["反转"] if rev_ok else [])
    return sig, kind, parts, ""


def live_row(r):
    """把面板里带 _4 后缀的列映射回 trader.py row 的字段名（conditions() 用）。"""
    return {"trend": r["trend4"], "momentum": r["momentum4"],
            "structure": r["structure4"], "volume": r["volume4"],
            "rs_raw": r["rs_raw"], "smomo": r["smomo4"],
            "strend": r["strend4"], "rev": r["rev"]}


def conditions_vec(frame, cfg):
    """conditions() 的向量化版本（同样逻辑，逐根 bar 一行）。

    返回 (sig, kind, hits)：sig ∈ {0,1,-1}；hits = 成立条件数（含反转，等于
    trader.py 里 len(parts)）；kind = 'trend' / 'rev'。
    """
    feats = {
        "trend": frame["trend4"], "momentum": frame["momentum4"],
        "structure": frame["structure4"], "volume": frame["volume4"],
        "rs": frame["rs_raw"],
        "confirm": frame["smomo4"] + frame["strend4"] * 0.5,
    }
    rev = frame["rev"]
    nrow = len(frame)
    sig = np.zeros(nrow, dtype=np.int8)
    kind = np.array([""] * nrow, dtype=object)
    hits = np.zeros(nrow, dtype=np.int16)
    best_score = np.full(nrow, -np.inf)

    for s in (1, -1):
        neg = (s < 0)
        cnt = np.zeros(nrow, dtype=np.int16)
        per = {}
        for k, v in feats.items():
            ok = (v < 0) if neg else (v > 0)
            per[k] = ok.to_numpy()
            cnt += ok.to_numpy().astype(np.int16)
        trend_ok = per["trend"] | per["momentum"] | per["structure"]
        if cfg["rev_entry"]:
            rev_ok = (rev <= -cfg["rev_thr"]) if neg else (rev >= cfg["rev_thr"])
            rev_ok = rev_ok.fillna(False).to_numpy()
        else:
            rev_ok = np.zeros(nrow, dtype=bool)
        n = cnt + rev_ok.astype(np.int16)
        valid = (n >= cfg["min_hits"]) & (trend_ok | rev_ok)
        score = n + 0.5 * trend_ok + 0.3 * (rev_ok & ~trend_ok)
        take = valid & (score > best_score)
        if take.any():
            sig[take] = s
            kind[take] = np.where(rev_ok[take] & ~trend_ok[take], "rev", "trend")
            hits[take] = n[take]
            best_score[take] = score[take]
    return sig, kind, hits


def tradeable_sequence(trades, cooldown_bars=8):
    """把「逐 bar 信号」压成实盘能真正执行的交易序列（同币不重叠 + 冷却）。

    run_once() 的约束：同一个币已持仓就不再开（`if row["instId"] in pos: continue`），
    平仓后 reentry_cool_min=120 分钟（=8 根 15m）冷却。max_pos=8 > 币数 6，不构成约束。
    逐 bar 信号高度重叠，简单相加不能当资金曲线；压成序列后累计净利才有意义。
    """
    keep = []
    for _s, sub in trades.groupby("sym", sort=False):
        sub = sub.sort_values("i")
        free = -1                                  # 允许入场的下一个信号 bar 序号
        for t in sub.itertuples():
            if t.i < free:
                continue
            keep.append(t.Index)
            free = int(t.i) + int(t.bars) + 1 + cooldown_bars
    out = trades.loc[keep].sort_values("bar_t").reset_index(drop=True)
    return out


# ============================ 四、三重障碍 ============================
def triple_barrier(op, hi, lo, cl, i, sig, sl_pct, tp_pct, max_hold):
    """从第 i+1 根开盘入场，往前走最多 max_hold 根，返回 (出场类型, 毛收益%, 持仓根数)。

    毛收益是方向化价格收益（%），止损/止盈直接取障碍距离。
    同一根 bar 内止损与止盈都触发 → 按止损算（保守，实盘跳空/插针常见）。
    """
    j0 = i + 1
    j1 = min(j0 + max_hold, len(cl))
    e = op[j0]
    if e <= 0 or j1 <= j0:
        return "na", 0.0, 0
    if sig > 0:
        sl_px = e * (1.0 - sl_pct)
        tp_px = e * (1.0 + tp_pct)
        h_sl = lo[j0:j1] <= sl_px
        h_tp = hi[j0:j1] >= tp_px
    else:
        sl_px = e * (1.0 + sl_pct)
        tp_px = e * (1.0 - tp_pct)
        h_sl = hi[j0:j1] >= sl_px
        h_tp = lo[j0:j1] <= tp_px

    i_sl = int(np.argmax(h_sl)) if h_sl.any() else 10 ** 9
    i_tp = int(np.argmax(h_tp)) if h_tp.any() else 10 ** 9
    if i_sl <= i_tp and i_sl < 10 ** 9:
        return "sl", -sl_pct * 100.0, i_sl + 1
    if i_tp < 10 ** 9:
        return "tp", tp_pct * 100.0, i_tp + 1
    # 超时：按最后一根收盘价平
    k = j1 - 1
    ret = (cl[k] / e - 1.0) * 100.0 * sig
    return "to", float(ret), j1 - j0


# ============================ 五、主流程 ============================
def pct(x, nd=1, sign=True):
    if x is None or not np.isfinite(x):
        return "—"
    return (f"{x:+.{nd}f}%" if sign else f"{x:.{nd}f}%")


def summarize(df, label, min_n, lev, cost_pct):
    """一行统计：笔数 / 胜率 / 止损率 / 超时率 / 平均毛利 / 平均净利 / 累计。"""
    n = len(df)
    if n == 0:
        return f"{label:<18}{0:>7d}   （无样本）"
    tp = float((df.exit == "tp").mean() * 100)
    sl = float((df.exit == "sl").mean() * 100)
    to = float((df.exit == "to").mean() * 100)
    gross = float(df.gross_pct.mean()) * lev          # 价格% → 保证金%
    net = float(df.net_pct.mean())
    cum = float(df.net_pct.sum())
    hold = float(df.bars.mean()) * 15 / 60
    flag = " *" if n < min_n else ""
    return (f"{label:<18}{n:>7d} {tp:>6.1f}% {sl:>6.1f}% {to:>6.1f}% "
            f"{pct(gross, 2):>9} {pct(net, 2):>9} {cum:>9.0f}% {hold:>6.1f}h{flag}")


def header(title, lev=None):
    print(f"\n{title}")
    print(f"{'分组':<18}{'笔数':>7} {'胜率':>6} {'止损':>6} {'超时':>6} "
          f"{'平均毛利':>9} {'平均净利':>9} {'累计净利':>9} {'平均持有':>7}")
    if lev:
        print(f"  （毛利 / 净利 / 累计都是保证金口径：价格收益 × {lev:g}；累计 = 各笔简单相加）")


def group_table(trades, min_n, lev, cost_pct):
    header("按 kind / hits 分组（净利已扣 0.14%/边·来回，按杠杆换成保证金口径）", lev)
    print(summarize(trades, "全部", min_n, lev, cost_pct))
    for k, name in (("trend", "顺势 trend"), ("rev", "反转 rev")):
        print(summarize(trades[trades.kind == k], f"  {name}", min_n, lev, cost_pct))
    for h in sorted(trades.hits.unique()):
        print(summarize(trades[trades.hits == h], f"  hits={int(h)}", min_n, lev, cost_pct))


def cross_table(trades, min_n, lev, cost_pct):
    header("kind × hits 交叉（基准情景）", lev)
    for k, name in (("trend", "顺势"), ("rev", "反转")):
        sub = trades[trades.kind == k]
        if len(sub) == 0:
            continue
        for h in sorted(sub.hits.unique()):
            print(summarize(sub[sub.hits == h], f"  {name} hits={int(h)}",
                            min_n, lev, cost_pct))


def main():
    ap = argparse.ArgumentParser(
        description="检验实盘开仓信号扣手续费后是否正期望",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--syms", nargs="+", default=SYMS, help="币种列表")
    ap.add_argument("--lev", type=float, default=40, help="杠杆（用于把价格收益换成保证金收益）")
    ap.add_argument("--sl-roi", type=float, default=0.7, help="止损=保证金的比例（0.7=70%%）")
    ap.add_argument("--tp-roi", type=float, default=0.6, help="止盈=保证金的比例（0.6=60%%）")
    ap.add_argument("--tp-roi-sens", type=float, default=1.2, help="敏感性测试的止盈（保证金比例）")
    ap.add_argument("--max-hold", type=int, default=96, help="最长持有（根 15m，96=24h）")
    ap.add_argument("--fee", type=float, default=FEE, help="单边 taker 手续费")
    ap.add_argument("--slip", type=float, default=SLIP, help="单边滑点")
    ap.add_argument("--start", default=None, help="回测开始（UTC 日期，默认各币 15m 数据交集起点）")
    ap.add_argument("--end", default=None, help="回测结束（UTC 日期，默认交集终点）")
    ap.add_argument("--warmup", type=int, default=200, help="每个币 15m 序列跳过的预热根数")
    ap.add_argument("--ema-window", type=int, default=0,
                    help=">0 时只保留最近 N 根 4H 做 EMA（复现实盘 220 根口径；0=全历史）")
    ap.add_argument("--min-n", type=int, default=100, help="样本数低于此值时打星号标注")
    args = ap.parse_args()

    cost_rt = 2.0 * (args.fee + args.slip)          # 来回（按名义）
    lev = args.lev
    sl_pct = args.sl_roi / lev
    tp_pct = args.tp_roi / lev
    tp_pct_sens = args.tp_roi_sens / lev
    cost_pct = cost_rt * lev * 100.0                # 换成保证金口径（%）

    print("=" * 96)
    print("edge_check.py — 实盘开仓信号的历史期望值（扣手续费后可交易性检验）")
    print("=" * 96)

    # ---- 1) 加载数据 ----
    d1, d15, reasons = {}, {}, []
    for s in args.syms:
        df1, why1 = load_1h(s)
        if df1 is None:
            reasons.append((s, why1))
            continue
        df15, why15 = load_15m(s)
        if df15 is None:
            reasons.append((s, why15))
            continue
        d1[s], d15[s] = df1, df15

    print(f"\n[数据] 尝试 {len(args.syms)} 个币：{', '.join(args.syms)}")
    for s, why in reasons:
        print(f"  跳过 {s}：{why}")
    if not d1:
        print("\n没有任何币能同时加载 1h 和 15m 数据，无法检验。")
        return 2
    ok_syms = [s for s in args.syms if s in d1]
    print(f"  成功加载 {len(ok_syms)} 个：{', '.join(ok_syms)}")
    for s in ok_syms:
        a, b = d15[s].index[0], d15[s].index[-1]
        print(f"    {s:9s} 1h {d1[s].index[0]:%Y-%m-%d}~{d1[s].index[-1]:%Y-%m-%d}"
              f" ({len(d1[s]):6d} 根)   15m {a:%Y-%m-%d}~{b:%Y-%m-%d} ({len(d15[s]):6d} 根)")

    # 交集窗口：所有币都有 15m 数据的那段（默认）
    start = pd.Timestamp(args.start, tz="UTC") if args.start else max(d15[s].index[0] for s in ok_syms)
    end = pd.Timestamp(args.end, tz="UTC") if args.end else min(d15[s].index[-1] for s in ok_syms)
    if end <= start:
        print(f"\n回测窗口为空（{start} ~ {end}），检查 --start/--end。")
        return 2

    # ---- 2) 逐币构造面板：15m bar + 已收线的 4H 特征 ----
    panels = {}
    for s in ok_syms:
        # 4H：1h 重采样（bar 覆盖 [t,t+4h)，收线时间 = t+4h）
        o = d1[s].resample("4h", label="left", closed="left")
        df4 = pd.DataFrame({"open": o["open"].first(), "high": o["high"].max(),
                            "low": o["low"].min(), "close": o["close"].last(),
                            "volume": o["volume"].sum()}).dropna()
        f4 = f4_series(df4, CFG["atr_n"], args.ema_window)
        f4["t_close"] = f4.index + pd.Timedelta("4h")

        m15 = d15[s]
        m = m15.copy()
        m["bar_t"] = m.index                       # 15m bar 开盘时间
        m["dec"] = m.index + pd.Timedelta("15min")  # 该 bar 收盘 = 决策时刻
        m["rev"] = rev_series(m15, CFG["atr_n"]).to_numpy()
        tl, ts_ = trig_series(m15)
        m["trig_long"] = tl.to_numpy()
        m["trig_short"] = ts_.to_numpy()

        right = f4[["t_close", "close4", "atr4", "ret30", "ret24", "trend",
                    "momentum", "structure", "volume", "strend", "smomo", "adx"]].copy()
        # 加 _4 后缀，避免和 15m 自己的 volume 等列名撞车
        right = right.rename(columns={"ret30": "ret30_4", "ret24": "ret24_4",
                                      "trend": "trend4", "momentum": "momentum4",
                                      "structure": "structure4", "volume": "volume4",
                                      "strend": "strend4", "smomo": "smomo4",
                                      "adx": "adx4"})
        m = pd.merge_asof(m.sort_values("dec"), right.sort_values("t_close"),
                          left_on="dec", right_on="t_close", direction="backward")
        m = m.dropna(subset=["close4", "atr4"]).set_index("bar_t").sort_index()
        panels[s] = m

    # BTC 的 4H ret30 作为相对强度基准；缺 BTC 时退化成绝对 ret30（会打印警告）
    btc_ret = None
    if "BTCUSDT" in panels:
        btc_ret = panels["BTCUSDT"].set_index("dec")["ret30_4"]
    for s in ok_syms:
        m = panels[s]
        if btc_ret is not None:
            b = btc_ret.reindex(m["dec"].to_numpy(), method="ffill")
            m["btc_ret30"] = np.asarray(b)
            m["rs_raw"] = m["ret30_4"] - m["btc_ret30"]
        else:
            m["rs_raw"] = m["ret30_4"]
        panels[s] = m
    if btc_ret is None:
        print("\n[警告] 没有 BTCUSDT，相对强度退化为 4H ret30 本身（与实盘条件有差异）")

    # ---- 3) 大盘状态（run_once 1.5 节）：全市场 24h 平均涨幅 + 上涨占比 ----
    ret24 = pd.DataFrame({s: panels[s].set_index("dec")["ret24_4"] for s in ok_syms})
    avg24 = ret24.mean(axis=1)
    up_ratio = (ret24 > 0).sum(axis=1) / ret24.notna().sum(axis=1).replace(0, np.nan)
    regime = pd.Series("中性", index=avg24.index)
    regime[(avg24 >= 0.025) & (up_ratio >= 0.65)] = "普涨"
    regime[(avg24 <= -0.025) & (up_ratio <= 0.35)] = "普跌"
    regime = regime.reindex(np.sort(np.unique(np.concatenate(
        [panels[s]["dec"].to_numpy() for s in ok_syms]))))

    # ---- 4) 逐币生成信号 + 三重障碍 ----
    all_trades, counters = [], {"raw": 0, "nan": 0, "regime": 0,
                                "atr": 0, "tail": 0, "kept": 0}
    per_sym_raw = {}
    for s in ok_syms:
        m = panels[s]
        m = m[m.index >= start]
        m = m[m.index <= end]
        m = m.iloc[args.warmup:]
        if len(m) < args.max_hold + 10:
            print(f"  跳过 {s}：窗口内只有 {len(m)} 根 15m")
            continue
        m = m.copy()
        sig, kind, hits = conditions_vec(m, CFG)
        m["sig"], m["kind"], m["hits"] = sig, kind, hits
        # 大盘状态
        m["regime"] = regime.reindex(m["dec"].to_numpy(), method="ffill").to_numpy()
        m["regime"] = m["regime"].fillna("中性")
        m["atr_pct"] = m["atr4"] / m["close4"]

        op = m["open"].to_numpy(float)
        hi = m["high"].to_numpy(float)
        lo = m["low"].to_numpy(float)
        cl = m["close"].to_numpy(float)
        sg = m["sig"].to_numpy()
        raw_idx = np.where(sg != 0)[0]
        per_sym_raw[s] = int(len(raw_idx))
        counters["raw"] += int(len(raw_idx))

        trips = []
        for i in raw_idx:
            if i + 1 >= len(cl) or i + 1 + args.max_hold > len(cl):
                counters["tail"] += 1
                continue
            row = m.iloc[i]
            if not np.isfinite(row["atr4"]) or row["close4"] <= 0:
                counters["nan"] += 1
                continue
            if row["regime"] == "普涨" and sg[i] < 0:
                counters["regime"] += 1
                continue
            if row["regime"] == "普跌" and sg[i] > 0:
                counters["regime"] += 1
                continue
            if row["atr_pct"] > CFG["max_atr_pct"]:
                counters["atr"] += 1
                continue
            s_ = int(sg[i])
            # 基准情景
            ex, gp, bars = triple_barrier(op, hi, lo, cl, i, s_,
                                          sl_pct, tp_pct, args.max_hold)
            # 敏感性（只改止盈距离）
            ex2, gp2, bars2 = triple_barrier(op, hi, lo, cl, i, s_,
                                             sl_pct, tp_pct_sens, args.max_hold)
            # 原始前瞻收益（不看障碍）
            entry = op[i + 1]
            fwd = {}
            for lab, nb in (("1h", 4), ("4h", 16), ("12h", 48), ("24h", 96)):
                k = i + nb
                fwd["fwd_" + lab] = ((cl[k] / entry - 1.0) * 100.0 * s_) if k < len(cl) else np.nan
            trips.append({
                "i": int(i), "sym": s, "bar_t": m.index[i], "sig": s_, "kind": row["kind"],
                "hits": int(row["hits"]), "regime": row["regime"],
                "trig_ok": bool(row["trig_long"] if s_ > 0 else row["trig_short"]),
                "entry": entry, "exit": ex, "gross_pct": gp, "bars": bars,
                "sens_exit": ex2, "sens_gross_pct": gp2, "sens_bars": bars2,
                **fwd,
            })
        if not trips:
            continue
        t = pd.DataFrame(trips)
        t["net_pct"] = t["gross_pct"] * lev - cost_pct          # 保证金口径净利
        t["sens_net_pct"] = t["sens_gross_pct"] * lev - cost_pct
        # 原始前瞻收益也换成保证金口径并扣费
        for lab in ("1h", "4h", "12h", "24h"):
            t["fwd_net_" + lab] = t["fwd_" + lab] * lev - cost_pct
        all_trades.append(t)
        counters["kept"] += len(t)

    if not all_trades:
        print("\n窗口内没有任何开仓信号（或全部被过滤），无法给出结论。")
        return 1
    trades = pd.concat(all_trades, ignore_index=True)
    seq = tradeable_sequence(trades)          # 实盘约束下的不重叠交易序列

    # ---- 5) 自检：公式和判定逻辑是否真的和原函数一致 ----
    print("\n[自检] 向量化实现 vs trader.py / factors.py 原函数")
    try:
        import factors as _F
        rng = np.random.default_rng(0)
        diffs, win_diff, cond_mism, cond_n = [], [], 0, 0
        for s in ok_syms[:2]:
            o = d1[s].resample("4h", label="left", closed="left")
            df4 = pd.DataFrame({"open": o["open"].first(), "high": o["high"].max(),
                                "low": o["low"].min(), "close": o["close"].last(),
                                "volume": o["volume"].sum()}).dropna()
            m15 = d15[s]
            full_f4 = f4_series(df4, CFG["atr_n"])
            for p in rng.choice(np.arange(260, len(df4) - 1), size=8, replace=False):
                sl = df4.iloc[p - 219:p + 1]                     # 实盘 scan() 只取 220 根
                a = _F.compute(sl, CFG["atr_n"])
                b = f4_series(sl, CFG["atr_n"], args.ema_window).iloc[-1]
                full = full_f4.iloc[p]                           # 本脚本用 2023 起全历史
                for k in ("trend", "momentum", "structure", "volume", "ret30"):
                    diffs.append((k, abs(a[k] - b[k])))
                    win_diff.append((k, abs(full[k] - b[k])))
            rs_full = rev_series(m15, CFG["atr_n"])
            for p in rng.choice(np.arange(60, len(m15) - 1), size=8, replace=False):
                sl = m15.iloc[p - 199:p + 1]                     # 实盘只喂 200 根 15m
                a = _F.reversal(sl, CFG["atr_n"])
                b = rev_series(sl, CFG["atr_n"]).iloc[-1]        # 同输入
                diffs.append(("rev", abs(a - b)))
                win_diff.append(("rev", abs(rs_full.iloc[p] - b)))  # 全历史 vs 200 根
            # 判定逻辑：向量化 conditions_vec vs 标量 conditions()
            sg, kd, ht = conditions_vec(panels[s], CFG)
            mrow = panels[s]
            for p in rng.choice(np.arange(len(mrow)), size=200, replace=False):
                lsig, lkind, lparts, _ = conditions(live_row(mrow.iloc[p]), CFG)
                cond_n += 1
                if (lsig != int(sg[p])) or ((lkind or "") != (str(kd[p]) or "")) \
                        or (len(lparts) != int(ht[p])):
                    cond_mism += 1
        d = pd.DataFrame(diffs, columns=["field", "absdiff"]).groupby("field").absdiff.max()
        print("  同输入公式偏差：" + "  ".join(f"{k}={v:.1e}" for k, v in d.items()))
        ok = bool(d.max() < 1e-12)
        print(f"  公式一致性：{'完全一致（逐位相符）' if ok else '有偏差，见上'}")
        print(f"  判定逻辑：对照 {cond_n} 根 bar → "
              f"{'完全一致' if cond_mism == 0 else f'{cond_mism} 处不一致'}")
        w = pd.DataFrame(win_diff, columns=["field", "absdiff"]).groupby("field").absdiff.max()
        print("  窗口差异（实盘 scan() 只喂 220 根 4H；本脚本喂 2023 起全历史），最大绝对差：")
        print("    " + "  ".join(f"{k}={v:.1e}" for k, v in w.items()))
        if not args.ema_window:
            flips = []
            for s in ok_syms[:2]:
                o = d1[s].resample("4h", label="left", closed="left")
                df4 = pd.DataFrame({"open": o["open"].first(), "high": o["high"].max(),
                                    "low": o["low"].min(), "close": o["close"].last(),
                                    "volume": o["volume"].sum()}).dropna()
                t_full = f4_series(df4, CFG["atr_n"])["trend"]
                t_220 = f4_series(df4, CFG["atr_n"], 220)["trend"]
                flips.append(float(((t_full > 0) != (t_220 > 0)).mean() * 100))
            print(f"  口径影响：4H trend 符号翻转率 {np.mean(flips):.1f}%"
                  f"（想完全复现实盘 220 根口径加 --ema-window 220）")
    except Exception as e:
        print(f"  自检跳过（{type(e).__name__}: {e}）")

    # ---- 6) 输出 ----
    span_days = (trades.bar_t.max() - trades.bar_t.min()).total_seconds() / 86400
    print("\n" + "=" * 96)
    print(f"[范围] {len(ok_syms)} 个币 {ok_syms}")
    print(f"       回测窗口 {start:%Y-%m-%d} ~ {end:%Y-%m-%d}（{span_days:.0f} 天，"
          f"按 15m 数据交集）")
    print(f"       原始信号 {counters['raw']} 个 → 过滤后 {counters['kept']} 笔 "
          f"（大盘逆势 -{counters['regime']} / ATR过大 -{counters['atr']} / "
          f"特征缺失 -{counters['nan']} / 末尾数据不足 -{counters['tail']}）")
    print(f"       每币原始信号：" + "  ".join(f"{s}={per_sym_raw.get(s, 0)}" for s in ok_syms))
    print(f"[成本] taker {args.fee:.2%}/边 + 滑点 {args.slip:.2%}/边 → "
          f"来回 {cost_rt:.2%}（名义） = {cost_pct:.2f}% 保证金/笔 @ {lev:g}x")
    print(f"[障碍] 止损 {args.sl_roi:.0%}/{lev:g}x = {sl_pct:.2%} 价格距离，"
          f"止盈 {args.tp_roi:.0%}/{lev:g}x = {tp_pct:.2%}，最长持有 {args.max_hold} 根 15m")
    trig = float(trades.trig_ok.mean() * 100)
    print(f"[触发] 15m 触发与信号方向一致 {trig:.1f}%（scan() 里只做日志，不参与开仓判定）")

    group_table(trades, args.min_n, lev, cost_pct)
    print(f"\n  注：hits = 成立条件数（含「反转」，同 trader.py 的 len(parts)）；"
          f"带 * 表示样本 < {args.min_n}。")
    print(f"  胜率 = 止盈先到；止损 = 止损先到；超时 = 24h 内都没碰到、按收盘价平。")

    cross_table(trades, args.min_n, lev, cost_pct)

    header("实盘约束下的交易序列（同币不重叠 + 平仓后冷却 120 分钟；6 币 < max_pos 8）", lev)
    print(summarize(seq, "全部", args.min_n, lev, cost_pct))
    for k, name in (("trend", "顺势 trend"), ("rev", "反转 rev")):
        print(summarize(seq[seq.kind == k], f"  {name}", args.min_n, lev, cost_pct))
    for h in sorted(seq.hits.unique()):
        print(summarize(seq[seq.hits == h], f"  hits={int(h)}", args.min_n, lev, cost_pct))
    print(f"  说明：这一段的「累计净利」是等保证金口径的简单相加（不做复利），"
          f"接近真实资金曲线；")
    print(f"        上一张表的累计值把重叠信号也加了，只能看「每笔期望」，不能当收益。")

    # 15m 触发是否加分（trigger 只写日志、不参与开仓，这里看它有没有信息量）
    header("15m 触发分组（基准情景）", lev)
    print(summarize(trades[trades.trig_ok], "  触发与信号同向", args.min_n, lev, cost_pct))
    print(summarize(trades[~trades.trig_ok], "  触发反向", args.min_n, lev, cost_pct))

    # 敏感性：只改止盈
    header(f"敏感性：止盈 {args.tp_roi_sens:.0%} 保证金（止损仍 {args.sl_roi:.0%}）", lev)
    t2 = trades.copy()
    t2["gross_pct"], t2["net_pct"] = t2["sens_gross_pct"], t2["sens_net_pct"]
    t2["exit"], t2["bars"] = t2["sens_exit"], t2["sens_bars"]
    print(summarize(t2, "全部", args.min_n, lev, cost_pct))
    for k, name in (("trend", "顺势 trend"), ("rev", "反转 rev")):
        print(summarize(t2[t2.kind == k], f"  {name}", args.min_n, lev, cost_pct))
    for h in sorted(t2.hits.unique()):
        print(summarize(t2[t2.hits == h], f"  hits={int(h)}", args.min_n, lev, cost_pct))

    # 原始前瞻收益
    print(f"\n原始前瞻收益（不看障碍，入场=下一根 15m 开盘；净利已扣 {cost_pct:.2f}% 保证金）")
    print(f"{'地平线':<10}{'样本':>7} {'原始收益':>10} {'净利(保证金)':>13} "
          f"{'胜率':>7}   {'趋势净利':>10} {'反转净利':>10}")
    for lab in ("1h", "4h", "12h", "24h"):
        col = "fwd_" + lab
        d = trades[col].dropna()
        dn = trades["fwd_net_" + lab].dropna()
        tr = trades[trades.kind == "trend"]["fwd_net_" + lab].dropna()
        rv = trades[trades.kind == "rev"]["fwd_net_" + lab].dropna()
        w = float((d * 1 > 0).mean() * 100) if len(d) else np.nan
        print(f"{lab:<10}{len(d):>7d} {np.mean(d):>9.3f}% {np.mean(dn):>12.2f}% "
              f"{w:>6.1f}%   {np.mean(tr) if len(tr) else np.nan:>9.2f}% "
              f"{np.mean(rv) if len(rv) else np.nan:>9.2f}%")

    # 按币
    header("按币（基准情景，逐 bar 事件口径，累计值不能当收益）", lev)
    for s in ok_syms:
        sub = trades[trades.sym == s]
        if len(sub):
            print(summarize(sub, f"  {s}", args.min_n, lev, cost_pct))

    # ---- 7) 结论 ----
    n = len(trades)
    net = float(trades.net_pct.mean())
    gross = float(trades.gross_pct.mean())
    n_trend = int((trades.kind == "trend").sum())
    n_rev = int((trades.kind == "rev").sum())
    ns = len(seq)
    nets = float(seq.net_pct.mean())
    cums = float(seq.net_pct.sum())
    gross_s = float(seq.gross_pct.mean())
    win_s = float((seq.exit == "tp").mean())
    win_sens = float((seq.sens_exit == "tp").mean())
    # 盈亏平衡需要的胜率：p*tp_roi - (1-p)*sl_roi - cost = 0
    be = (args.sl_roi + cost_pct / 100.0) / (args.sl_roi + args.tp_roi)
    be_sens = (args.sl_roi + cost_pct / 100.0) / (args.sl_roi + args.tp_roi_sens)
    print("\n" + "=" * 96)
    print("[结论]")
    print(f"  逐 bar 事件（信号几乎每根都有、高度重叠，只看每笔期望）：{n} 笔"
          f"（顺势 {n_trend} / 反转 {n_rev}）")
    print(f"    毛 {pct(gross, 3)} 价格（{pct(gross * lev, 2)} 保证金，未扣费），"
          f"净 {pct(net, 2)} 保证金/笔")
    print(f"  实盘约束序列（同币不重叠 + 120min 冷却，能真正下单的笔数）：{ns} 笔")
    print(f"    毛 {pct(gross_s, 3)} 价格（{pct(gross_s * lev, 2)} 保证金），"
          f"净 {pct(nets, 2)} 保证金/笔，累计 {cums:+.0f}% 保证金")
    print(f"  盈亏平衡：基准情景（止损 {args.sl_roi:.0%} / 止盈 {args.tp_roi:.0%}）需要胜率 "
          f"{be:.1%}，实际止盈先到率 {win_s:.1%}；")
    print(f"            敏感性情景（止盈 {args.tp_roi_sens:.0%}）需要胜率 {be_sens:.1%}，"
          f"实际止盈先到率 {win_sens:.1%}")
    print(f"  可交易频率：{ns / span_days:.1f} 笔/天（{len(ok_syms)} 个币合计）；"
          f"累计 {cums:+.0f}% 保证金 ≈ {cums / 100:+.0f} 个单笔保证金"
          f"（实盘每单 5% 权益 → 约 {cums * 0.05:+.0f}% 权益，不复利）")
    print(f"  每笔成本 {cost_pct:.2f}% 保证金 = 毛收益 {pct(gross_s * lev, 2)} 的 "
          f"{(cost_pct / (gross_s * lev) if gross_s > 0 else float('nan')):.1f} 倍")
    if ns < args.min_n:
        print(f"  【样本不足】可交易序列只有 {ns} 笔 < {args.min_n}，"
              f"结论只能当方向性参考，需要更多历史 15m 数据。")
    elif n < args.min_n:
        print(f"  【样本不足】只有 {n} 笔 < {args.min_n}，结论只能当方向性参考。")
    verdict = "正期望" if nets > 0 else "负期望"
    print(f"  → 一句话：扣掉 taker 0.05%×2 + 滑点 0.02%×2（来回 {cost_rt:.2%} 名义）之后，")
    print(f"    这套开仓信号在 {len(ok_syms)} 币 {span_days:.0f} 天样本上是**{verdict}**"
          f"（实盘约束序列 {ns} 笔，平均 {nets:+.2f}% 保证金/笔）。")
    print(f"    原因：毛期望只有 {pct(gross_s * lev, 2)} 保证金，"
          f"而一笔来回成本就是 {cost_pct:.2f}%，成本是毛期望的 "
          f"{(cost_pct / (gross_s * lev) if gross_s > 0 else float('nan')):.1f} 倍。")
    print("  未计入/未模拟：资金费、止损跳空与滑点恶化、max_pos=8 名额（6 币用不满）、"
          "打分排序只取前几名的选优（本脚本按「所有成立的信号」统计）。")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
