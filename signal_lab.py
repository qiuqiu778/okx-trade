#!/usr/bin/env python3
"""signal_lab.py — 用 4 年本地 1h/资金费数据，检验候选「事件型」信号到底有没有边际。

问题：上一轮 edge_check.py 已经证明「实盘那套 7 因子 ≥3 条件」在 15m 上是**状态判定**、
扣费后负期望。那换成**事件型**信号（一次触发 = 一笔交易）有没有哪个真有边际？

数据（本地只读，不做任何下载）：
    data/<SYM>USDT_1h_2023-01_2026-11.csv.gz        1h K 线，表头 time,open,high,low,close,volume,...
    data/<SYM>USDT_funding_2023-01_2026-11.csv.gz   资金费，表头 time,rate，每 8 小时一条

口径（全部写死，没有任何可调阈值，见 PARAMS）：
  * 只用**已收盘**的 bar：第 i 根 bar 收盘出信号 → 入场 = 第 i+1 根 bar 的 open
  * 4H 信号（donchian_break / ema_trend）：4H 收线时刻为 T，则落在「收盘时刻 == T」的
    那根 1h bar 上，入场 = 紧随其后的 1h open（就是 T 时刻的价格）——和 1h 信号同一套网格，
    不会因为重采样而白等一根
  * 持有 h 小时 = 出场取第 i+h 根 1h bar 的 close（该 close 的时刻正好是入场时刻 + h）
  * 收益 = 方向 × (出场价/入场价 − 1) × 100，**价格百分比，不带杠杆**
  * 成本同样换成价格百分比：taker 来回 0.14%（0.05%×2 手续费 + 0.02%×2 滑点），
    maker 来回 0.04%（0.02%×2，无滑点）
  * 判定：|均值| > 2×成本 **且** |t| > 2 →「可用」；只满足一项 →「存疑」；都不满足 →「无效」
  * 事件化：状态型条件（RSI 极值 / EMA 偏离 / 资金费）只在**条件首次成立**时触发一次，
    区间内连续成立不重复计数（一次触发就是一笔交易）。括号里另给条件成立的 bar 数，
    用来看这个信号本来有多「状态」。

统计：
  * 每个币先算每笔收益，再把所有币的**每笔收益**堆在一起算均值 / 标准误 / t（不是先按币平均）
  * t = 均值 / (样本标准差 / √n)；胜率 = 收益 > 0 的比例
  * 因为 4 年样本本身大涨（BTC +261%、SOL +627%），每个信号额外给三个「防自欺」的数：
      剔漂移  = 每笔收益 − 方向 × 该币同向无条件持有的平均收益（去掉「白拿 beta」）
      按日t   = 先把同一天的所有触发平均成 1 个观测再算 t（去掉「6 币同一天一起触发」重复计数）
      不重叠  = 同币持仓区间不重叠的子样本（去掉「几乎每根 bar 都在持仓」的伪独立）
  * 附带每笔持有 24h 的资金费 carry（正 = 收，负 = 付），只作参考，不计入毛收益

用法：
    python3 signal_lab.py                          # 6 个币，全 8 个信号 + 实盘交叉验证
    python3 signal_lab.py --syms BTCUSDT ETHUSDT   # 只跑指定币
    python3 signal_lab.py --start 2025-01-01 --end 2026-11-30
    python3 signal_lab.py --no-live                # 跳过 live_7f（不 import edge_check）
    python3 signal_lab.py --warmup 2000            # 指标预热根数（默认 1000 根 1h ≈ 42 天）

只读 data/，只 import 不修改 edge_check.py。
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import unicodedata

import numpy as np
import pandas as pd

SYMS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "XRPUSDT", "BNBUSDT"]
DATA = "data"

# ---------------- 成本（来回，价格百分比） ----------------
COST_TAKER = 0.14          # 0.05%×2 手续费 + 0.02%×2 滑点
COST_MAKER = 0.04          # 0.02%×2，无滑点
MULT = 2.0                 # |均值| > 2 × 成本
TMIN = 2.0                 # |t| > 2

HORIZONS = (("4h", 4), ("12h", 12), ("24h", 24), ("72h", 72))

# ---------------- 写死的信号参数（不允许调） ----------------
PARAMS = {
    "funding_z_win": 90,    # 过去 90 次结算
    "funding_z_thr": 1.5,
    "funding_lvl": 0.0001,  # 0.01%
    "rsi_n": 14, "rsi_lo": 20.0, "rsi_hi": 80.0,
    "ema_n": 200, "atr_n": 14, "dev_thr": 3.0,
    "donchian_n": 55, "ema_fast": 48, "ema_slow": 144,
    "drop_atr": 3.0,
}

# 信号清单：(名字, 用到的数据, 方向写死的一句话说明)
SIGNALS = [
    ("funding_z", "1h+资金费", "费率对过去 90 次结算的 z > +1.5 做空 / z < -1.5 做多"),
    ("funding_level", "1h+资金费", "单次费率 > +0.0001 做空 / < -0.0001 做多"),
    ("rsi_extreme", "1h", "RSI(14) < 20 做多 / > 80 做空"),
    ("ema_dev", "1h", "(收盘 − EMA200)/ATR14 > +3 做空 / < −3 做多"),
    ("donchian_break", "4h", "4H 收盘破前 55 根新高做多 / 破新低做空"),
    ("ema_trend", "4h", "4H EMA48 上穿 EMA144 做多 / 下穿做空"),
    ("rsi_trend", "1h", "RSI 从 <50 上穿 50 做多 / 从 >50 下穿 50 做空"),
    ("big_drop_reversal", "1h", "单根 1h 实体跌幅 > 3×ATR(14) 做多 / 涨幅 > 3×ATR 做空"),
    ("live_7f", "1h+4h", "上一轮实盘：7 因子条件数 ≥3（逐 bar 状态口径，与 edge_check 一致）"),
    ("live_7f_ev", "1h+4h", "同上，但只取「条件首次成立」（事件口径，可与上表直接比）"),
]

# 上一轮 edge_check.py 的结论（NOTES.md 2026-12-07 01:45 记录），用于交叉验证对照
PRIOR_15M = {"win": "2026-06 ~ 2026-11（180 天，15m）", "n": 2060,
             "gross_pct": 0.041, "win_rate": 48.5, "net_margin": -3.98, "lev": 40}

CHECK = {"n": 0, "bad": 0}   # 自检：抽样复算入场/出场/收益


# ============================ 一、数据加载（缺文件 / 缺列 / 坏行都跳过） ============================
def _num(df, cols):
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def load_1h(sym, data_dir=DATA):
    """读 1h K 线。返回 (df 或 None, 说明)；df 为 None 时说明是跳过原因。"""
    pats = sorted(glob.glob(os.path.join(data_dir, f"{sym}_1h_*.csv.gz")))
    if not pats:
        return None, f"缺文件 {data_dir}/{sym}_1h_*.csv.gz"
    path = pats[-1]
    try:
        df = pd.read_csv(path)
    except Exception as e:
        return None, f"{os.path.basename(path)} 读失败: {type(e).__name__}: {e}"
    need = ["time", "open", "high", "low", "close", "volume"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        return None, (f"{os.path.basename(path)} 缺列 {miss}"
                      f"（实有 {list(df.columns)[:10]}，共 {df.shape[1]} 列）")
    df = df.copy()
    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    df = _num(df, ["open", "high", "low", "close", "volume"])
    n0 = len(df)
    df = df.dropna(subset=["time", "open", "high", "low", "close"])
    df = df[(df["close"] > 0) & (df["open"] > 0) & (df["high"] >= df["low"])]
    bad = n0 - len(df)
    if len(df) < 2000:
        return None, f"{os.path.basename(path)} 有效行只有 {len(df)}，样本太少"
    df = df.drop_duplicates(subset="time").sort_values("time").set_index("time")
    note = f"{bad} 行无效已跳过" if bad else ""
    return df[["open", "high", "low", "close", "volume"]], note


def load_funding(sym, data_dir=DATA):
    """读资金费。返回 (rate Series 或 None, 说明)。"""
    pats = sorted(glob.glob(os.path.join(data_dir, f"{sym}_funding_*.csv.gz")))
    if not pats:
        return None, f"缺文件 {data_dir}/{sym}_funding_*.csv.gz"
    path = pats[-1]
    try:
        df = pd.read_csv(path)
    except Exception as e:
        return None, f"{os.path.basename(path)} 读失败: {type(e).__name__}: {e}"
    miss = [c for c in ("time", "rate") if c not in df.columns]
    if miss:
        return None, f"{os.path.basename(path)} 缺列 {miss}（实有 {list(df.columns)[:8]}）"
    df = df.copy()
    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    df = _num(df, ["rate"])
    n0 = len(df)
    df = df.dropna(subset=["time", "rate"])
    bad = n0 - len(df)
    if len(df) < 200:
        return None, f"{os.path.basename(path)} 有效行只有 {len(df)}，样本太少"
    df = df.drop_duplicates(subset="time").sort_values("time").set_index("time")
    note = f"{bad} 行无效已跳过" if bad else ""
    return df["rate"], note


# ============================ 二、指标 ============================
def _tr(df):
    h, l, c = df["high"], df["low"], df["close"]
    return pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()],
                     axis=1).max(axis=1)


def _rsi(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).rolling(n).mean()
    dn = (-d.clip(upper=0)).rolling(n).mean()
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def _atr(df, n=14):
    return _tr(df).rolling(n).mean()


def _ema(c, span):
    return c.ewm(span=span, adjust=False).mean()


def _event(st):
    """状态序列 → 事件序列：只在状态「首次成立 / 翻转」的那一根触发。"""
    st = np.asarray(st, dtype=np.int8)
    prev = np.concatenate([[np.int8(0)], st[:-1]])
    return np.where((st != 0) & (st != prev), st, 0).astype(np.int8)


def resample_4h(df):
    o = df.resample("4h", label="left", closed="left")
    return pd.DataFrame({"open": o["open"].first(), "high": o["high"].max(),
                         "low": o["low"].min(), "close": o["close"].last(),
                         "volume": o["volume"].sum()}).dropna()


# ============================ 三、信号（方向写死） ============================
def sig_1h(df, warmup):
    """1h 网格上的信号：{名字: int8 数组}；数组第 i 个只用第 i 根收盘及之前的信息。"""
    o = df["open"].to_numpy(float)
    c = df["close"].to_numpy(float)
    rsi = _rsi(df["close"], PARAMS["rsi_n"]).to_numpy()
    atr = _atr(df, PARAMS["atr_n"]).to_numpy()
    ema200 = _ema(df["close"], PARAMS["ema_n"]).to_numpy()
    out, raws = {}, {}

    # --- rsi_extreme：<20 做多 / >80 做空
    st = np.where(rsi < PARAMS["rsi_lo"], 1,
                  np.where(rsi > PARAMS["rsi_hi"], -1, 0)).astype(np.int8)
    out["rsi_extreme"] = _event(st)
    raws["rsi_extreme"] = int((st[warmup:] != 0).sum())

    # --- ema_dev：偏离 EMA200 超过 3 ATR → 反向
    with np.errstate(invalid="ignore", divide="ignore"):
        dev = (c - ema200) / atr
    st = np.where(dev > PARAMS["dev_thr"], -1,
                  np.where(dev < -PARAMS["dev_thr"], 1, 0)).astype(np.int8)
    out["ema_dev"] = _event(st)
    raws["ema_dev"] = int((st[warmup:] != 0).sum())

    # --- rsi_trend：穿越 50 中轴
    prev = np.concatenate([[np.nan], rsi[:-1]])
    up = (rsi > 50) & (prev <= 50)
    dn = (rsi < 50) & (prev >= 50)
    out["rsi_trend"] = np.where(up, 1, np.where(dn, -1, 0)).astype(np.int8)
    raws["rsi_trend"] = int((out["rsi_trend"][warmup:] != 0).sum())

    # --- big_drop_reversal：单根实体 > 3×前一根 ATR（阈值只用上一根 ATR，更保守）
    atr_prev = np.concatenate([[np.nan], atr[:-1]])
    body = c - o
    thr = PARAMS["drop_atr"] * atr_prev
    out["big_drop_reversal"] = np.where(body < -thr, 1,
                                        np.where(body > thr, -1, 0)).astype(np.int8)
    raws["big_drop_reversal"] = int((out["big_drop_reversal"][warmup:] != 0).sum())
    return out, raws


def sig_4h(df4, warmup4):
    """4H 网格上的事件信号：{名字: Series(int8)}，索引 = 该 4H bar 的收线时刻。"""
    c = df4["close"]
    out, raws = {}, {}

    # --- donchian_break：收盘破前 55 根新高/新低（只取首次破）
    hh = c.rolling(PARAMS["donchian_n"]).max().shift(1)
    ll = c.rolling(PARAMS["donchian_n"]).min().shift(1)
    hi = (c > hh)
    lo = (c < ll)
    hi_ev = hi & ~hi.shift(1, fill_value=False)
    lo_ev = lo & ~lo.shift(1, fill_value=False)
    st = np.where(hi_ev, 1, np.where(lo_ev, -1, 0)).astype(np.int8)
    idx = df4.index + pd.Timedelta("4h")
    out["donchian_break"] = pd.Series(st, index=idx)
    raws["donchian_break"] = int((st[warmup4:] != 0).sum())

    # --- ema_trend：EMA48 / EMA144 金叉死叉
    f = _ema(c, PARAMS["ema_fast"])
    s = _ema(c, PARAMS["ema_slow"])
    up = (f > s) & (f.shift(1) <= s.shift(1))
    dn = (f < s) & (f.shift(1) >= s.shift(1))
    st = np.where(up, 1, np.where(dn, -1, 0)).astype(np.int8)
    out["ema_trend"] = pd.Series(st, index=idx)
    raws["ema_trend"] = int((st[warmup4:] != 0).sum())
    return out, raws


def align_4h(df, ev):
    """把 4H 事件（索引 = 收线时刻）精确落到「收盘时刻恰好等于它」的 1h bar 上。

    这样入场价就是紧随其后的 1h open，也就是 4H 收线那一刻的价格，不会白等一根。
    """
    close_t = df.index + pd.Timedelta("1h")
    pos = {t: k for k, t in enumerate(close_t)}
    arr = np.zeros(len(df), dtype=np.int8)
    missed = 0
    for t, v in ev.items():
        k = pos.get(t)
        if k is None:
            missed += 1
        elif int(v) != 0:
            arr[k] = int(v)
    return arr, missed


def sig_funding(df, rate, warmup):
    """资金费信号。费率在两次结算之间不变，所以按「最后已知结算」铺到每根 1h 上。"""
    out, raws = {}, {}
    win = PARAMS["funding_z_win"]
    mu = rate.rolling(win, min_periods=win).mean()
    sd = rate.rolling(win, min_periods=win).std(ddof=0)
    z = (rate - mu) / sd.where(sd > 0)
    left = pd.DataFrame({"t": df.index + pd.Timedelta("1h")}).sort_values("t")
    right = pd.DataFrame({"t": rate.index, "rate": rate.to_numpy(float),
                          "z": z.to_numpy(float)}).sort_values("t")
    m = pd.merge_asof(left, right, on="t", direction="backward")
    zz = m["z"].to_numpy(float)
    rr = m["rate"].to_numpy(float)

    st = np.where(zz > PARAMS["funding_z_thr"], -1,
                  np.where(zz < -PARAMS["funding_z_thr"], 1, 0)).astype(np.int8)
    st[~np.isfinite(zz)] = 0
    out["funding_z"] = _event(st)
    raws["funding_z"] = int((st[warmup:] != 0).sum())

    st = np.where(rr > PARAMS["funding_lvl"], -1,
                  np.where(rr < -PARAMS["funding_lvl"], 1, 0)).astype(np.int8)
    st[~np.isfinite(rr)] = 0
    out["funding_level"] = _event(st)
    raws["funding_level"] = int((st[warmup:] != 0).sum())
    return out, raws


# ============================ 四、前瞻收益（入场 = 下一根开盘） ============================
def cum_funding(rate):
    """资金费累计（按结算时刻整数纳秒，便于 searchsorted 精确取「入场前 / 出场后」）。"""
    st = rate.index.asi8
    cs = np.concatenate([[0.0], np.cumsum(rate.to_numpy(float))])
    return st, cs


def unconditional_drift(df, warmup, start=None, end=None):
    """不看信号、每根 bar 都入场时的平均收益（= 这 4 年样本自带的漂移）。"""
    op = df["open"].to_numpy(float)
    cl = df["close"].to_numpy(float)
    n = len(df)
    out = {}
    for lab, h in HORIZONS:
        i = np.arange(warmup, n - h)
        if start is not None or end is not None:
            t = df.index[i + 1]
            mk = np.ones(len(i), dtype=bool)
            if start is not None:
                mk &= (t >= start)
            if end is not None:
                mk &= (t <= end)
            i = i[mk]
        out[lab] = float(np.mean((cl[i + h] / op[i + 1] - 1.0) * 100.0)) if len(i) else np.nan
    return out


def forward_returns(df, sig, warmup, sym, cumf=None):
    """把「逐 bar 信号」变成每笔交易：入场 = 第 i+1 根 open，出场 = 第 i+h 根 close。"""
    op = df["open"].to_numpy(float)
    cl = df["close"].to_numpy(float)
    n = len(df)
    idx = np.where(sig != 0)[0]
    idx = idx[(idx >= warmup) & (idx + 1 < n)]
    idx = idx[np.isfinite(op[idx + 1]) & (op[idx + 1] > 0)]
    if idx.size == 0:
        return pd.DataFrame(columns=["sym", "i", "sig", "entry_t", "buy_px",
                                     *[h[0] for h in HORIZONS], "carry24"])
    entry = op[idx + 1]
    rec = {"sym": sym, "i": idx, "sig": sig[idx], "entry_t": df.index[idx + 1],
           "buy_px": entry}
    for lab, h in HORIZONS:
        r = np.full(idx.size, np.nan)
        ok = idx + h < n
        r[ok] = (cl[idx[ok] + h] / entry[ok] - 1.0) * 100.0 * sig[idx[ok]]
        rec[lab] = r
    # 24h 持有期的资金费 carry（价格%等价，正 = 收）
    carry = np.full(idx.size, np.nan)
    if cumf is not None:
        st, cs = cumf
        ok = idx + 24 < n
        ent = df.index[idx[ok] + 1].asi8
        ext = (df.index[idx[ok] + 24] + pd.Timedelta("1h")).asi8
        k0 = np.searchsorted(st, ent, side="left")      # 入场那一刻之前的结算
        k1 = np.searchsorted(st, ext, side="right")     # 出场那一刻及之前的结算
        carry[ok] = -(cs[k1] - cs[k0]) * 100.0 * sig[idx[ok]]
    rec["carry24"] = carry
    td = pd.DataFrame(rec)

    # --- 自检：抽 5 笔从原始数组复算，确认入场价就是信号 bar 之后那根的开盘价 ---
    if len(td):
        for k in np.unique(np.linspace(0, len(td) - 1, 5).astype(int)):
            r = td.iloc[k]
            i = int(r["i"])
            s_ = int(r["sig"])
            CHECK["n"] += 1
            if not (i + 1 < n and r["entry_t"] == df.index[i + 1]
                    and abs(r["buy_px"] - op[i + 1]) < 1e-12):
                CHECK["bad"] += 1
                continue
            for lab, h in HORIZONS:
                if i + h < n:
                    ref = (cl[i + h] / op[i + 1] - 1.0) * 100.0 * s_
                    if not (np.isnan(r[lab]) or abs(r[lab] - ref) < 1e-9):
                        CHECK["bad"] += 1
    return td


# ============================ 五、统计与判定 ============================
def stat(r):
    r = np.asarray(r, dtype=float)
    r = r[np.isfinite(r)]
    n = int(r.size)
    if n < 2:
        return {"n": n, "mean": np.nan, "se": np.nan, "t": np.nan, "win": np.nan}
    m = float(r.mean())
    se = float(r.std(ddof=1) / np.sqrt(n))
    return {"n": n, "mean": m, "se": se, "t": (m / se if se > 0 else np.nan),
            "win": float((r > 0).mean() * 100)}


def verdict(st, cost):
    """判定：|均值| > 2×成本 且 |t| > 2 → 可用；一项 → 存疑；都不 → 无效。"""
    if not np.isfinite(st["mean"]) or not np.isfinite(st["t"]):
        return "—"
    ok_m = abs(st["mean"]) > MULT * cost
    ok_t = abs(st["t"]) > TMIN
    if ok_m and ok_t:
        return "可用"
    return "存疑" if (ok_m or ok_t) else "无效"


def closeness(st, cost):
    """(通过的条件数 0/1/2, 归一化差距)。差距越小越接近门槛。"""
    if not np.isfinite(st["mean"]) or not np.isfinite(st["t"]):
        return (-1, 9.9)
    need = MULT * cost
    ok_m = abs(st["mean"]) > need
    ok_t = abs(st["t"]) > TMIN
    gap = (max(0.0, need - abs(st["mean"])) / need
           + max(0.0, TMIN - abs(st["t"])) / TMIN)
    return (int(ok_m) + int(ok_t), gap)


def indep_subset(td, lab, h):
    """不重叠子样本：同币按时间顺序，入场 bar 晚于上一笔出场 bar 才保留。"""
    sub = td[np.isfinite(td[lab].to_numpy(float))]
    keep = []
    for _s, g in sub.groupby("sym", sort=False):
        free = -1
        for pos, i in zip(g.index, g["i"].to_numpy()):
            if i + 1 > free:
                keep.append(pos)
                free = int(i) + h
    return sub.loc[keep] if keep else sub.iloc[:0]


def cluster_t(td, lab, by):
    """把同一天（或同一个币）的交易先平均，再算 t —— 抵抗重叠与横截面相关。"""
    sub = td[np.isfinite(td[lab].to_numpy(float))]
    if len(sub) < 3:
        return np.nan
    g = sub.groupby(by)[lab].mean()
    g = g[np.isfinite(g.to_numpy(float))]
    if len(g) < 3:
        return np.nan
    se = float(g.std(ddof=1) / np.sqrt(len(g)))
    return float(g.mean()) / se if se > 0 else np.nan


def concentration(td, lab):
    """最赚的 5% 交易日贡献了多少比例的总收益（>100% 说明其余日子在亏）。"""
    sub = td[np.isfinite(td[lab].to_numpy(float))]
    if not len(sub) or "day" not in sub:
        return np.nan
    g = sub.groupby("day")[lab].sum()
    tot = float(g.sum())
    if tot <= 0 or len(g) < 20:
        return np.nan
    k = max(1, int(len(g) * 0.05))
    return float(g.nlargest(k).sum() / tot * 100)


# ============================ 六、实盘信号交叉验证（只 import，不改 edge_check） ============================
def try_import_edge():
    try:
        sys.dont_write_bytecode = True
        import edge_check as edge                      # noqa: F401  （只读引用）
        for fn in ("f4_series", "rev_series", "conditions_vec", "CFG"):
            if not hasattr(edge, fn):
                return None, f"edge_check.py 里没有 {fn}（接口变了），跳过交叉验证"
        return edge, ""
    except Exception as e:
        return None, f"import edge_check 失败（{type(e).__name__}: {e}），跳过交叉验证"


def build_live(d1, edge, warmup):
    """在 1h 数据上重跑实盘那套 7 因子逻辑。返回 {sym: (逐bar信号, 事件化信号)}。"""
    panels = {}
    for s, df in d1.items():
        df4 = resample_4h(df)
        f4 = edge.f4_series(df4, PARAMS["atr_n"]).copy()
        f4["t_close"] = f4.index + pd.Timedelta("4h")
        m = df.copy()
        m["bar_t"] = m.index
        m["dec"] = m.index + pd.Timedelta("1h")
        # 反转型因子只有 1h 数据，所以在 1h 上算（上一轮是 15m，这是有意的口径差异）
        m["rev"] = edge.rev_series(df, PARAMS["atr_n"]).to_numpy()
        right = f4[["t_close", "close4", "atr4", "ret30", "ret24", "trend",
                    "momentum", "structure", "volume", "strend", "smomo", "adx"]].copy()
        right = right.rename(columns={"ret30": "ret30_4", "ret24": "ret24_4",
                                      "trend": "trend4", "momentum": "momentum4",
                                      "structure": "structure4", "volume": "volume4",
                                      "strend": "strend4", "smomo": "smomo4",
                                      "adx": "adx4"})
        m = pd.merge_asof(m.sort_values("dec"), right.sort_values("t_close"),
                          left_on="dec", right_on="t_close", direction="backward")
        panels[s] = m.dropna(subset=["close4", "atr4"]).set_index("bar_t").sort_index()

    btc = panels.get("BTCUSDT")
    for s in panels:
        if btc is not None:
            b = btc.set_index("dec")["ret30_4"].reindex(
                panels[s]["dec"].to_numpy(), method="ffill")
            panels[s]["btc_ret30"] = np.asarray(b)
            panels[s]["rs_raw"] = panels[s]["ret30_4"] - panels[s]["btc_ret30"]
        else:
            panels[s]["rs_raw"] = panels[s]["ret30_4"]

    ret24 = pd.DataFrame({s: panels[s].set_index("dec")["ret24_4"] for s in panels})
    avg24 = ret24.mean(axis=1)
    up_ratio = (ret24 > 0).sum(axis=1) / ret24.notna().sum(axis=1).replace(0, np.nan)
    regime = pd.Series("中性", index=avg24.index)
    regime[(avg24 >= 0.025) & (up_ratio >= 0.65)] = "普涨"
    regime[(avg24 <= -0.025) & (up_ratio <= 0.35)] = "普跌"

    out, ctr = {}, {"raw": 0, "regime": 0, "atr": 0}
    for s, df in d1.items():
        m = panels[s]
        sig, _kind, _hits = edge.conditions_vec(m, edge.CFG)
        sg = np.asarray(sig).astype(np.int8)
        rg = regime.reindex(m["dec"].to_numpy(), method="ffill").fillna("中性").to_numpy()
        atr_pct = (m["atr4"] / m["close4"]).to_numpy()
        ctr["raw"] += int((sg != 0).sum())
        drop_r = ((rg == "普涨") & (sg < 0)) | ((rg == "普跌") & (sg > 0))
        ctr["regime"] += int((drop_r & (sg != 0)).sum())
        drop_a = atr_pct > edge.CFG["max_atr_pct"]
        ctr["atr"] += int((drop_a & (sg != 0) & ~drop_r).sum())
        sg = sg.copy()
        sg[drop_r | drop_a] = 0
        arr = pd.Series(sg, index=m.index).reindex(df.index).fillna(0).astype(np.int8).to_numpy()
        out[s] = (arr, _event(arr))
    return out, ctr, (btc is not None)


# ============================ 七、输出格式 ============================
def dwidth(s):
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in str(s))


def pad(s, w, align="<"):
    s = str(s)
    f = max(0, w - dwidth(s))
    if align == ">":
        return " " * f + s
    if align == "^":
        l = f // 2
        return " " * l + s + " " * (f - l)
    return s + " " * f


def row(cells):
    return "  " + " ".join(pad(t, w, a) for t, w, a in cells)


def pct(x, nd=2):
    return "—" if x is None or not np.isfinite(x) else f"{x:+.{nd}f}%"


def num(x, nd=2):
    return "—" if x is None or not np.isfinite(x) else f"{x:+.{nd}f}"


def win_s(x):
    return "—" if x is None or not np.isfinite(x) else f"{x:.1f}%"


# ============================ 八、主流程 ============================
def main():
    ap = argparse.ArgumentParser(
        description="用 4 年 1h/资金费数据检验事件型信号有没有边际",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--syms", nargs="+", default=SYMS, help="币种列表")
    ap.add_argument("--data", default=DATA, help="数据目录")
    ap.add_argument("--start", default=None, help="样本起点（UTC 日期，按入场时刻过滤）")
    ap.add_argument("--end", default=None, help="样本终点（UTC 日期）")
    ap.add_argument("--warmup", type=int, default=1000, help="每个币跳过的预热根数（1h）")
    ap.add_argument("--min-n", type=int, default=30, help="样本少于该值时标 *")
    ap.add_argument("--no-live", action="store_true", help="跳过 live_7f 交叉验证")
    ap.add_argument("--top", type=int, default=2, help="逐币展开最有希望的前 N 个信号")
    args = ap.parse_args()

    print("=" * 80)
    print("signal_lab.py — 事件型信号的历史边际检验（4 年 1h，价格百分比，不带杠杆）")
    print("=" * 80)
    print(f"[参数] 全部写死，未做任何调参：资金费 z 窗口={PARAMS['funding_z_win']} 阈值="
          f"±{PARAMS['funding_z_thr']}；单次费率阈值=±{PARAMS['funding_lvl']}；"
          f"RSI({PARAMS['rsi_n']}) {PARAMS['rsi_lo']:.0f}/{PARAMS['rsi_hi']:.0f}；"
          f"EMA{PARAMS['ema_n']} 偏离 ±{PARAMS['dev_thr']:.0f} ATR；"
          f"Donchian {PARAMS['donchian_n']}；EMA{PARAMS['ema_fast']}/{PARAMS['ema_slow']}；"
          f"单根 ±{PARAMS['drop_atr']:.0f} ATR")
    print(f"[成本] taker 来回 {COST_TAKER:.2f}%（0.05%×2+0.02%×2滑点）；"
          f"maker 来回 {COST_MAKER:.2f}%（0.02%×2）")
    print(f"[判定] |均值| > {MULT:.0f}×成本（taker {MULT * COST_TAKER:.2f}% / "
          f"maker {MULT * COST_MAKER:.2f}%）且 |t| > {TMIN:.0f} → 可用；"
          f"只满足一项 → 存疑；都不满足 → 无效")

    # ---- 1) 加载 ----
    d1, funding = {}, {}
    for s in args.syms:
        df, n1 = load_1h(s, args.data)
        if df is None:
            print(f"  [跳过] {s}：{n1}")
            continue
        if n1:
            print(f"  [提示] {s} 1h：{n1}")
        fr, n2 = load_funding(s, args.data)
        if fr is None:
            print(f"  [跳过] {s} 资金费：{n2}（该币的 funding_* 信号不出结果）")
        elif n2:
            print(f"  [提示] {s} 资金费：{n2}")
        d1[s] = df
        if fr is not None:
            funding[s] = fr
    if not d1:
        print("\n没有任何币能加载 1h 数据，无法检验。")
        return 2
    ok_syms = [s for s in args.syms if s in d1]
    print(f"\n[数据] 成功 {len(ok_syms)} 币：{', '.join(ok_syms)}；"
          f"资金费可用 {len([s for s in ok_syms if s in funding])} 币")
    for s in ok_syms:
        a, b = d1[s].index[0], d1[s].index[-1]
        fs = (f"资金费 {len(funding[s])} 条" if s in funding else "资金费 缺失")
        tot = (d1[s]["close"].iloc[-1] / d1[s]["close"].iloc[0] - 1) * 100
        print(f"    {s:9s} {a:%Y-%m-%d} ~ {b:%Y-%m-%d}  {len(d1[s]):6d} 根 1h，{fs}，"
              f"4 年 {tot:+.0f}%")

    start = pd.Timestamp(args.start, tz="UTC") if args.start else None
    end = pd.Timestamp(args.end, tz="UTC") if args.end else None
    warm = max(0, int(args.warmup))

    # ---- 2) 基准漂移：不看信号、每根 bar 都入场 ----
    drift = {s: unconditional_drift(d1[s], warm, start, end) for s in ok_syms}
    print(f"\n[基准] 无条件持有（不看信号、每根 bar 都入场，同样跳过前 {warm} 根预热）"
          f"的平均毛收益")
    print(row([("horizon", 8, "<")] + [(s.replace("USDT", ""), 9, ">") for s in ok_syms]
              + [("6币等权", 9, ">"), ("taker成本", 10, ">")]))
    for lab, _h in HORIZONS:
        cells = [(lab, 8, "<")] + [(pct(drift[s][lab]), 9, ">") for s in ok_syms]
        m = float(np.mean([drift[s][lab] for s in ok_syms]))
        cells += [(pct(m), 9, ">"), (pct(COST_TAKER), 10, ">")]
        print(row(cells))
    print("  → 4 年样本本身是上涨的：任何实质上偏多的信号都会白拿这段漂移，")
    print("    所以下面每个信号都额外给「剔漂移」的数（= 每笔收益 − 方向 × 同向无条件收益）。")

    # ---- 3) 逐币算信号 ----
    per_sym, rawinfo = {}, {}
    for s in ok_syms:
        df = d1[s]
        arrs, raw_s = sig_1h(df, warm)
        df4 = resample_4h(df)
        a4, raw4 = sig_4h(df4, warm // 4)
        for k, ev in a4.items():
            a, missed = align_4h(df, ev)
            arrs[k] = a
            raw_s[k] = raw4[k]
            if missed:
                print(f"  [提示] {s} {k}：{missed} 个 4H 事件找不到对应的 1h 收盘 bar（已跳过）")
        if s in funding:
            fa, rf = sig_funding(df, funding[s], warm)
            arrs.update(fa)
            raw_s.update(rf)
        cumf = cum_funding(funding[s]) if s in funding else None
        per_sym[s] = {}
        for name, arr in arrs.items():
            td = forward_returns(df, arr, warm, s, cumf)
            if start is not None:
                td = td[td["entry_t"] >= start]
            if end is not None:
                td = td[td["entry_t"] <= end]
            per_sym[s][name] = td
            if name not in rawinfo:
                rawinfo[name] = {"raw": 0, "tot": 0, "tf": ("4h" if name in a4 else "1h")}
            rawinfo[name]["raw"] += int(raw_s.get(name, 0))
            rawinfo[name]["tot"] += (len(df4) if name in a4 else len(df))

    # ---- 4) 实盘交叉验证 ----
    live_ctr, live_ok, live_why = None, False, "未启用（--no-live）"
    if not args.no_live:
        edge, why = try_import_edge()
        if edge is None:
            live_why = why
            print(f"\n[交叉验证] {why}")
        else:
            try:
                live, live_ctr, has_btc = build_live(d1, edge, warm)
                live_ok = True
                for s in ok_syms:
                    cumf = cum_funding(funding[s]) if s in funding else None
                    raw, ev = live[s]
                    for name, arr in (("live_7f", raw), ("live_7f_ev", ev)):
                        td = forward_returns(d1[s], arr, warm, s, cumf)
                        if start is not None:
                            td = td[td["entry_t"] >= start]
                        if end is not None:
                            td = td[td["entry_t"] <= end]
                        per_sym[s][name] = td
                    for name, arr in (("live_7f", raw), ("live_7f_ev", ev)):
                        rawinfo.setdefault(name, {"raw": 0, "tot": 0, "tf": "1h"})
                        rawinfo[name]["raw"] += int((arr[warm:] != 0).sum())
                        rawinfo[name]["tot"] += len(d1[s])
                if not has_btc:
                    print("\n[提示] 没有 BTCUSDT，相对强度退化为绝对 4H ret30")
            except Exception as e:
                live_why = f"实盘逻辑在 1h 上重跑失败（{type(e).__name__}: {e}），跳过"
                print(f"\n[交叉验证] {live_why}")

    names = [n for n, _tf, _d in SIGNALS if any(n in per_sym[s] for s in ok_syms)]
    desc = {n: (tf, d) for n, tf, d in SIGNALS}

    # ---- 5) 汇总 ----
    trades = {}
    for name in names:
        frames = [per_sym[s][name] for s in ok_syms if name in per_sym[s]]
        td = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        if len(td):
            td = td.sort_values("entry_t").reset_index(drop=True)
            td["day"] = td["entry_t"].dt.floor("D")
            td["yr"] = td["entry_t"].dt.year
            for lab, _h in HORIZONS:
                dmap = {s: drift[s][lab] for s in ok_syms}
                td["a_" + lab] = td[lab] - td["sig"] * td["sym"].map(dmap)
        trades[name] = td

    # ---- 6) 每个信号一张小结 ----
    print("\n" + "=" * 80)
    print("[一] 逐个信号（事件口径：条件首次成立算一次触发）")
    print("=" * 80)
    total = len(names)
    for k, name in enumerate(names):
        tf, d = desc.get(name, ("", ""))
        td = trades[name]
        print(f"\n{'-' * 78}")
        print(f"[{k + 1}/{total}] {name}  （{tf}）  {d}")
        if len(td) == 0:
            print("  没有任何触发（或全部被样本窗口过滤）")
            continue
        n = len(td)
        ri = rawinfo.get(name)
        extra = ""
        if ri and ri["tot"] > 0:
            extra = (f"　　条件成立的 {ri['tf']} bar 数 {ri['raw']:,}/{ri['tot']:,}"
                     f"（全样本 {ri['raw'] / ri['tot'] * 100:.1f}%，事件化后取区间首根）")
        print(f"  触发 {n:,} 笔（多 {int((td.sig > 0).sum()):,} / "
              f"空 {int((td.sig < 0).sum()):,}）{extra}")
        print(row([("horizon", 8, "<"), ("n", 7, ">"), ("均值", 10, ">"),
                   ("标准误", 9, ">"), ("t", 8, ">"), ("胜率", 7, ">"),
                   ("taker", 6, ">"), ("maker", 6, ">")]))
        for lab, h in HORIZONS:
            st = stat(td[lab].to_numpy())
            mark = "*" if st["n"] < args.min_n else ""
            print(row([(lab, 8, "<"), (f"{st['n']:,}{mark}", 7, ">"),
                       (pct(st["mean"]), 10, ">"), (pct(st["se"], 3), 9, ">"),
                       (num(st["t"]), 8, ">"), (win_s(st["win"]), 7, ">"),
                       (verdict(st, COST_TAKER), 6, ">"),
                       (verdict(st, COST_MAKER), 6, ">")]))
        # 重点 horizon：过关的取 |t| 最大那组；都不过就取最接近门槛那组
        choices = []
        for lab, h in HORIZONS:
            st = stat(td[lab].to_numpy())
            for tier, cost in (("taker", COST_TAKER), ("maker", COST_MAKER)):
                sc, gp = closeness(st, cost)
                choices.append((lab, h, tier, cost, st, sc, gp))
        ok = [c for c in choices if c[5] == 2]
        best = max(ok, key=lambda c: abs(c[4]["t"])) if ok else \
            max(choices, key=lambda c: (c[5], -c[6]))
        if best is not None:
            lab, h, tier, cost, st, _sc, _gp = best
            label = "过线组合" if _sc == 2 else "最接近门槛"
            print(f"  {label}：{lab} / {tier} —— 均值 {pct(st['mean'])} "
                  f"需 |均值| > {MULT * cost:.2f}%，|t| {abs(st['t']):.2f} 需 > {TMIN:.0f}"
                  f"（{verdict(st, cost)}）")
            # 稳健性：剔漂移 / 按日聚类 / 不重叠 / 分年 / 集中度
            sa = stat(td["a_" + lab].to_numpy())
            dct = cluster_t(td, lab, "day")
            sub = indep_subset(td, lab, h)
            si = stat(sub[lab])
            share = si["n"] / st["n"] * 100 if st["n"] else np.nan
            print(f"  稳健性（{lab}）：剔漂移 {pct(sa['mean'])}（t {num(sa['t'])}）"
                  f" | 按日聚类 t {num(dct)}"
                  f" | 不重叠 {si['n']:,}/{st['n']:,} 笔 t {num(si['t'])}"
                  f"（独立 {share:.0f}%）")
            yrs = td.groupby("yr")[lab].mean()
            print("     分年：" + "  ".join(f"{int(y)} {pct(v)}" for y, v in yrs.items())
                  + "；"
                  + f"扛住方向一致的有 {int((yrs > 0).sum() if st['mean'] > 0 else (yrs < 0).sum())}"
                  f"/{len(yrs)} 年")
            sides = []
            for sgn, nm in ((1, "多"), (-1, "空")):
                ss = stat(td.loc[td.sig == sgn, lab].to_numpy())
                sides.append(f"{nm} {ss['n']:,} 笔 {pct(ss['mean'])}（t {num(ss['t'])}）")
            print("     方向拆分：" + "；".join(sides))
            cn = concentration(td, lab)
            if np.isfinite(cn):
                tail = "（>100% = 除了最赚的那几天，其余日子合计是亏的）" if cn > 100 else ""
                print(f"     PnL 集中度：最赚的 5% 交易日贡献 {cn:.0f}% 的总收益{tail}")
        car = td["carry24"].to_numpy(float)
        car = car[np.isfinite(car)]
        if car.size and name.startswith("funding"):
            print(f"  参考：24h 持有期资金费 carry 平均 {pct(float(car.mean()))}"
                  f"（正 = 收，负 = 付；未计入上面的毛收益）")

    # ---- 7) 交叉验证 ----
    print("\n" + "=" * 80)
    print("[二] 交叉验证：上一轮实盘信号（7 因子条件下数 ≥3）在 4 年 1h 上重跑")
    print("=" * 80)
    if not live_ok:
        print(f"  {live_why}")
    else:
        print(f"  用的是 edge_check.py 的同一套函数（只 import 不修改）：f4_series / "
              f"conditions_vec / CFG(min_hits={edge.CFG['min_hits']})")
        print(f"  口径差异（有意）：反转型因子 rev 在 1h 上算（上一轮是 15m，本地没有 4 年 15m）")
        print(f"  逐 bar 原始信号 {live_ctr['raw']:,} 个 → 实盘过滤后 "
              f"{int((trades['live_7f'].sig != 0).sum()):,} 笔"
              f"（大盘逆势 −{live_ctr['regime']:,} / ATR 过大 −{live_ctr['atr']:,}）")
        td = trades["live_7f"]
        if len(td):
            st = stat(td["24h"].to_numpy())
            print(f"  本轮（1h / 4 年）：{len(td):,} 笔  24h 毛 {pct(st['mean'])}  胜率 "
                  f"{win_s(st['win'])}  t {num(st['t'])}（逐 bar，重叠极重）")
        print(f"  上一轮（15m / 180 天 / 三重障碍 24h 超时）：{PRIOR_15M['n']:,} 笔  "
              f"毛 {PRIOR_15M['gross_pct']:+.3f}%  胜率 {PRIOR_15M['win_rate']:.1f}%")
        m24 = stat(trades["live_7f"]["24h"].to_numpy())["mean"]
        print(f"  两轮一致的地方：24h 毛期望只有 {m24:+.2f}%，"
              f"要覆盖的 taker 来回成本是 {COST_TAKER:.2f}% —— 差 "
              f"{COST_TAKER / abs(m24):.1f} 倍，不是 180 天样本期挑错了。")
        print(f"  （上一轮那份毛 {PRIOR_15M['gross_pct']:+.3f}% 是价格口径；乘 "
              f"{PRIOR_15M['lev']}x 杠杆后净 {PRIOR_15M['net_margin']:+.2f}% 保证金/笔）")
        if len(trades.get("live_7f_ev", [])):
            te = trades["live_7f_ev"]
            st = stat(te["24h"].to_numpy())
            sa = stat(te["a_24h"].to_numpy())
            print(f"  事件化后（只取首次成立）：{len(te):,} 笔  24h 毛 {pct(st['mean'])}  "
                  f"胜率 {win_s(st['win'])}  t {num(st['t'])}  剔漂移 {pct(sa['mean'])}"
                  f"  按日聚类 t {num(cluster_t(te, '24h', 'day'))}")

    # ---- 8) 总排名 ----
    print("\n" + "=" * 80)
    print("[三] 总排名（按 24h 的 t 统计量降序；n 为该 horizon 的有效笔数）")
    print("=" * 80)
    order = sorted(((n_, stat(trades[n_]["24h"].to_numpy())["t"] if len(trades[n_]) else np.nan)
                    for n_ in names),
                   key=lambda x: (-np.inf if not np.isfinite(x[1]) else -x[1]))
    print(row([("排名", 4, ">"), ("信号", 17, "<"), ("h", 4, "<"), ("n", 8, ">"),
               ("均值", 10, ">"), ("t", 8, ">"), ("胜率", 7, ">"),
               ("taker", 6, ">"), ("maker", 6, ">"), ("", 1, "<")]))
    for rk, (name, _t24) in enumerate(order, 1):
        td = trades[name]
        if len(td) == 0:
            print(row([(rk, 4, ">"), (name, 17, "<"), ("—", 4, "<"), ("0", 8, ">"),
                       ("—", 10, ">"), ("—", 8, ">"), ("—", 7, ">"),
                       ("—", 6, ">"), ("—", 6, ">"), ("", 1, "<")]))
            continue
        for ki, (lab, h) in enumerate(HORIZONS):
            st = stat(td[lab].to_numpy())
            mark = "*" if st["n"] < args.min_n else ""
            dag = ""
            if ki == 0:
                sub = indep_subset(td, "24h", 24)
                s24 = stat(td["24h"].to_numpy())
                if s24["n"] and len(sub) / s24["n"] < 0.2:
                    dag = "†"
            print(row([(rk if ki == 0 else "", 4, ">"),
                       (name if ki == 0 else "", 17, "<"), (lab, 4, "<"),
                       (f"{st['n']:,}{mark}", 8, ">"), (pct(st["mean"]), 10, ">"),
                       (num(st["t"]), 8, ">"), (win_s(st["win"]), 7, ">"),
                       (verdict(st, COST_TAKER), 6, ">"),
                       (verdict(st, COST_MAKER), 6, ">"), (dag, 1, "<")]))
    print(f"  * = 样本 < {args.min_n}；† = 24h 不重叠子样本 < 总笔数的 20%，"
          f"「每根 bar 都算一笔」，t 没有统计意义")
    print("  判定里的「可用」按题面字面 |均值|、|t| 算；均值为负时意思是「反向做才成立」。")

    # ---- 9) 逐币 ----
    print("\n" + "=" * 80)
    print(f"[四] 逐币结果（最有希望的前 {args.top} 个信号）")
    print("=" * 80)
    score = []
    for name in names:
        td = trades[name]
        if len(td) == 0:
            continue
        sub24 = indep_subset(td, "24h", 24)
        s24 = stat(td["24h"].to_numpy())
        share = len(sub24) / s24["n"] if s24["n"] else 0.0
        if share < 0.2 and s24["n"] > 5000:
            continue                      # 逐 bar 状态口径，不参与「最有希望」
        n_taker, best_day = 0, 0.0
        for lab, h in HORIZONS:
            st = stat(td[lab].to_numpy())
            if verdict(st, COST_TAKER) == "可用":
                n_taker += 1
            d_ = cluster_t(td, lab, "day")
            if np.isfinite(d_) and d_ * st["mean"] > 0:
                best_day = max(best_day, abs(d_))
        score.append(((n_taker, round(best_day, 1)), name))
    score.sort(reverse=True)
    show = [r[1] for r in score[:max(1, args.top)]]
    for name in show:
        td = trades[name]
        tf, d = desc.get(name, ("", ""))
        print(f"\n  ◆ {name}（{tf}）{d}")
        print(row([("币", 9, "<"), ("n", 6, ">")] +
                  [(lab + " 均值/t", 16, ">") for lab, _h in HORIZONS]))
        for s in ok_syms:
            sub = td[td.sym == s]
            cells = [("  " + s, 9, "<"), (f"{len(sub):,}", 6, ">")]
            for lab, _h in HORIZONS:
                st = stat(sub[lab].to_numpy())
                cells.append((f"{pct(st['mean'])}/{num(st['t'])}", 16, ">"))
            print(row(cells))
        cells = [("  合计", 9, "<"), (f"{len(td):,}", 6, ">")]
        for lab, _h in HORIZONS:
            st = stat(td[lab].to_numpy())
            cells.append((f"{pct(st['mean'])}/{num(st['t'])}", 16, ">"))
        print(row(cells))
        print("  跨币 t（6 个币均值当 6 个观测）：" +
              "  ".join(f"{lab} {num(cluster_t(td, lab, 'sym'), 1)}" for lab, _h in HORIZONS))
        print(f"  按自然日聚类 t（{int(td['day'].nunique())} 天）：" +
              "  ".join(f"{lab} {num(cluster_t(td, lab, 'day'), 1)}" for lab, _h in HORIZONS))
        print("  不重叠子样本/全部（笔）：" +
              "  ".join(f"{lab} {indep_subset(td, lab, h).shape[0]:,}/"
                       f"{stat(td[lab].to_numpy())['n']:,}" for lab, h in HORIZONS))

    # ---- 10) 结论 ----
    print("\n" + "=" * 80)
    print("[五] 结论")
    print("=" * 80)
    combos = []
    for name in names:
        td = trades[name]
        if len(td) == 0:
            continue
        for lab, h in HORIZONS:
            st = stat(td[lab].to_numpy())
            sa = stat(td["a_" + lab].to_numpy())
            sub = indep_subset(td, lab, h)
            si = stat(sub[lab])
            c = dict(name=name, lab=lab, h=h, st=st, sa=sa, si=si,
                     share=(si["n"] / st["n"] * 100 if st["n"] else np.nan),
                     dayt=cluster_t(td, lab, "day"),
                     conc=concentration(td, lab),
                     yrs=td.groupby("yr")[lab].mean(),
                     vt=verdict(st, COST_TAKER), vm=verdict(st, COST_MAKER))
            # 每档成本下离「两项都过」还差多少（<1 没过，>=1 过了）
            c["ratio"] = {tier: min(abs(st["mean"]) / (MULT * cost), abs(st["t"]) / TMIN)
                          for tier, cost in (("taker", COST_TAKER), ("maker", COST_MAKER))}
            combos.append(c)

    def same_sign(a, b):
        return bool(np.isfinite(a) and b != 0 and a * b > 0)

    passed = [c for c in combos if "可用" in (c["vt"], c["vm"])]
    passed.sort(key=lambda c: -abs(c["st"]["t"]))
    if passed:
        print(f"  A. 按题面门槛，{len(passed)} 组同时满足「|均值| > 2×成本」和「|t| > 2」"
              f"（涉及 {len({c['name'] for c in passed})} 个信号）：")
        print(row([("信号/h", 21, "<"), ("档", 5, "<"), ("均值", 9, ">"), ("t", 7, ">"),
                   ("n", 8, ">"), ("剔漂移", 9, ">"), ("按日t", 7, ">"), ("独立%", 6, ">")]))
        for c in passed:
            st = c["st"]
            tier = "T+M" if c["vt"] == "可用" and c["vm"] == "可用" else (
                "taker" if c["vt"] == "可用" else "maker")
            print(row([(c["name"] + "/" + c["lab"], 21, "<"), (tier, 5, "<"),
                       (pct(st["mean"]), 9, ">"), (num(st["t"]), 7, ">"),
                       (f"{st['n']:,}", 8, ">"), (pct(c["sa"]["mean"]), 9, ">"),
                       (num(c["dayt"]), 7, ">"), (f"{c['share']:.0f}%", 6, ">")]))
        print("     「档」T+M = taker / maker 两档成本都过；taker、maker = 只过那一档。")
        print("     均值为负 = 信号写死的方向是反的，「可用」要靠反手做才成立。")
        print("     「按日t」= 先把同一天 6 个币的触发平均成 1 个观测再算 t（去掉重复计数）。")
        rob = [c for c in passed if same_sign(c["dayt"], c["st"]["mean"])
               and abs(c["dayt"]) >= 1.5 and c["share"] >= 50]
        if rob:
            print("  B. 上面这些里，扛得住「同一天多币齐发被算成好几笔」重复计数检查的：")
            for c in rob:
                st = c["st"]
                side = "（反向才赚）" if st["mean"] < 0 else ""
                print(f"     · {c['name']}/{c['lab']}{side}：均值 {pct(st['mean'])}，"
                      f"按日聚类 t {num(c['dayt'])}，不重叠 t {num(c['si']['t'])}"
                      f"（独立 {c['share']:.0f}%）")
        else:
            print("  B. 上面这些**一组都没扛住**重复计数检查：「按日t」要么掉到 1.5 以下，")
            print("     要么符号反过来 —— 说明均值主要来自「同一天好几个币一起触发」")
            print("     被算成了好几笔独立交易，不是独立样本意义上的显著。")
    else:
        print("  A. 没有任何一组同时满足「|均值| > 2×成本」和「|t| > 2」。")

    doubt = [c for c in combos if c not in passed and "存疑" in (c["vt"], c["vm"])
             and np.isfinite(c["st"]["mean"]) and np.isfinite(c["st"]["t"])]
    for c in doubt:
        tier = max(("taker", "maker"), key=lambda t: c["ratio"][t])
        c["tier"] = tier
    doubt.sort(key=lambda c: -c["ratio"][c["tier"]])
    if doubt:
        print("\n  C. 没通过、但最接近的（只差一项）：")
        for c in doubt[:5]:
            st = c["st"]
            tier = c["tier"]
            cost = COST_TAKER if tier == "taker" else COST_MAKER
            need = MULT * cost
            dm = abs(st["mean"]) - need
            dt = abs(st["t"]) - TMIN
            gm = "已过" if dm > 0 else f"差 {abs(dm):.3f}%"
            gt = "已过" if dt > 0 else f"差 {abs(dt):.2f}"
            print(f"     · {c['name']}/{c['lab']}/{tier}：|均值| {abs(st['mean']):.2f}% "
                  f"对门槛 {need:.2f}%（{gm}），|t| {abs(st['t']):.2f} 对 {TMIN:.0f}（{gt}）"
                  f"，n {st['n']:,}，剔漂移 {pct(c['sa']['mean'])}，按日t {num(c['dayt'])}")

    # 最值得继续跟的一个（排除已过线的）：三项稳健性都要同向
    cand = [c for c in combos if c not in passed and np.isfinite(c["st"]["t"])
            and c["st"]["n"] >= 50
            and same_sign(c["sa"]["t"], c["st"]["mean"]) and abs(c["sa"]["t"]) > 1.5
            and same_sign(c["dayt"], c["st"]["mean"]) and abs(c["dayt"]) > 1.5
            and c["share"] > 80]
    cand.sort(key=lambda c: -max(c["ratio"].values()))
    if cand:
        c = cand[0]
        st = c["st"]
        yrs = c["yrs"]
        same = int((yrs > 0).sum() if st["mean"] > 0 else (yrs < 0).sum())
        tier = c["tier"]
        print("\n  D. 如果只能挑一个继续做独立验证（剔漂移 / 按日聚类 / 不重叠 三条都还同向）：")
        print(f"     {c['name']} / {c['lab']}：均值 {pct(st['mean'])}，t {num(st['t'])}"
              f"（要 >{TMIN:.0f}），n {st['n']:,}，胜率 {win_s(st['win'])}")
        print(f"     剔漂移 {pct(c['sa']['mean'])}（t {num(c['sa']['t'])}），"
              f"按日聚类 t {num(c['dayt'])}，不重叠 {c['si']['n']:,}/{st['n']:,} 笔"
              f"（t {num(c['si']['t'])}），分年 {same}/{len(yrs)} 年方向一致")
        print(f"     判定（题面门槛，{tier}）：均值 {abs(st['mean']):.2f}% 对门槛 "
              f"{MULT * (COST_TAKER if tier == 'taker' else COST_MAKER):.2f}% 已经过了，"
              f"差的全在 |t| 上（{abs(st['t']):.2f} vs {TMIN:.0f}）")
    else:
        print("\n  D. 也没有哪一组在「剔漂移 + 按日聚类 + 不重叠」之后还同向站得住。")

    print("\n  E. 一句话：")
    if not passed:
        print("     8 个信号 + 实盘交叉验证，没有一个同时过「2×成本 + |t|>2」。")
    else:
        np_ = sorted({c["name"] for c in passed})
        n_rob = len({(c["name"], c["lab"]) for c in rob})
        n_all = len({(c["name"], c["lab"]) for c in passed})
        print(f"     题面门槛下有 {n_all} 组过线（{', '.join(np_)}）；"
              f"把「同一天多币齐发」合并成 1 个观测后，")
        if rob:
            print(f"     只剩 {n_rob} 组还站得住（见 B）。真正的结论落在这里，"
                  f"其余过线都是重复计数撑起来的。")
        else:
            print("     一组都不剩 —— 先当「值得用独立样本再验一次」，不要直接上实盘。")

    ok_check = "完全一致" if CHECK["bad"] == 0 else f"有 {CHECK['bad']} 处不一致"
    print(f"\n  [自检] 抽检 {CHECK['n']} 笔，入场价/入场时刻/毛收益与原始数组{ok_check}")
    print("  [口径提醒] 毛收益是纯价格、不带杠杆、未计资金费（funding 信号 carry 单列参考）；")
    print("            6 个币的同期信号高度相关，只看合并 t 会高估显著性；")
    print("            未模拟成交滑点恶化、未模拟同时持仓的名额/保证金约束。")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
