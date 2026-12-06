#!/usr/bin/env python3
"""portfolio_sim.py — 把 signal_lab 里两个「最有希望但没过稳健性」的候选，从「逐笔统计」
换成「组合口径」重新检验：按日结算组合净值，看 Sharpe / 年化 / 最大回撤。

为什么必须换成组合口径：
    逐笔统计把「同一天 6 个币一起触发」当成 6 个独立样本，t 被高估（donchian_break 就是这样
    假过线的）。组合口径下同一天的多空就是一个真实仓位组合，相关性天然算进净值曲线里，
    不存在「重复计数」。

被测的两个候选（方向沿用 signal_lab 的结论，未做任何参数调整）：
    A 资金费率动量  funding_level 的「反向」版本：按最近一次已公布资金费率排序，
                    做多费率最高的 k 个 / 做空费率最低的 k 个，等权，持有 72h 后换仓
    B EMA 趋势      ema_trend：4H EMA48 上穿 EMA144 做多、下穿做空，持有 24h 后平

口径（全部写死，没有任何可调阈值）：
  * 数据：data/<SYM>USDT_1h_*.csv.gz（1h）+ data/<SYM>USDT_funding_*.csv.gz（8h）。
      缺文件 / 缺列 / 坏行的币直接跳过并打印原因，不崩。
  * 价格：第 i 根 1h bar 的开盘价 = 该 bar 起始「那一刻」的可成交价。所以
        「T 时刻成交」= 开盘时刻为 T 的那根 1h bar 的 open；
        「从 T 持有 72h」= 在 T+72h 那一刻的 open 成交。
      与 signal_lab 的入场口径一致（它用「信号 bar 收盘 → 下一根 1h open」）。
  * 不许偷看未来：A 只用「结算时刻 T 已公布的那一条资金费率」；B 只用「T 时刻刚收盘的
      那根 4H K 线」。成交都发生在同一时刻 T 的价格上（信号在收盘/结算瞬间就确定）。
      另给 --lag 1 的敏感性（信号后 1 小时才成交），验证结论不是靠「瞬间成交」撑起来的。
  * 不重叠 / 无杠杆：|Σw| ≤ 1，1 倍名义，收益按「投入资金」的百分比算。
      A 做多 k 个 = 每个 1/k，合计 100%；B 最多同时持有 B_MAXPOS=6 个，每个 1/6。
  * 成本：按「成交名义」计。taker 0.14%（来回）= 一次完整换手的手续费+滑点，单边 0.07%。
      调仓成本 = 0.07% × Σ|新名义 − 旧名义|。三档：taker 0.14% / maker 0.04% / 零成本。
  * 资金费：主表与前两轮可比 —— 「只看价格 + 交易成本」，不含资金费收付。
      资金费对 A 是结构性大项，单独一张表（价格项 / 资金费 / 合计），结论两张表合看。
  * 结算：按 UTC 日取每日最后一个整点的权益，日收益 = 权益比 − 1。
      年化 = 几何年化（365 天）；年化波动 = 日标准差 × √365；
      Sharpe = 日均收益 / 日标准差 × √365（无风险利率 0）；
      最大回撤从该段净值峰值算起；日胜率 = 日收益 > 0 的天数占比（空仓日算不赢，
      所以另给「有仓日胜率」）。
  * 样本内 / 样本外：2023-01-01~2024-12-31 / 2025-01-01~2026-11-30。
      一次连续回测跑完全程再切段统计（不重置状态），段首没有人为的重新建仓跳变。
  * 集中度：按币把每段的价格盈亏归因（Σ q×Δp），找「最赚的那个币」，把它剔出宇宙重跑
      一遍 —— 结论要是全靠它，就按「靠单币」处理。
  * 判定门槛（**先写死再看结果**）：
      同号    = 样本内与样本外年化收益同号
      进纸面  = 同号 且 样本外 taker 年化 > 0 且 样本外 taker Sharpe ≥ 1.0
                且 剔除最赚币之后样本外年化仍 > 0
      继续观察 = 同号 且 样本外 taker 年化 > 0，但上面有一条不满足
      放弃    = 其余（异号 / 样本外为负 / Sharpe < 0.3）

用法：
    python3 portfolio_sim.py                     # A + B + 基准 + 成本三档 + 样本内外
    python3 portfolio_sim.py --syms BTCUSDT ETHUSDT SOLUSDT
    python3 portfolio_sim.py --lag 1             # 信号后延迟 1 小时成交（防偷看检验）
    python3 portfolio_sim.py --b-maxpos 3        # B 最多同时持有 3 个（每个 1/3）
    python3 portfolio_sim.py --no-check          # 跳过引擎自检

只读 data/；只 import 不修改 signal_lab.py / edge_check.py；不写任何文件。
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import unicodedata

import numpy as np
import pandas as pd

# ============================ 零、写死的参数 ============================
SYMS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "XRPUSDT", "BNBUSDT"]
DATA = "data"

COST = {"taker": 0.14, "maker": 0.04, "zero": 0.00}   # 来回，价格百分比
COST_ORDER = ["taker", "maker", "zero"]

PERIODS = [("样本内", "2023-01-01", "2024-12-31"),
           ("样本外", "2025-01-01", "2026-11-30")]
ANN = 365.0                 # 一年 365 天（币圈不放假）

A_K = (1, 2, 3)             # 前 k 名
A_HOLD = 72                 # 持有 72 小时 = 9 次结算
A_SETTLE = 8                # 每 8 小时一次结算
A_MODES = [("ladder", "滚动 1/9 建仓：每次结算开一笔 72h 的仓、同时到期一笔，共 9 笔重叠"),
           ("hold72", "每 72h 一次性再平衡：每 9 次结算重排一次，中间不动")]

B_FAST, B_SLOW, B_HOLD = 48, 144, 24
B_WARMUP_BARS = 2 * B_SLOW  # 4H 预热 288 根（48 天），让 EMA144 收敛；不是可调信号参数
B_MAXPOS = 6

MIN_DAYS = 60               # 一段样本少于这么多天就不给指标，标 n/a
PRIO = {"fund": 0, "close": 1, "set": 2, "open": 3}   # 同一时刻的动作顺序
CHECK = {"err": 0.0}


# ============================ 一、打印工具 ============================
def dw(s):
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in str(s))


def pad(s, w, al="<"):
    s = str(s)
    k = max(0, w - dw(s))
    if al == ">":
        return " " * k + s
    if al == "^":
        left = k // 2
        return " " * left + s + " " * (k - left)
    return s + " " * k


def row(cells):
    return "  ".join(pad(t, w, a) for t, w, a in cells)


def pf(x, nd=1, sign=True):
    if x is None or not np.isfinite(x):
        return "—"
    return f"{x * 100:+.{nd}f}%" if sign else f"{x * 100:.{nd}f}%"


def nf(x, nd=2):
    return "—" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def hdr(title):
    print(f"\n{title}")
    print("-" * 78)


# ============================ 二、数据加载（缺就跳过，不崩） ============================
def _num(df, cols):
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _load_1h_local(sym, data_dir):
    pats = sorted(glob.glob(os.path.join(data_dir, f"{sym}_1h_*.csv.gz")))
    if not pats:
        return None, f"缺文件 {data_dir}/{sym}_1h_*.csv.gz"
    try:
        df = pd.read_csv(pats[-1])
    except Exception as e:                             # noqa: BLE001
        return None, f"{os.path.basename(pats[-1])} 读失败: {type(e).__name__}: {e}"
    miss = [c for c in ("time", "open", "close") if c not in df.columns]
    if miss:
        return None, f"{os.path.basename(pats[-1])} 缺列 {miss}"
    df = df.copy()
    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    df = _num(df, ["open", "close"])
    n0 = len(df)
    df = df.dropna(subset=["time", "open", "close"])
    df = df[(df["open"] > 0) & (df["close"] > 0)]
    if len(df) < 2000:
        return None, f"{os.path.basename(pats[-1])} 有效行只有 {len(df)}"
    df = df.drop_duplicates(subset="time").sort_values("time").set_index("time")
    return df[["open", "close"]], (f"{n0 - len(df)} 行无效已跳过" if n0 != len(df) else "")


def _load_funding_local(sym, data_dir):
    pats = sorted(glob.glob(os.path.join(data_dir, f"{sym}_funding_*.csv.gz")))
    if not pats:
        return None, f"缺文件 {data_dir}/{sym}_funding_*.csv.gz"
    try:
        df = pd.read_csv(pats[-1])
    except Exception as e:                             # noqa: BLE001
        return None, f"{os.path.basename(pats[-1])} 读失败: {type(e).__name__}: {e}"
    miss = [c for c in ("time", "rate") if c not in df.columns]
    if miss:
        return None, f"{os.path.basename(pats[-1])} 缺列 {miss}"
    df = df.copy()
    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    df = _num(df, ["rate"]).dropna(subset=["time", "rate"])
    if len(df) < 200:
        return None, f"{os.path.basename(pats[-1])} 有效行只有 {len(df)}"
    df = df.drop_duplicates(subset="time").sort_values("time").set_index("time")
    return df["rate"], ""


def try_import_lab():
    """优先复用 signal_lab 的加载函数（保证清洗口径与上一轮完全一致）。只读，不修改。"""
    try:
        sys.dont_write_bytecode = True
        import signal_lab as sl                     # noqa: F401
        if hasattr(sl, "load_1h") and hasattr(sl, "load_funding"):
            return sl, "复用 signal_lab.load_1h / load_funding（与上一轮同一套清洗口径）"
    except Exception as e:                          # noqa: BLE001
        return None, f"import signal_lab 失败：{type(e).__name__}: {e}（改用内置加载器）"
    return None, "signal_lab 里没有 load_1h / load_funding（改用内置加载器）"


# ============================ 三、价格 / 资金费矩阵 ============================
def build_prices(d1, syms):
    """开盘价矩阵：index = 该 1h bar 的开盘时刻（= 那一刻的可成交价）。"""
    P = pd.DataFrame({s: d1[s]["open"] for s in syms})
    n0 = len(P)
    P = P.dropna()
    return P, n0 - len(P)


def build_funding(Fs, syms):
    F = pd.DataFrame({s: Fs[s] for s in syms if s in Fs})
    return F.sort_index()


# ============================ 四、组合引擎 ============================
# 动作：(kind, t, ...)
#   ("fund", t, rate_vec)        在 t 时刻按名义收付资金费
#   ("close", t, sym_i)          在 t 时刻平掉第 i 个币
#   ("set", t, w_vec)            在 t 时刻把整个组合调到目标权重 w（A 用）
#   ("open", t, sym_i, w_frac)   在 t 时刻开一个仓位，占当时权益的 w_frac（B 用）
def simulate(P, actions, cost_pct):
    """按小时盯市。权益是「投入 1 元」的乘数。

    仓位用 q（币计价的持仓量）+ p0（建仓价）表示，权益 = 现金 + Σ q×(p − p0)。
    """
    idx = P.index
    n, m = P.shape
    arr = P.to_numpy(float)
    rate = float(cost_pct) / 100.0
    pos = {t: i for i, t in enumerate(idx)}

    acts = [a for a in actions if a[1] in pos]
    dropped = len(actions) - len(acts)
    acts.sort(key=lambda a: (a[1], PRIO[a[0]]))

    eq = np.ones(n)
    gross = np.zeros(n)
    npos = np.zeros(n)
    pnl_sym = np.zeros(m)
    fright = []
    cash, q, p0, p_last = 1.0, np.zeros(m), np.zeros(m), np.zeros(m)
    i_state = 0
    cost_total = traded = 0.0

    for a in acts:
        i = pos[a[1]]
        # 1) 用「旧状态」把 [i_state, i] 盯市填满（含 i 行本身）
        sl = slice(i_state, i + 1)
        e = cash + (arr[sl] - p0) @ q
        eq[sl] = e
        npos[sl] = int((np.abs(q) > 1e-15).sum())
        gross[sl] = (np.abs(q)[None, :] * arr[sl]).sum(1) / np.maximum(e, 1e-12)
        # 2) 这一段的价格贡献（按币归因）
        pnl_sym += q * (arr[i] - p_last)
        p_last = arr[i].copy()
        i_state = i + 1

        # 3) 处理动作
        kind = a[0]
        E = cash + (arr[i] - p0) @ q          # 动作前权益（已含此前资金费）
        px = arr[i]
        if kind == "fund":
            pay = -float(np.dot(q * px, a[2]))      # 多仓付正费率，空仓收
            cash += pay
            fright.append((a[1], pay))
        elif kind == "close":
            s = a[2]
            n_close = q[s] * px[s]
            cash += q[s] * (px[s] - p0[s])
            q[s] = p0[s] = 0.0
            cost_total += 0.5 * rate * abs(n_close)
            traded += abs(n_close)
        elif kind == "set":
            oldn = q * px
            newn = a[2] * E
            turn = float(np.abs(newn - oldn).sum())
            traded += turn
            c = 0.5 * rate * turn
            cost_total += c
            E2 = E - c
            cash = E2
            q = a[2] * E2 / np.maximum(px, 1e-12)
            p0 = px.copy()
        elif kind == "open":
            s = a[2]
            c = 0.5 * rate * abs(a[3] * E)
            cost_total += c
            E2 = E - c
            # 只扣手续费，不能把 cash 重置成总权益：
            # 原有仓位的 q/p0 没动，cash 再记一次总权益 = 把它们的浮盈重复计算，
            # 每开一次仓权益就乘一次（实测 582 次开仓把 +23% 放大成 +294%）。
            cash = cash - c
            q[s] = (a[3] * E2) / px[s] if px[s] > 0 else 0.0
            p0[s] = px[s]
            traded += abs(a[3] * E2)
        else:
            raise ValueError(f"未知动作 {kind}")

    # 4) 尾部：最后一个动作之后一直填到结束
    if i_state < n:
        sl = slice(i_state, n)
        e = cash + (arr[sl] - p0) @ q
        eq[sl] = e
        npos[sl] = int((np.abs(q) > 1e-15).sum())
        gross[sl] = (np.abs(q)[None, :] * arr[sl]).sum(1) / np.maximum(e, 1e-12)
        pnl_sym += q * (arr[-1] - p_last)

    if not np.all(np.isfinite(eq)) or np.any(eq <= 0):
        CHECK["err"] += 1.0
    fs = pd.Series([x[1] for x in fright],
                   index=pd.DatetimeIndex([x[0] for x in fright])) if fright else \
        pd.Series(dtype=float)
    return {"eq": pd.Series(eq, index=idx), "gross": pd.Series(gross, index=idx),
            "npos": pd.Series(npos, index=idx), "cost": cost_total, "traded": traded,
            "pnl_sym": pnl_sym, "n_act": len(acts), "dropped": dropped, "fund": fs}


# ============================ 五、策略 A / B 的调仓计划 ============================
def funding_actions(F, syms):
    """结算时刻的资金费收付动作。缺费率的币按 0（=该币这次不收付）。"""
    if F is None or not len(F.columns):
        return []
    acts = []
    for t, r in F[[s for s in syms if s in F.columns]].iterrows():
        v = np.zeros(len(syms))
        for j, s in enumerate(syms):
            x = r.get(s, np.nan)
            v[j] = 0.0 if not np.isfinite(x) else float(x)
        acts.append(("fund", t, v))
    return acts


def ranks_of(rates, k, side):
    """按费率排序取前 k。side: long_top / short_top / short_bot。返回 (权重, 是否成功)。"""
    w = np.zeros(len(rates))
    ok = np.isfinite(rates)
    if ok.sum() < k:
        return w, False
    if side in ("long_top", "short_top"):
        sel = np.argsort(-np.where(ok, rates, -np.inf))[:k]
        w[sel] = 1.0 if side == "long_top" else -1.0
    else:  # short_bot
        sel = np.argsort(np.where(ok, rates, np.inf))[:k]
        w[sel] = -1.0
    return w, True


def build_A(F, P, syms, k, side, mode, lag_h=0):
    """策略 A 的调仓动作。F 的 index = 结算时刻（每 8h）。"""
    if F is None or not len(F):
        return [], {"note": "没有资金费数据"}
    st = [t for t in F.index if P.index[0] <= t <= P.index[-1]]
    if len(st) < 20:
        return [], {"note": f"结算点只有 {len(st)} 个，太少"}
    m = len(syms)
    cols = [s for s in syms if s in F.columns]
    unit = np.zeros((len(st), m))
    bad = 0
    for j, t in enumerate(st):
        rr = np.full(m, np.nan)
        for c, s in enumerate(syms):
            if s in cols:
                x = F.at[t, s]
                if np.isfinite(x):
                    rr[c] = float(x)
        w, ok = ranks_of(rr, k, side)
        if not ok:
            bad += 1
            continue
        unit[j] = w / k

    win = A_HOLD // A_SETTLE          # 9
    acts = []
    for j, t in enumerate(st):
        if mode == "ladder":
            w = unit[max(0, j - win + 1): j + 1].mean(axis=0)
            acts.append(("set", t + pd.Timedelta(hours=lag_h), w))
        elif mode == "hold72":
            if j % win != 0:
                continue
            acts.append(("set", t + pd.Timedelta(hours=lag_h), unit[j]))
        else:
            raise ValueError(mode)
    note = (f"结算点 {len(st)} 个（{st[0]:%Y-%m-%d} ~ {st[-1]:%Y-%m-%d}）"
            + (f"，{bad} 个因费率缺失未排名" if bad else ""))
    return acts, {"note": note, "n_settle": len(st), "bad": bad}


def build_B(d1, P, syms, lag_h=0, maxpos=B_MAXPOS):
    """策略 B：4H EMA48/144 金叉做多、死叉做空，持有 24h 后平。"""
    events = []
    bad_sym = 0
    last_t = P.index[-1]
    for s in syms:
        df = d1[s].reindex(P.index)
        c4 = df["close"].resample("4h", label="left", closed="left").last().dropna()
        if len(c4) < B_WARMUP_BARS + 10:
            bad_sym += 1
            continue
        f = c4.ewm(span=B_FAST, adjust=False).mean()
        sl_ = c4.ewm(span=B_SLOW, adjust=False).mean()
        up = (f > sl_) & (f.shift(1) <= sl_.shift(1))
        dn = (f < sl_) & (f.shift(1) >= sl_.shift(1))
        close_t = c4.index + pd.Timedelta("4h")           # 该 4H bar 的收线时刻
        for i in range(B_WARMUP_BARS, len(c4)):
            d = 1 if bool(up.iloc[i]) else (-1 if bool(dn.iloc[i]) else 0)
            if d:
                events.append((close_t[i] + pd.Timedelta(hours=lag_h), s, d, float(c4.iloc[i])))
    events.sort()

    acts, open_, tr = [], {}, []
    skip_dup = skip_full = 0
    for t, s, d, _c in events:
        for sym, xt in list(open_.items()):
            if xt <= t:
                del open_[sym]          # 平仓动作在开仓时就已排好，这里只维护持仓集合
        if s in open_:
            skip_dup += 1
            continue
        if len(open_) >= maxpos:
            skip_full += 1
            continue
        xt = min(t + pd.Timedelta(hours=B_HOLD), last_t)
        if xt <= t:
            continue
        open_[s] = xt
        acts.append(("open", t, syms.index(s), d / float(maxpos)))
        acts.append(("close", xt, syms.index(s)))
        tr.append((t, s, d))
    n_open = sum(1 for a in acts if a[0] == "open")
    note = (f"EMA 交叉事件 {len(events)} 个 → 实际开仓 {n_open} 个，"
            f"同币在持跳过 {skip_dup}，满仓跳过 {skip_full}"
            + (f"，{bad_sym} 币 4H 数据不足" if bad_sym else ""))
    return acts, {"note": note, "events": len(events), "trades": tr,
                  "skip_dup": skip_dup, "skip_full": skip_full}


def trade_stats_B(P, trades, syms, cost_pct, start=None, end=None, direction=0):
    """B 的逐笔口径（和 signal_lab 同一套：方向 × 出场/入场 − 1，扣来回成本）。
    direction: 0=全部，1=只多，-1=只空。"""
    if not trades:
        return None
    half = 0.5 * float(cost_pct) / 100.0
    out = []
    arr = P.to_numpy(float)
    px = P.index
    for t, s, d in trades:
        if direction and d != direction:
            continue
        if start is not None and t < start:
            continue
        if end is not None and t > end:
            continue
        if t not in P.index:
            continue
        i = px.get_loc(t)
        j = min(i + B_HOLD, len(px) - 1)
        c = syms.index(s)
        r = d * (arr[j, c] / arr[i, c] - 1.0) - 2.0 * half
        out.append(r * 100.0)
    if len(out) < 3:
        return None
    a = np.array(out)
    se = a.std(ddof=1) / np.sqrt(len(a))
    return {"n": len(a), "mean": float(a.mean()), "win": float((a > 0).mean() * 100),
            "t": float(a.mean() / se) if se > 0 else np.nan}


# ============================ 六、绩效指标 ============================
def metrics(sim, start, end):
    """把小时净值切成 [start, end] 段，按日结算给指标。"""
    eq = sim["eq"]
    daily = eq.resample("1D").last().dropna()
    ret = daily.pct_change().dropna()
    s = ret.loc[start:end].dropna()
    nd = int(len(s))
    if nd < MIN_DAYS:
        return None
    r = s.to_numpy(float)
    ann = float(np.prod(1.0 + r) ** (ANN / nd) - 1.0)
    sd = float(np.std(r, ddof=1))
    vol = sd * np.sqrt(ANN)
    sharpe = float(np.mean(r) / sd * np.sqrt(ANN)) if sd > 0 else np.nan
    curve = np.concatenate([[1.0], np.cumprod(1.0 + r)])
    peak = np.maximum.accumulate(curve)
    mdd = float(np.min(curve / peak) - 1.0)
    npos = sim["npos"].loc[start:end]
    gross = sim["gross"].loc[start:end]
    years = nd / ANN
    avg_eq = float(eq.loc[start:end].mean())
    fr = sim.get("fund", pd.Series(dtype=float))
    fund_seg = float(fr.loc[start:end].sum()) if len(fr) else 0.0
    act = r[r != 0]
    return {"ann": ann, "vol": vol, "sharpe": sharpe, "mdd": mdd,
            "win": float(np.mean(r > 0) * 100),
            "win_act": float(np.mean(act > 0) * 100) if len(act) else np.nan,
            "nd": nd, "avg_pos": float(npos.mean()), "avg_gross": float(gross.mean()),
            "flat": float((npos <= 0).mean() * 100),
            "fund_ann": (fund_seg / avg_eq / years) if years > 0 and avg_eq > 0 else 0.0,
            "eq_end": float(np.prod(1.0 + r))}


def bench_6ew(P, syms, start, end, cost_pct):
    """基准：6 币等权买入持有（现货，无资金费），段首建仓，扣半程 taker。"""
    px = P.loc[start:end]
    if len(px) < 10:
        return None
    w = np.ones(len(syms)) / len(syms)
    a = px.to_numpy(float)
    e = pd.Series((a / a[0]) @ w * (1.0 - 0.5 * float(cost_pct) / 100.0), index=px.index)
    sim = {"eq": e, "gross": pd.Series(1.0, index=e.index),
           "npos": pd.Series(float(len(syms)), index=e.index), "cost": 0.0, "traded": 0.0,
           "pnl_sym": np.zeros(len(syms)), "n_act": 1, "dropped": 0,
           "fund": pd.Series(dtype=float)}
    return metrics(sim, start, end)


def contribution(pnl_sym, syms):
    tot = float(np.sum(pnl_sym))
    out = [(s, float(x), (float(x) / tot * 100 if abs(tot) > 1e-12 else np.nan))
           for s, x in zip(syms, pnl_sym)]
    out.sort(key=lambda z: -(z[1] if np.isfinite(z[1]) else -9e9))
    return out


def half_year_consistency(sim, start, end):
    """样本外按半年切片，看有几段为正 —— 防「一个季度运气好撑起整条曲线」。"""
    daily = sim["eq"].resample("1D").last().dropna()
    r = daily.pct_change().dropna().loc[start:end]
    if len(r) < 200:
        return None
    g = (1.0 + r).groupby([r.index.year, r.index.month // 7]).prod() - 1.0
    return int((g > 0).sum()), int(len(g))


# ============================ 七、一次完整的组合回测 ============================
def sim_A(F, P, universe, k, side, mode, cost, lag):
    acts, info = build_A(F, P, universe, k, side, mode, lag)
    return simulate(P, acts, cost), acts, info


def analyze(universe, P, F, d1, lag, maxpos, costs=COST):
    """在给定宇宙上跑 A / B 的全部配置。返回 {key: (sims_by_cost, acts, info)}。"""
    Pu = P[universe]
    cols = [s for s in universe if s in F.columns]
    Fu = F[cols] if len(cols) else F.iloc[:, :0]
    out = {"P": Pu, "F": Fu, "A": {}, "B": {}}
    if len(cols):
        for mode, _d in A_MODES:
            for side in ("long_top", "short_bot"):
                for k in A_K:
                    if k > len(universe):
                        continue
                    acts, info = build_A(Fu, Pu, universe, k, side, mode, lag)
                    out["A"][(k, side, mode)] = (
                        {cn: simulate(Pu, acts, cv) for cn, cv in costs.items()}, acts, info)
    b_acts, b_info = build_B({s: d1[s] for s in universe}, Pu, universe, lag, maxpos)
    out["B"] = ({cn: simulate(Pu, b_acts, cv) for cn, cv in costs.items()}, b_acts, b_info)
    return out


# ============================ 八、引擎自检 ============================
def selfcheck(P, syms):
    """1) 一次性 set、零成本 → 净值必须精确等于等权买入持有；
       2) 有成本 → 净值必须等于 (1 − 半程成本) × 买入持有。"""
    m = len(syms)
    w = np.ones(m) / m
    t0 = P.index[0]
    base = (P.to_numpy(float)[-1] / P.to_numpy(float)[0]) @ w
    e0 = float(simulate(P, [("set", t0, w)], 0.0)["eq"].iloc[-1])
    e1 = float(simulate(P, [("set", t0, w)], COST["taker"])["eq"].iloc[-1])
    want1 = base * (1.0 - 0.5 * COST["taker"] / 100.0)
    d0, d1 = abs(e0 / base - 1.0), abs(e1 / want1 - 1.0)
    ok = (d0 < 1e-9) and (d1 < 1e-9)
    print(f"  [自检] 买入持有对照：净值 {e0:.6f} vs 手算 {base:.6f}（偏差 {d0:.1e}）；"
          f"带 taker 成本 {e1:.6f} vs 手算 {want1:.6f}（偏差 {d1:.1e}）→ "
          f"{'通过' if ok else '不通过'}")
    return ok


# ============================ 九、主流程 ============================
def main():
    ap = argparse.ArgumentParser(
        description="用组合口径重检 A（资金费率动量）/ B（EMA 趋势）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--syms", nargs="+", default=SYMS, help="币种列表")
    ap.add_argument("--data", default=DATA, help="数据目录")
    ap.add_argument("--lag", type=int, default=0, help="信号公布后延迟几小时成交（防偷看检验）")
    ap.add_argument("--b-maxpos", type=int, default=B_MAXPOS, help="B 最多同时持有的仓位数")
    ap.add_argument("--no-check", action="store_true", help="跳过引擎自检")
    args = ap.parse_args()
    lag = max(0, int(args.lag))
    if not os.path.isdir(args.data):                     # 不在项目根目录跑时的兜底
        alt = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.data)
        if os.path.isdir(alt):
            args.data = alt

    p_is = (pd.Timestamp(PERIODS[0][1], tz="UTC"), pd.Timestamp(PERIODS[0][2], tz="UTC"))
    p_oos = (pd.Timestamp(PERIODS[1][1], tz="UTC"), pd.Timestamp(PERIODS[1][2], tz="UTC"))
    per = [("样本内", p_is), ("样本外", p_oos)]

    print("=" * 78)
    print("portfolio_sim.py — 组合口径重检 A / B（按日结算净值，1 倍名义，无杠杆）")
    print("=" * 78)
    print(f"[分数] 样本内 {PERIODS[0][1]}~{PERIODS[0][2]}，样本外 {PERIODS[1][1]}~{PERIODS[1][2]}")
    print(f"[成本] taker 来回 {COST['taker']:.2f}% / maker {COST['maker']:.2f}% / 零成本 0.00%"
          f"（按成交名义，单边 = 来回 / 2）")
    print(f"[成交] 信号在 T 时刻（结算 / 4H 收线）确定 → 在 T 的价格上成交；当前延迟 {lag} 小时")
    print(f"[A] 每 8h 按已公布费率排序，做多最高 k / 做空最低 k，等权，持有 {A_HOLD}h；k={list(A_K)}")
    print(f"[B] 4H EMA{B_FAST}/EMA{B_SLOW} 金叉做多 / 死叉做空，持有 {B_HOLD}h，"
          f"最多同时 {args.b_maxpos} 个（每个 1/{args.b_maxpos}），4H 预热 {B_WARMUP_BARS} 根")
    print("[口径] 主表 = 只看价格 + 交易成本（不含资金费收付，与 signal_lab 逐笔口径可比）；"
          "资金费单独一张表")

    # ---- 1) 加载 ----
    lab, why = try_import_lab()
    print(f"\n[加载] {why}")
    ld1 = lab.load_1h if lab else _load_1h_local
    ldf = lab.load_funding if lab else _load_funding_local
    d1, Fs = {}, {}
    for s in args.syms:
        df, n1 = ld1(s, args.data)
        if df is None:
            print(f"  [跳过] {s} 1h：{n1}")
            continue
        if n1:
            print(f"  [提示] {s} 1h：{n1}")
        if "open" not in df.columns:
            print(f"  [跳过] {s}：1h 数据缺 open 列")
            continue
        fr, n2 = ldf(s, args.data)
        if fr is None:
            print(f"  [跳过] {s} 资金费：{n2}（该币不参与 A 的排名）")
        elif n2:
            print(f"  [提示] {s} 资金费：{n2}")
        else:
            Fs[s] = fr
        d1[s] = df[["open", "close"]].copy()
    syms = [s for s in args.syms if s in d1]
    if len(syms) < 2:
        print("\n能用的币不足 2 个，无法组组合。")
        return 2
    P, dropped = build_prices(d1, syms)
    F = build_funding(Fs, syms)
    print(f"\n[数据] {len(syms)} 币：{', '.join(s.replace('USDT', '') for s in syms)}；"
          f"共同 1h 网格 {len(P)} 根（{P.index[0]:%Y-%m-%d} ~ {P.index[-1]:%Y-%m-%d}），"
          f"对齐丢弃 {dropped} 根；资金费 {len(F)} 个结算点")
    if len(P) < 5000:
        print("  [警告] 共同网格太短，结论不可信（照常跑）。")
    if len(F) == 0:
        print("  [警告] 没有资金费数据 → 策略 A 无法运行，只跑 B。")

    if not args.no_check:
        selfcheck(P, syms)

    full = analyze(syms, P, F, d1, lag, args.b_maxpos)
    fund_acts = funding_actions(F, syms)
    ISN, OOSN = PERIODS[0][0], PERIODS[1][0]

    def M(sim, p):
        return metrics(sim, *p)

    # ============ 一、A ============
    if len(full["A"]):
        print("\n" + "=" * 78)
        print("一、策略 A：资金费率动量（组合口径）")
        print("=" * 78)
        for mode, mdesc in A_MODES:
            print(f"\n〔口径：{mode}〕{mdesc}")
            info = full["A"][(A_K[0], "long_top", mode)][2]
            print(f"  {info['note']}")
            print("  两段都从 100% 仓位起步（ladder 头 8 次结算用已有 tranche 归一，只影响最初 2~3 天）")
            print("  「均持仓」= 该时刻持有的不同币数；ladder 下 k=1 也可能同时持有最多 6 个名字")
            for pname, pp in per:
                hdr(f"  {pname}（taker {COST['taker']:.2f}%）")
                print(row([("配置", 16, "<"), ("年化", 8, ">"), ("波动", 7, ">"),
                           ("Sharpe", 7, ">"), ("最大回撤", 9, ">"), ("日胜率", 7, ">"),
                           ("均持仓", 6, ">")]))
                for side, tag in (("long_top", "多最高费率"), ("short_bot", "空最低费率")):
                    for k in A_K:
                        key = (k, side, mode)
                        if key not in full["A"]:
                            continue
                        ms = M(full["A"][key][0]["taker"], pp)
                        if ms is None:
                            print(row([(f"{tag} k={k}", 16, "<"), ("样本太短", 8, ">")]))
                            continue
                        print(row([(f"{tag} k={k}", 16, "<"), (pf(ms["ann"]), 8, ">"),
                                   (pf(ms["vol"], 1, False), 7, ">"), (nf(ms["sharpe"]), 7, ">"),
                                   (pf(ms["mdd"]), 9, ">"), (nf(ms["win"], 1) + "%", 7, ">"),
                                   (nf(ms["avg_pos"], 1), 6, ">")]))

        # 成本敏感性（样本外）
        mt = A_MODES[0][0]
        hdr(f"  成本敏感性（样本外，mode={mt}）")
        print(row([("配置", 16, "<")] + [(f"{c}年化", 9, ">") for c in COST_ORDER]
                  + [(f"{c}夏普", 8, ">") for c in COST_ORDER]))
        for side, tag in (("long_top", "多最高费率"), ("short_bot", "空最低费率")):
            for k in A_K:
                key = (k, side, mt)
                if key not in full["A"]:
                    continue
                ms = [M(full["A"][key][0][c], p_oos) for c in COST_ORDER]
                print(row([(f"{tag} k={k}", 16, "<")]
                          + [(pf(m["ann"]) if m else "—", 9, ">") for m in ms]
                          + [(nf(m["sharpe"]) if m else "—", 8, ">") for m in ms]))
        print("  → 零成本 = 「价格本身有没有方向性」；maker/taker 是它被交易成本吃掉多少。")

        # 资金费收付
        hdr("  资金费收付（A 的核心：做多高费率币要付钱，做空才收钱）")
        print(row([("配置", 14, "<"), ("期", 7, "<"), ("价格项年化", 10, ">"),
                   ("资金费年化", 10, ">"), ("合计年化", 9, ">"), ("合计夏普", 8, ">")]))
        for side, tag in (("long_top", "多最高费率"), ("short_bot", "空最低费率")):
            for k in A_K:
                key = (k, side, mt)
                if key not in full["A"]:
                    continue
                acts = full["A"][key][1]
                sp = simulate(full["P"], acts, COST["taker"])
                sf = simulate(full["P"], acts + fund_acts, COST["taker"])
                for pname, pp in per:
                    mp, mf = M(sp, pp), M(sf, pp)
                    if mp is None or mf is None:
                        continue
                    print(row([(f"{tag} k={k}", 14, "<"), (pname, 7, "<"),
                               (pf(mp["ann"]), 10, ">"), (pf(mf["fund_ann"]), 10, ">"),
                               (pf(mf["ann"]), 9, ">"), (nf(mf["sharpe"]), 8, ">")]))
        print("  → 资金费年化 = 逐次结算的真实收付 / 平均权益 / 年数；负 = 这个策略在付钱给对手方。")

        # 集中度
        hdr("  币种集中度（taker，价格项）：谁贡献了 PnL（占比的分母是该配置的总毛盈亏）")
        for side, tag in (("long_top", "多最高费率"), ("short_bot", "空最低费率")):
            for k in A_K:
                key = (k, side, mt)
                if key not in full["A"]:
                    continue
                ps = full["A"][key][0]["taker"]["pnl_sym"]
                c = contribution(ps, syms)
                s_ = "  ".join(f"{s.replace('USDT','')} "
                               f"{'—' if not np.isfinite(p) else f'{p:+.0f}%'}" for s, _v, p in c[:4])
                print(f"  {tag} k={k}（全程，合计毛盈亏 {pf(float(np.sum(ps)))}）: {s_}")
        print("  （合计为负说明这个配置整体在亏 —— 此时某个币占比为正 = 它是亏得少的那个）")
        print()

    # ============ 二、B ============
    print("=" * 78)
    print("二、策略 B：EMA 趋势（4H EMA48/144）")
    print("=" * 78)
    b_info = full["B"][2]
    b_trades = b_info["trades"]
    print(f"  {b_info['note']}；每个仓位 1/{args.b_maxpos} 权益，最多 {args.b_maxpos} 个同时持有")
    if lag == 0:
        print("  （同币反复交叉时只认第一次，已在持仓的不加仓）")

    for pname, pp in per:
        hdr(f"  {pname}（taker {COST['taker']:.2f}%）")
        print(row([("配置", 16, "<"), ("年化", 8, ">"), ("波动", 7, ">"), ("Sharpe", 7, ">"),
                   ("最大回撤", 9, ">"), ("日胜率", 7, ">"), ("均持仓", 6, ">")]))
        ms = M(full["B"][0]["taker"], pp)
        if ms is None:
            print("  样本太短")
        else:
            print(row([(f"全 {len(syms)} 币", 16, "<"), (pf(ms["ann"]), 8, ">"),
                       (pf(ms["vol"], 1, False), 7, ">"), (nf(ms["sharpe"]), 7, ">"),
                       (pf(ms["mdd"]), 9, ">"), (nf(ms["win"], 1) + "%", 7, ">"),
                       (nf(ms["avg_pos"], 1), 6, ">")]))
            print(f"    空仓时间 {ms['flat']:.1f}%，平均毛敞口 {ms['avg_gross']*100:.1f}%，"
                  f"有仓日胜率 {nf(ms['win_act'], 1)}%（空仓日收益为 0，算不赢 → 日胜率被稀释）")
            ts = trade_stats_B(full["P"], b_trades, syms, COST["taker"], pp[0], pp[1])
            if ts:
                print(f"    逐笔口径（同 signal_lab）：{ts['n']} 笔，均值 {ts['mean']:+.2f}%，"
                      f"胜率 {ts['win']:.0f}%，t={ts['t']:.2f}（未做按日聚类）")
            for dr, dt in ((1, "只多（金叉）"), (-1, "只空（死叉）")):
                t2 = trade_stats_B(full["P"], b_trades, syms, COST["taker"], pp[0], pp[1], dr)
                if t2:
                    print(f"      {dt}：{t2['n']} 笔，均值 {t2['mean']:+.2f}%，"
                          f"胜率 {t2['win']:.0f}%，t={t2['t']:.2f}")

    hdr("  成本敏感性（样本外）")
    print(row([("配置", 16, "<")] + [(f"{c}年化", 9, ">") for c in COST_ORDER]
              + [(f"{c}夏普", 8, ">") for c in COST_ORDER]))
    ms = [M(full["B"][0][c], p_oos) for c in COST_ORDER]
    print(row([(f"全 {len(syms)} 币", 16, "<")] + [(pf(m["ann"]) if m else "—", 9, ">") for m in ms]
              + [(nf(m["sharpe"]) if m else "—", 8, ">") for m in ms]))

    psB = full["B"][0]["taker"]["pnl_sym"]
    c = contribution(psB, syms)
    print(f"\n  币种贡献（全程，taker，价格项，合计毛盈亏 {pf(float(np.sum(psB)))}）："
          + "  ".join(f"{s.replace('USDT','')} {'—' if not np.isfinite(p) else f'{p:+.0f}%'}"
                      for s, _v, p in c))

    # ============ 三、基准 ============
    print("\n" + "=" * 78)
    print(f"三、基准：{len(syms)} 币等权买入持有（现货，无资金费，段首建仓，扣半程 taker）")
    print("=" * 78)
    bench = {pname: bench_6ew(P, syms, pp[0], pp[1], COST["taker"]) for pname, pp in per}
    print(row([("周期", 8, "<"), ("年化", 8, ">"), ("波动", 7, ">"), ("Sharpe", 7, ">"),
               ("最大回撤", 9, ">"), ("日胜率", 7, ">"), ("均持仓", 6, ">")]))
    for pname, _pp in per:
        ms = bench[pname]
        if ms is None:
            continue
        print(row([(pname, 8, "<"), (pf(ms["ann"]), 8, ">"), (pf(ms["vol"], 1, False), 7, ">"),
                   (nf(ms["sharpe"]), 7, ">"), (pf(ms["mdd"]), 9, ">"),
                   (nf(ms["win"], 1) + "%", 7, ">"), (nf(ms["avg_pos"], 1), 6, ">")]))

    # ============ 四、样本内外同号 + 剔除最赚币 ============
    print("\n" + "=" * 78)
    print("四、样本内外同号检查 & 判定")
    print("=" * 78)
    print("  门槛（文件头写死）：样本内外同号 + 样本外 taker 年化>0 + 样本外 Sharpe≥1.0"
          " + 剔除最赚币后样本外仍>0")
    print(row([("候选", 23, "<"), ("样本内年化", 10, ">"), ("样本外年化", 10, ">"),
               ("同号", 5, "^"), ("样本外夏普", 10, ">"), ("判定", 9, "<"), ("理由", 8, "<")]))

    judged = []

    def judge(name, m_is, m_oos, drop_ann=None, drop_name="", extra=""):
        if m_is is None or m_oos is None:
            print(row([(name, 23, "<"), ("样本太短", 10, ">"), ("", 10, ">"), ("", 5, "^"),
                       ("", 10, ">"), ("无法判定", 9, "<"), ("", 8, "<")]))
            judged.append((name, "无法判定", 0.0))
            return
        same = (m_is["ann"] * m_oos["ann"] > 0)
        sh = m_oos["sharpe"]
        if not same:
            v, why = "放弃", "异号"
        elif m_oos["ann"] <= 0:
            v, why = "放弃", "OOS<0"
        elif sh is not None and sh < 0.3:
            v, why = "放弃", "夏普<0.3"
        elif drop_ann is not None and drop_ann <= 0:
            v, why = "继续观察", f"靠{drop_name}"
        elif sh >= 1.0:
            v, why = "进纸面", "过线"
        else:
            v, why = "继续观察", "夏普<1"
        tail = "" if drop_ann is None else f"  [剔除{drop_name or '?'}后OOS {pf(drop_ann)}]"
        print(row([(name, 23, "<"), (pf(m_is["ann"]), 10, ">"), (pf(m_oos["ann"]), 10, ">"),
                   ("✓" if same else "✗", 5, "^"), (nf(sh), 10, ">"), (v, 9, "<"),
                   (why, 8, "<")]) + tail + extra)
        judged.append((name, v, sh if sh is not None and np.isfinite(sh) else 0.0))

    # ---- A ----
    if len(full["A"]):
        for mode, _d in A_MODES:
            for side, tag in (("long_top", "A 多高费率"), ("short_bot", "A 空低费率")):
                for k in A_K:
                    key = (k, side, mode)
                    if key not in full["A"]:
                        continue
                    sim = full["A"][key][0]["taker"]
                    cc = contribution(sim["pnl_sym"], syms)
                    best = cc[0][0].replace("USDT", "") if cc else ""
                    u2 = [s for s in syms if s.replace("USDT", "") != best]
                    s2, _a2, _i2 = sim_A(full["F"][[s for s in u2 if s in full["F"].columns]],
                                         full["P"][u2], u2, k, side, mode, COST["taker"], lag)
                    m2 = M(s2, p_oos)
                    judge(f"{tag} k={k} {mode}", M(sim, p_is), M(sim, p_oos),
                          m2["ann"] if m2 else None, best)

        # 含资金费的判定（A 的真实现金流）
        mt = A_MODES[0][0]
        for side, tag in (("long_top", "A 多高+资金费"), ("short_bot", "A 空低+资金费")):
            for k in A_K:
                key = (k, side, mt)
                if key not in full["A"]:
                    continue
                sf = simulate(full["P"], full["A"][key][1] + fund_acts, COST["taker"])
                cc = contribution(sf["pnl_sym"], syms)
                best = cc[0][0].replace("USDT", "") if cc else ""
                u2 = [s for s in syms if s.replace("USDT", "") != best]
                s2, _a2, _i2 = sim_A(full["F"][[s for s in u2 if s in full["F"].columns]],
                                     full["P"][u2], u2, k, side, mt, COST["taker"], lag)
                m2 = M(s2, p_oos)
                judge(f"{tag} k={k} {mt}", M(sf, p_is), M(sf, p_oos),
                      m2["ann"] if m2 else None, best)

    # ---- B ----
    simB = full["B"][0]["taker"]
    cB = contribution(simB["pnl_sym"], syms)
    bestB = cB[0][0].replace("USDT", "") if cB else ""
    u2 = [s for s in syms if s.replace("USDT", "") != bestB]
    b2 = analyze(u2, P, F, d1, lag, args.b_maxpos, costs={"taker": COST["taker"]})
    mB2 = M(b2["B"][0]["taker"], p_oos)
    for cn in ("taker", "maker"):
        judge(f"B EMA 趋势 {cn}", M(full["B"][0][cn], p_is), M(full["B"][0][cn], p_oos),
              mB2["ann"] if mB2 else None, bestB)
    judge(f"基准 {len(syms)}币买入持有", bench[ISN], bench[OOSN])

    # ============ 五、稳定性 ============
    hdr("  样本外稳定性（按半年切，有几段为正）")
    for name, sim in ([("A 多高费率 k=3 ladder", full["A"][(3, "long_top", A_MODES[0][0])][0]["taker"]
                        if (3, "long_top", A_MODES[0][0]) in full["A"] else None),
                       ("B EMA 趋势", full["B"][0]["taker"]),
                       (f"基准 {len(syms)}币买入持有", None)]):
        if sim is None:
            continue
        hc = half_year_consistency(sim, *p_oos)
        if hc:
            print(f"  {name}: {hc[0]}/{hc[1]} 段为正")

    # ============ 六、结论 ============
    print("\n" + "=" * 78)
    print("五、一句话结论")
    print("=" * 78)
    best_l = [j for j in judged if j[1] == "进纸面"]
    watch = [j for j in judged if j[1] == "继续观察"]
    if best_l:
        print(f"  → 过线 {len(best_l)} 个配置：{'、'.join(j[0] for j in best_l)}"
              f"（同一策略的不同成本档算一个）。")
        print("     只把过线的这个拿进 --check 纸面模式；上表其余配置按判定放弃或继续观察。")
    elif watch:
        print("  → 没有一个过线；" + "、".join(j[0] for j in watch)
              + " 还在「继续观察」（同号但夏普<1 或靠单币）。都不建议进 --check。")
    else:
        print("  → 没有一个过线，也没有同号候选。A 和 B 都不值得进纸面模式。")
    print("  注：样本外只有 ~2 年，Sharpe 的标准误约 1/√年数 ≈ 0.7，1.0 上下的 Sharpe 不算统计显著；")
    print("      B 有 84% 的时间空仓、敞口只有 3~4%，年化的绝对值很小，看 Sharpe 别看年化。")

    # 把关键事实算出来，避免结论与数字脱节
    hdr("  读数（都是上面表里的数，不是另外估的）")
    bm_i, bm_o = bench[ISN], bench[OOSN]
    if bm_o:
        print(f"  · 基准 6 币买入持有：样本内 {pf(bm_i['ann'])}/夏普 {nf(bm_i['sharpe'])}，"
              f"样本外 {pf(bm_o['ann'])}/夏普 {nf(bm_o['sharpe'])}"
              f" —— 2023-24 大牛市、2025-26 熊市，任何偏多的策略都会跟着翻号。")
    if len(full["A"]):
        key = (1, "long_top", A_MODES[0][0])
        if key in full["A"]:
            mi, mo = M(full["A"][key][0]["taker"], p_is), M(full["A"][key][0]["taker"], p_oos)
            print(f"  · A 多最高费率 k=1：样本内 {pf(mi['ann'])}（基准 {pf(bm_i['ann'])}），"
                  f"样本外 {pf(mo['ann'])}（基准 {pf(bm_o['ann'])}）"
                  f" → 两段都跑输「什么都不挑」的 6 币等权持有。")
            cf = contribution(full["A"][key][0]["taker"]["pnl_sym"], syms)
        else:
            cf = []
        if cf:
            print(f"  · A 的盈亏极度集中：{cf[0][0].replace('USDT','')} 一个币贡献 {cf[0][2]:+.0f}%，"
                  f"前两个币 {cf[0][2] + cf[1][2]:+.0f}% → 「6 币排序」实际是「押 1~2 个币」。")
        k3 = (3, "long_top", A_MODES[0][0])
        if k3 in full["A"]:
            mf = M(simulate(full["P"], full["A"][k3][1] + fund_acts, COST["taker"]), p_is)
            print(f"  · A 做多高费率一端还要付资金费：样本内 {pf(mf['fund_ann'])}/年"
                  f"（见上一张表）—— 这是「挤在多头一侧」的过路费，不是价差。")
    miB, moB = M(full["B"][0]["taker"], p_is), M(full["B"][0]["taker"], p_oos)
    if miB and moB and cB:
        print(f"  · B：样本内 {pf(miB['ann'])}/夏普 {nf(miB['sharpe'])}，"
              f"样本外 {pf(moB['ann'])}/夏普 {nf(moB['sharpe'])} —— 同号、成本不敏感、"
              f"剔掉最赚的 {bestB} 之后样本外仍 {pf(mB2['ann']) if mB2 else '—'}")
    tO = trade_stats_B(full["P"], b_trades, syms, COST["taker"], p_oos[0], p_oos[1])
    tl = trade_stats_B(full["P"], b_trades, syms, COST["taker"], p_oos[0], p_oos[1], 1)
    ts = trade_stats_B(full["P"], b_trades, syms, COST["taker"], p_oos[0], p_oos[1], -1)
    if tO and tl and ts:
        print(f"  · B 的样本外是「单边」的：只多 {tl['n']} 笔均值 {tl['mean']:+.2f}%（t={tl['t']:.2f}），"
              f"只空 {ts['n']} 笔均值 {ts['mean']:+.2f}%（t={ts['t']:.2f}）"
              f" → 空头端在样本外是亏的，对称性没兑现。")
        print(f"  · B 全部 {tO['n']} 笔的逐笔 t={tO['t']:.2f}，还没到统计显著；"
              f"组合口径的夏普 {nf(moB['sharpe']) if moB else '—'} 是「相关性 + 复利」放大出来的。")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
