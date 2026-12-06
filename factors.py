"""多因子打分：把「市场行为」拆成可比较的数，再横向排序。

关键思路是**横截面**：不给每只币设绝对阈值，而是问
「这个币今天在 50 个币里排第几」。市场整体涨跌会自动被抵消掉，
剩下的是相对强弱——这才是能持续赚钱的部分。

五个因子：
  trend      趋势位置   EMA48/EMA144 偏离 + 价格相对 EMA200
  momentum   动量       ROC24 与 RSI 偏离
  structure  结构       Donchian 通道内位置、高低点是否抬高
  volume     量能       近 20 根均量 / 近 60 根均量
  rs         相对强度   本币 30 根收益 - BTC 30 根收益

每个因子先在当前 universe 内做 z-score，再加权合成。
"""
import numpy as np
import pandas as pd


def _rsi(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).rolling(n).mean()
    dn = (-d.clip(upper=0)).rolling(n).mean()
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def _adx(df, n=14):
    h, l, c = df["high"], df["low"], df["close"]
    up = h.diff()
    dn = -l.diff()
    plus = np.where((up > dn) & (up > 0), up, 0.0)
    minus = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()],
                   axis=1).max(axis=1)
    atr = tr.rolling(n).mean()
    pdi = 100 * pd.Series(plus, index=df.index).rolling(n).mean() / atr
    mdi = 100 * pd.Series(minus, index=df.index).rolling(n).mean() / atr
    dx = (abs(pdi - mdi) / (pdi + mdi).replace(0, np.nan)) * 100
    return dx.rolling(n).mean().fillna(0)


def compute(df, atr_n=14):
    c, h, l, v = df["close"], df["high"], df["low"], df["volume"]
    price = float(c.iloc[-1])

    ema_f = c.ewm(span=48, adjust=False).mean()
    ema_s = c.ewm(span=144, adjust=False).mean()
    ema_l = c.ewm(span=200, adjust=False).mean()
    trend = float(ema_f.iloc[-1] / ema_s.iloc[-1] - 1.0) + \
            float(price / ema_l.iloc[-1] - 1.0) * 0.5

    roc24 = float(price / c.iloc[-25] - 1.0) if len(c) > 25 else 0.0
    rsi = float(_rsi(c).iloc[-1])
    momentum = roc24 + (rsi - 50) / 1000.0

    n = 55
    hh = float(h.rolling(n).max().shift(1).iloc[-1])
    ll = float(l.rolling(n).min().shift(1).iloc[-1])
    structure = float(np.clip((price - ll) / (hh - ll), 0, 1) * 2 - 1) if hh > ll else 0.0
    adx = float(_adx(df).iloc[-1])
    structure *= min(1.0, adx / 25.0)      # 无趋势时结构信号打折

    v20 = float(v.tail(20).mean())
    v60 = float(v.tail(60).mean())
    volume = float(np.log((v20 + 1e-9) / (v60 + 1e-9))) if v60 > 0 else 0.0

    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()],
                   axis=1).max(axis=1)
    atr = float(tr.rolling(atr_n).mean().iloc[-1])

    ret30 = float(price / c.iloc[-31] - 1.0) if len(c) > 31 else 0.0

    return {"price": price, "atr": atr, "trend": trend, "momentum": momentum,
            "structure": structure, "volume": volume, "ret30": ret30,
            "adx": adx, "bar": df.index[-1]}


def reversal(df, atr_n=14):
    """反转分：+1 = 强烈看多反转（超卖），-1 = 强烈看空反转（超买），0 = 无。

    和趋势分完全独立：趋势分问「它在往哪走」，反转分问「它是不是走过头了」。
    三个来源：
      ext      超买超卖   RSI 偏离 50 的程度
      stretch  乖离      价格离 48 均线多少个 ATR
      div      背离      创 12 根新高/新低但 RSI 没有同步
    低波动（ATR < 0.4%）时打折——没有波动就没有真正的超卖。
    """
    c, h, l = df["close"], df["high"], df["low"]
    price = float(c.iloc[-1])
    rsi = _rsi(c)
    r = float(rsi.iloc[-1])

    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()],
                   axis=1).max(axis=1)
    atr = float(tr.rolling(atr_n).mean().iloc[-1])
    if atr <= 0 or price <= 0:
        return 0.0

    ema = c.ewm(span=48, adjust=False).mean()
    stretch = float((price - ema.iloc[-1]) / atr)

    # RSI 28 → +1，RSI 72 → -1
    ext = float(np.clip(-(r - 50) / 22.0, -1, 1))
    st = float(np.clip(-stretch / 2.5, -1, 1))

    div = 0.0
    if len(c) >= 13:
        rsi_prev = rsi.iloc[-13:-1]
        if price <= float(l.tail(12).min()) + 1e-12 and r >= float(rsi_prev.min()):
            div = 0.5      # 价格新低、RSI 没新低 → 底背离
        elif price >= float(h.tail(12).max()) - 1e-12 and r <= float(rsi_prev.max()):
            div = -0.5     # 顶背离

    score = 0.55 * ext + 0.30 * st + 0.15 * div
    if atr / price < 0.004:
        score *= 0.5
    return float(np.clip(score, -1, 1))


# 4H 看结构，1H 看时机；权重合计 1.0
WEIGHTS = {"trend": 0.22, "momentum": 0.15, "structure": 0.11,
           "volume": 0.08, "rs": 0.18, "strend": 0.15, "smomo": 0.11}


def short_term(df1h):
    """短期（1 小时）指标：均线位置 + 近期动量。用于判断进场时机。"""
    c = df1h["close"]
    ef = c.ewm(span=12, adjust=False).mean()
    es = c.ewm(span=48, adjust=False).mean()
    strend = float(ef.iloc[-1] / es.iloc[-1] - 1.0)
    smomo = float(c.iloc[-1] / c.iloc[-13] - 1.0) if len(c) > 13 else 0.0
    return {"strend": strend, "smomo": smomo}


def _zscore(vals):
    a = np.asarray(vals, dtype=float)
    sd = a.std()
    if not np.isfinite(sd) or sd == 0:
        return np.zeros_like(a)
    return (a - a.mean()) / sd


def composite(rows, btc_ret30, weights=None):
    """给每行算综合分（z-score 加权和），原地写入 row['score'] 和因子明细。"""
    if not rows:
        return rows
    W = weights or WEIGHTS
    # 按权重表的键来算，缺字段按 0 处理——避免权重表和循环列表不同步
    for k in W:
        if k == "rs":
            vals = [float(r.get("ret30", 0.0)) - btc_ret30 for r in rows]
            for r, v in zip(rows, vals):
                r["rs_raw"] = float(v)   # 原始相对强度，条件打分要用符号
        else:
            vals = [float(r.get(k, 0.0)) for r in rows]
        zs = _zscore(vals)
        for r, z in zip(rows, zs):
            r.setdefault("z", {})[k] = float(z)

    for r in rows:
        r["score"] = float(sum(W[k] * r["z"].get(k, 0.0) for k in W))
    return rows


def breadth(rows):
    """市场宽度：多少比例的币在 0 上方（用 trend 原始值粗判）。"""
    if not rows:
        return 0.5
    return float(sum(1 for r in rows if r["trend"] > 0) / len(rows))
