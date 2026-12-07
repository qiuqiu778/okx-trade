"""指标插件：把 OKX 指标列表里的指标做成「一个指标 = 一个投票」。

为什么要有这一层：之前 m15_sig 把 7 个指标写死在代码里（EMA12/48、MACD、RSI、
ADX方向、布林位置、1H方向、量能），想换一个指标就要改信号代码、还要重跑回测。
现在每个指标是一个独立函数 + 一个投票函数，**策略只是「选哪些指标、给多少权重、
几个同意才开仓」的配置**——这就是「根据实时指标指定开单策略」的落点。

全部指标只用**已收线**的 15m K 线计算，滑窗计算天然无未来数据（有 causality 测试）。
列名约定沿用 m15_sig.build 的 o/h/l/c/v，方便回测和实盘共用同一份代码。

覆盖的指标（OKX 指标设置里的那一套）：
  主图   MA EMA WMA VWMA BOLL SAR 超级趋势 唐奇安通道 VWAP 包络线 AVL 均线斜率
  副图   VOL MACD KDJ SKDJ RSI StochRSI OBV MFI SAR CCI WR ROC MTM PSY DMI ADX
         ATR SMI TSI RVI QQE Mass index KST BBP NVI PMO RCI ribbon EMV PVT VR BRAR
  交易   OI / 多空比 / 主动买卖 / CVD 在 flow.py（盘口级数据，单独采集）
"""
import numpy as np
import pandas as pd

# ---------------- 基础工具 ----------------
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def sma(s, n):
    return s.rolling(n).mean()


def wma(s, n):
    """加权移动平均（向量化：滚动 apply 在 7 万根上要几秒，卷积是毫秒级）。"""
    w = np.arange(1, n + 1, dtype=float)
    w /= w.sum()
    arr = np.asarray(s, dtype=float)
    out = np.full(len(arr), np.nan)
    if len(arr) >= n:
        out[n - 1:] = np.convolve(arr, w[::-1], mode="valid")
    return pd.Series(out, index=s.index)


def vwma(c, v, n):
    return (c * v).rolling(n).sum() / v.rolling(n).sum().replace(0, np.nan)


def atr(h, l, c, n=14):
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def boll(c, n=20, k=2.0):
    mid = sma(c, n)
    sd = c.rolling(n).std()
    up, lo = mid + k * sd, mid - k * sd
    pctb = (c - lo) / (up - lo).replace(0, np.nan)
    return mid, up, lo, pctb, (up - lo) / mid.replace(0, np.nan)


def rsi(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return (100 - 100 / (1 + up / dn.replace(0, np.nan))).fillna(50)


def macd(c, fast=12, slow=26, sig=9):
    dif = ema(c, fast) - ema(c, slow)
    dea = ema(dif, sig)
    return dif, dea, dif - dea


def dmi(h, l, c, n=14):
    up, dn = h.diff(), -l.diff()
    plus = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=h.index)
    minus = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=h.index)
    a = atr(h, l, c, n)
    pdi = 100 * plus.ewm(alpha=1 / n, adjust=False).mean() / a
    mdi = 100 * minus.ewm(alpha=1 / n, adjust=False).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return pdi, mdi, dx.ewm(alpha=1 / n, adjust=False).mean().fillna(0)


def kdj(h, l, c, n=9, k_n=3, d_n=3):
    hh, ll = h.rolling(n).max(), l.rolling(n).min()
    rsv = ((c - ll) / (hh - ll).replace(0, np.nan) * 100).fillna(50)
    k = rsv.ewm(alpha=1 / k_n, adjust=False).mean()
    d = k.ewm(alpha=1 / d_n, adjust=False).mean()
    return k, d, 3 * k - 2 * d


def stochrsi(c, n=14, k_n=3, d_n=3):
    r = rsi(c, n)
    lo, hi = r.rolling(n).min(), r.rolling(n).max()
    st = (r - lo) / (hi - lo).replace(0, np.nan) * 100
    k = st.fillna(50).ewm(alpha=1 / k_n, adjust=False).mean()
    d = k.ewm(alpha=1 / d_n, adjust=False).mean()
    return k, d


def cci(h, l, c, n=20):
    tp = (h + l + c) / 3
    m = sma(tp, n)
    md = (tp - m).abs().rolling(n).mean()
    return (tp - m) / (0.015 * md.replace(0, np.nan))


def wr(h, l, c, n=14):
    hh, ll = h.rolling(n).max(), l.rolling(n).min()
    return -100 * (hh - c) / (hh - ll).replace(0, np.nan)


def psy(c, n=12):
    up = (c.diff() > 0).astype(float)
    return up.rolling(n).mean() * 100


def smi(h, l, c, n=10, k_n=3, d_n=3):
    hh, ll = h.rolling(n).max(), l.rolling(n).min()
    mid = (hh + ll) / 2
    rng = (hh - ll).replace(0, np.nan)
    raw = (c - mid) / (rng / 2)
    k = raw.ewm(alpha=1 / k_n, adjust=False).mean()
    return k.fillna(0), k.ewm(alpha=1 / d_n, adjust=False).mean()


def tsi(c, long_n=25, short_n=13):
    m = c.diff()
    num = ema(ema(m, long_n), short_n)
    den = ema(ema(m.abs(), long_n), short_n)
    return 100 * num / den.replace(0, np.nan)


def rvi(o, h, l, c, n=10):
    num = sma(c - o, n)
    den = sma(h - l, n)
    return num / den.replace(0, np.nan)


def mass_index(h, l, n=25, n2=9):
    r = ema(h - l, n) / ema(ema(h - l, n), n).replace(0, np.nan)
    return r.rolling(n2).sum()


def pmo(c, fast=35, slow=20, sig=10):
    roc1 = c.pct_change()
    p = 100 * ema(ema(roc1, fast), slow)
    return p, ema(p, sig)


def emv(h, l, v, n=14):
    mid = (h + l) / 2
    dm = mid - mid.shift(1)
    box = (v / 1e6) / (h - l).replace(0, np.nan)
    return sma(dm / box.replace(0, np.nan), n)


def pvt(c, v):
    return ((c.pct_change().fillna(0) * v).cumsum())


def obv(c, v):
    return (np.sign(c.diff().fillna(0)) * v).cumsum()


def mfi(h, l, c, v, n=14):
    tp = (h + l + c) / 3
    mf = tp * v
    d = tp.diff()
    pos = mf.where(d > 0, 0.0).rolling(n).sum()
    neg = mf.where(d < 0, 0.0).rolling(n).sum()
    return 100 - 100 / (1 + pos / neg.replace(0, np.nan))


def vr(c, v, n=26):
    d = c.diff()
    up = v.where(d > 0, 0.0).rolling(n).sum()
    dn = v.where(d < 0, 0.0).rolling(n).sum()
    eq = v.where(d == 0, 0.0).rolling(n).sum()
    return (up + eq / 2) / (dn + eq / 2).replace(0, np.nan) * 100


def brar(h, l, c, o, n=26):
    ar = (h - o).rolling(n).sum() / (o - l).rolling(n).sum().replace(0, np.nan) * 100
    br = (h - c.shift(1)).rolling(n).sum() / (c.shift(1) - l).rolling(n).sum().replace(0, np.nan) * 100
    return ar, br


def nvi(c, v):
    r = 1 + (c.pct_change().fillna(0) * (v.diff() < 0).astype(float))
    return r.cumprod()


def kst(c, rocs=(10, 15, 20, 30), smas=(10, 10, 10, 15), sig=9):
    v = sum(sma((c / c.shift(n) - 1) * 100, m) for n, m in zip(rocs, smas))
    return v, sma(v, sig)


def rci_like(c, n):
    """RCI（顺位相关系数）的向量化近似：价格与时间的相关系数。

    真 RCI 要算 Spearman 秩相关，滚动 rank 太慢（12 币 × 7 万根要几分钟）。
    这里用 Pearson 相关代替：RCI 的用途是「趋势单调性」，两者符号和大小高度一致。
    """
    t = pd.Series(np.arange(len(c), dtype=float), index=c.index)
    cm, tm = sma(c, n), sma(t, n)
    cov = sma(c * t, n) - cm * tm
    sc = c.rolling(n).std(ddof=0)
    st = t.rolling(n).std(ddof=0)
    return (cov / (sc * st).replace(0, np.nan)).fillna(0)


def qqe(c, rsi_n=14, smooth=5, sf=4.236):
    """QQE：RSI 平滑后套一条 ATR 追踪线，线上=多。"""
    r = rsi(c, rsi_n)
    rs = ema(r, smooth)
    atr_r = rs.diff().abs().ewm(alpha=1 / 14, adjust=False).mean() * sf
    trail = np.zeros(len(rs))
    long = np.ones(len(rs), dtype=bool)
    prev = rs.iloc[0]
    for i in range(len(rs)):
        v = rs.iloc[i]
        if np.isnan(v):
            trail[i] = 0
            continue
        if long[i - 1] if i else True:
            prev = max(prev - atr_r.iloc[i] if np.isfinite(atr_r.iloc[i]) else prev, v - atr_r.iloc[i]
                       if np.isfinite(atr_r.iloc[i]) else v)
            if v < prev:
                long[i] = False
                prev = v + (atr_r.iloc[i] if np.isfinite(atr_r.iloc[i]) else 0)
        else:
            prev = min(prev + atr_r.iloc[i] if np.isfinite(atr_r.iloc[i]) else prev,
                       v + atr_r.iloc[i] if np.isfinite(atr_r.iloc[i]) else v)
            if v > prev:
                long[i] = True
                prev = v - (atr_r.iloc[i] if np.isfinite(atr_r.iloc[i]) else 0)
        trail[i] = prev
    return pd.Series(long.astype(float), index=c.index), pd.Series(trail, index=c.index)


def sar(h, l, af0=0.02, af_max=0.2):
    """抛物线转向：返回 1=上升趋势 / -1=下降趋势。"""
    hh, ll = h.values, l.values
    n = len(hh)
    out = np.ones(n)
    if n < 3:
        return pd.Series(out, index=h.index)
    up = True
    ep = hh[0]
    af = af0
    s = ll[0]
    for i in range(1, n):
        s = s + af * (ep - s)
        if up:
            if ll[i] < s:
                up, s, ep, af = False, max(hh[max(0, i - 1)], hh[i]), ll[i], af0
            elif hh[i] > ep:
                ep, af = hh[i], min(af + af0, af_max)
        else:
            if hh[i] > s:
                up, s, ep, af = True, min(ll[max(0, i - 1)], ll[i]), hh[i], af0
            elif ll[i] < ep:
                ep, af = ll[i], min(af + af0, af_max)
        out[i] = 1 if up else -1
    return pd.Series(out, index=h.index)


def supertrend(h, l, c, n=10, mult=3.0):
    """超级趋势：ATR 通道方向，1=多头 / -1=空头。"""
    a = atr(h, l, c, n).values
    hl2 = ((h + l) / 2).values
    cc = c.values
    n_ = len(cc)
    ub = hl2 + mult * a
    lb = hl2 - mult * a
    dirn = np.ones(n_)
    fu, fl = ub.copy(), lb.copy()
    for i in range(1, n_):
        fu[i] = ub[i] if (ub[i] < fu[i - 1] or cc[i - 1] > fu[i - 1]) else fu[i - 1]
        fl[i] = lb[i] if (lb[i] > fl[i - 1] or cc[i - 1] < fl[i - 1]) else fl[i - 1]
        if dirn[i - 1] > 0:
            dirn[i] = -1 if cc[i] < fl[i] else 1
        else:
            dirn[i] = 1 if cc[i] > fu[i] else -1
    return pd.Series(dirn, index=c.index)


def chandelier(h, l, c, n=22, mult=3.0):
    """Chandelier Exit（LeBeau）：多止损 = 最高价 − mult×ATR，空止损 = 最低价 + mult×ATR。

    单向棘轮：多头时止损只抬不降，空头只降不抬；收盘跌破（涨破）就翻向。
    返回方向 1/-1，和超级趋势同结构，可直接当投票用。
    """
    a = atr(h, l, c, n).values
    hh = h.rolling(n).max().values
    ll = l.rolling(n).min().values
    cc = c.values
    n_ = len(cc)
    out = np.ones(n_)
    dirn = 1
    lp, sp = -np.inf, np.inf
    for i in range(1, n_):
        ls = hh[i] - mult * a[i]
        ss = ll[i] + mult * a[i]
        if dirn > 0:
            lp = ls if not np.isfinite(lp) else max(lp, ls)
            if cc[i] < lp:
                dirn, sp = -1, ss
        else:
            sp = ss if not np.isfinite(sp) else min(sp, ss)
            if cc[i] > sp:
                dirn, lp = 1, ls
        out[i] = dirn
    return pd.Series(out, index=c.index)


def donchian(h, l, n=20):
    return h.rolling(n).max(), l.rolling(n).min()


def slope(c, n=20, look=5):
    """均线斜率（归一化到价格的比例），正=上升。"""
    e = ema(c, n)
    return (e - e.shift(look)) / look / c


def build(df, htf=None, htf4=None):
    """把原始 OHLCV 变成指标表。df 需要 open/high/low/close/volume，索引 UTC。"""
    d = df.rename(columns={"open": "o", "high": "h", "low": "l", "close": "c", "volume": "v"})
    F = {}
    o, h, l, c, v = d["o"], d["h"], d["l"], d["c"], d["v"]
    F.update(o=o, h=h, l=l, c=c, v=v)
    F["atr"] = atr(h, l, c)
    F["atr_pct"] = F["atr"] / c
    for n in (5, 10, 20, 50, 100):
        F[f"ma{n}"] = sma(c, n)
        F[f"ema{n}"] = ema(c, n)
    F["wma20"] = wma(c, 20)
    F["vwma20"] = vwma(c, v, 20)
    F["vwap20"] = vwma(c, v, 20)
    F["boll_mid"], F["boll_up"], F["boll_lo"], F["boll_pctb"], F["boll_bw"] = boll(c)
    F["env_up"] = F["ema20"] * 1.02
    F["env_lo"] = F["ema20"] * 0.98
    F["avl"] = sma((h + l + c) / 3, 13)
    F["don_up"], F["don_lo"] = donchian(h, l, 20)
    F["sar"] = sar(h, l)
    F["st"] = supertrend(h, l, c)
    F["chand"] = chandelier(h, l, c)
    F["slope20"] = slope(c, 20, 5)
    F["rsi"] = rsi(c)
    F["macd_dif"], F["macd_dea"], F["macd_hist"] = macd(c)
    F["kdj_k"], F["kdj_d"], F["kdj_j"] = kdj(h, l, c)
    F["skdj_k"], F["skdj_d"] = kdj(h, l, c, 9, 5, 5)[:2]
    F["stochrsi_k"], F["stochrsi_d"] = stochrsi(c)
    F["cci"] = cci(h, l, c)
    F["wr"] = wr(h, l, c)
    F["roc"] = c.pct_change(12)
    F["mtm"] = c - c.shift(10)
    F["psy"] = psy(c)
    F["pdi"], F["mdi"], F["adx"] = dmi(h, l, c)
    F["smi_k"], F["smi_d"] = smi(h, l, c)
    F["tsi"] = tsi(c)
    F["rvi"] = rvi(o, h, l, c)
    F["qqe"], F["qqe_trail"] = qqe(c)
    F["mass"] = mass_index(h, l)
    F["kst"], F["kst_sig"] = kst(c)
    F["bbp"] = (h - ema(c, 13)) - (ema(c, 13) - l)
    F["nvi"] = nvi(c, v)
    F["pmo"], F["pmo_sig"] = pmo(c)
    F["rci9"] = rci_like(c, 9)
    F["rci20"] = rci_like(c, 20)
    F["rci45"] = rci_like(c, 45)
    F["emv"] = emv(h, l, v)
    F["pvt"] = pvt(c, v)
    F["obv"] = obv(c, v)
    F["mfi"] = mfi(h, l, c, v)
    F["vr"] = vr(c, v)
    F["ar"], F["br"] = brar(h, l, c, o)
    F["vol_r"] = v / sma(v, 20).replace(0, np.nan)
    if htf is None or htf4 is None:
        o1 = d.resample("1h").agg({"o": "first", "h": "max", "l": "min",
                                   "c": "last", "v": "sum"}).dropna()
        F["htf"] = np.sign(ema(o1["c"], 20) - ema(o1["c"], 50)).shift(1).reindex(
            c.index, method="ffill").fillna(0)
        o4 = d.resample("4h").agg({"o": "first", "h": "max", "l": "min",
                                   "c": "last", "v": "sum"}).dropna()
        F["htf4"] = np.sign(ema(o4["c"], 12) - ema(o4["c"], 48)).shift(1).reindex(
            c.index, method="ffill").fillna(0)
    else:
        F["htf"] = pd.Series(float(htf), index=c.index)
        F["htf4"] = pd.Series(float(htf4), index=c.index)
    return F


# ---------------- 投票层 ----------------
def _sign(x, lo=0.0, hi=0.0):
    """大于 hi 记 +1，小于 lo 记 -1，中间弃权。"""
    return pd.Series(np.where(x > hi, 1.0, np.where(x < lo, -1.0, 0.0)),
                     index=x.index).fillna(0.0)


def _break(c, up, lo):
    """突破型投票：收盘价站上上轨 +1，跌破下轨 -1，中间弃权。"""
    return pd.Series(np.where(c > up, 1.0, np.where(c < lo, -1.0, 0.0)),
                     index=c.index).fillna(0.0)


def _cross(a, b):
    d = a - b
    return pd.Series(np.where(d > 0, 1.0, np.where(d < 0, -1.0, 0.0)),
                     index=a.index).fillna(0.0)


# name -> (分组, 权重, 计算函数 F -> 序列, 说明)
VOTES = {
    # 趋势
    "ema_cross": ("trend", 1.2, lambda F: _cross(F["ema20"], F["ema50"]), "EMA20/50 方向"),
    "ma_cross": ("trend", 0.8, lambda F: _cross(F["ma20"], F["ma50"]), "MA20/50 方向"),
    "wma20": ("trend", 0.6, lambda F: _sign(F["c"] - F["wma20"]), "价格 vs WMA20"),
    "vwap": ("trend", 0.8, lambda F: _sign(F["c"] - F["vwap20"]), "价格 vs 20 根 VWAP"),
    "boll_pos": ("trend", 0.6, lambda F: _sign(F["boll_pctb"], 0.5, 0.5), "布林位置 >0.5"),
    "donchian": ("trend", 1.0, lambda F: _break(F["c"], F["don_up"].shift(1),
                                                F["don_lo"].shift(1)), "唐奇安突破"),
    "sar": ("trend", 1.0, lambda F: F["sar"], "抛物转向"),
    "st": ("trend", 1.2, lambda F: F["st"], "超级趋势"),
    "chandelier": ("trend", 1.0, lambda F: F["chand"], "Chandelier 通道"),
    "slope": ("trend", 1.0, lambda F: _sign(F["slope20"]), "EMA20 斜率"),
    "avl": ("trend", 0.5, lambda F: _sign(F["c"] - F["avl"]), "价格 vs AVL"),
    "env": ("trend", 0.6, lambda F: _break(F["c"], F["env_up"], F["env_lo"]), "包络线突破"),
    # 动量
    "macd": ("momentum", 1.0, lambda F: _sign(F["macd_hist"]), "MACD 柱"),
    "pmo": ("momentum", 0.8, lambda F: _cross(F["pmo"], F["pmo_sig"]), "PMO 与信号线"),
    "tsi": ("momentum", 0.8, lambda F: _sign(F["tsi"]), "TSI"),
    "roc": ("momentum", 0.6, lambda F: _sign(F["roc"]), "ROC12"),
    "mtm": ("momentum", 0.6, lambda F: _sign(F["mtm"]), "MTM10"),
    "kst": ("momentum", 0.6, lambda F: _cross(F["kst"], F["kst_sig"]), "KST"),
    "bbp": ("momentum", 0.6, lambda F: _sign(F["bbp"]), "多空力量 BBP"),
    "smi": ("momentum", 0.6, lambda F: _cross(F["smi_k"], F["smi_d"]), "SMI"),
    "rci": ("momentum", 0.8, lambda F: _sign(F["rci9"] + F["rci20"] + F["rci45"]), "RCI 带"),
    "qqe": ("momentum", 0.8, lambda F: F["qqe"], "QQE 趋势"),
    # 摆动（区间市用反向）
    "rsi": ("osc", 0.6, lambda F: _sign(F["rsi"], 48, 52), "RSI14"),
    "kdj": ("osc", 0.6, lambda F: _cross(F["kdj_k"], F["kdj_d"]), "KDJ"),
    "skdj": ("osc", 0.5, lambda F: _cross(F["skdj_k"], F["skdj_d"]), "SKDJ"),
    "stochrsi": ("osc", 0.5, lambda F: _sign(F["stochrsi_k"], 45, 55), "StochRSI"),
    "cci": ("osc", 0.6, lambda F: _sign(F["cci"]), "CCI20"),
    "wr": ("osc", 0.5, lambda F: _sign(F["wr"], -50, -50), "威廉指标"),
    "psy": ("osc", 0.4, lambda F: _sign(F["psy"], 45, 55), "心理线"),
    # 量能
    "obv": ("volume", 0.6, lambda F: _sign(F["obv"] - F["obv"].shift(10)), "OBV 10 根斜率"),
    "mfi": ("volume", 0.6, lambda F: _sign(F["mfi"], 45, 55), "资金流 MFI"),
    "pvt": ("volume", 0.5, lambda F: _sign(F["pvt"] - F["pvt"].shift(10)), "PVT 斜率"),
    "nvi": ("volume", 0.4, lambda F: _sign(F["nvi"] - F["nvi"].shift(10)), "NVI 斜率"),
    "vr": ("volume", 0.4, lambda F: _sign(F["vr"], 95, 105), "成交量比率"),
    "brar": ("volume", 0.4, lambda F: _sign(F["ar"], 95, 105), "BRAR/AR"),
    "vol_r": ("volume", 0.4, lambda F: np.sign(F["vol_r"] - 1.3) * np.sign(F["c"].pct_change()),
              "放量方向"),
    "emv": ("volume", 0.4, lambda F: _sign(F["emv"]), "简易波动 EMV"),
}

GROUP_NAMES = {"trend": "趋势", "momentum": "动量", "osc": "摆动", "volume": "量能"}


def vote_frame(F, enabled=None):
    """所有（或指定的）指标逐 bar 的投票矩阵：行=指标，列=bar。"""
    names = list(enabled or VOTES.keys())
    cols = []
    for k in names:
        col = np.asarray(VOTES[k][2](F).values, dtype=float)
        cols.append(np.nan_to_num(col, nan=0.0, posinf=0.0, neginf=0.0))
    return names, np.vstack(cols)


def score_series(F, enabled=None, weights=None, flip=None):
    """加权得分序列：Σ w·v / Σ w（在 [-1,1] 之间），用于回测和实盘共用。"""
    names, M = vote_frame(F, enabled)
    w = np.array([(weights or {}).get(k, VOTES[k][1]) for k in names], dtype=float)
    flip = flip or {}
    for i, k in enumerate(names):
        if flip.get(k):
            M[i] = -M[i]
    valid = (M != 0)
    num = (M * w[:, None]).sum(axis=0)
    den = (valid * w[:, None]).sum(axis=0)
    den = np.where(den == 0, np.nan, den)
    return names, num / den, valid.sum(axis=0), w


def side_array(F, cfg):
    """回测用：逐 bar 生成开仓方向（不含未来数据，与实盘 evaluate 同一套逻辑）。"""
    names, sc, nvalid, w = score_series(F, cfg.get("enabled"), cfg.get("weights"),
                                        cfg.get("flip"))
    thr = float(cfg.get("score_thr", 0.5))
    min_votes = int(cfg.get("min_votes", 3))
    atr_pct = F["atr_pct"].values
    adx = F["adx"].values
    h4 = F["htf4"].values
    n = len(sc)
    side = np.zeros(n)
    ok = (np.isfinite(sc) & np.isfinite(atr_pct) & (atr_pct > 0)
          & (atr_pct <= float(cfg.get("max_atr_pct", 0.03)))
          & (nvalid >= min_votes))
    if cfg.get("adx_min"):
        ok &= np.isfinite(adx) & (adx > float(cfg["adx_min"]))
    if cfg.get("htf_mode") == "either":
        h1 = F["htf"].values
        ok &= ((h1 > 0) | (h4 > 0) | ((h1 < 0) & (h4 < 0)))
    elif cfg.get("htf4_align", True):
        ok &= (h4 != 0)
    side[ok & (sc >= thr) & (h4 > 0)] = 1
    side[ok & (sc <= -thr) & (h4 < 0)] = -1
    # 区间市（低 ADX）用摆动指标反向：这里不叠加，只做开关
    if cfg.get("hours"):
        hr = F["c"].index.hour.values
        side = side * np.where((hr >= cfg["hours"][0]) & (hr < cfg["hours"][1]), 1.0, 0.0)
    if cfg.get("hours_skip"):
        hr = F["c"].index.hour.values
        side = side * np.where(np.isin(hr, list(cfg["hours_skip"])), 0.0, 1.0)
    side[:250] = 0.0        # 预热期指标还没稳定，不出信号
    return side


def evaluate(F, cfg):
    """实盘用：判最后一根已收线 bar。返回 dict（字段和 m15_sig.evaluate 一致）。"""
    cfg = cfg or {}
    names, sc, nvalid, w = score_series(F, cfg.get("enabled"), cfg.get("weights"),
                                        cfg.get("flip"))
    i = -1
    s = float(sc[i]) if np.isfinite(sc[i]) else 0.0
    thr = float(cfg.get("score_thr", 0.5))
    min_votes = int(cfg.get("min_votes", 3))
    side = 0
    if nvalid[i] >= min_votes:
        if s >= thr:
            side = 1
        elif s <= -thr:
            side = -1
    ev = {"ok": False, "blocked": "", "side": side, "score": round(s * 10, 2),
          "valid": int(nvalid[i]), "need": int(min_votes), "detail": {},
          "adx": _f(F["adx"].iloc[i]), "vol_r": _f(F["vol_r"].iloc[i]),
          "atr": _f(F["atr"].iloc[i]), "atr_pct": _f(F["atr_pct"].iloc[i]),
          "bar_ts": int(F["c"].index[i].timestamp()),
          "bar_close_utc": F["c"].index[i].strftime("%Y-%m-%d %H:%M"),
          "price": _f(F["c"].iloc[i])}
    # 每个指标的票（正=多/负=空/0=弃权），日志和雷达都用它
    try:
        _, M = vote_frame(F, names)
        ev["detail"] = {k: int(M[j, i]) for j, k in enumerate(names)}
    except Exception:
        ev["detail"] = {}
    if side == 0:
        ev["blocked"] = "分数不足" if nvalid[i] >= min_votes else "有效票不足"
        return ev
    if cfg.get("adx_min") and not (np.isfinite(ev["adx"]) and ev["adx"] > float(cfg["adx_min"])):
        ev["blocked"] = "ADX<25"
        return ev
    if cfg.get("htf_mode") == "either":
        h1, h4 = float(F["htf"].iloc[i]), float(F["htf4"].iloc[i])
        if (side > 0 and not (h1 > 0 or h4 > 0)) or \
                (side < 0 and not (h1 < 0 or h4 < 0)):
            ev["blocked"] = "1H/4H都不符"
            return ev
    elif cfg.get("htf4_align", True):
        h4 = float(F["htf4"].iloc[i])
        if (side > 0 and h4 <= 0) or (side < 0 and h4 >= 0):
            ev["blocked"] = "4H方向不符"
            return ev
    hr = F["c"].index[i].hour
    if cfg.get("hours_skip") and hr in cfg["hours_skip"]:
        ev["blocked"] = "跳过时段"
        return ev
    if cfg.get("hours"):
        if not (cfg["hours"][0] <= hr < cfg["hours"][1]):
            ev["blocked"] = "时段外"
            return ev
    if not (np.isfinite(ev["atr_pct"]) and 0 < ev["atr_pct"] <= float(cfg.get("max_atr_pct", 0.03))):
        ev["blocked"] = "波动过大"
        return ev
    ev["ok"] = True
    return ev


def _f(x):
    try:
        x = float(x)
        return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None


# 默认策略：趋势组 + 动量组 + 量能组，权重用 VOTES 里的默认值
DEFAULT_CFG = {
    "enabled": ["ema_cross", "st", "donchian", "sar", "vwap", "slope",
                "macd", "pmo", "tsi", "rci", "qqe",
                "obv", "mfi"],
    "score_thr": 0.5,
    "min_votes": 5,
    "adx_min": 25.0,
    "htf4_align": True,
    "hours": (12, 22),
    "max_atr_pct": 0.03,
}
