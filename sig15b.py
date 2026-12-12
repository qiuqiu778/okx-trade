"""sig15b.py —— 15 分钟「策略信号库 v2」（25 个方案 → 可计算信号 + 共识层）。

和 m15_sig.py 的关系（不动 m15_sig，只新增这一个文件）：
  * m15_sig.sync15 = 现役 6 票同周期引擎（EMA12/48、MACD、ADX方向、布林位置、
    EMA200斜率、量能）+ 1H/4H 双向闸门 + RSI 不追高/不杀低门 + 3.5ATR 止损 / 3R 止盈。
  * sig15b        = 把用户给的 25 个方案拆成 19 个「单策略信号」，每个输出 +1/-1/0，
                    再做一层共识投票（need 票数 + 分市门槛 + RSI 门 + 1H/4H 闸门），
                    输出与 m15_sig.evaluate 兼容的 dict。

25 个方案 → 19 个可计算信号（其余是执行/展示口径，不是方向信号）：
    双动量共振            -> dual_mom              (hybrid)
    三重过滤动量趋势捕捉    -> triple_filter         (trend)
    双重通道动量突破        -> dual_channel          (trend)   Donchian20 + 肯特纳/ATR 通道
    BBW 估波曲线           -> bbw_squeeze           (trend)   BB 宽度 z 值收缩后张口
    RSI 均值回归           -> rsi_mr                (range)
    突破交易               -> breakout20            (trend)   20 根高/低 + 放量
    肯特纳通道             -> keltner               (trend)
    Aroon 趋势             -> aroon                 (trend)
    抛物线趋势（SAR）       -> sar                   (trend)
    布林带通道             -> bb_channel            (trend)
    波动率结构突破          -> vol_break             (trend)   ATR 收缩后突破
    累积 RSI               -> crsi                  (range)
    多因子趋势共振          -> multi_factor          (trend)   5 因子≥4
    趋势转折               -> trend_turn            (hybrid)  EMA200 斜率翻向
    强弱动能分布            -> strength_dist         (trend)   100 根区间位置 + 动量
    日内趋势               -> intraday_trend        (hybrid)  24h 动量 + 均线
    动能区间突破            -> range_break           (trend)   55 根区间突破
    左侧交易               -> left_side             (range)   贴布林外轨 + RSI 极值
    全维通道               -> all_channel           (trend)   布林/肯特纳/Donchian 三通道同向
  另外「多模态网格 / 指标库 / 多指标组合 / 择时趋势跟随 / ETH 全维通道」是执行或组合口径，
  已分别落到 grid 无关的通道/组合信号里；「趋势波动」= 波动率结构突破。

分市（regime）：adx ≥ trend_adx 且 |EMA48 的 20 根变化| > trend_slope_atr×ATR → 趋势市，
其余为震荡市。regime_mode 三档：
    off  —— 全部票都算（对照组）
    soft —— 逆市类别的票打 0.5 折（趋势市里均值回归票只值半票），need 不变
    hard —— 逆市类别的票直接不计，且趋势市用 need_trend、震荡市用 need_range

红线（和 m15_sig 一致）：只用已收线 bar（信号在 bar i 收盘成立，入场在 i+1 开盘），
不引用未来数据；所有指标都是因果的（rolling/diff/ewm/shift(1)）。

跑自测（不需要行情文件）：python3 sig15b.py --selftest
"""
from __future__ import annotations

import numpy as np
import pandas as pd

try:                                                   # numpy >= 1.20
    from numpy.lib.stride_tricks import sliding_window_view
except Exception:                                      # pragma: no cover
    sliding_window_view = None

TREND, RANGE, HYBRID = "trend", "range", "hybrid"
_CLS_ID = {TREND: 0, RANGE: 1, HYBRID: 2}

# ---------------------------------------------------------------------------
# 部署参数。回测（bt_sig15b.py）和以后接实盘都用这一份，改这里就够了。
# ---------------------------------------------------------------------------
P = dict(
    # 共识层票数门槛（off / soft 模式用；hard 模式用下面两个分市门槛）
    need=6,
    min_valid=0,             # >need 才有意义（|score|≤valid 时 need 已经隐含了它）
    regime_mode="soft",      # off | soft | hard
    need_trend=5,            # hard 模式：趋势市只数趋势类票，门槛
    need_range=2,            # hard 模式：震荡市只数回归类票，门槛（回归票只有 3 个）
    trend_adx=25.0,          # 趋势市：ADX 下限
    trend_slope_atr=0.6,     # 趋势市：|EMA48 20 根变化| > 0.6×ATR
    # RSI 门（不追高 / 不杀低）：和现役 sync15 同一口径
    rsi_gate=True, rsi_max=72.0, rsi_min=28.0,
    # 1H/4H 方向闸门：both = 两边必须同向；either = 有一个一致就行；off = 关掉
    htf_mode="both",
    # 与现役一致的基础过滤
    adx_min=12.0,            # 趋势强度下限（入场过滤）
    max_atr_pct=0.03,        # ATR% 超过 3% 视为「太妖」，不做
    hours=(0, 24), hours_skip=(),
)

# ---------------------------------------------------------------------------
# 指标原语（全部因果，只用 ≤i 的数据）
# ---------------------------------------------------------------------------
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def _wilder(s, n):
    return s.ewm(alpha=1.0 / n, adjust=False).mean()


def rsi(c, n=14):
    d = c.diff()
    up = _wilder(d.clip(lower=0), n)
    dn = _wilder((-d).clip(lower=0), n)
    return (100 - 100 / (1 + up / dn.replace(0, np.nan))).fillna(50)


def _atr(h, l, c, n=14):
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return _wilder(tr, n)


def _rolling_pos(a, n, fn):
    """滚动窗口里「极值相对位置 0..n-1」：fn=argmax/argmin。窗口末根 = n-1。"""
    a = np.asarray(a, dtype=float)
    m = len(a)
    out = np.full(m, np.nan)
    if m < n or sliding_window_view is None:
        return out
    sw = sliding_window_view(a, n)                      # 视图，不复制数据
    out[n - 1:] = fn(sw, axis=1)
    return out


def roll_argmax(a, n):
    return _rolling_pos(a, n, np.argmax)


def roll_argmin(a, n):
    return _rolling_pos(a, n, np.argmin)


def roll_pct_rank(a, n):
    """a[i] 在最近 n 根里的百分位（0..1）。分块算，避免一次性开 bool 大矩阵。"""
    a = np.asarray(a, dtype=float)
    m = len(a)
    out = np.full(m, np.nan)
    if m < n:
        return out
    if sliding_window_view is None:                     # pragma: no cover
        s = pd.Series(a)
        out = s.rolling(n).apply(lambda x: float((x <= x[-1]).mean()), raw=True).values
        return out
    sw = sliding_window_view(a, n)
    step = 100000
    for s0 in range(0, len(sw), step):
        chunk = sw[s0:s0 + step]
        out[n - 1 + s0:n - 1 + s0 + len(chunk)] = (chunk <= chunk[:, -1:]).mean(axis=1)
    return out


def sar_dir(h, l, af0=0.02, af_max=0.2):
    """抛物线 SAR 的方向（+1 多头 / -1 空头）。顺序算法，纯 Python 循环。"""
    h = np.asarray(h, dtype=float)
    l = np.asarray(l, dtype=float)
    n = len(h)
    out = np.ones(n, dtype=np.int8)
    if n < 3:
        return out
    up = True
    sar = l[0]
    ep = h[0]
    af = af0
    for i in range(1, n):
        sar = sar + af * (ep - sar)
        if up:
            prev_lo = l[i - 1] if i < 2 else min(l[i - 1], l[i - 2])
            if sar > prev_lo:
                sar = prev_lo
            if l[i] < sar:
                up = False
                sar = ep
                ep = l[i]
                af = af0
            elif h[i] > ep:
                ep = h[i]
                af = min(af + af0, af_max)
        else:
            prev_hi = h[i - 1] if i < 2 else max(h[i - 1], h[i - 2])
            if sar < prev_hi:
                sar = prev_hi
            if h[i] > sar:
                up = True
                sar = ep
                ep = h[i]
                af = af0
            elif l[i] < ep:
                ep = l[i]
                af = min(af + af0, af_max)
        out[i] = 1 if up else -1
    return out


# ---------------------------------------------------------------------------
# 指标构建：一次算齐 19 个策略要用的所有列（每币只算一次，回测里复用）
# ---------------------------------------------------------------------------
def build_b(df, htf=None, htf4=None):
    """返回含指标簇的 DataFrame。列名同时保留 open/high/low/close 和 o/h/l/c/v。

    df 需要 open/high/low/close/volume（或 o/h/l/c/v 命名），索引是 UTC 时间。
    回测传 htf/htf4=None → 由 15m 自己重采样出 1H/4H 方向（已 shift(1)，无未来）。
    实盘传标量方向。
    """
    d = df.copy()
    ren = {}
    for a, b in (("o", "open"), ("h", "high"), ("l", "low"), ("c", "close"), ("v", "volume")):
        if b not in d.columns and a in d.columns:
            ren[a] = b
    if ren:
        d = d.rename(columns=ren)
    d = d[["open", "high", "low", "close", "volume"]].astype(float).sort_index()
    d = d[~d.index.duplicated(keep="last")]
    o, h, l, c, v = (d[k] for k in ("open", "high", "low", "close", "volume"))

    f = pd.DataFrame(index=d.index)
    f["open"], f["high"], f["low"], f["close"], f["volume"] = o, h, l, c, v
    # 与 m15_sig.build 同名的短列，方便回调它的函数 / 复用 exit_lab.one
    f["o"], f["h"], f["l"], f["c"], f["v"] = o, h, l, c, v

    # ---- 趋势 / 动量 ----
    f["atr"] = _atr(h, l, c)
    f["atr_pct"] = f["atr"] / c
    f["atr_rel"] = f["atr"] / f["atr"].rolling(50).mean().replace(0, np.nan)
    for n in (12, 20, 26, 48, 200):
        f[f"ema{n}"] = ema(c, n)
    f["slope200"] = f["ema200"].diff(10)
    f["macd"] = f["ema12"] - f["ema26"]
    f["macd_sig"] = ema(f["macd"], 9)
    f["macd_hist"] = f["macd"] - f["macd_sig"]
    f["hist"] = f["macd_hist"]                       # m15_sig 的列名
    f["ret1"] = c.pct_change()
    f["roc20"] = c.pct_change(20)
    f["roc96"] = c.pct_change(96)
    # ---- ADX / DI（和 m15_sig 同口径）----
    up, dn = h.diff(), -l.diff()
    plus = np.where((up > dn) & (up > 0), up, 0.0)
    minus = np.where((dn > up) & (dn > 0), dn, 0.0)
    a = f["atr"]
    pdi = 100 * _wilder(pd.Series(plus, index=f.index), 14) / a
    mdi = 100 * _wilder(pd.Series(minus, index=f.index), 14) / a
    f["pdi"], f["mdi"] = pdi, mdi
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    f["adx"] = _wilder(dx, 14).fillna(0)
    # ---- RSI / 累积 RSI ----
    f["rsi"] = rsi(c, 14)
    rsi3 = rsi(c, 3)
    sg = np.sign(c.diff().fillna(0).values)
    grp = np.cumsum(np.r_[0, (sg[1:] != sg[:-1]).astype(np.int64)])
    cnt = pd.Series(np.zeros(len(grp))).groupby(grp).cumcount().values.astype(float) + 1.0
    streak = np.where(sg > 0, cnt, np.where(sg < 0, -cnt, 0.0))
    rsi_streak = rsi(pd.Series(streak, index=f.index), 2)
    pct_rsi = roll_pct_rank(rsi(c, 14).values, 100) * 100.0
    f["crsi"] = (rsi3 + rsi_streak + pd.Series(pct_rsi, index=f.index)) / 3.0
    # ---- 布林带 + BBW ----
    mid = c.rolling(20).mean()
    sd = c.rolling(20).std()
    bb_up, bb_dn = mid + 2 * sd, mid - 2 * sd
    f["bb_mid"], f["bb_up"], f["bb_dn"] = mid, bb_up, bb_dn
    f["bb_pos"] = (c - bb_dn) / (bb_up - bb_dn).replace(0, np.nan)
    f["bbw"] = (bb_up - bb_dn) / mid.replace(0, np.nan)
    wm, ws = f["bbw"].rolling(100).mean(), f["bbw"].rolling(100).std()
    f["bbw_z"] = (f["bbw"] - wm) / ws.replace(0, np.nan)
    # ---- 肯特纳 / Donchian 双通道 ----
    f["kc_mid"] = f["ema20"]
    f["kc_up"] = f["ema20"] + 2 * f["atr"]
    f["kc_dn"] = f["ema20"] - 2 * f["atr"]
    f["don_hi20"] = h.rolling(20).max().shift(1)     # shift(1)：只和「之前」的高点比
    f["don_lo20"] = l.rolling(20).min().shift(1)
    f["don_hi55"] = h.rolling(55).max().shift(1)
    f["don_lo55"] = l.rolling(55).min().shift(1)
    # ---- Aroon ----
    n_ar = 25
    f["aroon_up"] = 100.0 * roll_argmax(h.values, n_ar) / (n_ar - 1)
    f["aroon_dn"] = 100.0 * roll_argmin(l.values, n_ar) / (n_ar - 1)
    # ---- 抛物线 SAR ----
    f["sar_dir"] = sar_dir(h.values, l.values).astype(float)
    # ---- 量能 / 区间位置 ----
    f["vol_r"] = v / v.rolling(20).mean().replace(0, np.nan)
    f["range_pos"] = ((c - l.rolling(100).min()) /
                      (h.rolling(100).max() - l.rolling(100).min()).replace(0, np.nan))
    # ---- 1H / 4H 方向（闸门用，不投票）----
    if htf is None or htf4 is None:
        o1 = d.resample("1h").agg({"open": "first", "high": "max", "low": "min",
                                   "close": "last", "volume": "sum"}).dropna()
        d1 = np.sign(ema(o1["close"], 20) - ema(o1["close"], 50)).shift(1)
        f["htf"] = d1.reindex(f.index, method="ffill").fillna(0).values
        o4 = d.resample("4h").agg({"open": "first", "high": "max", "low": "min",
                                   "close": "last", "volume": "sum"}).dropna()
        d4 = np.sign(ema(o4["close"], 12) - ema(o4["close"], 48)).shift(1)
        f["htf4"] = d4.reindex(f.index, method="ffill").fillna(0).values
    else:
        f["htf"] = float(htf)
        f["htf4"] = float(htf4)
    return f


# ---------------------------------------------------------------------------
# 19 个单策略信号。每个 fn(f, cfg) -> ndarray(-1 / 0 / +1)，长度 == len(f)
# 全部向量化；条件里 NaN 比较为 False → 自动弃权，不产生信号。
# ---------------------------------------------------------------------------
def _two(long, short):
    long = np.asarray(long, dtype=bool)
    short = np.asarray(short, dtype=bool)
    return np.where(long, 1.0, np.where(short, -1.0, 0.0))


def _g(f, k):
    return np.asarray(f[k].values, dtype=float)


def _shift(a, k):
    """向未来推 k 根（前面补 NaN）。不能用 np.roll：首元素会被最后一个值填上 = 偷看未来。"""
    a = np.asarray(a, dtype=float)
    out = np.full(a.shape, np.nan)
    if k <= 0:
        return a.copy()
    if k < len(a):
        out[k:] = a[:-k]
    return out


def st_dual_mom(f, cfg):
    """双动量共振：短动量(20 根) + 24h 动量(96 根) + 均线动量 三者同号。"""
    m1, m2 = np.sign(_g(f, "roc20")), np.sign(_g(f, "roc96"))
    m3 = np.sign(_g(f, "ema12") - _g(f, "ema48"))
    ok = (m1 != 0) & (m1 == m2) & (m1 == m3)
    return np.where(ok, m1, 0.0)


def st_triple_filter(f, cfg):
    """三重过滤动量趋势捕捉：EMA48>EMA200（趋势）+ MACD 柱（动量）+ 破 EMA12/DI（触发）。"""
    e12, e48, e200 = _g(f, "ema12"), _g(f, "ema48"), _g(f, "ema200")
    hist, adx = _g(f, "macd_hist"), _g(f, "adx")
    pdi, mdi = _g(f, "pdi"), _g(f, "mdi")
    c, hv = _g(f, "c"), _g(f, "vol_r")
    up = (e48 > e200) & (hist > 0) & (c > e12) & (pdi > mdi) & (adx > 20)
    dn = (e48 < e200) & (hist < 0) & (c < e12) & (mdi > pdi) & (adx > 20)
    return _two(up, dn)


def st_dual_channel(f, cfg):
    """双重通道动量突破：突破 Donchian20 **且** 站上肯特纳上轨（ATR 通道），动量同向。"""
    c = _g(f, "c")
    roc = _g(f, "roc20")
    up = (c > _g(f, "don_hi20")) & (c > _g(f, "kc_up")) & (roc > 0)
    dn = (c < _g(f, "don_lo20")) & (c < _g(f, "kc_dn")) & (roc < 0)
    return _two(up, dn)


def st_bbw_squeeze(f, cfg):
    """BBW 估波曲线：布林带宽 z 值处于低位后开始张口，方向由收盘 vs 中轨决定。"""
    z, z1 = _g(f, "bbw_z"), _shift(_g(f, "bbw_z"), 1)
    c, mid = _g(f, "c"), _g(f, "bb_mid")
    squeeze = z1 < -0.8
    opening = z > z1
    return _two(squeeze & opening & (c > mid), squeeze & opening & (c < mid))


def st_rsi_mr(f, cfg):
    """RSI 均值回归：超卖 + 长期趋势仍向上做多；超买 + 长期趋势向下做空。"""
    r, c, e200 = _g(f, "rsi"), _g(f, "c"), _g(f, "ema200")
    trend_up = c > e200
    trend_dn = (c < e200) & np.isfinite(e200)
    return _two((r < 30) & trend_up, (r > 70) & trend_dn)


def st_breakout20(f, cfg):
    """突破交易：破 20 根高/低点且放量。"""
    c, vr = _g(f, "c"), _g(f, "vol_r")
    up = (c > _g(f, "don_hi20")) & (vr > 1.1)
    dn = (c < _g(f, "don_lo20")) & (vr > 1.1)
    return _two(up, dn)


def st_keltner(f, cfg):
    """肯特纳通道：收盘站上/跌破 EMA20 ± 2ATR。"""
    c = _g(f, "c")
    return _two(c > _g(f, "kc_up"), c < _g(f, "kc_dn"))


def st_aroon(f, cfg):
    """Aroon 趋势：AroonUp>70 且 AroonDown<30 → 多；反向做空。"""
    au, ad = _g(f, "aroon_up"), _g(f, "aroon_dn")
    return _two((au > 70) & (ad < 30), (ad > 70) & (au < 30))


def st_sar(f, cfg):
    """抛物线趋势：SAR 方向。"""
    return np.nan_to_num(_g(f, "sar_dir"), nan=0.0)


def st_bb_channel(f, cfg):
    """布林带通道：贴上轨且短期均线向上 → 通道内做多；贴下轨同理做空。"""
    pos, e12, e48 = _g(f, "bb_pos"), _g(f, "ema12"), _g(f, "ema48")
    return _two((pos > 0.75) & (e12 > e48), (pos < 0.25) & (e12 < e48))


def st_vol_break(f, cfg):
    """波动率结构突破：ATR 相对值先收缩（前 1~2 根仍低），再破 20 根区间。"""
    rel, c = _g(f, "atr_rel"), _g(f, "c")
    quiet = (_shift(rel, 1) < 0.95) & (_shift(rel, 2) < 0.90)
    return _two(quiet & (c > _g(f, "don_hi20")), quiet & (c < _g(f, "don_lo20")))


def st_crsi(f, cfg):
    """累积 RSI：CRSI<20 超卖做多，>80 超买做空。"""
    x = _g(f, "crsi")
    return _two(x < 20, x > 80)


def st_multi_factor(f, cfg):
    """多因子趋势共振：趋势/动量/DI/大结构/量能 5 个因子里至少 4 个同向。"""
    e12, e48, e200 = _g(f, "ema12"), _g(f, "ema48"), _g(f, "ema200")
    hist, adx, pdi, mdi = _g(f, "macd_hist"), _g(f, "adx"), _g(f, "pdi"), _g(f, "mdi")
    c, vr = _g(f, "c"), _g(f, "vol_r")
    base = np.vstack([
        np.sign(e12 - e48), np.sign(hist),
        np.where(adx > 20, np.sign(pdi - mdi), 0.0),
        np.sign(c - e200),
        np.where(vr > 1.0, np.sign(_g(f, "ret1")), 0.0),
    ])
    score = np.nansum(base, axis=0)
    return _two(score >= 4, score <= -4)


def st_trend_turn(f, cfg):
    """趋势转折：EMA200 斜率在最近 3 根里翻向。"""
    s = _g(f, "slope200")
    s3 = _shift(s, 3)
    return _two((s > 0) & (s3 <= 0), (s < 0) & (s3 >= 0))


def st_strength_dist(f, cfg):
    """强弱动能分布：站在 100 根区间高位 + 20 根动量为正 → 强；低位 + 动量为负 → 弱。"""
    pos, roc = _g(f, "range_pos"), _g(f, "roc20")
    return _two((pos > 0.80) & (roc > 0), (pos < 0.20) & (roc < 0))


def st_intraday_trend(f, cfg):
    """日内趋势：24h（96 根）动量 + EMA12/48 同向，且有量。"""
    m, e = np.sign(_g(f, "roc96")), np.sign(_g(f, "ema12") - _g(f, "ema48"))
    vr = _g(f, "vol_r")
    ok = (m != 0) & (m == e) & (vr > 1.0)
    return np.where(ok, m, 0.0)


def st_range_break(f, cfg):
    """动能区间突破：破 55 根区间且在 EMA20 同一侧。"""
    c, e20 = _g(f, "c"), _g(f, "ema20")
    return _two((c > _g(f, "don_hi55")) & (c > e20),
                (c < _g(f, "don_lo55")) & (c < e20))


def st_left_side(f, cfg):
    """左侧交易：价格贴/破布林外轨 + RSI 极值，逆势接。"""
    c, r = _g(f, "c"), _g(f, "rsi")
    return _two((c < _g(f, "bb_dn")) & (r < 35), (c > _g(f, "bb_up")) & (r > 65))


def st_all_channel(f, cfg):
    """全维通道：布林中轨 / 肯特纳中轨 / Donchian20 三个通道同时同向突破。"""
    c = _g(f, "c")
    return _two((c > _g(f, "bb_mid")) & (c > _g(f, "kc_mid")) & (c > _g(f, "don_hi20")),
                (c < _g(f, "bb_mid")) & (c < _g(f, "kc_mid")) & (c < _g(f, "don_lo20")))


# (名字, 类别, 函数) —— 顺序就是 detail 里的顺序，也是「第几票」
STRATS = [
    ("双动量共振", TREND, st_dual_mom),          # 双动量本质是趋势确认，归 trend
    ("三重过滤动量趋势", TREND, st_triple_filter),
    ("双重通道动量突破", TREND, st_dual_channel),
    ("BBW估波曲线", TREND, st_bbw_squeeze),
    ("RSI均值回归", RANGE, st_rsi_mr),
    ("突破交易", TREND, st_breakout20),
    ("肯特纳通道", TREND, st_keltner),
    ("Aroon趋势", TREND, st_aroon),
    ("抛物线SAR", TREND, st_sar),
    ("布林带通道", TREND, st_bb_channel),
    ("波动率结构突破", TREND, st_vol_break),
    ("累积RSI", RANGE, st_crsi),
    ("多因子趋势共振", TREND, st_multi_factor),
    ("趋势转折", HYBRID, st_trend_turn),
    ("强弱动能分布", TREND, st_strength_dist),
    ("日内趋势", HYBRID, st_intraday_trend),
    ("动能区间突破", TREND, st_range_break),
    ("左侧交易", RANGE, st_left_side),
    ("全维通道", TREND, st_all_channel),
]
STRAT_NAMES = [s[0] for s in STRATS]
STRAT_CLASSES = [s[1] for s in STRATS]
_CLS_ARR = np.array([_CLS_ID[c] for c in STRAT_CLASSES], dtype=np.int8)


# ---------------------------------------------------------------------------
# 共识层
# ---------------------------------------------------------------------------
def votes_matrix(f, cfg=None):
    """19 个策略的票矩阵，int8 形状 (19, n)。内存友好（12 币全量只要 ~16MB）。"""
    cfg = {**P, **(cfg or {})}
    n = len(f)
    V = np.zeros((len(STRATS), n), dtype=np.int8)
    for k, (_nm, _cls, fn) in enumerate(STRATS):
        v = fn(f, cfg)
        v = np.nan_to_num(np.asarray(v, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        V[k] = np.sign(v).astype(np.int8)
    # 预热期 / 指标未就绪的 bar 一律弃权
    bad = ~(np.isfinite(np.asarray(f["atr"].values, float)) &
            np.isfinite(np.asarray(f["adx"].values, float)) &
            np.isfinite(np.asarray(f["ema200"].values, float)))
    if bad.any():
        V[:, bad] = 0
    return V, list(STRAT_NAMES), list(STRAT_CLASSES)


def regime_of(f, cfg=None):
    """分市：True = 趋势市，False = 震荡市。"""
    cfg = {**P, **(cfg or {})}
    adx = np.asarray(f["adx"].values, dtype=float)
    slope = np.asarray(f["ema48"].diff(20).values, dtype=float)
    atr = np.asarray(f["atr"].values, dtype=float)
    with np.errstate(invalid="ignore"):
        tr = (adx >= float(cfg["trend_adx"])) & \
             (np.abs(slope) > float(cfg["trend_slope_atr"]) * atr)
    return np.asarray(tr, dtype=bool)


def _weights(regime, cfg):
    """按分市给每个策略的票权重：soft 逆市 0.5，hard 逆市 0。"""
    mode = str(cfg.get("regime_mode") or "off")
    n = len(regime)
    if mode == "off":
        return np.ones((len(STRATS), n), dtype=np.float32)
    is_tr = (_CLS_ARR == _CLS_ID[TREND])[:, None]
    is_rg = (_CLS_ARR == _CLS_ID[RANGE])[:, None]
    is_hy = (_CLS_ARR == _CLS_ID[HYBRID])[:, None]
    r = regime[None, :]
    match = is_hy | (is_tr & r) | (is_rg & ~r)
    if mode == "hard":
        return match.astype(np.float32)
    return np.where(match, np.float32(1.0), np.float32(0.5))


def consensus(V, regime, cfg=None):
    """共识投票。返回 (side, score, valid, need_vec)。score 是加权票和。"""
    cfg = {**P, **(cfg or {})}
    mode = str(cfg.get("regime_mode") or "off")
    w = _weights(regime, cfg)
    Vs = V.astype(np.float32)
    score = (Vs * w).sum(axis=0)
    valid = ((Vs != 0) & (w != 0)).sum(axis=0).astype(np.int16)
    needv = np.full(V.shape[1], float(cfg["need"]), dtype=np.float32)
    if mode == "hard":
        needv = np.where(regime, float(cfg["need_trend"]), float(cfg["need_range"])).astype(np.float32)
    minv = float(cfg.get("min_valid") or 0)
    long_ = (score >= needv) & (valid >= minv)
    short_ = (score <= -needv) & (valid >= minv)
    side = np.where(long_, 1.0, np.where(short_, -1.0, 0.0))
    return side, score, valid, needv


def _gate_ok(f, side, cfg):
    """把「基础过滤 + RSI 门 + 1H/4H 闸门 + 时段」压成一个 bool 数组。"""
    adx = np.asarray(f["adx"].values, dtype=float)
    ap = np.asarray(f["atr_pct"].values, dtype=float)
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(ap) & (ap > 0) & (ap <= float(cfg["max_atr_pct"])) & \
             (adx > float(cfg["adx_min"]))
    mode = str(cfg.get("htf_mode") or "off")
    if mode in ("either", "both"):
        h1 = np.asarray(f["htf"].values, dtype=float)
        h4 = np.asarray(f["htf4"].values, dtype=float)
        if mode == "both":
            ok &= (h1 * side > 0) & (h4 * side > 0)
        else:
            ok &= (h1 * side > 0) | (h4 * side > 0)
    if bool(cfg.get("rsi_gate", True)):
        r = np.asarray(f["rsi"].values, dtype=float)
        ok &= ~((side > 0) & (r > float(cfg["rsi_max"])))
        ok &= ~((side < 0) & (r < float(cfg["rsi_min"])))
    hr = np.asarray(f.index.hour, dtype=int)
    hs = tuple(cfg.get("hours_skip") or ())
    if hs:
        ok &= ~np.isin(hr, hs)
    hh = cfg.get("hours") or (0, 24)
    ok &= (hr >= hh[0]) & (hr < hh[1])
    return ok


def side_from(V, f, regime, cfg=None):
    """由「预计算的票矩阵 + 分市」直接出整段 side 数组（+1/-1/0）。回测主入口。"""
    cfg = {**P, **(cfg or {})}
    side, _score, _valid, _needv = consensus(V, regime, cfg)
    ok = _gate_ok(f, side, cfg)
    side = np.where(ok, side, 0.0)
    side[side > 0] = 1.0
    side[side < 0] = -1.0
    return side


def side_array(f, cfg=None):
    """便捷版：自己算票 + 分市 + 闸门。回测里想省内存就用 side_from。"""
    cfg = {**P, **(cfg or {})}
    V, _names, _cls = votes_matrix(f, cfg)
    regime = regime_of(f, cfg)
    return side_from(V, f, regime, cfg)


def evaluate(f, cfg=None):
    """对最后一根**已收线** bar 做判定，返回与 m15_sig.evaluate 兼容的 dict。

    字段：ok / blocked / side / score / valid / need / detail / adx / vol_r /
          atr / atr_pct / bar_ts / bar_close_utc / price / rsi / regime /
          signal_set / n_long / n_short
    blocked 取值：数据不足 / 票数不足 / 分市不满足 / RSI追高 / RSI杀低 /
                  1H/4H不同向 / ADX<12 / 时段外 / 波动过大 / ATR异常
    """
    cfg = {**P, **(cfg or {})}
    ev = {"ok": False, "blocked": "", "side": 0, "score": 0.0, "valid": 0,
          "need": float(cfg.get("need")), "detail": {}, "adx": None, "vol_r": None,
          "atr": None, "atr_pct": None, "bar_ts": None, "price": None,
          "bar_close_utc": "", "rsi": None, "regime": None,
          "signal_set": "sig15b", "n_long": 0, "n_short": 0}
    if f is None or len(f) < 250:
        ev["blocked"] = "数据不足"
        return ev
    V, names, _cls = votes_matrix(f, cfg)
    regime = regime_of(f, cfg)
    side, score, valid, needv = consensus(V, regime, cfg)
    i = -1
    v = V[:, i]
    ev.update({
        "score": float(score[i]), "valid": int(valid[i]), "need": float(needv[i]),
        "detail": {names[k]: int(v[k]) for k in range(len(names))},
        "adx": float(f["adx"].iloc[i]), "vol_r": float(f["vol_r"].iloc[i]),
        "atr": float(f["atr"].iloc[i]), "atr_pct": float(f["atr_pct"].iloc[i]),
        "bar_ts": int(f.index[i].timestamp()),
        "bar_close_utc": f.index[i].strftime("%Y-%m-%d %H:%M"),
        "price": float(f["c"].iloc[i]), "rsi": float(f["rsi"].iloc[i]),
        "regime": "趋势" if bool(regime[i]) else "震荡",
        "n_long": int((v > 0).sum()), "n_short": int((v < 0).sum()),
    })
    s = int(side[i])
    ev["side"] = s
    if s == 0:
        mode = str(cfg.get("regime_mode") or "off")
        if mode == "hard" and int(ev["valid"]) < int(needv[i]):
            ev["blocked"] = "分市不满足"
        else:
            ev["blocked"] = "票数不足"
        return ev
    ok = bool(_gate_ok(f, _one_side(len(f), s), cfg)[-1])
    if not ok:
        r = float(f["rsi"].iloc[i])
        adx = float(f["adx"].iloc[i])
        ap = float(f["atr_pct"].iloc[i])
        h1, h4 = float(f["htf"].iloc[i]), float(f["htf4"].iloc[i])
        m = str(cfg.get("htf_mode") or "off")
        if bool(cfg.get("rsi_gate", True)) and ((s > 0 and r > float(cfg["rsi_max"])) or
                                                (s < 0 and r < float(cfg["rsi_min"]))):
            ev["blocked"] = "RSI追高" if s > 0 else "RSI杀低"
        elif m == "both" and not ((s > 0 and h1 > 0 and h4 > 0) or
                                  (s < 0 and h1 < 0 and h4 < 0)):
            ev["blocked"] = "1H/4H不同向"
        elif m == "either" and not ((h1 * s > 0) or (h4 * s > 0)):
            ev["blocked"] = "1H/4H不同向"
        elif not (np.isfinite(adx) and adx > float(cfg["adx_min"])):
            ev["blocked"] = "ADX<12"
        elif not (np.isfinite(ap) and 0 < ap <= float(cfg["max_atr_pct"])):
            ev["blocked"] = "波动过大"
        elif int(f.index[i].hour) in tuple(cfg.get("hours_skip") or ()):
            ev["blocked"] = "时段外"
        else:
            ev["blocked"] = "时段外"
        return ev
    ev["ok"] = True
    return ev


def _one_side(n, s):
    """长度为 n、只有最后一根是 s 的 side 数组（给 evaluate 复用向量化闸门用）。"""
    a = np.zeros(int(n), dtype=float)
    if n:
        a[-1] = float(s)
    return a


def signal_names():
    """19 个策略名字（给面板/日志用）。"""
    return list(STRAT_NAMES)


# ---------------------------------------------------------------------------
# 自测：合成行情跑一遍，验证「能出信号 / 无未来函数 / 输出字段齐全」
# ---------------------------------------------------------------------------
def _synth(n=800, drift=0.0006, seed=7, tz="UTC"):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(drift + rng.normal(0, 0.0012, n)))
    hi = close * (1 + np.abs(rng.normal(0, 0.0016, n)) + 0.0006)
    lo = close * (1 - np.abs(rng.normal(0, 0.0016, n)) - 0.0006)
    op = np.r_[close[0], close[:-1]]
    vol = rng.uniform(800, 1200, n)
    idx = pd.date_range("2025-01-01", periods=n, freq="15min", tz=tz)
    return pd.DataFrame({"open": op, "high": hi, "low": lo, "close": close,
                         "volume": vol}, index=idx)


def _selftest():
    print("=== sig15b 自测 ===")
    up = _synth(800, drift=0.0008)
    dn = _synth(800, drift=-0.0008)
    f_up, f_dn = build_b(up), build_b(dn)
    ok_all = True

    def ok(name, cond, detail=""):
        nonlocal ok_all
        ok_all = ok_all and bool(cond)
        print(f"  {'OK ' if cond else 'FAIL'} {name}{'' if cond else '  ' + str(detail)}")

    ok("指标列齐全", all(k in f_up.columns for k in
        ("atr", "atr_pct", "adx", "rsi", "crsi", "bbw_z", "kc_up", "don_hi20",
         "aroon_up", "sar_dir", "vol_r", "htf", "htf4", "hist", "slope200")))
    V, names, classes = votes_matrix(f_up)
    ok("票矩阵形状 19×n", V.shape == (19, len(f_up)) and len(names) == 19, V.shape)
    ok("票只取 -1/0/1", set(np.unique(V)).issubset({-1, 0, 1}), np.unique(V))
    fired = [names[k] for k in range(19) if np.abs(V[k]).sum() > 0]
    ok("至少 14/19 个策略出过票", len(fired) >= 14, f"只出了 {len(fired)} 个：{fired}")
    # 上涨行情里多头票应显著多于空头
    ok("上涨行情多头票多于空头", (V > 0).sum() > 2 * (V < 0).sum(),
       f"long={(V>0).sum()} short={(V<0).sum()}")
    ok("下跌行情空头票多于多头", _votes_ok(f_dn))
    # 无未来函数：截断到 i 算出的 side 必须与全量算出的 side[i] 一致
    # （退 64 根：截断帧的最后几个 1H/4H 重采样桶不完整，那几根不比）
    cut = 600
    f_cut = build_b(up.iloc[:cut])
    s_full = side_array(f_up, {"need": 3})
    s_cut = side_array(f_cut, {"need": 3})
    same = bool(np.allclose(s_full[:cut - 64], s_cut[:cut - 64]))
    ok("无未来函数（截断重算一致）", same)
    ev = evaluate(f_up, {"need": 3})
    need_keys = ("ok", "blocked", "side", "score", "valid", "need", "detail",
                 "adx", "vol_r", "atr", "atr_pct", "bar_ts", "bar_close_utc",
                 "price", "rsi", "signal_set")
    ok("evaluate 字段齐全", all(k in ev for k in need_keys),
       [k for k in need_keys if k not in ev])
    ok("evaluate 有票明细 19 项", len(ev["detail"]) == 19)
    # regime
    r = regime_of(f_up)
    ok("分市是 bool 数组", r.dtype == bool and len(r) == len(f_up))
    # 三档 regime_mode 都能跑通
    for mode in ("off", "soft", "hard"):
        s = side_array(f_up, {"regime_mode": mode, "need": 3, "need_trend": 3, "need_range": 2})
        ok(f"regime_mode={mode} 能出 side", len(s) == len(f_up) and np.isfinite(s).all())
    print(f"=== 自测{'全部通过' if ok_all else '有失败'} ===")
    return ok_all


def _votes_ok(f_dn):
    V, _n, _c = votes_matrix(f_dn)
    return (V < 0).sum() > 2 * (V > 0).sum()


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv or len(sys.argv) == 1:
        _selftest()
    else:
        print(__doc__)
