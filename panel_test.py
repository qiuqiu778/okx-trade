#!/usr/bin/env python3
"""panel_test.py —— 组合口径的「不同策略类」对照（本地 15m 数据，1h 网格）。

候选策略类（都和现在那套「逐币 15m 多指标共振」不同）：
  A. 横截面动量：每 24h 按过去 L 小时收益排名，做多最强的 k 个、做空最弱的 k 个
  B. 横截面反转：反过来（做多最弱、做空最强）
  C. 时序趋势（只多）：币在 4H EMA48 上方就持有，否则空仓
  D. 时序趋势（多空）：4H EMA48 上做多、下做空
成本：每个仓位往返 9bp（和实盘实测 6~9bp 一致），按日结算组合收益。
判定：年化夏普 / 日均收益 t / 前后两段同号 / 最大回撤 / 对成本是否敏感。
"""
import itertools

import numpy as np
import pandas as pd

from m15_lab import SYMS_MAJOR, SYMS_ALT, load15

COST = 0.0009
SYMS = SYMS_MAJOR + SYMS_ALT


def hourly_closes():
    out = {}
    for s in SYMS:
        df = load15(s)
        if df is None or len(df) < 5000:
            continue
        h = df["c"].resample("1h").last().dropna()
        out[s] = h
    px = pd.DataFrame(out).ffill()
    return px.dropna(how="all")


def stats(daily, name):
    x = np.array(daily, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 60:
        return None
    mu, sd = x.mean(), x.std(ddof=1)
    t = mu / (sd / np.sqrt(n)) if sd > 0 else 0
    sharpe = mu / sd * np.sqrt(365) if sd > 0 else 0
    half = n // 2
    eq = np.cumprod(1 + x)
    peak = np.maximum.accumulate(eq)
    dd = (eq / peak - 1).min()
    return {"name": name, "days": n, "mean_bp": mu * 1e4, "t": t,
            "sharpe": sharpe, "h1_bp": x[:half].mean() * 1e4,
            "h2_bp": x[half:].mean() * 1e4, "dd": dd,
            "win_days": (x > 0).mean(), "ann": (eq[-1] ** (365 / n) - 1)}


def xs_momentum(px, look_h=24, k=2, invert=False, hold_h=24, long_only=False,
                short_only=False):
    """每 hold_h 小时调仓一次：按过去 look_h 收益排名，多强空弱。"""
    ret_look = px.pct_change(look_h)
    idx = px.index
    step = hold_h
    daily = []
    for i in range(look_h, len(px) - hold_h, step):
        t0, t1 = idx[i], idx[i + hold_h]
        r = ret_look.iloc[i].dropna()
        if len(r) < 5:
            continue
        if invert:
            r = -r
        rank = r.sort_values()
        longs = list(rank.index[-k:])
        shorts = [] if long_only else list(rank.index[:0 if long_only else k])
        if short_only:
            longs, shorts = [], list(rank.index[:k])
        p0 = px.iloc[i]
        p1 = px.iloc[i + hold_h]
        rets = []
        for sym in longs:
            if p0[sym] > 0 and np.isfinite(p0[sym]):
                rets.append(p1[sym] / p0[sym] - 1 - COST)
        for sym in shorts:
            if p0[sym] > 0 and np.isfinite(p0[sym]):
                rets.append(-(p1[sym] / p0[sym] - 1) - COST)
        if not rets:
            continue
        daily.append(float(np.mean(rets)))
    return daily


def ts_trend(px, ema_h=48, side_both=False):
    """4H EMA48 趋势：价格在 EMA 上方持有/下方空仓（或做空）。按小时结算。"""
    e = px.ewm(span=ema_h, adjust=False).mean()
    pos = (px > e).astype(float)
    if side_both:
        pos = pos * 2 - 1
    # 每小时收益（持仓按上一小时的方向）
    r = px.pct_change().fillna(0)
    pnl = (pos.shift(1).fillna(0) * r)
    # 换仓成本：方向变化时收一次往返成本
    chg = pos.diff().abs().fillna(0)
    cost = chg * COST / 2
    # 组合口径：12 币等权，日收益取横截面均值
    daily = (pnl - cost).resample("1D").sum().mean(axis=1).dropna()
    return list(daily.astype(float))


def main():
    px = hourly_closes()
    print(f"币种 {len(px.columns)}，{px.index[0]:%Y-%m-%d} → {px.index[-1]:%Y-%m-%d}，"
          f"{len(px)} 小时", flush=True)
    rows = []
    grid = []
    for look, k, hold in itertools.product((24, 72, 168), (1, 2), (24, 72)):
        grid.append((look, k, hold))
    for look, k, hold in grid:
        for invert in (False, True):
            daily = xs_momentum(px, look, k, invert, hold)
            s = stats(daily, f"XSM {'rev' if invert else 'mom'} L{look}h k{k} H{hold}")
            if s:
                rows.append(s)
    for ema_h, both in ((48, False), (48, True), (144, False), (144, True), (200, True)):
        daily = ts_trend(px, ema_h, both)
        s = stats(daily, f"TST EMA{ema_h}{' 多空' if both else ' 只多'}")
        if s:
            rows.append(s)
    df = pd.DataFrame(rows).sort_values("sharpe", ascending=False)
    print(df.to_string(index=False, float_format=lambda x: f"{x:+.2f}"))
    df.to_csv("out/panel_test.csv", index=False)

    # 买入持有基准
    eq = (px / px.iloc[0]).mean(axis=1)
    d = eq.resample("1D").last().dropna().pct_change().dropna()
    s = stats(d, "基准 12 币等权买入持有")
    print(f"\n基准：日 {s['mean_bp']:+.1f}bp t={s['t']:+.2f} 夏普 {s['sharpe']:+.2f} "
          f"回撤 {s['dd']:.1%} 年化 {s['ann']:+.1%}")


if __name__ == "__main__":
    main()
