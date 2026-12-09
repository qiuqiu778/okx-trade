#!/usr/bin/env python3
"""refill_test.py —— 「空仓补位」值不值：日频调仓 vs 有空仓就每小时补位。

背景（2026-12-09）：xsm 现在是「每天 00:00Z 调仓一次，多最强 1 / 空最弱 1，持满
24h」。实盘面板经常出现「4/10 仓、剩余 6 个名额、本轮无信号」——用户提议：
有空仓的时候也扫描补位，别干等下一个日频时点。

这里用和 panel_test.py 同一批 12 币 15m 数据、同一套 36h 排名、9bp 往返成本比较：

  A. 日频调仓（现状）：每天 00:00Z 换仓，k=1/2/5 各一套（= 2/4/10 个仓位）
  B. 小时补位：每仓持 24h，每小时看一眼，有空位就补「1 多 + 1 空」，上限 S 个仓

口径：每个仓位占权益 1/S，逐小时 mark-to-market（不偷看下一根），日收益 =
权益变化。止损 5% / 止盈 10%（按小时收盘判断，不看盘中影线），和实盘 xsm 一致。

结论看：同 S 下 B 是否不输 A（日均收益、t、前后两段同号、回撤）。
"""
import numpy as np
import pandas as pd

from m15_lab import SYMS_MAJOR, SYMS_ALT, load15

SYMS = SYMS_MAJOR + SYMS_ALT
COST = 0.0009          # 往返成本（占名义）
LOOK_H = 36            # 36h 动量排名
HOLD_H = 24            # 持满 24h 平仓
SL = 0.05              # 价格止损
TP = 0.10              # 价格止盈（2R）


def hourly_closes():
    out = {}
    for s in SYMS:
        df = load15(s)
        if df is None or len(df) < 5000:
            continue
        out[s] = df["c"].resample("1h").last().dropna()
    px = pd.DataFrame(out).ffill()
    return px.dropna(how="all")


def stats(daily, name, n_trades=0):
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
            "win_days": (x > 0).mean(), "ann": (eq[-1] ** (365 / n) - 1),
            "trades": n_trades}


def simulate(px, slots, k=1, refill=False, sl=SL, tp=TP, mode="pair"):
    """slots 个仓位，每仓权重 1/slots。

    refill=False：每天 00:00Z 全换一次（现状），k 个多 + k 个空；
    refill=True ：每小时检查，有空位就补 1 多 + 1 空。
      mode="pair"   空位 1 个时也按 [多, 空] 顺序补，补到谁算谁；
      mode="balance"空位 1 个时补人少的那边（多空张数平衡）；
      mode="strict" 空位不足 2 个就不补（保持每次配对）。
    """
    ret_look = px.pct_change(LOOK_H)
    idx = px.index
    syms = list(px.columns)
    w = 1.0 / slots
    eq = 1.0
    eq_h = []
    pos = {}           # sym -> [side, entry_px, entry_i]
    n_trades = 0
    win = 0

    for i in range(LOOK_H, len(px) - 1):
        row, prev = px.iloc[i], px.iloc[i - 1]
        # 1) 逐小时 mark-to-market
        pnl = 0.0
        for sym, p in pos.items():
            p0, p1 = prev.get(sym), row.get(sym)
            if p0 and p1 and np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                pnl += w * p[0] * (p1 / p0 - 1)
        eq *= (1 + pnl)

        # 2) 出场：持满 24h / 价格止损 / 止盈
        for sym in list(pos):
            side, p0, i0 = pos[sym]
            px1 = row.get(sym)
            hit = None
            if px1 and np.isfinite(px1) and p0 > 0:
                roi = side * (px1 / p0 - 1)
                if roi <= -sl:
                    hit = -sl
                elif roi >= tp:
                    hit = tp
            if hit is not None:
                eq *= (1 + w * hit - w * COST / 2)   # 出场只补半程成本
                n_trades += 1
                win += int(hit > 0)
                pos.pop(sym)
            elif i - i0 >= HOLD_H:
                roi = side * (row[sym] / p0 - 1) if np.isfinite(row[sym]) else 0.0
                eq *= (1 + w * roi - w * COST / 2)
                n_trades += 1
                win += int(roi > 0)
                pos.pop(sym)

        # 3) 开仓
        r = ret_look.iloc[i].dropna()
        r = r[[s for s in r.index if s not in pos and s in syms]]
        if len(r) < 5:
            eq_h.append(eq)
            continue
        rank = r.sort_values()
        if refill:
            slots_left = slots - len(pos)
            long_n = sum(1 for p in pos.values() if p[0] > 0)
            short_n = len(pos) - long_n
            longs = [rank.index[-1]]
            shorts = [rank.index[0]]
            if mode == "strict" and slots_left < 2:
                cand = []
            elif mode == "balance" and slots_left == 1:
                cand = longs if long_n <= short_n else shorts
            else:
                cand = (longs + shorts)[:max(0, slots_left)]
        else:
            if not (idx[i].hour == 0):
                eq_h.append(eq)
                continue
            cand = list(rank.index[-k:]) + list(rank.index[:k])
            cand = cand[:max(0, slots - len(pos))]
        for sym in cand:
            p = row.get(sym)
            if not p or not np.isfinite(p) or p <= 0:
                continue
            side = 1 if (not refill and sym in rank.index[-k:]) or \
                (refill and sym == rank.index[-1]) else -1
            pos[sym] = [side, float(p), i]
            eq *= (1 - w * COST / 2)      # 入场先付半程成本
            n_trades += 0
        eq_h.append(eq)

    s = pd.Series(eq_h, index=idx[LOOK_H:LOOK_H + len(eq_h)])
    daily = s.resample("1D").last().pct_change().dropna()
    return list(daily.astype(float)), n_trades, (1 - win / n_trades) if n_trades else 0


def main():
    px = hourly_closes()
    print(f"币种 {len(px.columns)}，{px.index[0]:%Y-%m-%d} → {px.index[-1]:%Y-%m-%d}，"
          f"{len(px)} 小时", flush=True)
    rows = []
    for k in (1, 2, 5):
        d, n, _ = simulate(px, 2 * k, k=k, refill=False)
        st = stats(d, f"日频调仓 k={k}（{2*k} 仓）", n)
        st and rows.append(st)
    for slots in (2, 4, 6, 10):
        for mode in ("pair", "balance", "strict"):
            d, n, wr = simulate(px, slots, refill=True, mode=mode)
            st = stats(d, f"补位 S{slots} {mode}", n)
            st and rows.append(st)
    df = pd.DataFrame(rows)
    cols = ["name", "days", "mean_bp", "t", "sharpe", "h1_bp", "h2_bp",
            "dd", "win_days", "ann", "trades"]
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:+.2f}"))


if __name__ == "__main__":
    main()
