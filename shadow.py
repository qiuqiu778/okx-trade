"""纸面跟踪：4H EMA48/144 趋势信号（portfolio_sim 里唯一没被否掉的候选）。

为什么是纸面不是实盘：`portfolio_sim.py` 的结果是
  样本内 +3.6%/年 夏普 0.53，样本外 +9.1%/年 夏普 1.29，最大回撤 -7.1%，
  成本几乎不敏感（84% 时间空仓、平均敞口 3.5%），延迟 1 小时成交反而更好（不是偷看未来）。
但：逐笔 t 只有 1.15、两年样本外夏普的标准误约 1.0、空头端在样本外是亏的。

所以先跑两周纸面：每次 4H 收线出现金叉/死叉，就记一笔假想成交，持有 24 小时。
只记录，不下任何真实订单。实时期望和回测同号，再谈放行。

口径和 portfolio_sim 一致：多空都做（事后改成只做多就是过拟合），等权，不计杠杆。
"""
HOLD_SEC = 24 * 3600
FAST = 48
SLOW = 144
MAX_TRADES = 300


def ema_cross(df, fast=FAST, slow=SLOW):
    """最后一根已收线 4H bar 上是否发生均线交叉：+1 金叉 / -1 死叉 / 0 无。"""
    if df is None or len(df) < slow + 3:
        return 0
    c = df["close"]
    ef = c.ewm(span=fast, adjust=False).mean()
    es = c.ewm(span=slow, adjust=False).mean()
    up = float(ef.iloc[-1]) > float(es.iloc[-1]) and float(ef.iloc[-2]) <= float(es.iloc[-2])
    dn = float(ef.iloc[-1]) < float(es.iloc[-1]) and float(ef.iloc[-2]) >= float(es.iloc[-2])
    if up:
        return 1
    if dn:
        return -1
    return 0


def update(rows, st, now=None):
    """用这一轮扫描的数据推进纸面组合：开/平假想仓，写回 st["shadow"]。

    rows 里需要每行带 `instId` `price` `ema_cross` `bar_ts`（scan 里已经算好）。
    """
    import time as _t
    now = now or _t.time()
    sh = st.setdefault("shadow", {})
    sh.setdefault("open", [])
    sh.setdefault("trades", [])
    sh.setdefault("seen", {})          # inst -> 已经处理过的 bar 时间戳，防止同一根 4H 重复开仓
    openmap = {p["inst"]: p for p in sh["open"]}
    price = {r["instId"]: r["price"] for r in rows}

    opened = closed = 0

    # 1) 先平：持有满 24 小时的，按当前价平掉
    keep = []
    for p in sh["open"]:
        cur = price.get(p["inst"])
        if cur and now - p["t"] >= HOLD_SEC:
            px = float(cur)
            pnl = (px / p["entry"] - 1.0) * p["side"]
            sh["trades"].append({"inst": p["inst"], "side": p["side"],
                                 "entry": p["entry"], "exit": px,
                                 "pnl": round(pnl, 5), "t_open": int(p["t"]),
                                 "t_close": int(now), "kind": "ema_trend"})
            closed += 1
        else:
            keep.append(p)
    sh["open"] = keep
    openmap = {p["inst"]: p for p in sh["open"]}

    # 2) 再开：新出现的交叉且该币没有持仓
    for r in rows:
        iid = r["instId"]
        cross = int(r.get("ema_cross") or 0)
        bar_ts = r.get("bar_ts")
        if cross == 0 or not bar_ts:
            continue
        if sh["seen"].get(iid) == bar_ts:      # 这根 bar 已经处理过
            continue
        sh["seen"][iid] = bar_ts
        if iid in openmap:
            continue
        sh["open"].append({"inst": iid, "side": cross, "entry": float(r["price"]),
                           "t": int(now), "bar": bar_ts})
        openmap[iid] = sh["open"][-1]
        opened += 1

    sh["trades"] = sh["trades"][-MAX_TRADES:]
    sh["seen"] = {k: v for k, v in list(sh["seen"].items())[-200:]}
    sh["updated"] = int(now)
    sh["stats"] = stats(sh["trades"], sh["open"])
    return {"opened": opened, "closed": closed, "stats": sh["stats"]}


def stats(trades, open_pos=None):
    n = len(trades)
    if not n:
        return {"n": 0, "win": None, "mean": None, "sum": 0.0,
                "open": len(open_pos or [])}
    pnls = [float(t.get("pnl") or 0) for t in trades]
    wins = sum(1 for p in pnls if p > 0)
    return {"n": n, "win": round(wins / n, 3),
            "mean": round(sum(pnls) / n, 5),
            "sum": round(sum(pnls), 5),
            "open": len(open_pos or [])}
