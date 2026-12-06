"""影子策略记账：只记假想成交，不下单、不碰真实仓位。

为什么单独一层：策略插件负责「出信号」，记账负责「假设按这个信号做会怎样」。
两者分开以后，同一个策略既能在实盘跑、也能在影子跑，代码不用抄两遍。

口径：
  - 入场价 = 信号那根已收线 bar 的收盘价（实盘是下一轮开盘价，这里偏保守地不用最优价）
  - 出场 = 持满策略规定的 hold_sec，按当时最新价平
  - 成本 = 往返 4.5bp（maker 开 + maker 平），和 m15 的回测口径一致
"""
COST = 0.00045          # 往返手续费（占比）
MAX_SIGNALS = 200       # 未到期信号最多留多少条
MAX_TRADES = 300        # 已平仓记录最多留多少条


def advance(st, strat, cands, ctx):
    """推进影子组合一轮。返回 {name, opened, resolved, open, stats}。"""
    box = st.setdefault("shadow2", {}).setdefault(strat.name, {})
    signals = box.setdefault("signals", [])
    trades = box.setdefault("trades", [])
    box.setdefault("seen", {})
    now = float(ctx["now"])
    prices = ctx.get("prices") or {}
    hold = float(strat.hold_sec()) if hasattr(strat, "hold_sec") else 24 * 3600.0
    opened = resolved = 0

    # 1) 到期平仓
    keep = []
    for s in signals:
        px = prices.get(s["inst"])
        if px is None or now - float(s["t"]) < hold:
            keep.append(s)
            continue
        pnl = (float(px) / float(s["entry"]) - 1.0) * int(s["side"]) - COST
        trades.append({"inst": s["inst"], "side": int(s["side"]),
                       "entry": s["entry"], "exit": round(float(px), 8),
                       "pnl": round(pnl, 5), "t_open": int(s["t"]),
                       "t_close": int(now), "strategy": strat.name})
        resolved += 1
    box["signals"] = keep
    openmap = {s["inst"] for s in box["signals"]}
    box["seen"] = dict(list((box.get("seen") or {}).items())[-600:])

    # 2) 新信号入账（同一币已经有影子仓位就不再开）
    for c in cands:
        iid, bar = c["inst"], c.get("bar_ts")
        if iid in openmap or box["seen"].get(iid) == bar:
            continue
        side = int(c.get("side") or (c.get("ev") or {}).get("side") or 0)
        if not side:
            continue
        box["seen"][iid] = bar
        box["signals"].append({"inst": iid, "side": side, "entry": float(c["price"]),
                               "t": int(now), "bar": bar})
        openmap.add(iid)
        opened += 1

    box["signals"] = box["signals"][-MAX_SIGNALS:]
    box["trades"] = box["trades"][-MAX_TRADES:]
    box["updated"] = int(now)
    box["stats"] = stats(box["trades"], box["signals"])
    return {"name": strat.name, "opened": opened, "resolved": resolved,
            "open": len(box["signals"]), "stats": box["stats"]}


def stats(trades, open_signals=None):
    n = len(trades)
    if not n:
        return {"n": 0, "win": None, "mean": None, "sum": 0.0,
                "open": len(open_signals or [])}
    pnls = [float(t.get("pnl") or 0) for t in trades]
    return {"n": n, "win": round(sum(1 for x in pnls if x > 0) / n, 3),
            "mean": round(sum(pnls) / n, 5), "sum": round(sum(pnls), 5),
            "open": len(open_signals or [])}


def summary(st):
    """给 status.json 用：每条影子策略一行。"""
    out = []
    for name, box in (st.get("shadow2") or {}).items():
        s = box.get("stats") or stats(box.get("trades") or [], box.get("signals") or [])
        out.append({"name": name, "open": s.get("open"), "n": s.get("n"),
                    "win": s.get("win"), "mean": s.get("mean"), "sum": s.get("sum"),
                    "recent": [{"inst": t.get("inst"), "side": t.get("side"),
                                "pnl": t.get("pnl")}
                               for t in (box.get("trades") or [])[-3:]],
                    "updated": box.get("updated")})
    return out
