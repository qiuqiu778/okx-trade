"""影子策略：同一套 xsm 入场（36h 横截面动量），但**出场改按实时信号**。

为什么单独开一条影子：用户希望「不按固定止盈止损、按实时信号决定何时出场」。
用 12 币 2 年 1H 回测过：按排名跌出前 K / 24h 动量转负 / 4h 动量转负出场，
全都比现役「持满 24h + 5% 硬止损 」差（+19.2bp/日 → -21.8 / +3.0 / -5.0bp）。
但回测是回测，先纸面跑两周看实时是否同号，再决定要不要上实盘。

口径（只记账，不下单、不碰真实仓位）：
  - 入场：每轮有空格就补「36h 最强做多 / 最弱做空」，空 1 个时补人少的那边；上限 10 仓
  - 出场：① 价格反向 5% 硬止损（灾难保护，保留）② 36h 排名跌出「多前 K / 空后 K」→ 信号出场
          ③ 持满 24h 兜底（防止信号一直不翻）
  - 成本：往返 4.5bp（maker 开 + maker 平），与回测口径一致
"""
COST = 0.00045          # 往返成本（占名义）
MAX_OPEN = 10           # 最多假想仓
K_RANK = 5              # 多单要求停在前 K 强，空单要求停在后 K 弱
STOP = 0.05             # 硬止损（价格反向 5%）
HOLD_SEC = 24 * 3600    # 时间兜底
LOOK_H = 36             # 排名用的动量窗口（小时）
MAX_TRADES = 300


def _mom(frames, iid):
    """36h 动量：用已收线的 1H 收盘价，最后一根 / 36 小时前 - 1。"""
    row = (frames or {}).get(iid) or {}
    df = row.get("1H")
    if df is None or not hasattr(df, "columns") or len(df) < LOOK_H + 2:
        return None
    try:
        c = df["close"].values
        base = float(c[-1 - LOOK_H])
        last = float(c[-1])
        return last / base - 1.0 if base > 0 else None
    except Exception:
        return None


def _px(frames, iid, prices):
    p = (prices or {}).get(iid)
    if p:
        return float(p)
    row = (frames or {}).get(iid) or {}
    df = row.get("15m")
    if df is None or not hasattr(df, "columns") or not len(df):
        return None
    try:
        return float(df["close"].iloc[-1])
    except Exception:
        return None


def _close(box, p, px, now, why):
    pnl = (float(px) / float(p["entry"]) - 1.0) * int(p["side"]) - COST
    box["trades"].append({"inst": p["inst"], "side": int(p["side"]),
                          "entry": p["entry"], "exit": round(float(px), 8),
                          "pnl": round(pnl, 5), "why": why,
                          "t_open": int(p["t"]), "t_close": int(now)})
    return 1


def advance(st, ctx):
    """推进一轮信号出场影子组合。返回 {name, opened, resolved, open, stats}。"""
    box = st.setdefault("shadow_sig", {})
    box.setdefault("signals", [])
    box.setdefault("trades", [])
    now = float(ctx["now"])
    frames = ctx.get("frames") or {}
    prices = ctx.get("prices") or {}
    ids = list(ctx.get("ids") or [])
    resolved = 0

    mom = {iid: _mom(frames, iid) for iid in ids}
    mom = {k: v for k, v in mom.items() if v is not None}
    order = sorted(mom, key=lambda k: mom[k])
    rank = {iid: i + 1 for i, iid in enumerate(order)}   # 1 = 最弱
    n = len(mom)

    # 1) 出场：硬止损 → 排名出场 → 时间兜底
    keep = []
    for p in box["signals"]:
        px = _px(frames, p["inst"], prices)
        if px is None:
            keep.append(p)
            continue
        roi = (px / float(p["entry"]) - 1.0) * int(p["side"])
        rk = rank.get(p["inst"])
        why = None
        if roi <= -STOP:
            why = "sl"
        elif rk is not None and ((p["side"] > 0 and rk < n - K_RANK + 1)
                                 or (p["side"] < 0 and rk > K_RANK)):
            why = "sig"
        elif now - float(p["t"]) >= HOLD_SEC:
            why = "time"
        if why:
            resolved += _close(box, p, px, now, why)
        else:
            keep.append(p)
    box["signals"] = keep

    # 2) 入场：有空位就补，多空各 1；只剩 1 个名额补人少的那边
    openmap = {p["inst"] for p in box["signals"]}
    free = MAX_OPEN - len(box["signals"])
    opened = 0
    if free > 0 and len(order) >= 5:
        long_n = sum(1 for p in box["signals"] if p["side"] > 0)
        short_n = len(box["signals"]) - long_n
        want = []
        if free >= 2:
            want = [order[-1], order[0]]
        else:
            want = [order[-1] if long_n <= short_n else order[0]]
        for iid in want:
            if iid in openmap:
                continue
            px = _px(frames, iid, prices)
            if px is None or px <= 0:
                continue
            side = 1 if iid == order[-1] else -1
            box["signals"].append({"inst": iid, "side": side, "entry": px,
                                   "t": int(now)})
            openmap.add(iid)
            opened += 1

    box["trades"] = box["trades"][-MAX_TRADES:]
    box["updated"] = int(now)
    box["stats"] = _stats(box)
    st.setdefault("shadow2", {})["xsm_sig"] = box
    return {"name": "xsm_sig", "opened": opened, "resolved": resolved,
            "open": len(box["signals"]), "stats": box["stats"]}


def _stats(box):
    ts = box.get("trades") or []
    pnls = [float(t.get("pnl") or 0) for t in ts]
    n = len(pnls)
    return {"n": n,
            "win": round(sum(1 for x in pnls if x > 0) / n, 3) if n else None,
            "mean": round(sum(pnls) / n, 5) if n else None,
            "sum": round(sum(pnls), 5),
            "open": len(box.get("signals") or []),
            "by_why": _by_why(ts)}


def _by_why(ts):
    out = {}
    for t in ts:
        w = str(t.get("why") or "")
        out[w] = out.get(w, 0) + 1
    return out
