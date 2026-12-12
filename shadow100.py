"""影子账本 v2：100 USDT 初始资金，按 15m 信号模拟开仓/平仓，只记账、不下单。

用户 2026-12-12 要求：
  「影子开仓根据信号模拟开仓平仓，初始 100u」
  「只做主流币（知名）和知名山寨币」「杠杆拉满」「15 分钟 K 线信号」

和 strategies/shadow.py（4H EMA 纸面）不同，这一份直接复用**现役 15m 策略**的
scan() 候选：入场、止损、止盈、持仓上限、风险比例全部和实盘同一套参数
（m15_sig.plan，含 lev_mode="max"），唯一区别是不发订单、资金是虚拟的 100u。

记账口径（和回测一致，方便直接对照）：
  · 每笔入场风险 = 当时权益 × risk_pct（默认 0.6%），止损打掉亏这么多
  · 开/平仓各扣 4.5bp 手续费（taker 口径，偏保守）
  · 用已收线 15m bar 的 high/low 判 SL/TP；同一根 bar 同时触发 → 按止损算（保守）
  · 持满 hold_bars 根 15m 仍未触发 → 按最新收盘价平（时间止损）
  · 权益 = 100 + 已实现盈亏；浮盈浮亏不写进 equity，另给 open_upl 字段
"""
import time

import numpy as np

START_EQ = 100.0      # 用户指定：初始 100 USDT
FEE_BPS = 4.5         # 单边手续费（taker），回测同口径
MAX_POS = 10          # 和实盘 max_pos 一致
_SLIP_BPS = 1.0       # 模拟滑点（市价止损），1bp
# 分批止盈之后余仓的移动止盈（用户 2026-12-12 23:04「应该是止盈一半另外的移动止盈止损」）：
#   PART_R   : 浮盈到几个 R 平一半（0.5R = +1 单位，用户的「赚1」）
#   TRAIL_GATE_R: 峰值浮盈到几 R 之后才开始移动（0 = 分批后立刻移动）
#   TRAIL_DIST_R: 止损跟在高点后面几个 R（只抬不降，最低保本）
# 回测（12 币 2 年 40556 笔、同出场）：回撤 0.5R -0.014 / 0.75R -0.010 / 1.0R -0.004 /
# 1.5R +0.001 / 保本不动 +0.005 —— 收得越紧越吃趋势尾部，所以用最宽的 1.5R：
# 只在峰值 ≥1.5R 后把止损抬到「峰值 −1.5R」，既兑现「移动止盈」，又几乎不伤期望。
PART_R = 0.5
TP_R = 2.5
TRAIL_GATE_R = 1.5
TRAIL_DIST_R = 1.5


def _sh(st):
    sh = st.setdefault("shadow100", {})
    if not sh:
        sh.update({"equity": START_EQ, "start_ts": int(time.time()), "open": [],
                   "trades": [], "peak": START_EQ, "seen": {}, "updated": 0})
    sh.setdefault("open", [])
    sh.setdefault("trades", [])
    sh.setdefault("seen", {})
    sh.setdefault("peak", sh.get("equity") or START_EQ)
    return sh


def _bars_of(frames, iid):
    row = frames.get(iid) or {}
    df = row.get("15m")
    if df is None or not hasattr(df, "columns") or len(df) == 0:
        return None
    return df


def _close(sh, p, px, why, now, frac=1.0):
    """平仓 / 部分止盈。

    frac<1：只做分批止盈，盈亏累计到仓位上，**不写成交**（一笔仓最终只出一条记录）；
    frac>=1：平掉剩余仓位，把分批止盈的已实现盈亏合并，写一条成交。
    R 的分母始终是开仓时的原始风险（sl_loss），分批不会把 R 放大。
    """
    side = int(p["side"])
    frac = max(0.0, min(1.0, float(frac)))
    entry = float(p["entry"])
    notional = float(p["sz"]) * frac * float(p["ctVal"]) * entry
    px = float(px)
    gross = (px / entry - 1.0) * side * notional
    fee = notional * FEE_BPS / 1e4 * 2          # 开+平
    pnl = gross - fee
    sh["equity"] = float(sh.get("equity") or START_EQ) + pnl
    sh["peak"] = max(float(sh.get("peak") or START_EQ), sh["equity"])
    if frac < 1.0:
        p["real_pnl"] = float(p.get("real_pnl") or 0.0) + pnl
        p["real_fee"] = float(p.get("real_fee") or 0.0) + fee
        p["real_gross"] = float(p.get("real_gross") or 0.0) + gross
        p["partial_px"] = px
        p["partial_r"] = round(pnl / max(float(p.get("sl_loss") or 0.0), 1e-9), 4)
        return None
    total_pnl = float(p.get("real_pnl") or 0.0) + pnl
    total_fee = float(p.get("real_fee") or 0.0) + fee
    total_gross = float(p.get("real_gross") or 0.0) + gross
    sl_loss = max(float(p.get("sl_loss") or 0.0), 1e-9)
    tr = {"inst": p["inst"], "side": side, "entry": entry, "exit": px,
          "frac": 1.0,
          "pnl": round(total_pnl, 4), "gross": round(total_gross, 4),
          "fee": round(total_fee, 4),
          "r": round(total_pnl / sl_loss, 4), "why": why,
          "partial": bool(p.get("partial_done")),
          "partial_px": p.get("partial_px"),
          "partial_r": p.get("partial_r"),
          "lev": p.get("lev"), "held_min": round((now - float(p["t"])) / 60, 1),
          "t_open": int(p["t"]), "t": int(now),
          "score": p.get("score"), "adx": p.get("adx")}
    sh["trades"].append(tr)
    sh["trades"] = sh["trades"][-400:]
    return tr


def step(st, cands, frames, meta, cfg=None, now=None):
    """推进一轮：先按最新 bar 平仓，再按候选开新影子仓。返回本轮事件计数。"""
    cfg = cfg or {}
    now = float(now if now is not None else time.time())
    sh = _sh(st)
    op, cl = 0, 0
    # 影子账本只跟「已收线 15m bar」走：入场价 = 信号 bar 收盘价
    for p in list(sh["open"]):
        df = _bars_of(frames, p["inst"])
        why, px = None, None
        if df is not None:
            bar = df.iloc[-1]
            bt = float(df.index[-1].timestamp())
            if bt <= float(p["t"]) + 1:
                continue                       # 还没有新 bar，不判
            opn = float(bar["open"])
            hi, lo, close = float(bar["high"]), float(bar["low"]), float(bar["close"])
            side = int(p["side"])
            entry = float(p["entry"])
            sl_pct = float(p["sl_pct"])
            sl_px, tp_px = float(p["sl_px"]), float(p["tp_px"])
            part_px = float(p["part_px"]) if p.get("part_px") \
                else entry * (1 + PART_R * sl_pct * side)
            partial = bool(p.get("partial_done"))
            hit_sl = lo <= sl_px if side > 0 else hi >= sl_px
            hit_tp = hi >= tp_px if side > 0 else lo <= tp_px
            hit_part = hi >= part_px if side > 0 else lo <= part_px
            if hit_sl:                          # 同 bar 双触发按止损（保守）；跳空按开盘价
                fill = min(opn, sl_px) if side > 0 else max(opn, sl_px)
                if partial:
                    why = "移动止盈" if (sl_px - entry) * side > 1e-12 else "保本"
                    px = fill
                else:
                    why = "止损"
                    px = fill * (1 - side * _SLIP_BPS / 1e4)
            elif hit_tp:
                why, px = "止盈", tp_px
            elif hit_part and not partial:
                # 分批止盈：+PART_R 平一半（用户「赚1」），余仓先移到保本，
                # 之后按下面的移动止盈止损跟着价格走。
                _close(sh, p, part_px, "分批止盈", now, frac=0.5)
                p["partial_done"] = True
                p["sz"] = float(p["sz"]) * 0.5
                p["sl_px"] = entry
                p["peak_px"] = max(entry, hi) if side > 0 else min(entry, lo)
                cl += 1
            elif (bt - float(p["t"])) >= float(p.get("hold_bars") or 96) * 900:
                why, px = "时间平仓", close
            if why is None:
                # 移动止盈止损（用户 2026-12-12 要求「止盈一半另外的移动止盈止损」）：
                # 只用**已收线** bar 的极值抬止损，下一根生效（不看未来）。
                # 峰值浮盈 ≥ TRAIL_GATE_R 后启动，止损跟在高点后 TRAIL_DIST_R，只抬不降。
                peak = float(p.get("peak_px") or entry)
                peak = max(peak, hi) if side > 0 else min(peak, lo)
                p["peak_px"] = peak
                if p.get("partial_done"):
                    Rpx = entry * sl_pct
                    fav = (peak - entry) * side / Rpx
                    if fav >= TRAIL_GATE_R:
                        cand = peak - side * TRAIL_DIST_R * Rpx
                        if side > 0:
                            p["sl_px"] = max(float(p["sl_px"]), cand)
                        else:
                            p["sl_px"] = min(float(p["sl_px"]), cand)
            p["last_bar"] = bt
        if why:
            _close(sh, p, px, why, now)
            sh["open"].remove(p)
            cl += 1
    # 同币已有影子仓就不再开（避免同一信号重复）
    held = {p["inst"] for p in sh["open"]}
    rows = sorted(cands or [], key=lambda c: (float((c.get("ev") or {}).get("adx") or 0),
                                              -float((c.get("ev") or {}).get("atr_pct") or 0)),
                  reverse=True)
    eq = float(sh.get("equity") or START_EQ)
    for c in rows:
        if len(sh["open"]) >= MAX_POS:
            break
        iid = c.get("inst")
        if not iid or iid in held:
            continue
        ev = c.get("ev") or {}
        seen = sh["seen"]
        if seen.get(iid) == ev.get("bar_ts"):
            continue
        seen[iid] = ev.get("bar_ts")
        try:
            import m15_sig as S
            m = meta.get(iid) or {}
            plan, why = S.plan(int(ev.get("side") or 0), float(c.get("price") or 0),
                               float(ev.get("atr_pct") or 0), max(eq, 1.0), m, cfg)
        except Exception:
            plan, why = None, "计划异常"
        if not plan:
            continue
        price = float(plan["price"])
        p = {"inst": iid, "side": int(plan["sig"]), "entry": price,
             "sz": float(plan["sz"]), "ctVal": float(m["ctVal"]),
             "lev": int(plan["lev"]), "sl_pct": float(plan["sl_pct"]),
             "tp_pct": float(plan["tp_pct"]),
             "sl_px": price * (1 - plan["sl_pct"]) if plan["sig"] > 0
             else price * (1 + plan["sl_pct"]),
             "tp_px": price * (1 + plan["tp_pct"]) if plan["sig"] > 0
             else price * (1 - plan["tp_pct"]),
             "sl_loss": float(plan["sl_loss"]), "t": now,
             "hold_bars": int((cfg.get("hold_bars") or 96)),
             "score": ev.get("score"), "adx": ev.get("adx"),
             "bar_ts": ev.get("bar_ts"), "last_bar": 0.0,
             "partial_done": False,
             "part_px": price * (1 + PART_R * plan["sl_pct"]) if plan["sig"] > 0
             else price * (1 - PART_R * plan["sl_pct"]),
             "peak_px": price, "real_pnl": 0.0, "real_fee": 0.0,
             "real_gross": 0.0}
        sh["open"].append(p)
        held.add(iid)
        op += 1
    # 浮动盈亏（只展示，不进 equity）；同时把每个仓的最新价/浮盈写进记录，
    # 面板要显示「影子开仓/平仓」就得有 mark，不能只给一个总数。
    upl = 0.0
    for p in sh["open"]:
        df = _bars_of(frames, p["inst"])
        if df is None:
            continue
        px = float(df["close"].iloc[-1])
        notional = float(p["sz"]) * float(p["ctVal"]) * float(p["entry"])
        up = (px / float(p["entry"]) - 1.0) * int(p["side"]) * notional
        p["mark"] = round(px, 10)
        p["upl"] = round(up, 4)
        p["upl_roi"] = round(up / max(notional / max(int(p["lev"]), 1), 1e-9), 4)
        upl += up
    sh["upl"] = round(upl, 4)
    sh["updated"] = int(now)
    st["shadow100"] = sh
    return {"opened": op, "closed": cl}


def stats(sh):
    """统计块：胜率 / 每笔 R / 期望 / 最大回撤 / 权益。"""
    tr = (sh or {}).get("trades") or []
    n = len(tr)
    wins = [t for t in tr if float(t.get("pnl") or 0) > 0]
    rs = [float(t.get("r") or 0) for t in tr]
    eqs = [START_EQ]
    e = START_EQ
    for t in tr:
        e += float(t.get("pnl") or 0)
        eqs.append(e)
    peak, dd = START_EQ, 0.0
    for v in eqs:
        peak = max(peak, v)
        dd = max(dd, (peak - v) / peak if peak > 0 else 0.0)
    return {"n": n, "win": round(len(wins) / n, 3) if n else None,
            "mean_r": round(float(np.mean(rs)), 4) if rs else None,
            "sum_r": round(float(np.sum(rs)), 4) if rs else None,
            "pnl": round(float(sh.get("equity") or START_EQ) - START_EQ, 4),
            "equity": round(float(sh.get("equity") or START_EQ), 4),
            "ret": round((float(sh.get("equity") or START_EQ) / START_EQ - 1) * 100, 2),
            "max_dd": round(dd, 4), "open": len((sh or {}).get("open") or []),
            "uptime_h": round((int(sh.get("updated") or 0) - int(sh.get("start_ts") or 0))
                              / 3600, 1)}


def payload(st):
    """给 status.json 的精简块（手机面板直接读）。"""
    sh = (st or {}).get("shadow100") or {}
    if not sh:
        return {"stats": None, "open": [], "recent": []}
    s = stats(sh)
    return {"stats": s,
            "open": [{k: p.get(k) for k in ("inst", "side", "lev", "entry", "mark",
                                            "upl", "upl_roi", "sl_px", "tp_px", "score",
                                            "partial_done", "part_px", "peak_px")}
                     for p in (sh.get("open") or [])],
            "recent": [{"inst": t.get("inst"), "side": t.get("side"), "pnl": t.get("pnl"),
                        "r": t.get("r"), "why": t.get("why"), "held_min": t.get("held_min"),
                        "partial": t.get("partial"), "partial_r": t.get("partial_r")}
                       for t in (sh.get("trades") or [])[-8:]],
            "upl": sh.get("upl"),
            "updated": sh.get("updated"),
            "start_eq": START_EQ}
