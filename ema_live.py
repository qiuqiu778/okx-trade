"""实盘版 EMA 趋势策略（4H EMA48/144 交叉，持有 24h）。

为什么单独一个文件：原来的开仓逻辑是「7 因子条件数 ≥3」，
`edge_check.py` 已经证明那套扣费后是 -3.98%/笔。这里换成唯一在组合口径下
两段同号的候选（样本内 +3.7%/年 夏普 0.60，样本外 +4.9%/年 夏普 0.82），
逻辑简单到可以逐行核对：

  开仓：4H 收线 EMA48 上穿 EMA144 → 做多；下穿 → 做空
  出场：持满 24 小时无条件平仓；交易所侧还有止盈止损兜底
  仓位：每仓名义 = 权益 × ema_notional_pct（默认 1/6），固定低杠杆，
        和回测的组合口径一致，不放大风险

风险控制沿用原来那套：每单必有 TP/SL（挂不上就立即平仓），
熔断/当日亏损检查在 run_once 里已经做过，这里不重复。
"""
import time

import numpy as np

import trader as T


def _plan(row, equity, cfg, sig):
    """算这一笔的仓位和止盈止损。返回 t 字典或 (None, 原因)。"""
    meta = row["meta"]
    price = float(row["price"])
    if price <= 0:
        return None, "价格异常"
    lev = int(cfg.get("ema_lev", 5))
    target = equity * float(cfg.get("ema_notional_pct", 1.0 / 6))
    ctval, lotsz, minsz = meta["ctVal"], meta["lotSz"], meta["minSz"]
    need = minsz * ctval * price
    if need > target * 1.05:
        return None, f"最小下单 {need:.2f}U > 目标 {target:.2f}U"
    q = T.rnd_down(target / (price * ctval), lotsz)
    notional = q * ctval * price
    if q <= 0 or notional <= 0:
        return None, "算出来的张数为 0"
    sl_pct = float(cfg.get("ema_sl_pct", 0.08))
    tp_pct = float(cfg.get("ema_tp_pct", 0.12))
    return {"sz": q, "lev": lev, "notional": notional, "margin": notional / lev,
            "sl_dist": price * sl_pct, "tp_dist": price * tp_pct,
            "sl_roi": sl_pct * lev, "tp_roi": tp_pct * lev,
            # sig 是 open_position 判定多空的唯一依据，漏了会直接 KeyError
            "sig": int(sig), "kind": "ema", "price": price}, ""


def trade(api, rows, cfg, send, log=None):
    """一轮 EMA 策略：先出场，再补止盈止损，最后开新仓。"""
    log = log or T.log
    now = time.time()
    hold_sec = float(cfg.get("ema_hold_h", 24)) * 3600.0
    pos = T.current_positions(api)
    st = T.load_state()
    held = st.get("pos") or {}
    opened = closed = 0

    # ---- 1) 持满 24 小时 → 平仓 ----
    for iid, p in list(pos.items()):
        info = held.get(iid) or {}
        t0 = float(info.get("t") or 0)
        if not t0:
            continue                      # 不是本策略开的仓，不动它
        mins = (now - t0) / 60.0
        if now - t0 < hold_sec:
            log(f"  {iid:20} 持 {mins:.0f} 分钟，未到 {hold_sec/3600:.0f} 小时")
            continue
        log(f"  {iid:20} 持满 {mins/60:.1f} 小时 → 时间止盈止损平仓")
        if send:
            try:
                side = p.get("side") if p.get("side") in ("long", "short") else None
                api.close_position(iid, pos_side=side if T.HEDGE["on"] else None)
                T.mark_closed(iid)
                st = T.load_state()
                st.setdefault("pos", {}).pop(iid, None)
                T.save_state(st)
                pos.pop(iid, None)
                closed += 1
            except Exception as e:
                log(f"    平仓失败: {e}")

    # ---- 2) 裸仓巡检：每张仓位必须同时有止盈和止损 ----
    if pos:
        try:
            T.ensure_tpsl(api, pos, {r["instId"]: r["meta"] for r in rows}, send)
        except Exception as e:
            log(f"  止盈止损巡检异常: {type(e).__name__}: {e}")

    # ---- 3) 开新仓 ----
    equity = api.balance_usdt()
    slots = int(cfg.get("max_pos", 6)) - len(pos)
    if slots <= 0:
        log(f"  名额已满（{len(pos)}/{cfg.get('max_pos')}），本轮不开新仓")
        return {"opened": 0, "closed": closed, "slots": 0}

    sees = held.get("ema_seen") or {}
    cands = []
    for r in rows:
        cross = int(r.get("ema_cross") or 0)
        bar = r.get("bar_ts")
        if not cross or not bar:
            continue
        if r["instId"] in pos:
            continue
        if sees.get(r["instId"]) == bar:
            continue
        cands.append((cross, r, bar))
    cands.sort(key=lambda x: -abs(float(x[1].get("score") or 0)))

    for cross, r, bar in cands:
        if slots <= 0:
            break
        iid = r["instId"]
        t, why = _plan(r, equity, cfg, cross)
        if t is None:
            log(f"  {iid:20} 跳过：{why}")
            continue
        log(f"  {iid:20} {'多' if cross > 0 else '空'} [EMA交叉] "
            f"{t['sz']:g} 张 {t['lev']}x 名义 {t['notional']:,.2f} "
            f"SL {t['sl_dist']/t['price']:.1%} TP {t['tp_dist']/t['price']:.1%}")
        if not send:
            slots -= 1
            continue
        try:
            ok = T.open_position(api, r, t, cfg)
        except Exception as e:
            log(f"    下单异常: {type(e).__name__}: {e}")
            # 兜底：异常可能发生在「已成交、但止盈止损还没挂上」之间。
            # 这种情况绝对不能留着裸仓，发现就立刻平掉。
            try:
                p_now = T.current_positions(api).get(iid)
                if p_now:
                    log(f"    {iid} 有仓位但保护没挂上 → 立即平仓")
                    ps = p_now.get("side") if p_now.get("side") in ("long", "short") else None
                    api.close_position(iid, pos_side=ps if T.HEDGE["on"] else None)
                    T.mark_closed(iid)
            except Exception as e2:
                log(f"    兜底平仓也失败: {type(e2).__name__}: {e2}")
            continue
        if ok:
            st = T.load_state()
            st.setdefault("pos", {}).setdefault(iid, {})["t"] = int(now)
            st.setdefault("ema_seen", {})[iid] = bar
            T.save_state(st)
            slots -= 1
            opened += 1

    if not send:
        log("DRY-RUN：以上是 EMA 策略的计划，没有下单")
    return {"opened": opened, "closed": closed, "slots": max(0, slots)}
