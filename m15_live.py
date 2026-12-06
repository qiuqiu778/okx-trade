"""15m 多指标共振——实盘执行（用户 4 条红线的落地）。

四条红线在这里的落点：
  1. 15m K 线：每次只看「最后一根已收线的 15m bar」，信号成立才开仓；
     信号 bar 收盘超过 max_gap_min（8 分钟）就不追，避免拿过期信号进场。
  2. 多指标同时满足：m15_sig 里 7 个指标投票，要求 **6 个同向**；
     而且 4H 方向必须一致、ADX>25、ATR 不能太离谱、只在 UTC 12-22 交易。
  3. 杠杆 30~75：杠杆由止损宽度反推（lev = 0.30 / 止损%），夹在 [30,75]，
     这样「止损打掉 = 保证金 30%」，离强平（1/lev）永远还有 2 倍以上距离。
  4. 止盈止损必须做好：plan() 必须同时给出止盈和止损才允许下单；
     开仓后立刻挂止盈 + 止损，**止盈用挂单（maker 0.02%，不是市价 0.05%）**，
     挂不上就立即平仓；每轮巡检缺哪条补哪条，并对已平仓的币清理残留挂单。

出场：止盈 3R / 止损 2.5×ATR / 持满 24 小时无条件平仓。
"""
import time

import m15_sig as S
import trader as T
import universe as U
from okx import OkxError


def _log(log, msg):
    (log or T.log)(msg)


# ---------------- 更高周期方向 ----------------
def _dirs(api, iid):
    d1 = api.candles(iid, "1H", 200)
    d4 = api.candles(iid, "4H", 120)
    h1 = S.dir_from(d1, 20, 50) if len(d1) >= 60 else 0.0
    h4 = S.dir_from(d4, 12, 48) if len(d4) >= 60 else 0.0
    return h1, h4


# ---------------- 平仓 / 挂单 ----------------
def _close(api, iid, p, log, why=""):
    try:
        side = p.get("side") if p.get("side") in ("long", "short") else None
        api.close_position(iid, pos_side=side if T.HEDGE["on"] else None)
        T.mark_closed(iid)
        st = T.load_state()
        (st.get("pos") or {}).pop(iid, None)
        T.save_state(st)
        _log(log, f"  {iid:20} 平仓完成 {why}")
        return True
    except Exception as e:
        _log(log, f"  {iid:20} 平仓失败 {type(e).__name__}: {e}")
        return False


def _tp_limit(api, iid, long_, sz, px):
    """止盈用「挂单」而不是条件单：条件单触发后是市价（0.05%），挂单是 maker（0.02%）。"""
    body = {"instId": iid, "tdMode": "cross", "side": "sell" if long_ else "buy",
            "ordType": "limit", "sz": T.fs(sz), "px": T.fs(px), "reduceOnly": "true"}
    if T.HEDGE["on"]:
        body["posSide"] = "long" if long_ else "short"
    return api.private("POST", "/api/v5/trade/order", body=body)


def _cancel_tp_algo(api, iid):
    """把条件单里的止盈撤掉（止损保留），止盈改由挂单承担。"""
    try:
        algos = T.pending_algos(api).get(iid, [])
    except OkxError:
        return 0
    tps = [a for a in algos if a.get("tpTriggerPx")]
    for a in tps:
        try:
            api.private("POST", "/api/v5/trade/cancel-algos",
                        body=[{"instId": iid, "algoId": a["algoId"]}])
        except OkxError as e:
            _log(T.log, f"    撤止盈条件单失败 {iid}: {e}")
    return len(tps)


def _cleanup_flat(api, pos, send, log):
    """兜底清理：已经没仓位、却还挂着这个币的条件单/减仓单，全部撤掉。

    为什么要清：止盈是「减仓挂单」，如果止损先打到，仓位没了，
    这个挂单会留在盘口；以后再开仓时它可能把新仓位平掉。
    """
    if not send:
        return 0
    killed = 0
    try:
        algos = T.pending_algos(api)
    except OkxError:
        algos = {}
    for iid, al in algos.items():
        if iid in pos:
            continue
        for a in al:
            try:
                api.private("POST", "/api/v5/trade/cancel-algos",
                            body=[{"instId": iid, "algoId": a["algoId"]}])
                killed += 1
            except OkxError:
                pass
    try:
        pend = api.private("GET", "/api/v5/trade/orders-pending", {"instType": "SWAP"}) or []
    except OkxError:
        pend = []
    for o in pend:
        iid = o.get("instId")
        if iid in pos:
            continue
        if str(o.get("reduceOnly", "")).lower() != "true":
            continue
        try:
            api.private("POST", "/api/v5/trade/cancel-order",
                        body={"instId": iid, "ordId": o.get("ordId")})
            killed += 1
        except OkxError:
            pass
    if killed:
        _log(log, f"  清理已平仓币种的残留挂单 {killed} 条")
    return killed


def _repair(api, pos, held, meta, send, log):
    """巡检：m15 仓位必须同时有止盈和止损；缺了就按开仓时记录的距离补挂。"""
    if not pos:
        return 0
    try:
        algos = T.pending_algos(api)
    except OkxError as e:
        _log(log, f"  查询条件单失败: {e}")
        return 0
    try:
        pend = api.private("GET", "/api/v5/trade/orders-pending", {"instType": "SWAP"}) or []
    except OkxError:
        pend = []
    resting = {}
    for o in pend:
        resting.setdefault(o.get("instId"), []).append(o)
    fixed = 0
    for iid, p in pos.items():
        info = held.get(iid) or {}
        m = meta.get(iid)
        if not m:
            continue
        al = algos.get(iid, [])
        has_tp = any(a.get("tpTriggerPx") for a in al) or bool(resting.get(iid))
        has_sl = any(a.get("slTriggerPx") for a in al)
        if has_tp and has_sl:
            continue
        if info.get("strategy") != "m15":
            # 不是本策略开的仓（比如残留的老策略仓位）：有保护就不碰，
            # 一点保护都没有就直接平掉——裸仓比平错更危险。
            _log(log, f"  {iid:20} 非本策略仓位且缺保护 → 立即平仓保命")
            if send:
                _close(api, iid, p, log, "（裸仓）")
            continue
        entry = float(p.get("avg_px") or 0)
        sl_pct = float(info.get("sl_pct") or 0)
        tp_pct = float(info.get("tp_pct") or 0)
        if entry <= 0 or sl_pct <= 0 or tp_pct <= 0:
            _log(log, f"  {iid:20} 缺保护且没有开仓记录 → 立即平仓保命")
            if send:
                _close(api, iid, p, log, "（无保护记录）")
            continue
        long_ = p.get("side") == "long" if T.HEDGE["on"] else p.get("pos", 0) > 0
        sign = 1 if long_ else -1
        sz = T.rnd_down(abs(p["pos"]), m["lotSz"])
        tp = T.rnd_px(entry * (1 + sign * tp_pct), m["tickSz"])
        sl = T.rnd_px(entry * (1 - sign * sl_pct), m["tickSz"])
        _log(log, f"  {iid:20} 补保护 {'TP ' + T.fs(tp) if not has_tp else ''} "
                  f"{'SL ' + T.fs(sl) if not has_sl else ''}")
        if not send:
            continue
        try:
            if not has_tp:
                _tp_limit(api, iid, long_, sz, tp)
            if not has_sl:
                T.place_leg(api, iid, "sell" if long_ else "buy",
                            p.get("side") if T.HEDGE["on"] else None, sz, sl, "sl")
            fixed += 1
        except OkxError as e:
            _log(log, f"    补挂失败: {e}")
    return fixed


# ---------------- 主循环 ----------------
def trade(api, cfg, send, log=None, now=None):
    """一轮：时间止损 → 保护巡检 → 残留清理 → 扫 15m 信号开仓。

    cfg 是 trader.CFG（账户级：max_pos / 池子），
    mc 是策略级参数（S.P 被 cfg["m15"] 覆盖）。
    """
    mc = {**S.P, **(cfg.get("m15") or {})}
    now = float(now if now is not None else time.time())   # 测试可以注入固定时间
    hold_sec = float(mc["hold_bars"]) * 900.0
    st = T.load_state()
    held = st.get("pos") or {}
    pos = T.current_positions(api)
    opened = closed = 0

    # ---- 1) 持满 24 小时 → 时间止损 ----
    for iid, p in list(pos.items()):
        info = held.get(iid) or {}
        if info.get("strategy") != "m15":
            continue
        t0 = float(info.get("t") or 0)
        if not t0:
            continue
        mins = (now - t0) / 60.0
        if now - t0 < hold_sec:
            _log(log, f"  {iid:20} 持 {mins:.0f} 分钟，未到 24 小时")
            continue
        _log(log, f"  {iid:20} 持满 {mins/60:.1f} 小时 → 时间止损平仓")
        if send and _close(api, iid, p, log, "（时间止损）"):
            pos.pop(iid, None)
            closed += 1

    # ---- 2) 保护巡检 + 残留清理 ----
    meta = U.swap_meta(api)
    try:
        _repair(api, pos, held, meta, send, log)
        _cleanup_flat(api, pos, send, log)
    except Exception as e:
        _log(log, f"  巡检异常 {type(e).__name__}: {e}")

    # ---- 3) 开新仓 ----
    slots = int(cfg.get("max_pos", 6)) - len(pos)
    if slots <= 0:
        _log(log, f"  名额已满（{len(pos)}），本轮不开新仓")
        return {"opened": 0, "closed": closed, "slots": 0}

    # 每日开仓笔数上限：15m 信号多，不掐住的话手续费会吃掉一切
    today = time.strftime("%Y-%m-%d", time.gmtime(now))
    if st.get("m15_day") != today:
        st["m15_day"], st["m15_n"] = today, 0
        T.save_state(st)
    left_today = int(mc["max_trades_day"]) - int(st.get("m15_n") or 0)
    if left_today <= 0:
        _log(log, f"  今日已开 {st.get('m15_n')} 笔，达到上限 {mc['max_trades_day']} → 不再开仓")
        return {"opened": 0, "closed": closed, "slots": slots}

    equity = api.balance_usdt()
    pool, _ = T.get_pool(api, cfg, st)
    ids = [i for i in dict.fromkeys(list(pool) + list(pos)) if i in meta]
    if not ids:
        _log(log, "  池子为空")
        return {"opened": 0, "closed": closed, "slots": slots}
    _log(log, f"  扫 {len(ids)} 个币的 15m 信号（门槛：{mc['need']}/7 指标同向）")

    seen = st.get("m15_seen") or {}
    cands = []
    for iid in ids:
        if iid in pos:
            continue
        try:
            h1, h4 = _dirs(api, iid)
            if h1 == 0 or h4 == 0:
                continue
            df = api.candles(iid, "15m", 300)
            if len(df) < 260:
                continue
            f = S.build(df, htf=h1, htf4=h4)
            sig = S.last_signal(f, mc)
        except Exception as e:
            _log(log, f"    {iid} 取数/计算失败 {type(e).__name__}")
            continue
        if not sig:
            continue
        bar_ts = sig["bar_ts"]
        if seen.get(iid) == bar_ts:
            continue                       # 这根 bar 已经处理过
        lag = now - (bar_ts + 900)         # 信号 bar 收盘到现在过了多久
        st.setdefault("m15_seen", {})[iid] = bar_ts
        T.save_state(st)
        if lag > float(mc["max_gap_min"]) * 60:
            _log(log, f"    {iid:20} 信号已过期 {lag/60:.0f} 分钟 → 不追")
            continue
        cands.append((abs(sig["score"]), iid, sig, df))

    cands.sort(key=lambda x: -x[0])
    if not cands:
        _log(log, "  本轮没有满足条件的 15m 共振信号")
    for _sc, iid, sig, df in cands:
        if slots <= 0 or left_today <= 0:
            break
        side = sig["side"]
        price = float(df["close"].iloc[-1])
        t, why = S.plan(side, price, sig["atr_pct"], equity, meta[iid], mc)
        if t is None:
            _log(log, f"  {iid:20} 跳过：{why}")
            continue
        _log(log, f"  {iid:20} {'多' if side > 0 else '空'} 共振 {int(abs(sig['score']))}/7 "
                  f"{sig['bar_close_utc']}Z | {t['sz']:g} 张 {t['lev']}x "
                  f"名义 {t['notional']:,.2f} 保证金 {t['margin']:,.2f} | "
                  f"SL {t['sl_pct']:.2%}({t['sl_loss']:.3f}U) TP {t['tp_pct']:.2%}")
        _log(log, "     指标：" + " ".join(f"{k}{v:+d}" for k, v in sig["detail"].items()))
        row = {"instId": iid, "meta": meta[iid]}
        if not send:
            slots -= 1
            continue
        try:
            ok = T.open_position(api, row, t, {**cfg, "maker_only": False,
                                               "maker_wait_sec": 3})
        except Exception as e:
            _log(log, f"    下单异常 {type(e).__name__}: {e}")
            try:
                p_now = T.current_positions(api).get(iid)
                if p_now:
                    _log(log, f"    {iid} 有仓位但保护没挂上 → 立即平仓")
                    _close(api, iid, p_now, log, "（下单异常）")
            except Exception as e2:
                _log(log, f"    兜底平仓也失败 {type(e2).__name__}: {e2}")
            continue
        if not ok:
            continue

        # 止盈改成「减仓挂单」（maker），条件单里的止盈撤掉，止损保留
        try:
            p_now = T.current_positions(api).get(iid) or {}
            entry = float(p_now.get("avg_px") or 0) or t["price"]
            long_ = side > 0
            sz_actual = T.rnd_down(abs(p_now.get("pos") or t["sz"]), meta[iid]["lotSz"])
            tp_px = T.rnd_px(entry * (1 + (t["tp_pct"] if long_ else -t["tp_pct"])),
                             meta[iid]["tickSz"])
            n_cancel = _cancel_tp_algo(api, iid)
            _tp_limit(api, iid, long_, sz_actual, tp_px)
            _log(log, f"    止盈挂单 {T.fs(tp_px)}（maker 0.02%），撤掉条件止盈 {n_cancel} 条")
        except Exception as e:
            _log(log, f"    止盈改挂单失败 {type(e).__name__}: {e} → 保留条件止盈兜底")

        st = T.load_state()
        pp = st.setdefault("pos", {}).setdefault(iid, {})
        pp.update({"t": int(now), "strategy": "m15", "sl_pct": t["sl_pct"],
                   "tp_pct": t["tp_pct"], "atr_pct": sig["atr_pct"],
                   "bar_ts": sig["bar_ts"], "side": "long" if side > 0 else "short",
                   "lev": t["lev"], "sl_dist": t["sl_dist"], "tp_dist": t["tp_dist"]})
        st["m15_n"] = int(st.get("m15_n") or 0) + 1
        st.setdefault("m15_seen", {})[iid] = sig["bar_ts"]
        T.save_state(st)
        slots -= 1
        left_today -= 1
        opened += 1
    return {"opened": opened, "closed": closed, "slots": max(0, slots)}


def scan_signals(api, cfg, send=False, log=None):
    """只扫不下的诊断模式（--check 用）：把 7 个指标的票打出来。"""
    mc = {**S.P, **(cfg.get("m15") or {})}
    st = T.load_state()
    meta = U.swap_meta(api)
    pool, _ = T.get_pool(api, cfg, st)
    _log(log, f"扫描 {len(pool)} 个币的 15m 共振信号（门槛 {mc['need']}/7）")
    hits = 0
    for iid in pool:
        if iid not in meta:
            continue
        try:
            h1, h4 = _dirs(api, iid)
            df = api.candles(iid, "15m", 300)
            if len(df) < 260:
                continue
            f = S.build(df, htf=h1, htf4=h4)
            sig = S.last_signal(f, mc)
            M = S.vote_matrix(f)
            score, valid = float(M[:, -1].sum()), int((M[:, -1] != 0).sum())
            ap = float(f["atr_pct"].iloc[-1])
        except Exception as e:
            _log(log, f"  {iid} 跳过 {type(e).__name__}")
            continue
        _log(log, f"  {iid:20} {'命中' if sig else '----'} 票 {score:+.0f}/7 valid {valid} "
                  f"ADX {f['adx'].iloc[-1]:4.0f} ATR {ap:5.2%} 1H {h1:+.0f} 4H {h4:+.0f}")
        if sig:
            hits += 1
    _log(log, f"共 {hits} 个信号")
    return hits
