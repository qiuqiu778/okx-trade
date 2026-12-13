"""15m 多指标共振——实盘执行（用户 4 条红线的落地）。

四条红线在这里的落点：
  1. 15m K 线：每次只看「最后一根已收线的 15m bar」，信号成立才开仓；
     信号 bar 收盘超过 max_gap_min（8 分钟）就不追，避免拿过期信号进场。
     扫描节奏由 watch.py 跟收线对齐（watch.entry_due）：每根 bar 收线后 30 秒
     扫一次，正常迟滞 <1 分钟；max_gap 退化成一个安全网（主循环被堵/接口挂时才触发）。
  2. 多指标同时满足：m15_sig 里 7 个指标投票，要求 **6 个同向**；
     而且 4H 方向必须一致、ADX>25、ATR 不能太离谱、只在 UTC 12-22 交易。
  3. 杠杆 30~75：杠杆由止损宽度反推（lev = 0.30 / 止损%），夹在 [30,75]，
      这样「止损打掉 = 保证金 30%」，离强平（1/lev）永远还有 2 倍以上距离。
  4. 止盈止损必须做好：plan() 必须同时给出止盈和止损才允许下单；
      开仓后立刻挂止盈 + 止损，**止盈用挂单（maker 0.02%，不是市价 0.05%）**，
      挂不上就立即平仓；每轮巡检缺哪条补哪条，并对已平仓的币清理残留挂单。

出场：止盈按杠杆档的 tp_r / 止损 3.5×ATR（保底 0.6%）/ 保证金 ROI 到档位后阶梯移动止损
      （30–40x：35% 起，每 +10% 上移一档；回落到止损线就平仓）/ 持满 24 小时无条件平仓。
开仓闸门：同方向最多 3 仓；同方向最近 3 笔全亏 → 该方向冷却 2 小时（2026-12-07 A+C）。

插件接入点（见 plugins/）：
  - fast    并行抓 15m/1H/4H（原来每个币 3 次串行请求，现在一次并行）+ K 线缓存
  - think   开单前闸门：滚动期望 / 同向相关 / 单币失效；震荡市把门槛提到 7/7
  - radar   记录每个币被哪道闸挡住、近失机会、回访
  - analysis 平仓后归因（在 watch.py 的推送里）
  所有插件都是**可选**的：关掉任何一个，这里的代码都会退回原来的直算路径。
"""
import math
import time

import m15_sig as S
import plugins as P
import plugins.indicators as IND
import trader as T
import universe as U
from okx import OkxError

SCAN_SPECS = (("15m", 300), ("1H", 200), ("4H", 200), ("1D", 120))


def _evaluator(cfg):
    """信号引擎：默认 m15_sig 的 7 因子；cfg["m15"]["signal_set"]="ind" 时用指标插件。

    两套都返回同样字段的 dict（ok/blocked/side/score/valid/need/detail/atr_pct/...），
    所以下面的开仓、止损、日志、雷达全部不用改——这就是把「策略」变成配置的意义。
    """
    if str(cfg.get("signal_set") or "") == "ind":
        return "ind"
    return "m15"


def _sig_of(kind, df, h1, h4, mc):
    if kind == "ind":
        F = IND.build(df, htf=h1, htf4=h4)
        return IND.evaluate(F, mc.get("ind") or IND.DEFAULT_CFG)
    f = S.build(df, htf=h1, htf4=h4)
    return S.evaluate(f, mc)


def _log(log, msg):
    (log or T.log)(msg)


def _pct(x, nd=1):
    """日志里的百分比：缺数据显示「—」，不写 0.00% 冒充数据。"""
    try:
        return f"{float(x):+.{nd}%}"
    except (TypeError, ValueError):
        return "—"


# ---------------- 更高周期方向 ----------------
def _dirs(api, iid):
    d1 = api.candles(iid, "1H", 200)
    d4 = api.candles(iid, "4H", 120)
    h1 = S.dir_from(d1, 20, 50) if len(d1) >= 60 else 0.0
    h4 = S.dir_from(d4, 12, 48) if len(d4) >= 60 else 0.0
    return h1, h4


def _load_frames(api, ids, fast=None):
    """取所有币的 15m/1H/4H。

    有 fast 插件时：线程池并行 + 缓存到下一根收线（30 币 × 3 周期 ≈ 3~5 秒）。
    没有时：退回串行（行为和改动前一致，只是慢）。
    """
    if fast is not None:
        return fast.fetch_all(api, ids, SCAN_SPECS)
    out = {}
    for iid in ids:
        row = {}
        for bar, n in SCAN_SPECS:
            try:
                row[bar] = api.candles(iid, bar, n)
            except Exception as e:
                row[bar] = e
        out[iid] = row
    return out


def _forming_frames(api, frames, workers=8):
    """把每个币的 15m 换成「包含当前未收线 bar」的版本，用于盘中连续扫描。

    用户 2026-12-12：「不是每多少分钟扫描一下，而是不论何时只要信号满足条件就开仓」。
    1H/4H/1D 仍用已收线数据（大周期不需要抢这一根）；只有 15m 用 forming，
    所以每轮多 1 次/币 的 15m 请求，其余走缓存。
    注意：未收线 bar 的指标会随价格变化（可能的 repaint），这是盘中入场的代价。
    """
    from concurrent.futures import ThreadPoolExecutor
    out = {}
    items = [(iid, row) for iid, row in (frames or {}).items()]
    if not items:
        return frames
    def one(iid_row):
        iid, row = iid_row
        try:
            df = api.candles(iid, "15m", 300, forming=True)
        except Exception:
            return iid, row
        if not hasattr(df, "columns") or len(df) < 260:
            return iid, row
        new = dict(row or {})
        new["15m"] = df
        return iid, new
    with ThreadPoolExecutor(max_workers=min(workers, len(items))) as ex:
        for iid, row in ex.map(one, items):
            out[iid] = row
    return out


def _dirs_of(frames_row):
    """从已经抓好的 K 线算 1H / 4H 方向（0 = 数据不够，不参与）。"""
    d1, d4 = frames_row.get("1H"), frames_row.get("4H")
    h1 = S.dir_from(d1, 20, 50) if hasattr(d1, "columns") and len(d1) >= 60 else 0.0
    h4 = S.dir_from(d4, 12, 48) if hasattr(d4, "columns") and len(d4) >= 60 else 0.0
    return h1, h4


# ---------------- 大盘宽度 ----------------
def _breadth(api, ids, fast=None, frames=None):
    """一次 tickers 请求算大盘状态；fast 没加载时也走同一条路（只是多 1 次请求）。

    frames 是已经抓好（或命中缓存）的 15m/1H/4H K 线：传进来后盘感会顺带算
    4H/1H 两层和「启动/延续/末端」阶段，**不发额外请求**；没传就只给 24h 老口径，
    阶段标「未知」（调用方会退回老规则，不猜）。
    """
    if fast is not None:
        try:
            return fast.breadth(ids=ids, frames=frames)
        except TypeError:                     # 老版本 fast：没有 frames 参数
            return fast.breadth(ids=ids)
    rows = api.public("/api/v5/market/tickers", {"instType": "SWAP"}) or []
    rets = {}
    poss = []
    for t in rows:
        iid = t.get("instId", "")
        if iid not in ids:
            continue
        try:
            last, op = float(t.get("last") or 0), float(t.get("open24h") or 0)
        except (TypeError, ValueError):
            continue
        if last > 0 and op > 0:
            rets[iid] = last / op - 1
            try:
                hi, lo = float(t.get("high24h") or 0), float(t.get("low24h") or 0)
                if hi > lo:
                    poss.append(min(1.0, max(0.0, (last - lo) / (hi - lo))))
            except (TypeError, ValueError):
                pass
    empty = {"avg24": 0.0, "up_ratio": 0.5, "n": 0, "regime": "中性", "rets": {},
             "avg4": None, "up4": None, "avg1": None, "up1": None,
             "pos": None, "volr": None, "phase": "未知", "phase_label": "未知"}
    if not rets:
        return empty
    avg = sum(rets.values()) / len(rets)
    up = sum(1 for x in rets.values() if x > 0) / len(rets)
    regime = "中性"
    if avg >= 0.025 and up >= 0.65:
        regime = "普涨"
    elif avg <= -0.025 and up <= 0.35:
        regime = "普跌"
    return {"avg24": avg, "up_ratio": up, "n": len(rets), "regime": regime,
            "rets": rets, "avg4": None, "up4": None, "avg1": None, "up1": None,
            "pos": (sum(poss) / len(poss)) if poss else None, "volr": None,
            "phase": "未知", "phase_label": "未知"}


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


def _close_market(api, iid, p, log, why=""):
    """市价 reduceOnly 平仓。

    不用 close-position：有止盈挂单/止损条件单时 OKX 会回 51115
    「Cancel all pending close-orders before liquidation」，换仓平旧仓就是这么 24 次全失败。
    走 reduceOnly 市价单不受这条限制，也不用先撤保护（撤了就有裸仓窗口）。
    """
    try:
        long_ = (p.get("side") == "long") if T.HEDGE["on"] else (float(p.get("pos") or 0) > 0)
        sz = abs(float(p.get("pos") or 0))
        if sz <= 0:
            return False
        body = {"instId": iid, "tdMode": "cross",
                "side": "sell" if long_ else "buy", "ordType": "market",
                "sz": T.fs(sz), "reduceOnly": "true"}
        if T.HEDGE["on"]:
            body["posSide"] = "long" if long_ else "short"
        api.private("POST", "/api/v5/trade/order", body=body)
        T.mark_closed(iid)
        st = T.load_state()
        (st.get("pos") or {}).pop(iid, None)
        T.save_state(st)
        _log(log, f"  {iid:20} 平仓完成（市价 {sz:g} 张）{why}")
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


# ---------------- 移动止盈/止损：按杠杆分档的保证金 ROI 阶梯（2026-12-08 用户方案） ----------------
def _tier_of_lev(mc, lev):
    """按杠杆找分档（含 trail_start_roi / tp_r / 止损区间）。找不到返回 {}。"""
    try:
        lev = int(round(float(lev)))
    except (TypeError, ValueError):
        return {}
    for t in (mc.get("lev_tiers") or []):
        try:
            if int(t.get("lo", 0)) <= lev <= int(t.get("hi", 10 ** 6)):
                return t
        except (TypeError, ValueError):
            continue
    return {}


def _cancel_sl_only(api, iid):
    """只撤止损条件单（止盈挂单保留）。移动止损时张数不变，只换触发价。"""
    n = 0
    try:
        algos = T.pending_algos(api).get(iid, [])
    except OkxError:
        algos = []
    for a in algos:
        if not a.get("slTriggerPx"):
            continue
        try:
            api.private("POST", "/api/v5/trade/cancel-algos",
                        body=[{"instId": iid, "algoId": a["algoId"]}])
            n += 1
        except OkxError:
            pass
    return n


def _trail_stop(api, pos, meta, send, log, mc, now, skip=()):
    """按杠杆分档的移动止盈/止损（用户 2026-12-08 的规则）：

    1. 保证金收益率 = 价格变动% × 杠杆。达到本档 trail_start_roi 后，止损上移到该水平；
    2. 之后每再涨 trail_step_roi（默认 10%）就上移一档：35% → 45% → 55% …；
    3. 只抬不降：价格回落到当前止损线 → 交易所止损单平仓（用户要的「回落到 35% 就平」）；
    4. 锁定位最多放到止盈的 85%，避免锁定位跑到止盈之外、永远触发不了。
    每轮主循环都会跑，所以价格继续走时止损会一档一档地跟上去。
    返回本轮上移过止损的仓数。
    """
    if not send or not pos:
        return 0
    st = T.load_state()
    done = 0
    step = float(mc.get("trail_step_roi") or 0.10)
    try:
        tr = P.get("trail")
    except Exception:
        tr = None
    ai_last = st.get("ai_last") or {}
    ai_items = ai_last.get("items") or {}
    for iid, p in list(pos.items()):
        if iid in skip:
            continue                       # 本轮刚分批减仓：张数已变，下一轮再算
        info = (st.get("pos") or {}).get(iid) or {}
        if info.get("strategy") != "m15":
            continue
        m = meta.get(iid) or {}
        tick = m.get("tickSz") or "0.0001"
        lotsz = m.get("lotSz") or "1"
        entry = float(p.get("avg_px") or 0)
        mark = float(p.get("mark") or 0)
        if entry <= 0 or mark <= 0:
            continue
        long_ = (p.get("side") == "long") if T.HEDGE["on"] else (p.get("pos", 0) > 0)
        sign = 1 if long_ else -1
        lev = float(info.get("lev") or p.get("lever") or 0) \
            or float(mc.get("lev_min") or 10)
        roi = (mark - entry) * sign / entry * lev
        tp_pct = float(info.get("tp_pct") or 0)
        start = float((_tier_of_lev(mc, lev) or {}).get("trail_start_roi") or 0)
        # AI 出场收紧：AI 判断见顶/反向 → 移动止盈起点提前（只收紧，默认 35%→20%）
        if tr is not None and start > 0:
            ai_it = ai_items.get(iid)
            if ai_it:
                try:
                    cap_ai = tr.ai_start_cap(ai_it, sign, now,
                                             float(ai_last.get("t") or 0))
                except Exception:
                    cap_ai = None
                if cap_ai:
                    start = min(start, float(cap_ai))
        # 持仓期最高价（多）／最低价（空）：Chandelier 追踪要用，顺手只在创新高时写盘
        peak = float(info.get("peak_px") or 0)
        if peak <= 0 or sign * (mark - peak) > 0:
            peak = mark
            st = T.load_state()
            (st.get("pos") or {}).setdefault(iid, {})["peak_px"] = peak
            T.save_state(st)
        cap = 0.85 * tp_pct * lev if tp_pct > 0 else start
        # 出场管理插件（plugins/trail.py）：保本 / 棘轮 / ATR 追踪，和 ROI 阶梯取较大值。
        # 插件没装、没开、抛异常都退回原来的阶梯规则，行为不变。
        tgt = None
        if roi >= start and start > 0:
            tgt = start + math.floor((roi - start) / step + 1e-9) * step
        if tr is not None:
            atr = float(info.get("atr_pct") or 0) or (float(info.get("sl_pct") or 0) / 3.5)
            extra = tr.lock_roi(entry, mark, peak, sign, lev,
                                info.get("sl_pct") or 0, tp_pct, atr)
            if extra is not None and (tgt is None or float(extra) > tgt):
                tgt = float(extra)
        # 分批止盈后的余仓：连续移动止盈（用户 2026-12-12「止盈一半另外的移动止盈止损」）。
        # 峰值浮盈 ≥ 1.5R 后启动，止损 = 峰值 − 1.5R，只抬不降、最低保本；
        # 回测（12 币 2 年）：比「保本不动」的期望持平，但能把「止盈后回落」变成锁利，
        # 不会再把余仓打回保本甚至记成止损。
        if info.get("partial"):
            r1_roi = float(info.get("sl_pct") or 0) * lev
            peak_roi = (peak - entry) * sign / entry * lev
            if r1_roi > 0 and peak_roi >= 1.5 * r1_roi:
                lock = peak_roi - 1.5 * r1_roi
                if lock > 0 and (tgt is None or lock > tgt):
                    tgt = lock
        if tgt is None:
            continue
        if cap > 0:
            tgt = min(tgt, cap)
        sl_px = T.rnd_px(entry * (1 + sign * tgt / lev), tick)
        old = float(info.get("be_px") or 0)
        if old and sign * (sl_px - old) <= 0:
            continue                      # 只抬不降
        sz = T.rnd_down(abs(float(p.get("pos") or 0)), lotsz)
        if sz <= 0:
            continue
        # 移动止损用 amend-algos 改触发价：它是**原子**的，失败时旧止损还挂着，
        # 不会出现「先撤后挂、挂单失败 → 裸仓」。旧代码是撤了再挂，实测会撞
        # sCode 51280/51279（快速行情里价格已经越过目标止损价）→ 那一瞬间没保护。
        sls = [a for a in (T.pending_algos(api).get(iid) or [])
               if a.get("slTriggerPx")]
        moved, err = False, None
        for a in sls:
            try:
                api.private("POST", "/api/v5/trade/amend-algos", body={
                    "instId": iid, "algoId": a["algoId"],
                    "newSlTriggerPx": T.fs(sl_px), "newSlOrdPx": "-1",
                    "newSlTriggerPxType": a.get("slTriggerPxType") or "last"})
                moved = True
                break
            except OkxError as e:
                err = e
                break
        if not moved:
            # amend 失败先看现价：已经越过目标止损价 = 移动止损本来就该在这平仓
            last = 0.0
            try:
                tk = api.public("/api/v5/market/ticker", {"instId": iid}) or []
                if tk:
                    last = float(tk[0].get("last") or 0)
            except Exception:
                last = 0.0
            crossed = last > 0 and (
                (sign > 0 and last <= sl_px) or (sign < 0 and last >= sl_px))
            if crossed:
                _log(log, f"  {iid:20} 现价已越过移动止损 {T.fs(sl_px)}"
                          f"（目标 ROI {tgt:.0%}）→ 市价平仓")
                if _close(api, iid, p, log, f"（移动止损回落 {tgt:.0%}）"):
                    pos.pop(iid, None)
                    done += 1
                continue
            if sls:
                _log(log, f"  {iid:20} 移动止损 amend 失败 {err}"
                          f"（旧止损保留，下一轮再试）")
                continue
            # 一个止损都没有（首次移动止损/巡检没补上）→ 直接挂；挂不上就平仓保命
            try:
                T.place_leg(api, iid, "sell" if long_ else "buy",
                            ("long" if long_ else "short") if T.HEDGE["on"] else None,
                            sz, sl_px, "sl")
            except OkxError as e:
                _log(log, f"  {iid:20} 移动止损挂单失败 {e} → 无止损，立即市价平仓保命")
                if _close(api, iid, p, log, "（移动止损挂不上）"):
                    pos.pop(iid, None)
                    done += 1
                continue
        st = T.load_state()
        (st.get("pos") or {}).setdefault(iid, {}).update(
            {"trail": True, "be_px": sl_px, "trail_roi": round(tgt, 4),
             "trail_t": int(now)})
        T.save_state(st)
        done += 1
        _log(log, f"  {iid:20} 盈利 {roi:.0%}（{lev:g}x）→ 止损上移到 "
                  f"{tgt:.0%} 保证金（价格 {T.fs(sl_px)}）")
    return done


def _close_part(api, iid, p, sz):
    """市价减仓 sz 张（reduceOnly）。只减一部分，不碰其余。"""
    long_ = (p.get("side") == "long") if T.HEDGE["on"] else (p.get("pos", 0) > 0)
    body = {"instId": iid, "tdMode": "cross",
            "side": "sell" if long_ else "buy", "ordType": "market",
            "sz": T.fs(sz), "reduceOnly": "true"}
    if T.HEDGE["on"]:
        body["posSide"] = "long" if long_ else "short"
    api.private("POST", "/api/v5/trade/order", body=body)


def _cancel_side_orders(api, iid):
    """撤掉这个币的减仓挂单（止盈）和条件单（止损）。减仓后必须整套重挂，
    因为交易所的挂单/条件单都按「张数」挂，张数变了旧单就对不上。"""
    n = 0
    try:
        pend = api.private("GET", "/api/v5/trade/orders-pending", {"instType": "SWAP"}) or []
    except OkxError:
        pend = []
    for o in pend:
        if o.get("instId") != iid or str(o.get("reduceOnly", "")).lower() != "true":
            continue
        try:
            api.private("POST", "/api/v5/trade/cancel-order",
                        body={"instId": iid, "ordId": o.get("ordId")})
            n += 1
        except OkxError:
            pass
    try:
        algos = T.pending_algos(api).get(iid, [])
    except OkxError:
        algos = []
    for a in algos:
        try:
            api.private("POST", "/api/v5/trade/cancel-algos",
                        body=[{"instId": iid, "algoId": a["algoId"]}])
            n += 1
        except OkxError:
            pass
    return n


def _partial_take(api, pos, meta, send, log, mc, now):
    """分批止盈（用户 2026-12-08 选定，出场管理插件给计划）：
    浮盈到 1R（或 AI 判断见顶/反向）先平掉一部分，剩余仓位止损移到保本并继续追踪。

    每个仓只做一次（state 里 partial=True 后跳过）；插件没装/关掉/异常时完全不动。
    返回本轮减过仓的 inst 集合：这些仓本轮不再做移动止损（张数变了，下一轮按新仓算）。
    """
    if not send or not pos:
        return set()
    try:
        tr = P.get("trail")
    except Exception:
        tr = None
    if tr is None:
        return set()
    st = T.load_state()
    ai_last = st.get("ai_last") or {}
    ai_items = ai_last.get("items") or {}
    done = set()
    for iid, p in list(pos.items()):
        info = (st.get("pos") or {}).get(iid) or {}
        if info.get("strategy") != "m15" or info.get("partial"):
            continue
        m = meta.get(iid) or {}
        tick = m.get("tickSz") or "0.0001"
        lot = m.get("lotSz") or "1"
        entry = float(p.get("avg_px") or 0)
        mark = float(p.get("mark") or 0)
        if entry <= 0 or mark <= 0:
            continue
        long_ = (p.get("side") == "long") if T.HEDGE["on"] else (p.get("pos", 0) > 0)
        sign = 1 if long_ else -1
        lev = float(info.get("lev") or p.get("lever") or 0) \
            or float(mc.get("lev_min") or 10)
        try:
            plan = tr.partial_plan(info=info, entry=entry, mark=mark, sign=sign,
                                   lev=lev, sl_pct=float(info.get("sl_pct") or 0),
                                   ai=ai_items.get(iid))
        except Exception as e:
            _log(log, f"  {iid:20} 分批止盈计划异常 {type(e).__name__}: {e}")
            continue
        if not plan:
            continue
        sz_total = abs(float(p.get("pos") or 0))
        close_sz = T.rnd_down(sz_total * float(plan.get("frac") or 0), lot)
        if close_sz <= 0 or close_sz >= sz_total:
            continue
        rest = T.rnd_down(sz_total - close_sz, lot)
        if rest <= 0:
            continue
        # 1) 市价平掉一部分（reduceOnly，只动这部分）
        try:
            _close_part(api, iid, p, close_sz)
        except OkxError as e:
            _log(log, f"  {iid:20} 分批止盈下单失败 {e} → 下轮再试")
            continue
        # 2) 旧止盈/止损是按全仓张数挂的，撤掉重挂
        _cancel_side_orders(api, iid)
        # 3) 剩余仓：止损按插件给的位置（默认保本），止盈仍按开仓时的 tp_pct
        lock = float(plan.get("lock_roi") or 0.0)
        sl_px = T.rnd_px(entry * (1 + sign * lock / lev), tick)
        tp_pct = float(info.get("tp_pct") or 0)
        tp_px = T.rnd_px(entry * (1 + sign * tp_pct), tick) if tp_pct > 0 else 0.0
        try:
            T.place_leg(api, iid, "sell" if long_ else "buy",
                        ("long" if long_ else "short") if T.HEDGE["on"] else None,
                        rest, sl_px, "sl")
        except OkxError as e:
            # 没挂上就交给下一轮的 _repair / 裸仓巡检补，别留裸仓
            _log(log, f"  {iid:20} 剩余仓止损重挂失败 {e}（巡检会补）")
        if tp_px > 0:
            try:
                _tp_limit(api, iid, long_, rest, tp_px)
            except OkxError as e:
                _log(log, f"  {iid:20} 剩余仓止盈挂单失败 {e}")
        st = T.load_state()
        (st.get("pos") or {}).setdefault(iid, {}).update(
            {"partial": True, "partial_sz": close_sz, "partial_t": int(now),
             "be_px": sl_px, "trail": True, "trail_roi": lock})
        T.save_state(st)
        done.add(iid)
        _log(log, f"  {iid:20} {plan.get('why')} → 分批平掉 {close_sz:g} 张"
                  f"（{float(plan.get('frac') or 0):.0%}），剩余 {rest:g} 张"
                  f"止损移到 {T.fs(sl_px)}（保证金 {lock:.0%}）")
    return done


def _maker_params(api, mc):
    """maker 追单力度：真钱 3 次 × 4 秒；模拟盘 6 次 × 6 秒（先拿成交样本）。

    用户 2026-12-08 选择「加大 maker 追单次数/时间」：模拟盘里手续费不是真钱，
    成交率比省手续费重要；换真钱（api.demo=False）自动回到 3×4。
    """
    demo = bool(getattr(api, "demo", False))
    chase = int((mc.get("maker_chase_demo") if demo else mc.get("maker_chase")) or 3)
    wait = float((mc.get("maker_wait_sec_demo") if demo
                  else mc.get("maker_wait_sec")) or 4)
    return max(1, chase), max(1.0, wait)


def _maker_aggr(api, mc):
    """追不到单时是否切「价差内侧一档」挂法（仍是 post_only / maker 费）。

    模拟盘默认开（先拿成交样本），真钱默认关（保持 3×4 的保守口径）。
    """
    demo = bool(getattr(api, "demo", False))
    on = mc.get("maker_aggr_demo") if demo else mc.get("maker_aggr")
    try:
        after = max(2, int(mc.get("maker_aggr_after") or 2))
    except (TypeError, ValueError):
        after = 2
    return bool(on), after


def _taker_fallback(api, mc):
    """maker 追不到时是否转市价兜底（2026-12-09 B 档）。

    真钱默认关（taker 5bp vs maker 2bp，成本更高）；模拟盘默认开（先拿成交样本）。
    兜底前会先查一次持仓：maker 其实已经成交/部分成交时不再市价重复下单。
    """
    demo = bool(getattr(api, "demo", False))
    return bool(mc.get("taker_fallback_demo") if demo else mc.get("taker_fallback"))


def _swap_params(api, mc):
    """满仓时要不要「弱仓让位」：真钱默认关，模拟盘默认开（用户 2026-12-08 选 B 档）。

    返回 (开关, 单轮最多换几次)。
    """
    demo = bool(getattr(api, "demo", False))
    on = mc.get("swap_enabled_demo") if demo else mc.get("swap_enabled")
    try:
        mx = max(0, int(mc.get("swap_max_per_round") or 1))
    except (TypeError, ValueError):
        mx = 1
    return bool(on), mx


def _ai_items(st):
    """AI 看盘结果（只读）：{inst: {dir,p_up,topping,...}}；没跑过就是空 dict。"""
    ai = (st or {}).get("ai_last") or {}
    if not ai.get("ok"):
        return {}
    return ai.get("items") or {}


def _weak_idx(pos, pstate, ai, now):
    """给每个持仓算「弱」分（越大越该被换掉）。只用量能解释清楚的量：

    - 浮盈/保证金越低越弱（赚着的不动）；
    - 持越久越弱（占着名额不走的仓位）；
    - AI 看盘：与持仓反向 / 多单见顶 → 加分；AI 同向且概率高 → 减分（保护，不许换）。
    """
    out = []
    for iid, p in (pos or {}).items():
        e = (pstate or {}).get(iid) or {}
        sd = str(p.get("side") or "")
        if sd in ("long", "short"):
            side = 1 if sd == "long" else -1
        else:                                  # OKX 原始仓位只有 pos 正负，没有 side
            try:
                side = 1 if float(p.get("pos") or 0) > 0 else -1
            except (TypeError, ValueError):
                side = 1
        try:
            upl = float(p.get("upl") or 0)
            margin = float(p.get("margin") or 0)
        except (TypeError, ValueError):
            upl, margin = 0.0, 0.0
        roi = upl / margin if margin > 0 else 0.0
        held = max(0.0, (now - float(e.get("t") or now)) / 60.0)
        it = (ai or {}).get(iid) or {}
        ai_bad = 0.0
        d, pu = it.get("dir"), it.get("p_up")
        if d:
            if d == "neutral":
                ai_bad += 0.3
            elif (side > 0 and d == "down") or (side < 0 and d == "up"):
                ai_bad += 2.0                       # AI 和持仓方向相反
            if it.get("topping") and side > 0:
                ai_bad += 1.0                       # 多单见顶
            pv = 0.5 if pu is None else float(pu)
            if (side > 0 and d == "up" and pv >= 0.6) or \
               (side < 0 and d == "down" and pv <= 0.4):
                ai_bad -= 3.0                       # AI 同向且够确信 → 保护
        weak = (-roi) * 2.0 + ai_bad + min(held, 600.0) / 300.0
        out.append({"inst": iid, "weak": round(weak, 3),
                    "upl_roi": round(roi, 3), "held_min": round(held, 0),
                    "ai": d or None, "topping": bool(it.get("topping")),
                    "score": float(e.get("score") or 0),
                    "hits": int(e.get("hits") or 0)})
    return sorted(out, key=lambda x: -x["weak"])


def _recent_skip_map(st, now, secs=3600):
    """最近 N 分钟「做市单没成交、被放弃」的币 → {inst: 最近时间}。

    换仓先把旧仓平了、再去追这个候选；如果这个候选本来就在连续追不到单的名单里，
    等于白平一笔旧仓（2026-12-08 的 24 次失败换仓就是这么来的）。
    """
    out = {}
    for e in ((st or {}).get("maker_skip_log") or []):
        try:
            ts = float(e.get("t") or 0)
        except (TypeError, ValueError):
            continue
        if isinstance(e, dict) and now - ts < secs:
            out[str(e.get("inst"))] = max(ts, out.get(str(e.get("inst")), 0.0))
    for iid, ts in ((st or {}).get("swap_fail") or {}).items():
        try:
            if now - float(ts) < secs:
                out[str(iid)] = max(float(ts), out.get(str(iid), 0.0))
        except (TypeError, ValueError):
            continue
    return out


def _pick_swap(pos, pstate, ai, cand, mc, now, out_cool=None, skip_recent=None):
    """给「满仓 + 这个候选」挑一个可让位的弱仓；没有就返回 None。

    约束（用户要求：换仓要考虑止盈止损和 AI 看盘）：
      1. 旧仓必须**明显不赚**（浮盈/保证金 ≤ swap_weak_upl_roi，默认 10%），赚着的不换；
      2. 刚开的仓不换（swap_min_hold_min，默认 15 分钟）；
      3. AI 同向且确信的仓不换（_weak_idx 里减了 3 分，这里再兜一层 weak<0 直接排除）；
      4. 候选得分要比旧仓开仓时高（swap_min_score_gap）；
      5. 被换掉的币 N 分钟内不再接回来 / 不再被换（防来回打脸）。
    """
    try:
        min_hold = float(mc.get("swap_min_hold_min") or 15)
        max_roi = float(mc.get("swap_weak_upl_roi") or 0.10)
        gap = float(mc.get("swap_min_score_gap") or 0)
        cool = float(mc.get("swap_cooldown_min") or 30) * 60
    except (TypeError, ValueError):
        min_hold, max_roi, gap, cool = 15.0, 0.10, 0.0, 1800.0
    iid = cand.get("inst")
    if iid in (pos or {}):
        return None
    if out_cool and now - float((out_cool or {}).get(iid) or 0) < cool:
        return None                                  # 刚被换掉的币，冷却期内不接回来
    if skip_recent and iid in (skip_recent or {}):
        return None                                  # 近期追不到单/换仓失败过的币，不拿旧仓去换
    ev = cand.get("ev") or {}
    # 得分是「带方向」的（空单是负数），拿来比强弱会把所有空单都判成最弱；
    # 强弱的可比口径是票数（hits = |score|），7 票制。
    score = abs(float(ev.get("score") or 0))
    if not score:
        score = abs(float(ev.get("hits") or 0))
    for w in _weak_idx(pos, pstate, ai, now):
        if w["inst"] == iid:
            continue
        if w["weak"] < 0:          # AI 强烈同向 → 保护
            continue
        if w["upl_roi"] > max_roi:  # 浮盈够多，不动
            continue
        if w["held_min"] < min_hold:  # 刚开，不动
            continue
        if out_cool and now - float((out_cool or {}).get(w["inst"]) or 0) < cool:
            continue
        if score < w["hits"] + gap:
            continue
        return {"out": w, "cand": cand, "gap": round(score - w["hits"], 2),
                "why": (f"候选 {score:g}/7 票 ≥ {w['inst'].split('-')[0]} 开仓 {w['hits']:g}/7；"
                        f"旧仓浮盈 {w['upl_roi']:+.0%} 持 {w['held_min']:.0f} 分"
                        f" AI={w['ai'] or '无'}"
                        + ("（见顶）" if w["topping"] else ""))}
    return None


def _demo_relax(api, mc):
    """模拟盘（OKX_DEMO=1）时放开「同向仓数」和「同向连亏冷却」，先拿成交样本。

    这两道护栏防的是真钱才会死人「相关性堆仓 / 一段行情反复送」；模拟盘要的是样本量。
    换真钱（api.demo=False）或 mc["demo_relax"]=False 时自动恢复。
    """
    return bool(mc.get("demo_relax", True)) and bool(getattr(api, "demo", False))


def _side_cool(st, side, now, mc):
    """同方向连续止损 N 笔后，该方向冷却 H 小时。返回冷却结束时间（HH:MMZ）或 None。

    用 state["trades"] 现算，不另存计数器：重启/接力后不会丢，也不会漏记一次就卡死。
    """
    n = int(mc.get("side_loss_stop") or 0)
    hours = float(mc.get("side_cool_hours") or 0)
    if n <= 0 or hours <= 0:
        return None
    side_s = "long" if side > 0 else "short"
    import anomaly
    tr = [t for t in anomaly.clean(st.get("trades"))
          if str(t.get("side") or "") == side_s and t.get("pnl") is not None]
    if len(tr) < n:
        return None
    tr.sort(key=lambda x: float(x.get("t") or 0))
    last = tr[-n:]
    if not all(float(t.get("pnl") or 0) < 0 for t in last):
        return None
    until = float(last[-1].get("t") or 0) + hours * 3600
    if until <= now:
        return None
    return time.strftime("%H:%MZ", time.gmtime(until))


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


# ---------------- 保护（止盈/止损） ----------------
def _exits_state(api, iid):
    """查这张仓位现在到底有没有止盈、有没有止损。

    止盈有两种形态，都要认：
      - 条件单 tpTriggerPx（open_position 兜底挂的）
      - 减仓**挂单** reduceOnly limit（m15 正常形态，maker 0.02%）
    """
    out = {"algo_tp": False, "limit_tp": False, "sl": False}
    try:
        algos = T.pending_algos(api).get(iid, [])
    except Exception:
        algos = []
    out["algo_tp"] = any(a.get("tpTriggerPx") for a in algos)
    out["sl"] = any(a.get("slTriggerPx") for a in algos)
    try:
        pend = api.private("GET", "/api/v5/trade/orders-pending", {"instType": "SWAP"}) or []
    except Exception:
        pend = []
    for o in pend:
        if o.get("instId") != iid:
            continue
        if str(o.get("reduceOnly", "")).lower() != "true":
            continue
        if float(o.get("px") or 0) > 0:
            out["limit_tp"] = True
            break
    return out


def _protect_m15(api, iid, t, meta, log, send=True):
    """开仓后**确认**止盈 + 止损真的挂上了：缺什么补什么，补不上就平仓保命。

    为什么要单独做这一步：open_position 的兜底挂单可能部分失败（网络/精度/仓位已变），
    而 m15 的止盈要靠「减仓挂单」替换条件单。任何一步错都不能留裸仓。
    """
    p = T.current_positions(api).get(iid)
    if not p:
        _log(log, f"    {iid} 开仓后立刻看不到仓位")
        return False
    long_ = (p.get("side") == "long") if T.HEDGE["on"] else (p.get("pos", 0) > 0)
    sign = 1 if long_ else -1
    entry = float(p.get("avg_px") or 0) or float(t["price"])
    sz = T.rnd_down(abs(p.get("pos") or t["sz"]), meta["lotSz"])
    sl_px = T.rnd_px(entry * (1 - sign * float(t["sl_pct"])), meta["tickSz"])
    tp_px = T.rnd_px(entry * (1 + sign * float(t["tp_pct"])), meta["tickSz"])

    for attempt in (1, 2):
        st_ = _exits_state(api, iid)
        # 止损必须有；止盈**优先做成 maker 挂单**，条件单止盈只是兜底
        need_sl, need_tp = not st_["sl"], not st_["limit_tp"]
        if not need_sl and not need_tp:
            break
        if need_sl:
            try:
                T.place_leg(api, iid, "sell" if long_ else "buy",
                            p.get("side") if T.HEDGE["on"] else None, sz, sl_px, "sl")
                _log(log, f"    补挂止损 {T.fs(sl_px)}")
            except Exception as e:
                _log(log, f"    补挂止损失败 {type(e).__name__}: {e}")
        # 止盈优先做成 maker 挂单；挂成功再把条件单里的止盈撤掉，绝不先撤后挂
        if need_tp:
            try:
                _tp_limit(api, iid, long_, sz, tp_px)
                if _exits_state(api, iid)["limit_tp"]:
                    n = _cancel_tp_algo(api, iid)
                    _log(log, f"    止盈挂单 {T.fs(tp_px)}（maker）"
                              f"{f'，撤掉条件止盈 {n} 条' if n else ''}")
            except Exception as e:
                _log(log, f"    止盈挂单失败 {type(e).__name__}: {e}（保留条件止盈兜底）")
        time.sleep(0.4)

    st_ = _exits_state(api, iid)
    if st_["sl"] and (st_["limit_tp"] or st_["algo_tp"]):
        return True
    _log(log, f"    ⚠ {iid} 保护挂不上（止损={st_['sl']} 止盈={st_['limit_tp'] or st_['algo_tp']}）"
              f" → 立即平仓保命")
    if send:
        _close(api, iid, p, log, "（保护挂不上）")
    return False


# ---------------- 主循环 ----------------
def _rank(ev):
    """名额不够时怎么挑：ADX 高的先上，同 ADX 取波动(ATR%)小的。

    依据（12 币 2 年、need=6、成本 4.5bp，按 R 口径）：
      · ADX 每高 1 个标准差，期望 R +0.044（t=+2.49）→ 趋势强的是好单
      · ATR 最高四分位 R = -0.026（最差），回归系数 -0.045（t=-2.69）→ 波动大的反而差
      · 7/7 的 R = +0.006，6/7 是 +0.041 → 票数高低没有预测力，不再参与排序
    """
    return (float(ev.get("adx") or 0), -float(ev.get("atr_pct") or 0))


def trade(api, cfg, send, log=None, now=None, allow_entry=True, forming=False):
    """一轮：出场 → 保护巡检 → （可选）扫信号开仓。策略由 strategies 注册表决定。

    allow_entry=False = 仓位管理轮：只做出场/分批止盈/移动止损/补挂，不抓全池 K 线、
    不扫信号。开仓扫描由 watch.py 跟 15m 收线对齐调度，这两件事必须能分开，
    否则「开仓改成 15 分钟一次」会把止损响应也拖慢 3 倍。

    cfg 是 trader.CFG（账户级：max_pos / 池子 / strategy / shadow）。
    策略只负责「算」；这里的执行层统一负责名额/日限额、下单、追单、补保护、平仓。
    """
    import strategies as ST
    import strategies.shadow as SHMOD
    now = float(now if now is not None else time.time())   # 测试可以注入固定时间
    st = T.load_state()
    P.attach_state(st)
    held = st.get("pos") or {}
    pos = T.current_positions(api)
    opened = closed = planned = 0
    fast = P.get("fast")
    P.emit("cycle_start", now=now)
    try:
        strat = ST.get(cfg.get("strategy") or "m15", cfg)
    except Exception as e:
        _log(log, f"  策略加载失败 {type(e).__name__}: {e} → 本轮不开新仓")
        strat = None

    # ---- 1) 主动出场：按仓位记录里的策略名找对应策略 ----
    meta = fast.meta(api) if fast is not None else U.swap_meta(api)
    mc = {**S.P, **(cfg.get("m15") or {})}
    for iid, p in list(pos.items()):
        info = held.get(iid) or {}
        sname = info.get("strategy")
        if not sname:
            continue                       # 不是策略开的仓，不动它
        why = None
        try:
            stg = strat if (strat is not None and strat.name == sname) else ST.get(sname, cfg)
            why = stg.exit_reason(info, {"now": now, "pos": pos, "st": st})
        except Exception as e:
            _log(log, f"  {iid} 出场判断异常 {type(e).__name__}: {e}")
        if not why:
            mins = (now - float(info.get("t") or now)) / 60.0
            _log(log, f"  {iid:20} 持 {mins:.0f} 分钟，还没到出场条件")
            continue
        _log(log, f"  {iid:20} {why} → 平仓")
        if send and _close(api, iid, p, log, f"（{why}）"):
            pos.pop(iid, None)
            closed += 1

    # ---- 1.4) 分批止盈：浮盈到 1R（或 AI 见顶/反向）先平一部分 ----
    # 放在移动止损之前：减仓后张数变了，本轮让 _trail_stop 跳过这些仓，下一轮按新仓算。
    partialed = set()
    try:
        partialed = _partial_take(api, pos, meta, send, log, mc, now)
    except Exception as e:
        _log(log, f"  分批止盈异常 {type(e).__name__}: {e}")
    if partialed:
        pos = T.current_positions(api)      # 张数变了，后面的挂单/巡检都要按新仓
        st = T.load_state()
        P.attach_state(st)
        held = st.get("pos") or {}

    # ---- 1.5) 移动止盈/止损：保证金 ROI 到档位就上移止损（只抬不降） ----
    # 放在保护巡检之前：重挂完的止损能被 _repair 当场验证；重挂失败也会被巡检补上。
    try:
        locked = _trail_stop(api, pos, meta, send, log, mc, now, skip=partialed)
    except Exception as e:
        locked = 0
        _log(log, f"  移动止盈异常 {type(e).__name__}: {e}")
    if locked:
        # _trail_stop 自己读过并写过 state；这里必须重读，否则后面保存的旧 st
        # 会把刚写进去的 be_px/trail 标记覆盖掉（下一轮会用旧止损位判断「只抬不降」）。
        st = T.load_state()
        P.attach_state(st)
        held = st.get("pos") or {}

    # ---- 2) 保护巡检 + 残留清理 ----
    try:
        _repair(api, pos, held, meta, send, log)
        _cleanup_flat(api, pos, send, log)
    except Exception as e:
        _log(log, f"  巡检异常 {type(e).__name__}: {e}")

    # ---- 2.5) 同向敞口护栏 ----
    # 用户 2026-12-07：笔数不限制（可以多个同向），但「同向名义敞口」要有上限，
    # 否则普涨行情一轮 50+ 个 6/6 候选，10 个仓全做多 = 1 个放大 10 倍的 BTC 多单。
    # 敞口按「张数 × ctVal × 标记价」算，和 status 里的名义口径一致。
    # 2026-12-07 22:56 再加一条「同向仓数上限」：名义敞口挡不住「止损后立刻补一个同向」，
    # 11 个多单就是这么滚出来的——一天被同一段下跌扫掉 10 笔。
    side_gross = {1: 0.0, -1: 0.0}
    side_cnt = {1: 0, -1: 0}
    for iid, p in pos.items():
        m = meta.get(iid) or {}
        try:
            ntl = abs(float(p.get("pos") or 0)) * float(m.get("ctVal") or 0) \
                * float(p.get("mark") or 0)
        except (TypeError, ValueError):
            ntl = 0.0
        _sd = 1 if float(p.get("pos") or 0) > 0 else -1
        side_gross[_sd] += ntl
        side_cnt[_sd] += 1
    side_cap_mult = float(mc.get("max_side_gross_mult") or 0.0)
    batch_cap = int(mc.get("max_open_per_cycle") or 0)

    if not allow_entry:
        # 仓位管理轮：到此为止。开仓扫描跟 15m 收线对齐，由 watch.py 调度。
        _log(log, "  仓位管理轮（开仓按 15m 收线对齐，本轮不扫信号、不抓全池）")
        return {"opened": 0, "planned": 0, "closed": closed,
                "slots": max(0, int(cfg.get("max_pos") or 6) - len(pos)),
                "need": 0, "breadth": {}, "strategy": strat.name if strat else None,
                "shadow": [], "entry": None}

    # ---- 3) 开新仓 ----
    # 模拟盘放开「同向仓数 / 同向连亏冷却」（用户 2026-12-08：先拿样本；真钱自动恢复）
    relax = _demo_relax(api, mc)
    if relax:
        _log(log, "  模拟盘：同向仓数 / 同向连亏冷却已放开（先拿样本，真钱自动恢复）")
    chase, wait_sec = _maker_params(api, mc)
    aggr, aggr_after = _maker_aggr(api, mc)
    swap_on, swap_max = _swap_params(api, mc)
    budget_sec = float(mc.get("order_budget_sec") or 180)
    if chase != 3 or wait_sec != 4 or aggr:
        _log(log, f"  模拟盘：maker 追单 {chase} 次 × {wait_sec:g} 秒"
                  + (f"，第 {aggr_after} 次起挂价差内侧（仍是 post_only）" if aggr else "")
                  + f"（真钱 3 次 × 4 秒；单轮尝试预算 {budget_sec:g} 秒）")
    # 名额/日限额满了也**照常扫描**，只是不下单：
    #   1) 雷达要持续出数据（否则 status.json 里的信号会「停更」，还会误报 STALE_DATA）
    #   2) 满仓时更需要监控，知道下一根 bar 有没有更好的机会
    # K 线有缓存，扫一轮几乎不花请求（同一根 bar 内 0 次网络请求）。
    slots = int(cfg.get("max_pos", 6)) - len(pos)
    open_block = ""
    if slots <= 0:
        if swap_on:
            open_block = (f"名额已满（{len(pos)}/{cfg.get('max_pos')}），"
                          f"有更强的候选就弱仓让位")
        else:
            open_block = f"名额已满（{len(pos)}/{cfg.get('max_pos')}），本轮只扫不开"
        _log(log, f"  {open_block}")

    today = time.strftime("%Y-%m-%d", time.gmtime(now))
    cap = strat.daily_cap() if strat is not None else None
    left_today = 10 ** 9
    can_open = bool(strat) and (slots > 0 or (swap_on and swap_max > 0))
    if strat is not None:
        day_key, n_key = f"{strat.name}_day", f"{strat.name}_n"
        if st.get(day_key) != today:
            st[day_key], st[n_key] = today, 0
            T.save_state(st)
        if cap:
            st[f"{strat.name}_cap"] = int(cap)
            left_today = int(cap) - int(st.get(n_key) or 0)
            if left_today <= 0:
                open_block = f"今日已开 {st.get(n_key)} 笔，达到上限 {cap}"
                _log(log, f"  {open_block} → 只扫不开")
                can_open = False
        else:
            st[f"{strat.name}_cap"] = 0     # 每日不限：清掉额度，雷达不再报「额度用完」

    equity = api.balance_usdt()
    pool, _ = T.get_pool(api, cfg, st)
    ids = [i for i in dict.fromkeys(list(pool) + list(pos)) if i in meta]
    if not ids:
        _log(log, "  池子为空")
        return {"opened": 0, "closed": closed, "slots": slots}

    # 并行抓 K 线（fast 插件）；一次拿全 15m/1H/4H
    t0 = time.time()
    frames = _load_frames(api, ids, fast)
    dt = time.time() - t0
    if fast is not None:
        _log(log, f"  并行取数 {len(ids)} 币 × 3 周期：{dt*1000:.0f} ms"
                  f"（缓存命中 {fast.cache.hit} / 未命中 {fast.cache.miss}）")

    # 大盘宽度：1 次 tickers + 上面已经抓好、缓存里的 1H/4H（0 额外请求）。
    # 必须放在 K 线之后：只靠 24h 是固定回溯窗口，行情走完还会亮很久
    # （2026-12-09 用户报障；回测数据见 plugins/fast.py 的 breadth_phase 注释）。
    breadth = _breadth(api, set(ids), fast, frames)
    need = 0
    if strat is not None:
        try:
            tune = strat.tune(breadth)
            if tune:
                _log(log, tune)
        except Exception as e:
            _log(log, f"  策略调参异常 {type(e).__name__}: {e}")
        need = int(getattr(strat, "mc", {}).get("need") or 0)
    _log(log, f"  扫 {len(ids)} 个币的 {strat.label if strat else '（无策略）'} 信号"
              f"（大盘 {breadth['regime']} / {breadth.get('phase_label') or '阶段未知'}"
              f" 4H {_pct(breadth.get('avg4'))} 1H {_pct(breadth.get('avg1'))}）")

    # 连续扫描（2026-12-12）：开仓判定用「包含当前未收线 15m bar」的数据，
    # 盘中信号一满足就开，不再等 15m 收线。出场/影子账本仍用已收线 frames。
    frames_closed = frames
    if forming:
        frames_scan = _forming_frames(api, frames_closed)
        if fast is not None:
            _log(log, "  盘中信号扫描：15m 用未收线 bar（其余周期已收线）")
    else:
        frames_scan = frames_closed
    ctx = {"ids": ids, "frames": frames_scan, "meta": meta, "pos": pos,
           "equity": equity, "breadth": breadth, "now": now, "st": st,
           "cfg": cfg, "log": log, "quiet": False}
    cands = []
    if strat is not None:
        try:
            cands = strat.scan(ctx) or []
        except Exception as e:
            _log(log, f"  策略扫描异常 {type(e).__name__}: {e} → 本轮不开新仓")
            cands = []
    # 过期的信号记进 seen，免得每轮重复算；剩下的才是真候选
    expired = [c for c in cands if c.get("expired")]
    cands = [c for c in cands if not c.get("expired")]
    for c in expired:
        st.setdefault(strat.seen_key(), {})[c["inst"]] = c["bar_ts"]
        _log(log, f"    {c['inst']:20} 信号已过期 {float(c.get('lag_min') or 0):.0f} 分钟 → 不追")

    # 一轮结束：把漏斗/近失交给雷达插件（它负责写 state["radar"]）
    P.emit("cycle_end", need=need, frames=frames, state=st, now=now)
    T.save_state(st)

    # ---- 3b) 影子策略：只记账，不下单 ----
    shadow_res = []
    for sname in (cfg.get("shadow") or []):
        try:
            sg = ST.get(sname, cfg)
            sc = sg.scan({**ctx, "quiet": True}) or []
            prices = {}
            for iid, row in frames.items():
                df = row.get("15m")
                if hasattr(df, "columns") and len(df):
                    prices[iid] = float(df["close"].iloc[-1])
            shadow_res.append(SHMOD.advance(st, sg, sc, {**ctx, "prices": prices}))
        except Exception as e:
            _log(log, f"  影子策略 {sname} 异常 {type(e).__name__}: {e}")
    if shadow_res:
        T.save_state(st)

    # ---- 3c) 影子：信号出场版（用户 2026-12-11 要求，只记账不下单）----
    # 同 xsm 入场，但出场改成「36h 排名跌出前 K + 5% 硬止损 + 24h 兜底」，
    # 跑两周纸面，和实盘的「持满 24h」对比，同号再谈上线。
    if cfg.get("shadow_sig", True):
        try:
            import strategies.shadow_sig as SHS
            prices = {}
            for iid, row in frames_closed.items():
                df = row.get("15m")
                if hasattr(df, "columns") and len(df):
                    prices[iid] = float(df["close"].iloc[-1])
            shadow_res.append(SHS.advance(st, {**ctx, "prices": prices}))
            T.save_state(st)
        except Exception as e:
            _log(log, f"  影子信号出场异常 {type(e).__name__}: {e}")

    # ---- 3d) 影子账本 v2：100 USDT 按现役 15m 信号模拟开/平（只记账，不下单）----
    # 用户 2026-12-12：「影子开仓根据信号模拟开仓平仓，初始 100u」。
    # 入场/止损/止盈/杠杆和实盘同一套 m15_sig.plan（含 lev_mode 拉满），
    # 不占实盘名额、不动实盘仓位，用来先验证信号再加钱。
    if cfg.get("shadow100", True):
        try:
            import shadow100 as SH100
            sev = SH100.step(st, cands, frames_closed, meta, mc, now)
            so = st.get("shadow100") or {}
            if sev.get("opened") or sev.get("closed"):
                ss = SH100.stats(so)
                _log(log, f"  影子100u：开 {sev['opened']} 平 {sev['closed']}"
                          f"（持仓 {ss['open']}、权益 {ss['equity']:.2f}u、"
                          f"已平 {ss['n']} 笔胜率 {ss['win']}）")
            T.save_state(st)
        except Exception as e:
            _log(log, f"  影子100u 异常 {type(e).__name__}: {e}")

    # 名额有限时先挑质量最高的（排序规则由策略给：ADX > ATR）
    if strat is not None:
        cands.sort(key=lambda c: strat.rank(c), reverse=True)

    # ---- 开仓闸门的诊断（status.entry）----
    # 「名额 5 个、信号 70 个，却一笔没开」在手机上没法解释，只能翻 Actions 日志。
    # 这里把每道闸门的拦截数记下来，面板直接显示「卡在哪」。
    bar_ts_now = int(now // 900 * 900 - 900)          # 上一根已收线的 15m bar 起点
    bar_hour = int((bar_ts_now // 3600) % 24)
    # 反转单不做时段黑名单（rev_lab 回测口径里没有时段门；多头/空头都是逆势接回，
    # 差时段主要伤的是趋势单的追高追空）。trend 模式保持原样。
    if str(mc.get("signal_set") or "") == "rev":
        hours_skip = []
    else:
        hours_skip = [int(h) for h in (mc.get("hours_skip") or ())]
    session_ok = bar_hour not in hours_skip
    sides = {"long": 0, "short": 0}
    for c in cands:
        s = int((c.get("ev") or {}).get("side") or 0)
        sides["long" if s > 0 else "short"] += 1

    # 杠杆上限 < 30x 的品种（基本就是股票/ETF 代币）：红线 3 不允许做，
    # 不能让它排在候选最前面白占名额。它们已经在池子里被剔掉，这里再兜一道
    # （当日池子是缓存的老池子时，新规则要等明天重建才生效）。
    min_lev = float(mc.get("lev_min") or 0)
    ok_cands, low_lev = [], []
    for c in cands:
        lev = float((meta.get(c["inst"]) or {}).get("maxLev") or 0)
        (low_lev if lev < min_lev else ok_cands).append(c)
    cands = ok_cands
    for c in low_lev:
        st.setdefault(strat.seen_key(), {})[c["inst"]] = c["bar_ts"]
    if low_lev:
        _log(log, f"  {len(low_lev)} 个信号杠杆上限 < {min_lev:g}x（红线 3）→ 不参与")
    if not cands:
        _log(log, "  本轮没有满足条件的信号")

    blk = {"杠杆不足": len(low_lev)}
    opened_names = []
    swaps = []          # 本轮「弱仓让位」记录（写 status.entry，方便手机看）
    n_expired = len(expired)

    def _blk(k, n=1):
        blk[k] = blk.get(k, 0) + n

    def _entry(opened_now=0):
        """本轮开仓闸门的可读快照：手机面板/推送共用。"""
        nxt = int(bar_ts_now // 3600 * 3600 + 3600)
        if open_block:
            why = open_block
        elif not session_ok:
            why = (f"跳过时段 UTC {bar_hour:02d}:00（黑名单 "
                   f"{'/'.join(f'{h:02d}' for h in hours_skip)}），"
                   f"下一可开时段 {time.strftime('%H:%M', time.gmtime(nxt))}Z")
        elif opened_now:
            why = f"已开 {opened_now} 笔；剩余名额 {max(0, slots)}"
            if blk:
                why += "；另有 " + "、".join(f"{k} {v}" for k, v in blk.items() if v) + " 被挡"
        elif n_expired and not cands:
            why = (f"{n_expired} 个信号过期（收盘已超过 "
                   f"{float(mc.get('max_gap_min') or 0):.0f} 分钟，不追）")
        elif not cands:
            why = "本轮无信号（票数 / ADX / 方向闸门）"
        else:
            why = "候选都被挡：" + "、".join(f"{k} {v}" for k, v in blk.items() if v)
        return {"t": int(now),
                "bar": time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime(bar_ts_now)),
                "bar_hour": bar_hour, "session_ok": session_ok,
                "hours_skip": hours_skip,
                "session_next": None if session_ok else
                time.strftime("%H:%MZ", time.gmtime(nxt)),
                "open_block": open_block,
                "cands": len(cands), "expired": n_expired,
                "sides": sides, "opened": opened_now,
                "slots": max(0, slots), "max_pos": int(cfg.get("max_pos") or 0),
                "blocked": {k: v for k, v in blk.items() if v},
                "opened_names": list(opened_names),
                "swaps": list(swaps), "why": why}

    if not can_open:
        st["entry"] = _entry()
        T.save_state(st)
        return {"opened": 0, "closed": closed, "slots": max(0, slots),
                "need": int(need), "breadth": breadth,
                "strategy": strat.name if strat else None, "shadow": shadow_res,
                "swaps": len(swaps), "entry": st["entry"]}

    take = max(0, min(slots, left_today))
    if take and len(cands) > take:
        tail = cands[take:]
        _log(log, f"  本轮 {len(cands)} 个可开候选 > 剩余名额 {take}"
                  f" → 按策略优先级择优，先上 "
                  f"{'、'.join(c['inst'].split('-')[0] for c in cands[:take])}")
        if len(tail) <= 4:
            _log(log, "    排队（名额空出来下一轮还能上）："
                      + "、".join(c['inst'].split('-')[0] for c in tail))
    order_deadline = time.time() + budget_sec   # 6×6 秒一笔很慢，防止堵住主循环
    for c in cands:
        if left_today <= 0:
            _blk("额度")
            break
        if slots <= 0 and not (swap_on and len(swaps) < swap_max):
            _blk("名额")
            break                          # 名额不够：不标记 seen，下一轮名额空出来还能上
        if time.time() > order_deadline:
            _blk("时间预算")
            _log(log, f"  单轮开仓预算 {budget_sec:g} 秒用完 → 剩余候选放下"
                      f"（模拟盘追单更久，预算保护主循环）")
            break
        iid = c["inst"]
        ev = c.get("ev") or {}
        side = int(c.get("side") or ev.get("side") or 0)
        price = float(c["price"])
        # 连续扫描（每 entry_scan_sec 秒一轮）时，同一根未收线 bar 可能反复出现：
        # 挂单没成交允许重试，但每根 bar 最多 ENTRY_TRY_MAX 次，避免刷单/占满主循环。
        ENTRY_TRY_MAX = 3
        tries = st.setdefault("entry_try", {})
        rec = tries.get(iid) or {}
        if int(rec.get("bar") or 0) == int(c.get("bar_ts") or 0) \
                and int(rec.get("n") or 0) >= ENTRY_TRY_MAX:
            _blk("同bar重试上限")
            continue

        # 同向闸门（2026-12-07 22:56 用户选定的 C 方案）：
        #   1) 同方向最多同时持 max_same_side 个仓——治「11 个多单一起被一段下跌扫光」
        #   2) 同方向最近 side_loss_stop 笔全亏 → 该方向冷却 side_cool_hours 小时
        # 只在开仓前挡，不影响已有仓位的止损/止盈；被挡的候选不标记 seen，冷却完还能上。
        max_same = int(mc.get("max_same_side") or 0)
        if max_same and not relax and side_cnt.get(side, 0) >= max_same:
            _blk("同向仓数")
            _log(log, f"  {iid:20} 跳过：同向已有 {side_cnt[side]} 仓"
                      f"（同向仓数上限 {max_same}）")
            continue
        cool_until = None if relax else _side_cool(st, side, now, mc)
        if cool_until:
            _blk("同向连亏冷却")
            _log(log, f"  {iid:20} 跳过：{'多' if side > 0 else '空'}头最近连亏 "
                      f"{int(mc.get('side_loss_stop') or 0)} 笔"
                      f"（{float(mc.get('side_cool_hours') or 0):g}h）"
                      f"，冷却到 {cool_until}")
            continue

        # 股票 / ETF 代币一律不碰（2026-12-07 07:55 实盘发现）：
        # 当日池子是按天缓存的，universe.STOCK 补的名单要等明天重建池子才生效，
        # 所以在这里再拦一次。这些标的休市时 15m K 线平躺、ATR 只剩 0.02%，
        # 手续费 4.5bp 就吃掉一半信号，且不受「跳过时段」以外的任何闸门约束。
        if U.classify(iid) == "stock":
            _blk("股票代币")
            st.setdefault(strat.seen_key(), {})[iid] = c["bar_ts"]
            T.save_state(st)
            _log(log, f"  {iid:20} 跳过：股票/ETF 代币（不在策略样本内）")
            continue

        # 决策插件：滚动期望 / 同向相关 / 单币失效。任何一条否决就不开。
        verdict = P.decide(inst=iid, side=side, score=float(ev.get("score") or 0),
                           meta=meta[iid], equity=equity, pos=pos, state=st,
                           atr_pct=ev.get("atr_pct"), breadth=breadth, now=now)
        if verdict["veto"]:
            v = str(verdict["veto"])
            # 「盘感偏多 → 不做空」这类否决单独计数：它是最常见的「名额没满」原因，
            # 但它是会变的（盘感翻转后同一条 bar 后面还能开），所以不标记 seen。
            _blk("盘感否决" if "盘感" in v else "决策否决")
            _log(log, f"  {iid:20} 决策插件否决：{verdict['veto']}")
            continue
        stg_use = strat
        if abs(verdict["size_mult"] - 1.0) > 1e-6:
            try:
                stg_use = strat.scale(verdict["size_mult"])
                _log(log, f"  {iid:20} 仓位缩放 ×{verdict['size_mult']:g}"
                          f"（{'；'.join(verdict['reasons'])}）")
            except Exception as e:
                _log(log, f"  {iid:20} 仓位缩放失败 {type(e).__name__}: {e}")

        t, why = stg_use.plan(c, ctx)
        if t is None:
            _blk("计划失败")
            _log(log, f"  {iid:20} 跳过：{why}")
            continue

        # 满仓时「弱仓让位」（用户 2026-12-08 选择）：拿最弱的持仓跟这个候选比，
        # 明显更强才换。换仓必须：旧仓 TP+SL 齐全才动、AI 不保护它、新仓开完必须挂上保护。
        swap_in = None          # 本轮为这个候选让过一次位（旧仓已平），用于失败后冷却
        if slots <= 0:
            hist = []
            for x in (st.get("swap_hist") or []):
                try:
                    hist.append(float(x))
                except (TypeError, ValueError):
                    continue
            if (sum(1 for x in hist if now - x < 3600)
                    >= int(mc.get("swap_max_per_hour") or 1)
                    or sum(1 for x in hist if now - x < 86400)
                    >= int(mc.get("swap_max_per_day") or 4)):
                _blk("换仓节流")
                break
            sw = _pick_swap(pos, st.get("pos") or {}, _ai_items(st), c, mc, now,
                            out_cool=st.get("swap_out") or {},
                            skip_recent=_recent_skip_map(st, now))
            if not sw:
                _blk("名额")
                break
            v = sw["out"]["inst"]
            vp = pos.get(v) or {}
            vx = _exits_state(api, v)
            if not (vx["sl"] and (vx["limit_tp"] or vx["algo_tp"])):
                _blk("换仓保护不齐")
                _log(log, f"  {v:20} 止盈止损不齐 → 先不换（等巡检补齐，下一轮再说）")
                break
            _log(log, f"  换仓：{v.split('-')[0]} → {c['inst'].split('-')[0]}"
                      f"（{sw['why']}）")
            T.save_state(st)      # 先落盘：平仓会读改写 state（mark_closed），不能丢
            # 用 reduceOnly 市价单平，不用 close-position（有挂单时会 51115 拒绝）
            if not _close_market(api, v, vp,
                                 log, f"（弱仓让位 →{c['inst'].split('-')[0]}）"):
                _blk("换仓失败")
                break
            st = T.load_state()   # 平仓刚写过 state（closed 标记、pos 移除），重读再改
            try:
                _cancel_side_orders(api, v)   # 旧仓的止盈挂单/止损条件单一起撤掉
            except Exception:
                pass
            swap_in = c["inst"]
            pos.pop(v, None)
            _vsd = 1 if float(vp.get("pos") or 0) > 0 else -1
            try:
                _vntl = (abs(float(vp.get("pos") or 0))
                         * float((meta.get(v) or {}).get("ctVal") or 0)
                         * float(vp.get("mark") or 0))
            except (TypeError, ValueError):
                _vntl = 0.0
            side_gross[_vsd] = max(0.0, side_gross.get(_vsd, 0.0) - _vntl)
            side_cnt[_vsd] = max(0, side_cnt.get(_vsd, 0) - 1)
            st.setdefault("pos", {}).pop(v, None)
            so = dict(st.get("swap_out") or {})
            so[v] = int(now)
            st["swap_out"] = so
            swaps.append({"out": v, "in": c["inst"], "why": sw["why"], "t": int(now)})
            st["swap_log"] = (list(st.get("swap_log") or []) + swaps[-1:])[-10:]
            st["swap_hist"] = (list(st.get("swap_hist") or []) + [int(now)])[-40:]
            T.save_state(st)
            slots += 1
            _blk("换仓")

        # 单轮开仓批次：一轮开太多就是同一根 bar 的批量下单，历史证明会立刻反向被扫
        if batch_cap and (opened + planned) >= batch_cap:
            _blk("单轮上限")
            _log(log, f"  本轮已开 {opened + planned} 笔（单轮上限 {batch_cap}）"
                      f"→ 剩余候选下一轮再上")
            break
        # 同向名义敞口上限（笔数不限，只限方向上的总仓位）
        if side_cap_mult > 0:
            cap_u = equity * side_cap_mult
            cur = side_gross.get(side, 0.0)
            if cur + float(t["notional"]) > cap_u + 1e-9:
                _blk("同向敞口")
                _log(log, f"  {iid:20} 跳过：同向敞口 {cur:,.1f} + {t['notional']:,.1f}U "
                          f"> 上限 {cap_u:,.1f}U（权益×{side_cap_mult:g}）")
                continue
        _log(log, f"  {iid:20} {'多' if side > 0 else '空'} 信号 {strat.describe(c)} | "
                  f"{t['sz']:g} 张 {t['lev']}x 名义 {t['notional']:,.2f} "
                  f"保证金 {t['margin']:,.2f} | "
                  f"SL {t['sl_pct']:.2%}({t['sl_loss']:.3f}U) TP {t['tp_pct']:.2%}")
        strat.annotate(c, log)
        row = {"instId": iid, "meta": meta[iid]}
        side_gross[side] = side_gross.get(side, 0.0) + float(t["notional"])
        side_cnt[side] = side_cnt.get(side, 0) + 1   # 本轮已开/已计划的同向仓数
        if not send:
            slots -= 1
            planned += 1
            continue
        tries = st.setdefault("entry_try", {})
        rec = tries.get(iid) or {}
        if int(rec.get("bar") or 0) != int(c.get("bar_ts") or 0):
            tries[iid] = {"bar": int(c.get("bar_ts") or 0), "n": 1}
        else:
            rec["n"] = int(rec.get("n") or 0) + 1
            tries[iid] = rec
        try:
            # 只做 maker：post_only 挂单，不成交就刷新盘口再挂；追不到就放弃这一笔，
            # 绝不转市价（成本从 9bp 降到 4.5bp 的关键）。次数/等待由 _maker_params 给：
            # 真钱 3×4 秒，模拟盘 6×6 秒（先拿成交样本）。
            ok = T.open_position(api, row, t, {**cfg, "maker_only": True,
                                               "maker_chase": chase,
                                               "maker_wait_sec": wait_sec,
                                               "maker_aggr": aggr,
                                               "maker_aggr_after": aggr_after})
        except Exception as e:
            _log(log, f"    下单异常 {type(e).__name__}: {e}")
            try:
                p_now = T.current_positions(api).get(iid)
                if p_now:
                    _log(log, f"    {iid} 有仓位但保护没挂上 → 立即平仓")
                    _close(api, iid, p_now, log, "（下单异常）")
            except Exception as e2:
                _log(log, f"    兜底平仓也失败 {type(e2).__name__}: {e2}")
            _blk("下单失败")
            continue
        if not ok and _taker_fallback(api, mc):
            # 先确认 maker 不是「其实成交了」——避免市价单把仓位加成两倍
            try:
                p_now = T.current_positions(api).get(iid)
            except Exception:
                p_now = None
            if p_now and abs(float(p_now.get("pos") or 0)) > 0:
                ok = True
                _log(log, f"    {iid} maker 已成交（不必 taker 兜底）")
            else:
                _log(log, f"    {iid} maker 追不到 → taker 市价兜底")
                try:
                    ok = T.open_position(api, row, t, {**cfg, "maker_only": False})
                except Exception as e:
                    _log(log, f"    taker 兜底异常 {type(e).__name__}: {e}")
                    ok = False
        if not ok:
            if swap_in:
                # 旧仓已经平了、新仓没开成：30 分钟内别再拿旧仓换这个候选
                sf = dict(st.get("swap_fail") or {})
                sf[swap_in] = int(now)
                st["swap_fail"] = sf
                T.save_state(st)
                _log(log, f"    换仓失败：{swap_in.split('-')[0]} 30 分钟内不再作为换仓目标")
            _blk("下单失败")
            continue

        # 确认止盈 + 止损都真的挂上（缺什么补什么，补不上立刻平仓）
        if send and not _protect_m15(api, iid, t, meta[iid], log, send=send):
            _blk("保护失败")
            _log(log, f"    {iid} 保护没挂上、仓位已平 → 本轮不算开仓")
            continue

        st = T.load_state()
        P.attach_state(st)
        pp = st.setdefault("pos", {}).setdefault(iid, {})
        pp.update({"t": int(now), "strategy": strat.name, "sl_pct": t["sl_pct"],
                   "tp_pct": t["tp_pct"], "side": "long" if side > 0 else "short",
                   "lev": t["lev"], "sl_dist": t["sl_dist"], "tp_dist": t["tp_dist"],
                   # ↓ 归因用：止损金额（算 R 的分母）、信号价（算跳空/滑点）
                   "sl_loss": t["sl_loss"], "sig_price": float(price),
                   # 出场管理插件（trail）要用：开仓时的 ATR 波动率、持仓期极值
                   "atr_pct": ev.get("atr_pct"), "peak_px": float(price),
                   "regime": breadth["regime"], "size_mult": verdict["size_mult"]})
        pp.update(strat.entry_fields(c, ctx, verdict))
        n_key = f"{strat.name}_n"
        st[n_key] = int(st.get(n_key) or 0) + 1
        st.setdefault(strat.seen_key(), {})[iid] = c["bar_ts"]
        T.save_state(st)
        # 把刚开的仓写进本轮内存里的 pos，否则同一轮里后面的候选看不到它：
        # think 的「同方向最多 4 仓」会失效（2026-12-07 实盘就一轮开了 4 个多单）。
        pos[iid] = {"side": "long" if side > 0 else "short",
                    "pos": t["sz"] if side > 0 else -t["sz"],
                    "avg_px": t["price"], "lever": t["lev"], "upl": 0.0}
        P.emit("opened", inst=iid, side=side,
               detail={**t, "strategy": strat.name}, score=float(ev.get("score") or 0),
               now=now)
        slots -= 1
        left_today -= 1
        opened += 1
        opened_names.append(iid.split("-")[0])

    st["entry"] = _entry(opened)
    T.save_state(st)
    if opened:
        _log(log, f"  本轮开 {opened} 笔 → 名额 {max(0, slots)}/{cfg.get('max_pos')}"
                  f"｜{'、'.join(opened_names)}")
    return {"opened": opened, "planned": planned, "closed": closed,
            "slots": max(0, slots),
            "need": need, "breadth": breadth,
            "strategy": strat.name if strat else None, "shadow": shadow_res,
            "swaps": len(swaps), "entry": st["entry"]}


def scan_signals(api, cfg, send=False, log=None):
    """只扫不下的诊断模式（--check 用）：把 7 个指标的票打出来。"""
    mc = {**S.P, **(cfg.get("m15") or {})}
    st = T.load_state()
    P.attach_state(st)
    fast = P.get("fast")
    meta = fast.meta(api) if fast is not None else U.swap_meta(api)
    pool, _ = T.get_pool(api, cfg, st)
    pool = [i for i in pool if i in meta]
    frames = _load_frames(api, pool, fast)
    breadth = _breadth(api, set(pool), fast, frames)
    need, why = P.need(int(mc["need"]), breadth)
    if need != int(mc["need"]):
        _log(log, f"决策插件调整门槛：{int(mc['need'])} → {need}/7（{'；'.join(why)}）")
    mc = {**mc, "need": need}
    _log(log, f"扫描 {len(pool)} 个币的 15m 共振信号（门槛 {need}/7，"
              f"大盘 {breadth['regime']} {breadth['avg24']:+.2%} / "
              f"{breadth.get('phase_label') or '阶段未知'}）")
    hits = 0
    for iid in pool:
        row = frames.get(iid) or {}
        df = row.get("15m")
        if not hasattr(df, "columns") or len(df) < 260:
            continue
        try:
            h1, h4 = _dirs_of(row)
            ev = _sig_of(_evaluator(mc), df, h1, h4, mc)
        except Exception as e:
            _log(log, f"  {iid} 跳过 {type(e).__name__}")
            continue
        tag = "命中" if ev.get("ok") else (ev.get("blocked") or "----")
        _log(log, f"  {iid:20} {tag:<6} 票 {ev['score']:+.0f}/7 valid {ev['valid']} "
                  f"ADX {(ev['adx'] or 0):4.0f} ATR {(ev['atr_pct'] or 0):5.2%} "
                  f"1H {h1:+.0f} 4H {h4:+.0f}")
        if ev.get("ok"):
            hits += 1
    _log(log, f"共 {hits} 个信号")
    return hits
