"""多币种执行器 v2 —— 按硬性要求实现：

  1. 每次开单重新计算余额，仓位 = 当前权益 × 5%（全仓 cross）
  2. 每单必须挂止盈 + 止损（attachAlgoOrds，交易所侧执行）
  3. 出场条件：到达止盈，或信号反转（bot 每次运行检查）
  4. 多种信号模式：trend / breakout / meanrev
  5. 最多 10 个仓位
  6. 杠杆按波动率+信号强度动态算，夹在 3-100 倍

杠杆公式：lev = (0.40 / (2ATR/price)) × 信号强度加成，再 clamp(3, 100)
  含义：止损打满时亏掉保证金的约 40%，永远先止损、后爆仓。
  100 倍是上限，只有当 ATR < 0.4% 这种极端低波动才会触发。
"""
import argparse
import json
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import factors
import universe as U
from okx import Okx, OkxError

BAR = "4H"
BAR_SEC = 4 * 3600
STOP_FILE = "STOP_TRADING"
STATE_FILE = "state.json"

CFG = {
    "top_n": 50,
    "n_major": 4,           # 主流几个
    "n_alt": 6,             # 山寨几个
    "max_daily_loss": 0.40,
    "require_1h_confirm": True,  # 1H 动量必须和 4H 方向一致才开仓
    "max_atr_pct": 0.08,         # ATR 超过 8% 不开（0.6% 止损必被扫） # 当日亏损超过 40% 禁止开新单
    # 主流：重趋势和相对强弱；山寨：重动量和量能
    "w_major": {"trend": 0.28, "momentum": 0.12, "structure": 0.18,
                "volume": 0.05, "rs": 0.20, "strend": 0.12, "smomo": 0.05},
    "w_alt": {"trend": 0.15, "momentum": 0.20, "structure": 0.10,
              "volume": 0.13, "rs": 0.15, "strend": 0.17, "smomo": 0.10},
    "max_pos": 10,          # 最多同时持仓
    "margin_pct": 0.05,     # 每单保证金 = 当前权益 × 5%
    "lev_stop_frac": 0.40,  # 止损打满 = 保证金的 40%
    "lev_min": 20,
    "lev_max": 100,
    "lev_boost": 0.30,      # 信号越强，杠杆最多加 30%
    "lev_mode": "max",      # atr=按波动率反推 | max=尽量用满（取币种上限）
    "maxlev_sl_frac": 0.60, # max 模式下，止损设在强平距离的 60%
    "tp_rr": 3.0,           # 止盈 = 止损 × 3（两种模式统一）
    "max_gross_hi": 25.0,   # max 模式下的总敞口上限（权益倍数），够 10 仓拉满
    "breakeven_r": 1.0,     # 盈利达 1R 后把止损移到开仓价
    "tighten_r": 0.5,       # 短期反向时把止损收紧到 0.5R
    "tp_atr": 4.5,          # 3R：止盈 = 止损 × 3
    "sl_atr": 1.5,          # 止损 = 1.5 × ATR
    "max_sl_pct": 0.20,
    "mode": "multi",        # multi | trend | breakout | meanrev
    "fast": 48, "slow": 144,
    "brk_n": 55,
    "bb_n": 48,
    "atr_n": 14,
    "min_score": {"trend": 0.005, "breakout": 0.5, "meanrev": 1.0, "multi": 0.5},
    "allow": ("crypto", "commodity"),   # 保留加密 + 大宗商品，剔除股票代币
    "max_gross": 25.0,      # 总名义上限 = 权益 × 25（10仓 × 5% × 50x 刚好用满）
    "max_dd": 0.35,
}


def log(msg):
    print(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S}  {msg}", flush=True)


def rnd_down(x, step):
    return float(np.floor(x / step + 1e-9) * step)


def fs(v):
    """把数字格式化成 OKX 能吃的十进制字符串（避免 2.9e-06 这种科学计数法）。"""
    return np.format_float_positional(float(v), trim="-", precision=12)


def rnd_px(x, tick):
    return float(round(x / tick) * tick)


def load_state():
    try:
        return json.load(open(STATE_FILE))
    except Exception:
        return {"hwm": 0.0}


def save_state(st):
    tmp = STATE_FILE + ".tmp"
    json.dump(st, open(tmp, "w"))
    os.replace(tmp, STATE_FILE)


def compute(df, cfg):
    """返回 (score, atr, price, last_bar)。

    score 是统一的方向分：正=做多，负=做空，绝对值用于排序。
    三种模式的分数量纲不同，所以门槛用 min_score 分模式设定。
    """
    c, h, l = df["close"], df["high"], df["low"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()],
                   axis=1).max(axis=1)
    atr = float(tr.rolling(cfg["atr_n"]).mean().iloc[-1])
    price = float(c.iloc[-1])
    mode = cfg["mode"]

    if mode == "trend":
        ef = c.ewm(span=cfg["fast"], adjust=False).mean()
        es = c.ewm(span=cfg["slow"], adjust=False).mean()
        score = float(ef.iloc[-1] / es.iloc[-1] - 1.0)
    elif mode == "breakout":
        n = cfg["brk_n"]
        hh = float(h.rolling(n).max().shift(1).iloc[-1])
        ll = float(l.rolling(n).min().shift(1).iloc[-1])
        if price > hh:
            score = (price - hh) / atr
        elif price < ll:
            score = (price - ll) / atr
        else:
            score = 0.0
    elif mode == "meanrev":
        n = cfg["bb_n"]
        mid = float(c.rolling(n).mean().iloc[-1])
        sd = float(c.rolling(n).std().iloc[-1])
        score = -(price - mid) / (2 * sd) if sd > 0 else 0.0
    else:
        raise ValueError(f"未知模式 {mode}")
    return score, atr, price, df.index[-1]


def signal_of(score, cfg):
    thr = cfg["min_score"][cfg["mode"]]
    if score > thr:
        return 1
    if score < -thr:
        return -1
    return 0


HEDGE = {"on": False}     # 双向持仓模式标记


def current_positions(api):
    rows = api.private("GET", "/api/v5/account/positions", {"instType": "SWAP"})
    out = {}
    for d in rows:
        try:
            pos = float(d.get("pos") or 0)
        except ValueError:
            continue
        if abs(pos) > 0:
            out[d["instId"]] = {"pos": pos, "avg_px": float(d.get("avgPx") or 0),
                                "side": d.get("posSide", "net"),
                                "lever": float(d.get("lever") or 0)}
    return out


def get_pool(api, cfg, st):
    """池子每天只重建一次，日内固定，避免按小时换手。"""
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if st.get("pool_day") == today and st.get("pool"):
        log(f"沿用今日池子（{today}）：{len(st['pool'])} 个")
        return st["pool"], {}
    picked, _meta, dropped = U.pick_pool(api, cfg["n_major"], cfg["n_alt"], cfg["allow"])
    ids = [r["instId"] for r in picked]
    st["pool_day"] = today
    st["pool"] = ids
    save_state(st)
    log(f"重建今日池子（{today}）：{len(ids)} 个  过滤掉 {dropped}")
    return ids, dropped


def scan(api, cfg, pool_ids, held_ids=()):
    meta = U.swap_meta(api)
    ids = list(dict.fromkeys(list(pool_ids) + list(held_ids)))
    rows = []
    for iid in ids:
        if iid not in meta:
            continue
        try:
            df = api.candles(iid, BAR, 220)
            need = max(cfg["slow"], cfg["brk_n"], cfg["bb_n"]) + 5
            if len(df) < need:
                continue
            if cfg["mode"] == "multi":
                f = factors.compute(df, cfg["atr_n"])
                try:
                    f.update(factors.short_term(api.candles(iid, "1H", 200)))
                except Exception:
                    f.update({"strend": 0.0, "smomo": 0.0})
                if f["price"] <= 0 or f["atr"] <= 0:
                    continue
                rows.append({"instId": iid, **f, "meta": meta[iid]})
            else:
                score, atr, price, last_t = compute(df, cfg)
                if price <= 0 or atr <= 0:
                    continue
                rows.append({"instId": iid, "price": price, "score": score,
                             "atr": atr, "bar": last_t, "meta": meta[iid]})
        except Exception as e:
            log(f"  {iid} 取数失败: {type(e).__name__}")
    if cfg["mode"] == "multi" and rows:
        btc = api.candles("BTC-USDT-SWAP", BAR, 220)
        btc_ret30 = factors.compute(btc, cfg["atr_n"])["ret30"]
        majors = [r for r in rows if U.is_major(r["instId"])]
        alts = [r for r in rows if not U.is_major(r["instId"])]
        if majors:
            factors.composite(majors, btc_ret30, cfg["w_major"])
        if alts:
            factors.composite(alts, btc_ret30, cfg["w_alt"])
        log(f"市场宽度 {factors.breadth(rows):.0%}（趋势向上的币占比）")
    return rows


def plan_trade(row, equity, cfg):
    price, atr, meta = row["price"], row["atr"], row["meta"]
    inst_max = float(meta.get("maxLev") or cfg["lev_max"])

    if cfg["lev_mode"] == "max":
        # 拉满：杠杆取上限，止损按强平距离的固定比例摆，保证先止损后爆仓
        lev = int(min(cfg["lev_max"], inst_max))
        sl_pct = cfg["maxlev_sl_frac"] / lev
        sl_dist = price * sl_pct
        tp_dist = sl_dist * cfg["tp_rr"]
    else:
        sl_dist = cfg["sl_atr"] * atr
        tp_dist = cfg["tp_atr"] * atr
        sl_pct = sl_dist / price
        if sl_pct > cfg["max_sl_pct"]:
            return None, f"止损 {sl_pct:.1%} 超过上限 {cfg['max_sl_pct']:.0%}"
        base = cfg["lev_stop_frac"] / sl_pct
        thr = cfg["min_score"][cfg["mode"]]
        strength = min(1.0, abs(row["score"]) / (thr * 4))
        lev = base * (1 + cfg["lev_boost"] * strength)
        lev = int(round(max(cfg["lev_min"], min(cfg["lev_max"], lev))))
        # 杠杆有下限后，止损必须收进强平线内侧，否则等于不设止损
        cap_pct = cfg["maxlev_sl_frac"] / lev
        if sl_pct > cap_pct:
            sl_dist = price * cap_pct
            tp_dist = sl_dist * cfg["tp_rr"]
            sl_pct = cap_pct
        else:
            tp_dist = sl_dist * cfg["tp_rr"]

    # 仓位：每次重新按当前权益算 5% 保证金
    margin = equity * cfg["margin_pct"]
    need_n = meta["minSz"] * meta["ctVal"] * price

    def size_with(lv):
        n = margin * lv
        q = rnd_down(n / (price * meta["ctVal"]), meta["lotSz"])
        return q, q * meta["ctVal"] * price

    sz, notional = size_with(lev)
    if notional + 1e-9 < need_n:
        # 小账户够不到最小下单额：抬杠杆去够，但止损必须仍在强平线内侧
        lev_need = int(np.ceil(need_n / margin))
        if lev_need <= cfg["lev_max"] and sl_pct * lev_need <= 0.9:
            lev = max(lev, lev_need)
            sz, notional = size_with(lev)
        if notional + 1e-9 < need_n:
            return None, f"5%保证金在{cfg['lev_max']}x下仍不够最小{need_n:.2f}U"

    sig = signal_of(row["score"], cfg)
    tp = rnd_px(price + sig * tp_dist, meta["tickSz"])
    sl = rnd_px(price - sig * sl_dist, meta["tickSz"])
    return {"sz": sz, "sig": sig, "tp": tp, "sl": sl, "lev": lev,
            "sl_dist": sl_dist, "tp_dist": tp_dist,
            "notional": notional, "margin": notional / lev}, ""


def pending_algos(api):
    """当前挂着的条件单（止盈止损），按 instId 索引。"""
    rows = api.private("GET", "/api/v5/trade/orders-algo-pending",
                       {"instType": "SWAP", "ordType": "conditional"})
    out = {}
    for r in rows:
        if abs(float(r.get("sz") or 0)) > 0:
            out.setdefault(r["instId"], []).append(r)
    return out


def ensure_tpsl(api, pos, meta, send):
    """每次运行都检查：有仓位却没有条件单，就按均价补挂。"""
    if not pos or not send:
        return
    try:
        algos = pending_algos(api)
    except OkxError as e:
        log(f"  查询条件单失败: {e}")
        return
    for iid, p in pos.items():
        if len(algos.get(iid, [])) or iid not in meta:
            continue
        entry = p.get("avg_px") or 0
        if entry <= 0:
            continue
        lev = p.get("lever") or 20
        sl_pct = min(0.6 / lev, 0.10)
        long_ = p.get("side") == "long"
        sl = entry * (1 - sl_pct) if long_ else entry * (1 + sl_pct)
        tp = entry * (1 + sl_pct * 3) if long_ else entry * (1 - sl_pct * 3)
        m = meta[iid]
        sl = rnd_px(sl, m["tickSz"]); tp = rnd_px(tp, m["tickSz"])
        body = {"instId": iid, "tdMode": "cross",
                "side": "sell" if long_ else "buy",
                "ordType": "conditional",
                "sz": fs(rnd_down(abs(p["pos"]), m["lotSz"])),
                "tpTriggerPx": fs(tp), "tpOrdPx": "-1",
                "slTriggerPx": fs(sl), "slOrdPx": "-1", "reduceOnly": "true"}
        if HEDGE["on"]:
            body["posSide"] = p.get("side")
        try:
            api.private("POST", "/api/v5/trade/order-algo", body=body)
            log(f"  {iid:20} 裸仓！已补挂 TP {fs(tp)} SL {fs(sl)}")
        except OkxError as e:
            log(f"  {iid:20} 裸仓补挂失败: {e}")


def sync_exits(api, rows, pos, send):
    """按短期信号和浮盈，动态调整止损。

    * 盈利 ≥ breakeven_r 倍初始风险 → 止损移到开仓价（保本）
    * 4H 仍同向但 1H 反向 → 止损收紧到 tighten_r 倍止损距离
    """
    if not pos:
        return
    algos = pending_algos(api) if send else {}
    by_inst = {r["instId"]: r for r in rows}
    for iid, p in pos.items():
        row = by_inst.get(iid)
        if not row:
            continue
        entry = p["avg_px"]
        if entry <= 0:
            continue
        cur = 1 if (p.get("side") == "long" or p["pos"] > 0) else -1
        move = (row["price"] - entry) * cur      # 每张的正向收益
        r_dist = max(entry * 0.005, 1.5 * row["atr"])
        gain_r = move / r_dist

        short_against = (p.get("side") == "long" and row.get("strend", 0) < 0) or \
                        (p.get("side") == "short" and row.get("strend", 0) > 0)

        new_sl = None
        # 只在盈利 1R 后把止损移到开仓价；不因短期反向提前收紧
        if gain_r >= CFG["breakeven_r"]:
            new_sl = entry

        if new_sl is None:
            continue
        log(f"  {iid:20} 浮盈 {gain_r:.2f}R"
            f"{' 短期反向' if short_against else ''} → 止损移至 {new_sl:,.6g}")
        if not send:
            continue
        for a in algos.get(iid, []):
            try:
                api.private("POST", "/api/v5/trade/amend-algos", body={
                    "instId": iid, "algoId": a["algoId"],
                    "newSlTriggerPx": fs(new_sl), "newSlOrdPx": "-1"})
            except OkxError as e:
                log(f"    调整止损失败: {e}")


def open_position(api, row, t, cfg):
    """两步下单：先市价成交，再按真实成交价挂止盈止损。

    一步挂 attachAlgoOrds 在 100 倍杠杆下会失败——止损只有 0.6%，
    滑点一抖动止损价就跑到开仓价另一侧，OKX 直接拒单（51050/51051/51053）。
    """
    iid = row["instId"]
    meta = row["meta"]
    try:
        api.set_leverage(iid, t["lev"], "cross")
    except OkxError as e:
        log(f"    {iid} 设置杠杆失败: {e}")

    side = "buy" if t["sig"] > 0 else "sell"
    pos_side = ("long" if t["sig"] > 0 else "short") if HEDGE["on"] else None
    body = {"instId": iid, "tdMode": "cross", "side": side,
            "ordType": "market", "sz": fs(t["sz"])}
    if pos_side:
        body["posSide"] = pos_side
    api.private("POST", "/api/v5/trade/order", body=body)

    # 拿真实成交均价
    entry = 0.0
    for _ in range(4):
        time.sleep(0.6)
        p = current_positions(api).get(iid)
        if p and p["avg_px"] > 0:
            entry = p["avg_px"]
            break
    if entry <= 0:
        log(f"    {iid} 拿不到成交价，无法挂止盈止损")
        return False

    sl = rnd_px(entry - t["sig"] * t["sl_dist"], meta["tickSz"])
    tp = rnd_px(entry + t["sig"] * t["tp_dist"], meta["tickSz"])
    # 防御：万一算出来仍在错误一侧，就按成交价放大 0.3% 兜底
    pad = entry * 0.003
    if t["sig"] > 0:
        sl = min(sl, rnd_px(entry - pad, meta["tickSz"]))
        tp = max(tp, rnd_px(entry + pad, meta["tickSz"]))
    else:
        sl = max(sl, rnd_px(entry + pad, meta["tickSz"]))
        tp = min(tp, rnd_px(entry - pad, meta["tickSz"]))

    algo = {
        "instId": iid, "tdMode": "cross",
        "side": "sell" if t["sig"] > 0 else "buy",
        "ordType": "conditional", "sz": fs(t["sz"]),
        "tpTriggerPx": fs(tp), "tpOrdPx": "-1",
        "slTriggerPx": fs(sl), "slOrdPx": "-1",
        "reduceOnly": "true",
    }
    if pos_side:
        algo["posSide"] = pos_side
    try:
        api.private("POST", "/api/v5/trade/order-algo", body=algo)
        log(f"    成交 {fs(entry)} → TP {fs(tp)} SL {fs(sl)}")
    except OkxError as e:
        log(f"    {iid} 止盈止损挂单失败: {e} → 立即平仓保命")
        try:
            api.close_position(iid, pos_side=pos_side)
        except OkxError as e2:
            log(f"    平仓也失败: {e2}")
        return False
    return True


def run_once(api, cfg, send, pretend=0.0):
    equity = api.balance_usdt() if not pretend else pretend
    if pretend:
        st, dd = load_state(), 0.0
    else:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        st = load_state()
        if st.get("day") != today:
            st["day"] = today
            st["day_start"] = equity
        st["hwm"] = max(float(st.get("hwm", 0)), equity)
        save_state(st)
        dd = 1 - equity / st["hwm"] if st["hwm"] > 0 else 0.0

    pos = current_positions(api)
    log(f"权益 {equity:,.2f} USDT  回撤 {dd:.1%}  持仓 {len(pos)}/{cfg['max_pos']}  "
        f"模式 {cfg['mode']}")
    if dd > cfg["max_dd"]:
        open(STOP_FILE, "w").write(f"回撤 {dd:.1%} 熔断\n")
        log(f"熔断：回撤超过 {cfg['max_dd']:.0%}")
        return

    if equity <= 0:
        log("权益为 0，无法开仓（先入金）")
        return

    try:
        cfgs = api.private("GET", "/api/v5/account/config")
        if cfgs:
            HEDGE["on"] = cfgs[0].get("posMode") == "long_short_mode"
            log(f"账户模式 posMode={cfgs[0].get('posMode')} acctLv={cfgs[0].get('acctLv')}"
                f"{' (双向持仓)' if HEDGE['on'] else ' (单向持仓)'}")
    except OkxError as e:
        log(f"读取账户配置失败: {e}")

    day_loss = 1 - equity / float(st.get("day_start") or equity) if st.get("day_start") else 0.0
    if day_loss >= cfg["max_daily_loss"]:
        log(f"当日亏损 {day_loss:.1%} ≥ {cfg['max_daily_loss']:.0%} → 今天不开新单")
        return

    pool_ids, _dropped = get_pool(api, cfg, st)
    rows = scan(api, cfg, pool_ids, held_ids=pos.keys())
    log(f"扫描 {len(rows)} 个币")
    top = sorted(rows, key=lambda r: abs(r["score"]), reverse=True)[:6]
    log("信号强度前 6：")
    for r in top:
        sig = signal_of(r["score"], cfg)
        sc = (f"{r['score']:+6.2f}" if cfg["mode"] == "multi"
              else f"{r['score']:+7.2%}")
        log(f"  {r['instId']:20} {r['price']:>13,.4f} score {sc} "
            f"ATR {r['atr']/r['price']:5.2%} {'→ 多' if sig>0 else ('→ 空' if sig<0 else '→ 观望')}")

    # 0a) 杠杆不达标的仓位 → 平掉，下一轮按新杠杆重建
    for iid, p in list(pos.items()):
        lv = p.get("lever") or 0
        if lv and lv < cfg["lev_min"]:
            log(f"  {iid:20} 当前 {lv:g}x < 下限 {cfg['lev_min']}x → 平仓重建")
            if send:
                try:
                    api.close_position(iid, pos_side=p.get("side") if HEDGE["on"] else None)
                    pos.pop(iid, None)
                except OkxError as e:
                    log(f"    平仓失败: {e}")

    # 0b) 池子变化不再强制平仓：老仓位只按信号/止盈止损出场

    try:
        ensure_tpsl(api, pos, {r["instId"]: r["meta"] for r in rows}, send)
    except Exception as e:
        log(f"止盈止损巡检异常: {type(e).__name__}: {e}")

    # 0) 仓位管理：保本止损
    try:
        sync_exits(api, rows, pos, send)
    except Exception as e:
        log(f"止盈止损同步失败: {type(e).__name__}: {e}")

    # 1) 已有仓位：信号反转就平
    for iid, p in list(pos.items()):
        row = next((r for r in rows if r["instId"] == iid), None)
        if row is None:
            continue
        sig = signal_of(row["score"], cfg)
        if HEDGE["on"] and p.get("side") in ("long", "short"):
            cur = 1 if p["side"] == "long" else -1
        else:
            cur = 1 if p["pos"] > 0 else -1
        if sig == -cur:   # 只在明确反向时平仓；信号转中性就持有，交给止盈止损
            log(f"  {iid:20} 信号反转 {sig:+d} → 平掉 {cur:+d}")
            if send:
                api.close_position(iid, pos_side=p.get("side") if HEDGE["on"] else None)
                pos.pop(iid, None)

    # 2) 开新仓：按信号强度排序填满名额
    cands = []
    for row in rows:
        if row["instId"] in pos:
            continue
        sig = signal_of(row["score"], cfg)
        if sig == 0:
            continue
        # 1H 动量必须同向：4H 看结构，1H 看是不是正在动
        if cfg["require_1h_confirm"] and sig * row.get("smomo", 0.0) <= 0:
            log(f"  {row['instId']:20} 跳过：1H 动量 {row.get('smomo',0):+.2%} 与方向不一致")
            continue
        # 波动太大时 0.6% 止损必然被扫
        atr_pct = row["atr"] / row["price"]
        if atr_pct > cfg["max_atr_pct"]:
            log(f"  {row['instId']:20} 跳过：ATR {atr_pct:.1%} 超过 {cfg['max_atr_pct']:.0%}")
            continue
        cands.append((abs(row["score"]), row, sig))
    cands.sort(key=lambda x: x[0], reverse=True)

    # 已有持仓的名义敞口
    gross = 0.0
    for iid, p in pos.items():
        row = next((r for r in rows if r["instId"] == iid), None)
        if row:
            gross += abs(p["pos"]) * row["meta"]["ctVal"] * row["price"]
    cap_mult = cfg["max_gross_hi"] if cfg["lev_mode"] == "max" else cfg["max_gross"]
    gross_cap = equity * cap_mult
    log(f"已有名义敞口 {gross:,.2f} / 上限 {gross_cap:,.2f} U")

    slots = cfg["max_pos"] - len(pos)
    log(f"候选 {len(cands)} 个，可用名额 {max(0, slots)} 个")

    for _, row, sig in cands:
        if slots <= 0:
            break
        t, why = plan_trade(row, equity, cfg)
        if t is None:
            log(f"  {row['instId']:20} 跳过：{why}")
            continue
        if gross + t["notional"] > gross_cap:
            log(f"  {row['instId']:20} 跳过：总敞口超上限 "
                f"({gross+t['notional']:,.1f} > {gross_cap:,.1f} U)")
            continue
        log(f"  {row['instId']:20} {row['price']:>13,.4f} {'多' if sig>0 else '空'} "
            f"{t['sz']:g} 张 {t['lev']}x 名义 {t['notional']:,.2f} "
            f"保证金 {t['margin']:,.2f} TP {t['tp']:,.6g} SL {t['sl']:,.6g}")
        if send:
            try:
                open_position(api, row, t, cfg)
            except OkxError as e:
                log(f"    下单失败: {e}")
                continue
        gross += t["notional"]
        slots -= 1
    if not send:
        log("DRY-RUN：以上是计划，没有下单")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="只看信号不下单（默认）")
    ap.add_argument("--send", action="store_true", help="真的下单")
    ap.add_argument("--confirm-live", action="store_true", help="实盘二次确认")
    ap.add_argument("--demo", action="store_true", help="模拟盘")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--mode", choices=["multi", "trend", "breakout", "meanrev"],
                    help="信号模式，默认用配置里的")
    ap.add_argument("--lev-mode", choices=["atr", "max"],
                    help="atr=按波动率 | max=拉满上限")
    ap.add_argument("--pretend-equity", type=float, default=0.0)
    ap.add_argument("--min-sizes", action="store_true")
    ap.add_argument("--close-all", action="store_true", help="平掉全部仓位后退出")
    ap.add_argument("--pool", action="store_true", help="打印当前币种池后退出")
    ap.add_argument("--fills", action="store_true", help="打印最近成交后退出")
    ap.add_argument("--orders", action="store_true", help="打印最近订单后退出")
    ap.add_argument("--fix-tpsl", action="store_true", help="检查并补挂止盈止损")
    args = ap.parse_args()

    if args.mode:
        CFG["mode"] = args.mode
    if args.lev_mode:
        CFG["lev_mode"] = args.lev_mode
    if args.check:
        args.send = False
    if args.send and not args.demo and not args.confirm_live:
        log("实盘下单必须同时加 --confirm-live")
        return 2

    api = Okx(demo=args.demo)

    if args.close_all:
        cfgs = api.private("GET", "/api/v5/account/config")
        HEDGE["on"] = bool(cfgs) and cfgs[0].get("posMode") == "long_short_mode"
        pos = current_positions(api)
        log(f"待平仓 {len(pos)} 个")
        for iid, p in pos.items():
            try:
                api.close_position(iid, pos_side=p.get("side") if HEDGE["on"] else None)
                log(f"  已平 {iid} {p.get('side','')}")
            except OkxError as e:
                log(f"  平仓失败 {iid}: {e}")
        log("完成")
        return 0

    if args.fix_tpsl:
        cfgs = api.private("GET", "/api/v5/account/config")
        HEDGE["on"] = bool(cfgs) and cfgs[0].get("posMode") == "long_short_mode"
        meta = U.swap_meta(api)
        pos = current_positions(api)
        algos = pending_algos(api)
        log(f"持仓 {len(pos)} 个，挂着的条件单覆盖 {len(algos)} 个")
        for iid, p in pos.items():
            alist = algos.get(iid, [])
            log(f"  {iid:20} 方向={p.get('side',''):5} 杠杆={p.get('lever',0):g}x "
                f"均价={p.get('avg_px',0):.6g} 条件单={len(alist)}")
            for a in alist:
                log(f"      algoId={a.get('algoId','')} sz={a.get('sz','')} "
                    f"tpTriggerPx={a.get('tpTriggerPx') or '空'} "
                    f"slTriggerPx={a.get('slTriggerPx') or '空'}")
                if not a.get("tpTriggerPx"):
                    log(f"      ⚠ 这张单没有止盈！")
            if len(alist) or iid not in meta:
                continue
            entry = p["avg_px"]
            lev = p.get("lever") or 20
            sl_pct = min(0.6 / lev, 0.10)
            sl = entry * (1 - sl_pct) if p.get("side") == "long" else entry * (1 + sl_pct)
            tp = entry * (1 + sl_pct * 3) if p.get("side") == "long" else entry * (1 - sl_pct * 3)
            m = meta[iid]
            sl = rnd_px(sl, m["tickSz"]); tp = rnd_px(tp, m["tickSz"])
            algo = {"instId": iid, "tdMode": "cross",
                    "side": "sell" if p.get("side") == "long" else "buy",
                    "ordType": "conditional",
                    "sz": fs(rnd_down(abs(p["pos"]), m["lotSz"])),
                    "tpTriggerPx": fs(tp), "tpOrdPx": "-1",
                    "slTriggerPx": fs(sl), "slOrdPx": "-1", "reduceOnly": "true"}
            if HEDGE["on"]:
                algo["posSide"] = p.get("side")
            try:
                api.private("POST", "/api/v5/trade/order-algo", body=algo)
                log(f"    → 已补挂 TP {fs(tp)} SL {fs(sl)}")
            except OkxError as e:
                log(f"    → 补挂失败: {e}")
        return 0

    if args.orders:
        rows = api.private("GET", "/api/v5/trade/orders-history",
                           {"instType": "SWAP", "limit": "30"})
        log(f"最近 {len(rows)} 笔订单")
        for r in rows:
            ts = datetime.fromtimestamp(int(r.get("cTime", 0)) / 1000, timezone.utc)
            log(f"  {ts:%m-%d %H:%M:%S} {r.get('instId',''):20} {r.get('side',''):5}"
                f" {r.get('posSide',''):5} sz={r.get('sz',''):>8} st={r.get('state',''):9}"
                f" code={r.get('code','')} msg={r.get('msg','')}")
        return 0

    if args.fills:
        rows = api.private("GET", "/api/v5/trade/fills",
                           {"instType": "SWAP", "limit": "40"})
        log(f"最近 {len(rows)} 笔成交")
        for r in rows:
            ts = datetime.fromtimestamp(int(r.get("ts", 0)) / 1000, timezone.utc)
            sz = r.get("fillSz") or r.get("sz") or "?"
            px = r.get("fillPx") or r.get("px") or "?"
            log(f"  {ts:%m-%d %H:%M:%S} {r.get('instId',''):20} {r.get('side',''):5}"
                f" {r.get('posSide',''):5} sz={sz:>10} px={px:>12}"
                f" fee={r.get('fee','')}")
        return 0

    if args.pool:
        picked, meta, dropped = U.pick_pool(api, CFG["n_major"], CFG["n_alt"], CFG["allow"])
        log(f"池内 {len(picked)} 个  过滤掉：{dropped}")
        for i, r in enumerate(picked, 1):
            kind = "主流" if U.is_major(r["instId"]) else (
                "商品" if U.classify(r["instId"]) == "commodity" else "山寨")
            log(f"  {i:2d}. {r['instId']:20} {kind} 24h {r['quote_vol']/1e6:>9,.0f}M  {r['price']:>13,.6g}")
        return 0

    if args.min_sizes:
        picked, meta, _ = U.universe(api, CFG["top_n"], CFG["allow"])
        rows = sorted(
            (meta[r["instId"]]["minSz"] * meta[r["instId"]]["ctVal"] * r["price"],
             r["instId"]) for r in picked)
        for mn, iid in rows[:12]:
            print(f"{iid:22}{mn:>10,.2f} USDT")
        print(f"中位数 {rows[len(rows)//2][0]:.2f}  最大 {rows[-1][0]:.2f} USDT")
        return 0

    log(f"启动 {('模拟盘' if api.demo else '实盘')} / "
        f"{'真实下单' if args.send else 'DRY-RUN'} / 前{CFG['top_n']}币 / "
        f"每单{CFG['margin_pct']:.0%}保证金 / 杠杆{CFG['lev_min']}-{CFG['lev_max']}自适应 / "
        f"最多{CFG['max_pos']}仓 / 模式 {CFG['mode']} / 杠杆{CFG['lev_mode']} / "
        f"ATR {CFG['tp_atr']:g}:{CFG['sl_atr']:g}")

    while True:
        try:
            if os.path.exists(STOP_FILE):
                log(f"{STOP_FILE} 存在，停止")
                return 0
            run_once(api, CFG, args.send,
                     pretend=args.pretend_equity if not args.send else 0.0)
        except OkxError as e:
            log(f"OKX 报错: {e}")
            if str(e.code) in {"50111", "50113", "50102", "50101"}:
                return 1
        except Exception as e:
            import traceback
            log(f"异常 {type(e).__name__}: {e}")
            for line in traceback.format_exc().strip().splitlines()[-6:]:
                log(f"    {line}")
            return 1
        if not args.loop:
            return 0
        now = time.time()
        nxt = (now // BAR_SEC + 1) * BAR_SEC
        time.sleep(max(5, nxt - now + 8))


if __name__ == "__main__":
    raise SystemExit(main())
