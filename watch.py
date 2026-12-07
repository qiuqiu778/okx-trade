"""24 小时常驻监控（跑在 GitHub Actions 上）。

为什么需要它：GitHub 的定时器在这个账号上不触发，而交易所侧止盈止损只能兜底，
保本止损、信号反转出场、裸仓巡检都需要「有人一直在看」。

单次最长跑 --max-minutes（默认 330 分钟 = 5.5 小时，留出 checkout/安装的余量），
到点后写 chain_ok 让 watch.yml 再触发下一段，形成自续航。

节奏：
  每 30 秒   看仓位（只读，不写）；发现仓位消失就记下平仓时间（用于冷却）
  每 90 秒   裸仓巡检：缺止盈/止损立刻补
  每 5 分钟  信号巡检：保本止损、方向反转平仓（15m 条件）
  每 5 分钟  扫信号并开新仓（4H 定大势 + 15m 择时）
"""
import argparse
import base64
import json
import os
import time
import urllib.request
from datetime import datetime, timezone

import plugins as P
import trader as T
import universe as U
from okx import Okx, OkxError

POLL = 30
ALGO_EVERY = 60
SIGNAL_EVERY = 180
STATUS_EVERY = 300      # 每 5 分钟把状态推到仓库 status.json，方便外部实时查看
FEE_EVERY = 1800        # 每 30 分钟统计一次成交成本（多一次接口调用，别太勤）
# 实时捕捉信号：**每个 tick 都扫**（30 秒一次）。
# 之所以敢这么勤：fast 插件把 15m/1H/4H 缓存到下一根收线，同一根 bar 内的重复扫描
# 基本 0 次 API 请求，只花几十毫秒 CPU；换成每 3 分钟扫一次，反而可能把刚收线的
# 信号拖到 max_gap_min（8 分钟）之外。
# 用户 2026-12-07 要求：每 5 分钟扫一次前 100 个币。
# 100 币 × 3 周期 = 300 次请求，按 12 次/秒限速约 25 秒抓完，5 分钟一轮绰绰有余；
# 再加 6 个仓位的保护巡检（30 秒一次）不受影响。
ENTRY_EVERY = 300
BAR_SEC_15 = 900


def push_status(payload):
    """把当前状态写成仓库里的 status.json（走 Contents API）。

    GitHub Actions 的日志要等 job 结束才出来，所以运行中看不了一眼；
    推这个文件就能随时用 gh api 读到最新的权益/持仓/信号。
    """
    tok = os.getenv("GITHUB_TOKEN")
    repo = os.getenv("GITHUB_REPOSITORY")
    if not tok or not repo:
        return
    path = "status.json"
    url = f"https://api.github.com/repos/{repo}/contents/{path}"
    hdr = {"Authorization": f"Bearer {tok}", "Accept": "application/vnd.github+json",
           "User-Agent": "okx-watch"}
    sha = ""
    try:
        req = urllib.request.Request(url, headers=hdr)
        sha = json.loads(urllib.request.urlopen(req, timeout=15).read()).get("sha", "")
    except Exception:
        sha = ""
    body = {"message": "status", "branch": "main",
            "content": base64.b64encode(
                json.dumps(payload, ensure_ascii=False).encode()).decode()}
    if sha:
        body["sha"] = sha
    try:
        req = urllib.request.Request(url, method="PUT", headers=hdr,
                                     data=json.dumps(body).encode())
        urllib.request.urlopen(req, timeout=20).read()
    except Exception as e:
        T.log(f"  状态推送失败: {type(e).__name__}")


def status_extra(api, stx, eq, pos):
    """状态推送的附加块：风控 / 止盈止损 / 净值曲线。

    每块单独 try——任何一块挂了都不影响老字段，推出去的老数据照样能看。
    全部只读，不碰仓位。
    """
    out = {}

    # 风控：熔断 flag、当日亏损、回撤。以前这些只在 state.json 里，
     # 手机上完全看不见，规则写了不等于在跑。
    try:
        day_start = float(stx.get("day_start") or 0)
        hwm = float(stx.get("hwm") or 0)
        out["risk"] = {
            "halted": stx.get("halted") or "",
            "day_start": round(day_start, 4) if day_start > 0 else None,
            "day_loss": round(1 - eq / day_start, 4) if day_start > 0 else None,
            "hwm": round(hwm, 4) if hwm > 0 else None,
            "drawdown": round(1 - eq / hwm, 4) if hwm > 0 else None,
        }
    except Exception as e:
        T.log(f"  风控块组装失败: {type(e).__name__}")

    # 每张仓位实际挂着的止盈止损价：缺一条就是裸仓，止损落在强平外侧等于没挂。
    # 注意 m15 的止盈是**减仓挂单**（maker 0.02%），不是条件单；只看条件单会把
    # 有止盈的仓位误报成裸仓（2026-12-07 实盘就误报过 XPL）。所以两处都要查。
    try:
        algos = T.pending_algos(api)
        try:
            pend = api.private("GET", "/api/v5/trade/orders-pending",
                               {"instType": "SWAP"}) or []
        except Exception:
            pend = []
        resting = {}
        for o in pend:
            if str(o.get("reduceOnly", "")).lower() == "true":
                resting.setdefault(o.get("instId"), []).append(o)
        exits, naked = {}, []
        for iid in pos:
            alist = algos.get(iid, [])
            tp_kind = ""
            tp = next((a.get("tpTriggerPx") for a in alist if a.get("tpTriggerPx")), "")
            if tp:
                tp_kind = "algo"
            else:
                rs = [o for o in (resting.get(iid) or []) if float(o.get("px") or 0) > 0]
                if rs:
                    tp, tp_kind = rs[0].get("px"), "limit"
            sl = next((a.get("slTriggerPx") for a in alist if a.get("slTriggerPx")), "")
            exits[iid] = {"tp": tp, "sl": sl, "tp_kind": tp_kind or None}
            if not tp or not sl:
                naked.append(iid)
        out["exits"] = exits
        out["naked"] = naked
    except Exception as e:
        T.log(f"  止盈止损读取失败: {type(e).__name__}")

    # 净值曲线：每次推送追加一个点，保留最近 288 个（5 分钟一个 = 24 小时）
    try:
        hist = list(stx.get("eq_hist") or [])
        hist.append([int(time.time()), round(eq, 4)])
        stx["eq_hist"] = hist[-288:]
        T.save_state(stx)
        out["equity_hist"] = stx["eq_hist"]
    except Exception as e:
        T.log(f"  净值曲线保存失败: {type(e).__name__}")

    # 持仓 K 线：给手机插件的「AI 看盘」用（只读、只推持仓、15m 最近 48 根）。
    # 手机连不上 OKX，K 线只能从这边带出去；压成紧凑格式控制 status.json 体积。
    try:
        cd, ts = {}, time.time()
        for iid in list(pos)[:10]:
            try:
                rows = T.compact_candles(api.candles(iid, "15m", 60), 48)
                if rows:
                    cd[iid] = rows
            except Exception:
                continue
        if cd:
            out["candles"] = {"bar": "15m", "n": 48,
                              "ms": round((time.time() - ts) * 1000), "data": cd}
    except Exception as e:
        T.log(f"  K 线块组装失败: {type(e).__name__}")

    return out


def daily_ledger(st, eq, now=None):
    """每天 UTC 00:00 记一次权益，用来判定「连续 N 天不亏」。

    目标定的是「每日 00:00 权益不低于前一日」，所以要有日收盘序列，
    不能只看当前权益。当天反复更新最后一条，跨天时自然定稿。
    """
    now = now or time.time()
    day = datetime.fromtimestamp(now, timezone.utc).strftime("%Y-%m-%d")
    rows = list(st.get("daily") or [])
    if rows and rows[-1].get("day") == day:
        rows[-1]["eq"] = round(eq, 4)
    else:
        rows.append({"day": day, "eq": round(eq, 4)})
    st["daily"] = rows[-60:]
    streak = 0
    for i in range(len(st["daily"]) - 1, 0, -1):
        if float(st["daily"][i]["eq"]) >= float(st["daily"][i - 1]["eq"]):
            streak += 1
        else:
            break
    return {"streak": streak, "rows": st["daily"]}


def realized(api, inst_id, since_ts):
    """从成交记录里取这笔仓位的真实盈亏：价格盈亏 + 手续费分开算。

    原来用「仓位消失前最后一次轮询的浮盈亏」估算，会系统性偏乐观
    （止损单常常在两轮轮询之间就成交了）。这里改成直接读交易所的成交。
    """
    try:
        rows = api.private("GET", "/api/v5/trade/fills-history",
                           {"instType": "SWAP", "instId": inst_id, "limit": "30"})
    except Exception:
        return None, None
    gross = fee = 0.0
    n = 0
    for r in rows or []:
        try:
            ts = int(r.get("ts") or 0) / 1000.0
        except (TypeError, ValueError):
            continue
        if since_ts and ts < float(since_ts) - 120:
            continue
        try:
            gross += float(r.get("fillPnl") or 0)
            fee += float(r.get("fee") or 0)
            n += 1
        except (TypeError, ValueError):
            continue
    if n == 0:
        return None, None
    return round(gross, 4), round(fee, 4)


def attribution(trades):
    """按类型 / maker / 条件数分组的实盘战绩。样本小就明说，不吹。"""
    def agg(key_fn):
        d = {}
        for t in trades:
            k = key_fn(t)
            if k is None:
                continue
            a = d.setdefault(str(k), {"n": 0, "w": 0, "pnl": 0.0})
            a["n"] += 1
            if (t.get("pnl") or 0) > 0:
                a["w"] += 1
            a["pnl"] += float(t.get("pnl") or 0)
        return {k: {"n": v["n"],
                    "win": round(v["w"] / v["n"], 3) if v["n"] else None,
                    "pnl": round(v["pnl"], 4)} for k, v in d.items()}
    gross = sum(float(t.get("pnl_gross") if t.get("pnl_gross") is not None
                       else (t.get("pnl") or 0)) for t in trades)
    fee_sum = sum(float(t.get("fee") or 0) for t in trades)
    return {"n": len(trades),
            "gross_pnl": round(gross, 4),
            "fee_total": round(fee_sum, 4),
            "net_pnl": round(gross + fee_sum, 4),
            "by_kind": agg(lambda t: t.get("kind")),
            "by_fill": agg(lambda t: "maker" if t.get("maker") else "taker"),
            "by_hits": agg(lambda t: t.get("hits"))}



def strategy_block(stx, cfg=None):
    """当前策略 + 影子策略的摘要，给面板显示用。"""
    out = {"name": None, "label": "", "params": {}, "shadow": []}
    try:
        import strategies as ST
        cfg = cfg or T.CFG
        name = cfg.get("strategy") or "m15"
        st = ST.get(name, cfg)
        out.update({"name": name, "label": st.label, "params": st.params()})
    except Exception:
        pass
    try:
        import strategies.shadow as SH
        out["shadow"] = SH.summary(stx)
    except Exception:
        pass
    return out


def shadow_payload(stx):
    """老面板的 shadow 字段改成读影子策略的账本（原来那套在 m15 模式下永远是空的）。"""
    try:
        import strategies.shadow as SH
        rows = SH.summary(stx)
        if not rows:
            return {"stats": None, "open": [], "recent": [], "updated": None}
        s = rows[0]
        return {"stats": {"n": s["n"], "win": s["win"], "mean": s["mean"],
                          "sum": s["sum"], "open": s["open"]},
                "open": [], "recent": s["recent"], "updated": s["updated"],
                "strategy": s["name"]}
    except Exception:
        return {"stats": None, "open": [], "recent": [], "updated": None}


def fee_block(api):
    """最近 24 小时的成交成本：笔数、名义、手续费、maker 占比。

    maker 占比是做市挂单有没有真成交的直接证据；fee_bps 是每笔名义的费率。
    """
    now = int(time.time())
    rows = api.private("GET", "/api/v5/trade/fills-history",
                       {"instType": "SWAP", "limit": "100",
                        "begin": str((now - 86400) * 1000),
                        "end": str(now * 1000)})
    # 名义必须乘 ctVal：张数不是币数，不折算会把费率算小 10-100 倍
    try:
        ctval = {k: v["ctVal"] for k, v in U.swap_meta(api).items()}
    except Exception:
        ctval = {}
    n = len(rows)
    fee = sum(float(r.get("fee") or 0) for r in rows)
    gross = 0.0
    for r in rows:
        cv = ctval.get(r.get("instId"), 0.0)
        if cv > 0:
            gross += abs(float(r.get("fillSz") or 0) * cv * float(r.get("fillPx") or 0))
    maker = sum(1 for r in rows if (r.get("execType") or "") == "M")
    fee_m = sum(float(r.get("fee") or 0) for r in rows if (r.get("execType") or "") == "M")
    fee_t = sum(float(r.get("fee") or 0) for r in rows if (r.get("execType") or "") == "T")
    return {"n": n, "capped": n >= 100, "window_min": 1440,
            "fee": round(fee, 4), "gross": round(gross, 1),
            "maker": maker, "taker": n - maker,
            "maker_ratio": round(maker / n, 3) if n else None,
            "fee_maker": round(fee_m, 4), "fee_taker": round(fee_t, 4),
            "fee_bps": round(-fee / gross * 1e4, 3) if gross > 0 else None}


def hb(msg):
    T.log(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-minutes", type=float, default=330)
    ap.add_argument("--confirm-live", action="store_true")
    args = ap.parse_args()

    api = Okx()
    cfg = T.CFG
    try:
        cfgs = api.private("GET", "/api/v5/account/config")
        if cfgs:
            T.HEDGE["on"] = cfgs[0].get("posMode") == "long_short_mode"
            hb(f"账户模式 posMode={cfgs[0].get('posMode')}")
    except OkxError as e:
        hb(f"读账户配置失败: {e}")

    P.load(cfg, api, hb)
    T.ensure_account_state()          # 实盘/模拟盘切换时清旧账本（见 trader.py）
    pls = [pl.name for pl in (P.bus().plugins if P.bus() else [])]
    hb(f"插件 {len(pls)} 个：{', '.join(pls) if pls else '无'}")

    enabled = os.getenv("TRADE_ENABLED", "").strip().lower() in ("1", "true", "yes")
    hb(f"交易开关 TRADE_ENABLED={os.getenv('TRADE_ENABLED')!r} → "
       f"{'真实下单' if enabled else '只监控不下单'}")
    t_start = time.time()
    deadline = t_start + args.max_minutes * 60
    last_algo = last_signal = last_status = last_entry = last_fee = 0.0
    prev_ids = set()
    prev_snap = {}
    rounds = 0

    hb(f"监控启动：最长 {args.max_minutes:.0f} 分钟，"
       f"轮询 {POLL}s / 裸仓 {ALGO_EVERY}s / 信号 {SIGNAL_EVERY}s / 准点开仓")

    while time.time() < deadline:
        cycles = 0
        try:
            pos = T.current_positions(api)
            # 仓位消失了（止盈/止损/手动平）→ 记时间 + 估算盈亏，供复盘
            cur_ids = set(pos.keys())
            for gone in prev_ids - cur_ids:
                # 单笔记账失败不能拖垮整个 30 秒主循环：老代码用 tr["roi"]*100 拼日志，
                # 而 cross 全仓下 OKX 的 margin 常是 0 → roi=None → TypeError，
                # 结果每笔平仓都要白丢 1~2 个 tick（status 不推、裸仓不巡检、开仓扫描被拖）。
                try:
                    st0 = T.load_state()
                    st0.setdefault("closed", {})[gone] = time.time()
                    info = (st0.get("pos", {}) or {}).pop(gone, None)
                    if info is None:
                        T.save_state(st0)      # 这笔已经记过，不重复记
                        continue
                    last = prev_snap.get(gone, {})
                    pnl = float(last.get("upl") or 0)
                    margin = float(last.get("margin") or 0)
                    g_real, fee_real = realized(api, gone, info.get("t"))
                    if g_real is not None:
                        pnl = g_real + (fee_real or 0.0)
                    # 保证金口径在 cross 下经常拿到 0：这时 roi 记 None，
                    # 绝不能让 None 参与乘法（2026-12-07 01:02 实盘就是这样炸的）。
                    roi = round(pnl / margin, 4) if margin > 0 else None
                    # net 模式下 posSide 是 "net"，取不到多/空；用开仓记录里的 side 兜底，
                    # 否则「同向连亏冷却」在单向持仓账户上永远不触发（2026-12-07）。
                    _side = last.get("side")
                    if _side not in ("long", "short"):
                        _side = info.get("side") or _side
                    tr = {"inst": gone, "side": _side,
                          "kind": info.get("kind", "trend") or info.get("strategy"),
                          "entry": info.get("entry") or last.get("avg"),
                          "pnl": round(pnl, 4),
                          "pnl_gross": g_real if g_real is not None else round(pnl, 4),
                          "fee": fee_real if fee_real is not None else None,
                          "roi": roi,
                          "held_min": round((time.time() - float(info.get("t") or time.time())) / 60, 1),
                          "t": int(time.time())}
                    # 把开仓时的证据一起带进成交记录，归因靠它（analysis 插件按这些算 R/跳空）
                    for k in ("hits", "parts", "score", "atr_pct", "oi1h", "maker", "flow",
                              "sl_loss", "sig_price", "regime", "need", "size_mult",
                              "valid", "votes", "lev"):
                        if info.get(k) is not None:
                            tr[k] = info[k]
                    st0.setdefault("trades", []).append(tr)
                    st0["trades"] = st0["trades"][-80:]
                    T.save_state(st0)
                    hb(f"  {gone} 已平仓 估算 {pnl:+.3f}U"
                       f"（{(f'{roi*100:+.0f}%' if roi is not None else '保证金未知')}），"
                       f"冷却 {cfg['reentry_cool_min']:.0f} 分钟")
                    P.attach_state(st0)
                    P.emit("trade_closed", trade=tr)
                except Exception as e:
                    import traceback
                    hb(f"  平仓记账异常 {type(e).__name__}: {e}")
                    hb("    " + traceback.format_exc().strip().splitlines()[-1])
            prev_ids = cur_ids
            prev_snap = {k: dict(v) for k, v in pos.items()}
            eq = api.balance_usdt()
            upnl = 0.0
            detail = []
            for iid, p in pos.items():
                detail.append(f"{iid.split('-')[0]}{'多' if p['pos'] > 0 else '空'}"
                              f"{p.get('lever', 0):g}x")
            hb(f"持仓 {len(pos)}/{cfg['max_pos']}  权益 {eq:,.2f}  "
               f"{' '.join(detail) if detail else '空仓'}")

            # 1) 裸仓巡检
            if time.time() - last_algo >= ALGO_EVERY:
                last_algo = time.time()
                if pos:
                    try:
                        T.ensure_tpsl(api, pos, U.swap_meta(api), send=enabled)
                    except Exception as e:
                        hb(f"裸仓巡检异常 {type(e).__name__}: {e}")

            # 2) 信号巡检：保本止损 + 反转出场
            if time.time() - last_signal >= SIGNAL_EVERY:
                last_signal = time.time()
                if pos:
                    try:
                        st = T.load_state()
                        # 只扫持仓的币（5 个而不是 506 个）。
                        # 老代码扫全池：每币 4H 220 根 + 15m 200 根、不走 fast 缓存，
                        # 实测一次 3.8~4.2 分钟，把 30 秒主循环整个堵死 ——
                        # 于是 status 不推、裸仓不巡检、开仓扫描被拖到信号过期（max_gap 8 分钟）。
                        # sync_exits 只用得到持仓币的 price/atr/strend，扫 506 个纯属浪费。
                        ids_held = list(pos.keys())
                        rows = T.scan(api, cfg, ids_held, held_ids=ids_held)
                        # 出场统一交给 run_once（它带最短持有时间 + 冷却），
                        # 这里只做保本止损，避免两套出场逻辑打架
                        T.sync_exits(api, rows, pos, send=enabled)
                    except Exception as e:
                        import traceback
                        hb(f"信号巡检异常 {type(e).__name__}: {e}")
                        hb("    " + traceback.format_exc().strip().splitlines()[-1])

            # 3) 每 5 分钟把状态推出去
            if time.time() - last_status >= STATUS_EVERY:
                last_status = time.time()
                stx = T.load_state()
                trades = []
                for tr in sorted(stx.get("trades", []), key=lambda x: x.get("t", 0)):
                    if trades and trades[-1].get("inst") == tr.get("inst") \
                            and tr.get("t", 0) - trades[-1].get("t", 0) < 900:
                        trades[-1] = tr        # 同一笔重复记录，只留最后一条
                    else:
                        trades.append(tr)
                trades = trades[-12:]
                wins = [t for t in trades if (t.get("pnl") or 0) > 0]
                extra = status_extra(api, stx, eq, pos)
                if time.time() - last_fee >= FEE_EVERY:
                    last_fee = time.time()
                    try:
                        extra["fees"] = fee_block(api)
                        stx["fees_last"] = extra["fees"]
                        T.save_state(stx)
                    except Exception as e:
                        hb(f"  手续费统计失败 {type(e).__name__}")
                if "fees" not in extra and stx.get("fees_last"):
                    extra["fees"] = stx["fees_last"]
                payload = {
                    "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "equity": round(eq, 4),
                    "positions": [{"inst": iid, "side": p.get("side"),
                                   "lev": p.get("lever"), "sz": abs(p["pos"]),
                                   "avg": p.get("avg_px"), "mark": p.get("mark"),
                                   "liq": p.get("liq"), "upl": p.get("upl")}
                                  for iid, p in pos.items()],
                    "max_pos": cfg["max_pos"],
                    "rounds": rounds,
                    "uptime_min": round((time.time() - t_start) / 60, 1),
                    "recent_trades": trades,
                    "stats": {"n": len(trades), "wins": len(wins),
                              "win_rate": round(len(wins) / len(trades), 3) if trades else None,
                              "sum_pnl": round(sum(t.get("pnl") or 0 for t in trades), 4)},
                    "last_scan": stx.get("last_scan"),
                    # 开仓闸门：为什么「名额还有、信号也有」却没开单
                    "entry": stx.get("entry"),
                    "scan_top": stx.get("scan_top"),
                    "flow": stx.get("flow"),
                    "attr": attribution(stx.get("trades") or []),
                    "daily": (daily_ledger(stx, eq) or {}),
                    "shadow": shadow_payload(stx),
                    "strategy": strategy_block(stx, cfg),
                    "maker_skip": stx.get("maker_skip"),
                    **extra,
                }
                # 插件往 status.json 里加：radar(漏斗/近失) alerts health think analysis
                P.attach_state(stx)
                P.emit("status", payload=payload, state=stx, api=api, pos=pos,
                       equity=eq, max_dd=cfg["max_dd"], cfg=cfg,
                       need=((stx.get("radar") or {}).get("need")),
                       max_daily_loss=cfg["max_daily_loss"], rounds=rounds)
                T.save_state(stx)
                push_status(payload)

            # 4) 每 5 分钟扫信号并开仓（实时跟随，不等整点）
            if time.time() - last_entry >= ENTRY_EVERY:
                last_entry = time.time()
                try:
                    T.run_once(api, cfg, send=enabled)
                except Exception as e:
                    hb(f"信号扫描异常 {type(e).__name__}: {e}")

            rounds += 1
            P.emit("tick", pos=pos, equity=eq, rounds=rounds, ok=True)
        except OkxError as e:
            P.emit("tick", ok=False)
            hb(f"OKX 报错 {e}（继续跑）")
        except Exception as e:
            P.emit("tick", ok=False)
            import traceback
            tb = traceback.format_exc().strip().splitlines()
            hb(f"异常 {type(e).__name__}: {e}")
            # 只打最后一行定位不到问题（2026-12-07 01:02 那个 None*int 就是这样白丢两轮）；
            # 打「文件:行号」那一行，一眼能看出是哪段代码。
            hb("    " + (tb[-2] if len(tb) >= 2 else tb[-1]))
            hb("    " + tb[-1])

        # 睡到下一个 30 秒刻度，避免漂移
        cycles = int(time.time() // POLL) + 1
        time.sleep(max(5, cycles * POLL - time.time()))

    el = (time.time() - t_start) / 60
    P.emit("exit", reason=f"max_minutes={args.max_minutes}")
    hb(f"监控到点退出：跑了 {el:.0f} 分钟，{rounds} 轮")
    if el >= 60:                       # 正常跑完才接力，防出错时疯狂重启
        open("chain_ok", "w").write(f"{el:.0f}\n")


if __name__ == "__main__":
    main()
