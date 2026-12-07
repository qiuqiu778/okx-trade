"""信号雷达插件：把「为什么没开单」摊开，并给监控加告警。

背景（NOTES 2026-12-07 01:10 的结论）：信号是黑的，只看得到「候选 0 个」。
真正要回答的是四个问题：
  1. 30 个币各自卡在哪一道闸？（票数 / ADX / 4H 方向 / 时段 / ATR / 过期 / 名额）
  2. 有没有「差 1 票」的机会？它们后来涨了还是跌了？（门槛 6/7 是不是太严）
  3. 策略还活着吗？（数据停更、API 连续报错、裸仓、回撤、手续费吃穿）
  4. 这一轮花了多久、插件有没有炸？

这个插件只读不写交易：所有输出进 state["radar"] / state["alerts"]，
再由 watch.py 推进 status.json，手机端看板直接展示。

为什么要给它独立成插件：归因和告警改起来最频繁，放进 m15_live 里会把
「开仓正确性」和「观测」搅在一起——12-06 那次两套出场逻辑打架就是这么来的。
"""
import time

import universe as U

from .base import Plugin


class Radar(Plugin):
    name = "radar"
    order = 30
    version = "1.0"
    desc = "漏斗 / 近失机会回访 / 健康告警"

    def __init__(self, cfg=None):
        super().__init__(cfg)
        self.rows = []
        self.t_cycle = 0.0
        self.last_push = 0.0
        self.api_err = 0
        self.last_ok_alerts = []

    # ---------- 一轮 ----------
    def on_cycle_start(self, now=None, **kw):
        self.rows = []
        self.t_cycle = now or time.time()
        return {}

    def on_candidate(self, inst="", ev=None, ret24=None, now=None, **kw):
        """记住每个币这一轮的评估结果（包括被挡掉的）。"""
        ev = ev or {}
        # 股票 / ETF 代币：不进候选榜、也不算近失。名单见 universe.STOCK，
        # 开仓那边还有一道硬拦（m15_live.trade），这里只管把面板显示对齐。
        stock = U.classify(inst) == "stock"
        self.rows.append({
            "inst": inst,
            "side": ev.get("side") or 0,
            "score": None if stock else ev.get("score"),
            "valid": None if stock else ev.get("valid"),
            "need": ev.get("need"),
            "blocked": "股票代币" if stock else (ev.get("blocked") or ""),
            "adx": ev.get("adx"),
            "atr_pct": ev.get("atr_pct"),
            "ret24": ret24 if ret24 is not None else ev.get("ret24"),
            "bar_ts": ev.get("bar_ts"),
            "detail": ev.get("detail"),
        })
        return {}

    def on_cycle_end(self, need=6, frames=None, state=None, now=None, **kw):
        """把本轮摊平成漏斗 + 近失 + 回访，写进 state。"""
        state = state if state is not None else (self.bus.state if self.bus else None)
        if state is None:
            return {}
        now = now or time.time()
        c = self.cfg
        rows = self.rows

        funnel = {"scanned": len(rows), "ok": 0, "blocked": {}}
        for r in rows:
            if r["blocked"]:
                k = r["blocked"]
                funnel["blocked"][k] = funnel["blocked"].get(k, 0) + 1
            else:
                funnel["ok"] += 1
        # 漏斗按数量排序，状态里只留前 8 个原因，手机屏放不下
        funnel["blocked"] = dict(sorted(funnel["blocked"].items(),
                                        key=lambda kv: -kv[1])[:8])

        # 候选榜：按票数（同向票数）排，ok 的排前面
        top = sorted(rows, key=lambda r: (-(r["valid"] or 0), -(r["score"] or 0)))[:8]

        # 近失：差 1 票（valid = need-1 或 score = need-1）且没有更早的硬否决
        near = []
        if c.get("near_miss", True):
            for r in rows:
                need = int(r.get("need") or 0)
                valid = r.get("valid")
                sc = abs(r.get("score") or 0)
                # 近失 = 「有效票数只差 1 票」。用 valid 比用 score 更准：
                # 指标引擎的 score 是加权分（-10~10），m15 是票数（-7~7），
                # 只有 valid/need 两个口径是一致的。
                if (need and valid is not None and 0 < need - int(valid) <= 1
                        and r["blocked"] in ("票数不足", "有效票不足", "分数不足")):
                    near.append({
                        "inst": r["inst"], "side": _side_name(r["side"], r["score"]),
                        "dir": int(r["side"] or 1),
                        # valid = 有效票数；面板算「差几票」必须用它，
                        # 不能用 score（净票，可能被反向票抵掉）。2026-12-07 面板就因此显示过错数。
                        "valid": int(r.get("valid") or 0),
                        "score": round(sc, 1), "need": need,
                        "blocked": r["blocked"],
                        "missing": [k for k, v in (r.get("detail") or {}).items() if v == 0],
                        "bar_ts": r.get("bar_ts"),
                    })
            near = near[:12]

        radar = {
            "t": int(now),
            "bar": _bar_label(now),
            "need": need,
            "funnel": funnel,
            # side 统一输出 "long"/"short"：手机端面板只认这个（内部计算仍用 ±1）
            "top": [{"inst": r["inst"], "side": _side_name(r["side"], r["score"]),
                     "score": _r4(r["score"]), "valid": r["valid"],
                     "need": r["need"], "blocked": r["blocked"],
                     "adx": _r4(r["adx"]), "atr_pct": _r4(r["atr_pct"]),
                     "ret24": _r4(r["ret24"]), "near": (r["blocked"] in ("", "票数不足")
                                                        and r["valid"] is not None
                                                        and r["need"] is not None
                                                        and (r["need"] or 0) - (r["valid"] or 0) <= 1)}
                    for r in top],
            "near_miss": near,
        }

        # 近失回访：这些「差 1 票」后来到底走没走？用 15m 收盘价算持有 16/96 根的收益。
        try:
            follow = self._followup(near, frames or {}, state)
            if follow:
                radar["followups"] = follow
        except Exception as e:
            self.count("followup_err")
            self.log(f"  雷达回访失败 {type(e).__name__}: {e}")

        state["radar"] = radar
        self.stats["cycles"] = self.stats.get("cycles", 0) + 1
        return {"radar": radar}

    def _followup(self, near, frames, state):
        """对近失记录算「信号 bar 之后 4h / 24h」的价格变化。

        这是判断门槛严不严的唯一实证：如果 5/7 的币后来平均涨得比 6/7 还好，
        说明 `need` 可以下调；如果更差，保持 6/7。
        """
        bars = list(self.cfg.get("followup_bars") or [16, 96])
        hist = list(state.get("radar_follow") or [])
        known = {(h["inst"], h["bar_ts"]) for h in hist}
        for r in near:
            iid, ts = r["inst"], r.get("bar_ts")
            if not ts or (iid, ts) in known:
                continue
            row = {"inst": iid, "side": r["side"], "dir": int(r.get("dir") or 1),
                   "score": r["score"], "bar_ts": ts, "t": int(time.time())}
            df = (frames.get(iid) or {}).get("15m")
            if df is not None and hasattr(df, "index"):
                try:
                    pos = df.index.get_indexer([_utc(ts)], method="nearest")[0]
                    if pos >= 0:
                        base = float(df["close"].iloc[pos])
                        for b in bars:
                            j = pos + int(b)
                            if j < len(df) and base > 0:
                                row[f"ret{b}"] = round(
                                    (float(df["close"].iloc[j]) / base - 1)
                                    * int(r.get("dir") or 1), 4)
                except Exception:
                    pass
            hist.append(row)
        # 未到期的行后面几轮再补：用当前 frames 把 ret 填上
        for row in hist:
            df = (frames.get(row["inst"]) or {}).get("15m")
            if df is None or not hasattr(df, "index"):
                continue
            try:
                pos = df.index.get_indexer([_utc(row["bar_ts"])], method="nearest")[0]
                if pos < 0:
                    continue
                base = float(df["close"].iloc[pos])
                for b in bars:
                    key = f"ret{b}"
                    j = pos + int(b)
                    if key not in row and j < len(df) and base > 0:
                        row[key] = round((float(df["close"].iloc[j]) / base - 1)
                                         * int(row.get("dir") or 1), 4)
            except Exception:
                continue
        hist = hist[-int(self.cfg.get("keep", 40)):]
        state["radar_follow"] = hist
        done = [h for h in hist if any(k.startswith("ret") for k in h)]
        return done[-8:]

    # ---------- 告警 ----------
    def on_tick(self, ok=True, **kw):
        if ok:
            self.api_err = 0
        else:
            self.api_err += 1
        return {}

    def on_status(self, payload=None, state=None, pos=None, equity=0.0,
                  max_dd=0.30, max_daily_loss=0.10, rounds=0, **kw):
        state = state if state is not None else (self.bus.state if self.bus else None)
        if payload is None:
            return {}
        now = time.time()
        alerts = []

        # 1) 数据停更。两种「年龄」必须分开看：
        #    data_age = 最新一根**已收线**的 15m bar 到现在（数据本身有多旧，0~15 分钟）
        #    scan_age = 上一轮**扫描**到现在（主循环是否在跑、有没有卡住）
        # 老代码把 scan_age 当 data_age 用。开仓改成跟收线对齐后，scan_age 会周期性
        # 跳到 ~15 分钟（正常等下一根 bar），面板就会误报「数据 15 分钟没更新」。
        radar = (state or {}).get("radar") or {}
        data_age = (now % 900) / 60.0       # 0~15 分钟，收线后立刻归零
        ts = radar.get("t")
        scan_age = (now - float(ts)) / 60.0 if ts else None
        stale = float(self.cfg.get("stale_min", 20))
        if scan_age is not None and scan_age > stale:
            alerts.append({"level": "bad", "code": "STALE_DATA",
                           "msg": f"15m 扫描已经 {scan_age:.0f} 分钟没跑（阈值 {stale:.0f}）",
                           "t": int(now)})

        # 2) 裸仓：有仓位但没有止盈或止损
        naked = payload.get("naked") or []
        if naked:
            alerts.append({"level": "bad", "code": "NAKED_POS",
                           "msg": "裸仓（缺止盈/止损）：" + ", ".join(naked[:5]),
                           "t": int(now)})

        # 3) 风控：回撤 / 当日亏损
        risk = payload.get("risk") or {}
        dd = risk.get("drawdown")
        if isinstance(dd, (int, float)) and dd >= float(max_dd) * 0.8:
            alerts.append({"level": "bad" if dd >= max_dd else "warn", "code": "DRAWDOWN",
                           "msg": f"回撤 {dd:.1%}（熔断线 {max_dd:.0%}）", "t": int(now)})
        dl = risk.get("day_loss")
        if isinstance(dl, (int, float)) and dl >= float(max_daily_loss) * 0.8:
            alerts.append({"level": "bad" if dl >= max_daily_loss else "warn",
                           "code": "DAY_STOP",
                           "msg": f"当日亏损 {dl:.1%}（停手线 {max_daily_loss:.0%}）",
                           "t": int(now)})

        # 4) 手续费吃穿：24h 手续费 > 权益 2%
        fees = payload.get("fees") or {}
        fee = fees.get("fee")
        if isinstance(fee, (int, float)) and equity > 0:
            share = -fee / equity
            if share >= 0.02:
                alerts.append({"level": "warn", "code": "FEE_BURN",
                               "msg": f"24h 手续费 {-fee:.2f}U = 权益 {share:.1%}", "t": int(now)})

        # 5) 接口连续报错
        if self.api_err >= 3:
            alerts.append({"level": "warn", "code": "API_ERR",
                           "msg": f"接口连续失败 {self.api_err} 轮", "t": int(now)})

        # 6) 今日开仓额度用完（不是错误，但要看得到）
        m_n = int((state or {}).get("m15_n") or 0)
        m_cap = int(((state or {}).get("m15_cap")) or 0)
        if m_cap and m_n >= m_cap:
            alerts.append({"level": "info", "code": "TRADE_LIMIT",
                           "msg": f"今日已开 {m_n}/{m_cap} 笔，额度用完", "t": int(now)})

        # 健康块：手机端顶部的圆点靠它
        bus = self.bus
        health = {
            "data_age_min": round(data_age, 1),
            "scan_age_min": round(scan_age, 1) if scan_age is not None else None,
            "status_age_min": round((now - self.last_push) / 60.0, 1) if self.last_push else None,
            "api_err": self.api_err,
            "rounds": rounds,
            "scan_ms": None,
            "plugins": (bus.summary() if bus else {}),
        }
        fast = bus.get("fast") if bus else None
        if fast is not None and getattr(fast, "last", None):
            health["scan_ms"] = fast.last.get("elapsed_ms")
            health["scan_req"] = fast.last.get("n_req")
            health["scan_hit"] = fast.last.get("hit")
            health["scan_miss"] = fast.last.get("miss")

        payload["radar"] = (state or {}).get("radar")
        payload["alerts"] = alerts
        payload["health"] = health
        self.last_push = now
        self.stats["alerts"] = len(alerts)
        return {"alerts": alerts, "health": health}

    def summary(self):
        s = super().summary()
        b = self.bus
        st = b.state if b else None
        radar = (st or {}).get("radar") or {}
        s["funnel"] = radar.get("funnel")
        return s


def _side_name(side, score=None):
    """内部 ±1 → 手机端认的 long/short。

    被「票数不足」挡住的候选 side 是 0，但 score 的正负说明它想往哪边走
    （-3 分 = 偏空但只凑了 3 票）。面板上显示倾向比显示「—」有用。
    """
    v = int(side or 0)
    if v == 0 and score is not None:
        try:
            v = 1 if float(score) > 0 else (-1 if float(score) < 0 else 0)
        except (TypeError, ValueError):
            v = 0
    return "long" if v > 0 else ("short" if v < 0 else "")


def _r4(x):
    try:
        return round(float(x), 4)
    except (TypeError, ValueError):
        return None


def _utc(ts):
    import pandas as pd
    return pd.Timestamp(int(ts), unit="s", tz="UTC")


def _bar_label(now):
    """当前 15m bar 的标签（UTC），手机上显示「哪根 bar 的数据」。"""
    b = int(now // 900) * 900
    return time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime(b))


PLUGIN = Radar
