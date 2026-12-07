"""出场管理插件：保本推进 / 棘轮锁利 / Chandelier ATR 追踪。

**只收紧、不放宽**：插件只返回「我想把止损锁到多少保证金 ROI」，调用方
（`m15_live._trail_stop`）拿它和原有的「按杠杆分档 ROI 阶梯」取较大值，
仍然只抬不降、锁定位不超过止盈的 85%。所以：
  - 插件关掉 / 炸掉 / 返回 None → 行为和现在 100% 一样；
  - 插件打开 → 最坏情况是止损比原来更早收紧，不会出现「止损比原来更松」。

研究依据（2026-12-08 查的公开做法，写进 NOTES 了）：
  * **Chandelier Exit**（Chuck LeBeau）：止损 = 持仓期最高价 − 3×ATR(22)，
    单向棘轮只抬不降（[backtrader 策略汇编](https://backtrader.readthedocs.io/en/latest/strategies-series/en/16-volatility.html)、
    [TradingView 版](https://il.tradingview.com/script/5VTUAJNV-Chandelier-Trend-Quanty/)）。
  * **SuperTrend**：ATR(10)×3，本质是同一族波动率通道。
  * **分批止盈 + 保本**：TP1 平掉一部分后，剩余仓位止损移到成本，再交给追踪止损
    （[Fomoed 机器人止盈止损](https://fomoed.com/zh-CN/blog/crypto-trading-bot-take-profit-stop-loss-strategies/)、
    [MEXC 分批止盈说明](https://www.mexc.io/zh-hans/support/article/mexc-futures-take-profit-and-stop-loss-faq-350096811661177856)）。
  * **棘轮规则**：盈利 0.5R 保本、1R 锁 1/3 浮盈、≥2.5R 回吐 1/3 让利润奔跑
    （[Spiral Trading Theory §8.5](https://zenodo.org/records/23567125)）。

三种模式（`CFG["plugins"]["trail"]["mode"]`）：
  - `tier`（默认）只复刻现有 ROI 阶梯，等于不改变行为；
  - `hybrid` 保本 + 棘轮 + 3×ATR Chandelier 三者取最紧，和阶梯取较大值；
  - `chandelier` 只加 ATR 追踪（最接近 LeBeau 原始规则）。
"""
from .base import Plugin


class Trail(Plugin):
    name = "trail"
    order = 25            # 在 radar(30) 之前，进场位一致
    version = "1.0"
    desc = "出场管理：保本 / 棘轮锁利 / ATR 追踪（只收紧，可关）"

    def __init__(self, cfg=None):
        super().__init__(cfg)
        cfg = cfg or {}
        self.mode = str(cfg.get("mode") or "tier").lower()
        self.breakeven_r = float(cfg.get("breakeven_r") or 0.0)
        self.ratchet_from_r = float(cfg.get("ratchet_from_r") or 0.0)
        self.ratchet_frac = float(cfg.get("ratchet_frac") or 0.0)
        self.atr_mult = float(cfg.get("atr_mult") or 0.0)
        self.cap_tp_frac = float(cfg.get("cap_tp_frac") or 0.85)
        # 分批止盈（2026-12-08 用户选定）：浮盈到 1R 平一半；AI 见顶/反向时提前落袋
        self.partial = dict(cfg.get("partial") or {})
        # AI 出场收紧：AI 判断见顶/反向 → 移动止盈起点提前（只收紧）
        self.ai_exit = dict(cfg.get("ai_exit") or {})

    # ---------- 纯计算（测试和调用方都用它） ----------
    def lock_roi(self, entry=0.0, mark=0.0, peak_px=0.0, sign=1, lev=0.0,
                 sl_pct=0.0, tp_pct=0.0, atr_pct=0.0):
        """返回希望锁定的保证金 ROI；None = 不额外收紧（走原有阶梯）。

        sign=+1 多 / -1 空。roi / peak_roi 都是保证金口径（价格变动% × 杠杆）。
        """
        if self.mode == "tier" or entry <= 0 or mark <= 0 or lev <= 0:
            return None
        roi = (mark - entry) * sign / entry * lev
        r1 = float(sl_pct or 0.0) * lev        # 1R 在保证金口径下是多少
        peak = peak_px if (peak_px and sign * (peak_px - mark) > 0) else mark
        peak_roi = (peak - entry) * sign / entry * lev

        cands = []
        # 1) 保本：浮盈 ≥ breakeven_r 个 R → 止损至少到成本价
        if self.mode in ("hybrid", "breakeven") and self.breakeven_r > 0 and r1 > 0:
            if roi >= self.breakeven_r * r1:
                cands.append(0.0)
        # 2) 棘轮：从 1R 起锁住峰值浮盈的 ratchet_frac（回吐其余部分换趋势）
        if (self.mode in ("hybrid", "ratchet") and self.ratchet_from_r > 0
                and self.ratchet_frac > 0 and r1 > 0
                and peak_roi >= self.ratchet_from_r * r1):
            cands.append(peak_roi * self.ratchet_frac)
        # 3) Chandelier：peak − atr_mult × ATR（空头对称）
        if self.mode in ("hybrid", "chandelier") and self.atr_mult > 0 and atr_pct > 0:
            stop_px = peak * (1 - sign * self.atr_mult * float(atr_pct))
            cands.append((stop_px - entry) * sign / entry * lev)
        if not cands:
            return None
        lock = max(cands)
        # 锁定位最多放到止盈的 cap_tp_frac，否则永远触发不了止盈
        if tp_pct and float(tp_pct) > 0:
            lock = min(lock, self.cap_tp_frac * float(tp_pct) * lev)
        if lock < 0:
            return None
        return round(lock, 4)

    def params(self):
        return {"mode": self.mode, "breakeven_r": self.breakeven_r,
                "ratchet_from_r": self.ratchet_from_r,
                "ratchet_frac": round(self.ratchet_frac, 3),
                "atr_mult": self.atr_mult, "cap_tp_frac": self.cap_tp_frac,
                "partial": self.partial, "ai_exit": self.ai_exit}

    # ---------- AI 出场收紧 ----------
    def ai_adverse(self, ai, sign, conf=None):
        """AI 结论是否对持仓不利：多单遇「看跌 / 见顶」，空单遇「看涨」。

        ai 是 aipa 写进 status.ai 的单币结论：{dir, topping, confidence, p_up, ...}
        """
        if not isinstance(ai, dict) or not ai or ai.get("ok") is False:
            return False
        conf = float(self.ai_exit.get("conf") or 0.6) if conf is None else float(conf)
        d = str(ai.get("dir") or "").lower()
        try:
            c = float(ai.get("confidence") or ai.get("p_up") or 0.0)
        except (TypeError, ValueError):
            c = 0.0
        if sign > 0:
            return (d == "down" or bool(ai.get("topping"))) and c >= conf
        return d == "up" and c >= conf

    def ai_start_cap(self, ai, sign, now=0.0, ai_t=0.0):
        """AI 不利时把移动止盈起点提前到 ai_exit.trail_start_cap；None = 不干预。"""
        if not self.ai_exit.get("enabled"):
            return None
        age = float(self.ai_exit.get("max_age_min") or 0) * 60
        if age > 0 and ai_t > 0 and now - ai_t > age:
            return None                     # AI 结论过期（默认 90 分钟）就不再用它
        if not self.ai_adverse(ai, sign):
            return None
        cap = float(self.ai_exit.get("trail_start_cap") or 0.0)
        return cap if cap > 0 else None

    # ---------- 分批止盈 ----------
    def partial_plan(self, info=None, entry=0.0, mark=0.0, sign=1, lev=0.0,
                     sl_pct=0.0, ai=None):
        """浮盈到 1R（或 AI 见顶/反向）→ 建议先平掉一部分。

        返回 {"frac": 0.5, "lock_roi": 0.0, "why": "浮盈 1.0R"}；None = 不减。
        lock_roi 是减仓后剩余仓位的止损位（保证金 ROI，0 = 保本），只抬不降由调用方保证。
        """
        c = self.partial
        if not c.get("enabled") or not isinstance(info, dict) or info.get("partial"):
            return None
        if entry <= 0 or mark <= 0 or lev <= 0:
            return None
        r1 = float(sl_pct or 0.0) * lev
        if r1 <= 0:
            return None
        roi = (mark - entry) * sign / entry * lev
        frac = float(c.get("frac") or 0.5)
        at_r = float(c.get("at_r") or 0.0)
        if at_r > 0 and roi >= at_r * r1:
            return {"frac": frac, "lock_roi": float(c.get("lock_roi") or 0.0),
                    "why": f"浮盈 {roi / r1:.1f}R"}
        # AI 提前落袋：见顶/反向且已经有一点浮盈（默认 25% 保证金）
        if ai is not None and self.ai_adverse(ai, sign, c.get("ai_conf")):
            if roi >= float(c.get("ai_min_roi") or 0.25):
                return {"frac": float(c.get("ai_frac") or frac),
                        "lock_roi": float(c.get("lock_roi") or 0.0),
                        "why": "AI 见顶/反向"}
        return None

    # ---------- 钩子 ----------
    def on_status(self, payload=None, state=None, **kw):
        """把每个持仓的锁定档位/距止损写进 status.json，手机看板能直接画。"""
        payload = payload if payload is not None else {}
        pos = (state or {}).get("pos") or {}
        rows = []
        for p in (payload.get("positions") or []):
            iid = p.get("inst") or ""
            info = pos.get(iid) or {}
            entry = float(p.get("avg") or 0)
            mark = float(p.get("mark") or 0)
            lev = float(info.get("lev") or p.get("lev") or 0)
            if entry <= 0 or mark <= 0 or lev <= 0:
                continue
            side = str(p.get("side") or "")
            long_ = side == "long" if side in ("long", "short") else float(p.get("pos") or 0) > 0
            sign = 1 if long_ else -1
            atr = float(info.get("atr_pct") or 0) or (float(info.get("sl_pct") or 0) / 3.5)
            roi = (mark - entry) * sign / entry * lev
            rows.append({
                "inst": iid, "side": "long" if long_ else "short", "lev": lev,
                "roi": round(roi, 4),
                "lock": self.lock_roi(entry, mark, float(info.get("peak_px") or 0),
                                      sign, lev, info.get("sl_pct") or 0,
                                      info.get("tp_pct") or 0, atr),
                "be_px": info.get("be_px"),           # 交易所上已挂的止损价
                "trail_roi": info.get("trail_roi"),   # 已锁定的保证金 ROI
            })
        payload["trail"] = {"mode": self.mode, "params": self.params(), "plans": rows}
        return {}


PLUGIN = Trail
