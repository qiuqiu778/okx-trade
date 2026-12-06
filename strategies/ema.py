"""4H EMA48/144 趋势策略（原 ema_live.py / shadow.py 的移植）。

为什么把它做成第二个策略：它是 portfolio_sim 里唯一组合口径样本内外同号的候选，
而且成本不敏感（84% 时间空仓）。但逐笔 t 只有 1.15，所以先做影子——
只记账、绝不下单，和 15m 策略同屏比 N 笔再谈放行。

信号和影子记账用的是 shadow.py 里同一份 ema_cross()，保证「回测/影子/将来实盘」一个口径。
"""
import shadow as SH

from . import register
from .base import Strategy


@register
class EmaStrategy(Strategy):
    name = "ema"
    label = "4H EMA48/144 趋势"

    def __init__(self, cfg=None):
        super().__init__(cfg)
        cfg = cfg or {}
        self.lev = int(cfg.get("ema_lev", 5))
        self.notional_pct = float(cfg.get("ema_notional_pct", 1.0 / 6))
        self.sl_pct = float(cfg.get("ema_sl_pct", 0.08))
        self.tp_pct = float(cfg.get("ema_tp_pct", 0.12))
        self.hold_h = float(cfg.get("ema_hold_h", 24))

    def params(self):
        return {"lev": self.lev, "notional_pct": round(self.notional_pct, 3),
                "sl_pct": self.sl_pct, "tp_pct": self.tp_pct,
                "hold_h": self.hold_h, "fast": SH.FAST, "slow": SH.SLOW}

    def hold_sec(self):
        return self.hold_h * 3600.0

    # ---------- 决策点 ----------
    def scan(self, ctx):
        seen = (ctx["st"].get(self.seen_key()) or {})
        out = []
        for iid in ctx["ids"]:
            if iid in ctx["pos"]:
                continue
            row = ctx["frames"].get(iid) or {}
            df4 = row.get("4H")
            if not hasattr(df4, "columns") or len(df4) < SH.SLOW + 3:
                continue
            cross = SH.ema_cross(df4)
            if not cross:
                continue
            bar_ts = int(df4.index[-1].timestamp())
            if seen.get(iid) == bar_ts:
                continue                        # 这根 4H 已经处理过
            out.append({"inst": iid, "bar_ts": bar_ts, "side": int(cross),
                        "price": float(df4["close"].iloc[-1]), "df": df4})
        return out

    def plan(self, cand, ctx):
        import trader as T
        meta = ctx["meta"][cand["inst"]]
        price, equity = float(cand["price"]), float(ctx["equity"])
        if price <= 0 or equity <= 0:
            return None, "价格/权益异常"
        target = equity * self.notional_pct
        ctval, lotsz, minsz = meta["ctVal"], meta["lotSz"], meta["minSz"]
        need = minsz * ctval * price
        if need > target * 1.05:
            return None, f"最小下单 {need:.2f}U > 目标 {target:.2f}U"
        q = T.rnd_down(target / (price * ctval), lotsz)
        notional = q * ctval * price
        if q <= 0 or notional <= 0:
            return None, "张数为 0"
        return {"sig": int(cand["side"]), "sz": q, "lev": self.lev,
                "notional": notional, "margin": notional / self.lev,
                "sl_pct": self.sl_pct, "tp_pct": self.tp_pct,
                "sl_dist": price * self.sl_pct, "tp_dist": price * self.tp_pct,
                "sl_roi": self.sl_pct * self.lev, "tp_roi": self.tp_pct * self.lev,
                "sl_loss": notional * self.sl_pct, "kind": "ema", "price": price}, ""

    def scale(self, mult):
        import copy
        obj = copy.copy(self)
        obj.notional_pct = self.notional_pct * float(mult)
        return obj

    def describe(self, cand):
        return f"4H {'金叉' if int(cand['side']) > 0 else '死叉'}"

    def entry_fields(self, cand, ctx, verdict):
        return {"bar_ts": cand.get("bar_ts"), "atr_pct": None}

    def exit_reason(self, info, ctx):
        t0 = float(info.get("t") or 0)
        if not t0:
            return None
        if ctx["now"] - t0 >= self.hold_sec():
            return "时间止盈止损"
        return None
