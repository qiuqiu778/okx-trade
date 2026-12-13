"""15m 多指标共振策略（原 m15_live.py 里的信号/计划部分搬过来）。

行为必须和重构前完全一致：同样的 K 线、同样的参数，scan() 选出的候选和
plan() 算出的下单计划要逐项相同（plugins_test 的 test_strategy_parity 守这条）。
重构只换了「谁调谁」，没换公式。
"""
import m15_sig as S

from . import register
from .base import Strategy


def _dirs_of(row):
    """从已经抓好的 K 线算 1H / 4H 方向（0 = 数据不够，不参与）。"""
    d1, d4 = row.get("1H"), row.get("4H")
    h1 = S.dir_from(d1, 20, 50) if hasattr(d1, "columns") and len(d1) >= 60 else 0.0
    h4 = S.dir_from(d4, 12, 48) if hasattr(d4, "columns") and len(d4) >= 60 else 0.0
    return h1, h4


def _d1_of(row):
    """日线大方向（2026-12-12 用户「胜率低是信号/入场问题」复盘后加的闸门）。

    口径：只用**已收线**的日线（okx.candles 本身只返回 confirm=1），EMA20 vs EMA50 方向。
    回测（12 币 2 年、同一出场）：
      * 日线同向：TP2.5R 胜率 27.0% / +0.095R（t 1.82），两段 +0.096/+0.094
      * 日线反向：胜率 24.2% / -0.002R，两段都差 → 反向单不做
    和现有 1H/4H 闸门是同一思路（顺大周期），但周期更大、更能挡熊市里的反弹多单。
    """
    d = row.get("1D")
    # okx.candles 只返回 confirm=1 的已收线 bar，最后一根就是昨天收盘的日线，
    # 正好等于回测里「用前一交易日收盘算日线方向」的口径，不用再 shift。
    if not hasattr(d, "columns") or len(d) < 60:
        return 0.0
    return S.dir_from(d, 20, 50)


@register
class M15Strategy(Strategy):
    name = "m15"
    label = "15m 多指标共振"

    def __init__(self, cfg=None):
        super().__init__(cfg)
        self.mc = {**S.P, **((cfg or {}).get("m15") or {})}
        self.kind_sig = "ind" if str(self.mc.get("signal_set") or "") == "ind" else "m15"
        # 反转单（signal_set="rev"）：只在已收线 15m bar 上判，盘中不追未收线 bar
        # （回测口径就是「信号 bar 收盘后下一根开盘入场」）。
        self.rev = str(self.mc.get("signal_set") or "") == "rev"
        self._log = None

    # ---------- 元信息 ----------
    def params(self):
        mc = self.mc
        rev = str(mc.get("signal_set") or "") == "rev"
        sync = str(mc.get("signal_set") or "m15") == "sync15"
        need = 1 if rev else (int(mc.get("sync15_need", 5)) if sync else int(mc["need"]))
        mvalid = 1 if rev else (int(mc.get("sync15_min_valid", 5)) if sync else int(mc["min_valid"]))
        return {"daily_gate": not rev, "hours_skip": list(mc.get("hours_skip") or ()),
                "rev_kind": (mc.get("rev") or {}).get("kind") if rev else None,
                "need": need, "min_valid": mvalid,
                "signal_set": str(mc.get("signal_set") or "m15"),
                "htf_mode": str(mc.get("htf_mode") or "either"),
                "sync15_need": mc.get("sync15_need"),
                "profiles": sorted((mc.get("profiles") or {}).keys()),
                "taker_fallback": mc.get("taker_fallback"),
                "partial_at_r": (mc.get("partial") or {}).get("at_r"),
                "vol_min": mc.get("vol_min"), "adx_min": mc.get("adx_min"),
                "sl_mult": mc.get("sl_mult"), "tp_r": mc.get("tp_r"),
                "hold_h": round(float(mc.get("hold_bars") or 96) * 0.25, 1),
                "hours_skip": list(mc.get("hours_skip") or ()),
                "max_trades_day": int(mc.get("max_trades_day") or 0),
                "max_pos": int((self.cfg or {}).get("max_pos") or 0),
                # 币种准入（账户级配置，2026-12-09）——手机面板「参数摘要」直接展示
                "min_quote_vol": (self.cfg or {}).get("min_quote_vol_24h"),
                "min_list_days": (self.cfg or {}).get("min_list_days"),
                "scan_all": bool((self.cfg or {}).get("scan_all")),
                "scan_min": 5,
                "rank": "adx_desc,atr_asc",
                "max_side_gross_mult": mc.get("max_side_gross_mult"),
                "max_same_side": mc.get("max_same_side"),
                "lev_min": mc.get("lev_min"), "lev_max": mc.get("lev_max"),
                "trail_start_roi": [t.get("trail_start_roi") for t in
                                    (mc.get("lev_tiers") or [])],
                "trail_step_roi": mc.get("trail_step_roi"),
                "side_loss_stop": mc.get("side_loss_stop"),
                "side_cool_hours": mc.get("side_cool_hours"),
                "max_open_per_cycle": mc.get("max_open_per_cycle")}

    def daily_cap(self):
        return int(self.mc.get("max_trades_day") or 0) or None

    def _group(self, iid):
        """币种分组：major / alt。profiles 就是按这个键覆盖参数的。"""
        try:
            import universe as U
            return "major" if U.is_major(iid) else "alt"
        except Exception:
            return "alt"

    def _mc_for(self, iid):
        """取该币适用的参数：profiles 里配了该组就用覆盖值，否则原样（行为不变）。

        「不同币配不同策略/参数」的落点（2026-12-09）：不写 12 套策略，先按
        主流/山寨两组做参数覆盖；profiles 默认空，等于没改。
        """
        prof = self.mc.get("profiles") or {}
        if not prof:
            return self.mc
        return {**self.mc, **(prof.get(self._group(iid)) or {})}

    def _evaluate(self, df, h1, h4, iid="", d1=0.0):
        mc = self._mc_for(iid)
        rev = str(mc.get("signal_set") or "") == "rev"
        if self.kind_sig == "ind":
            import plugins.indicators as IND
            F = IND.build(df, htf=h1, htf4=h4)
            ev = IND.evaluate(F, mc.get("ind") or IND.DEFAULT_CFG)
        else:
            f = S.build(df, htf=h1, htf4=h4)
            if str(mc.get("signal_set") or "") == "combo":
                # 2026-12-13 用户「两个全部实盘」：趋势单 + 反转单同时在线上跑。
                # 每根 bar 先判趋势共振（含日线闸门）；趋势不成立再判反转形态，
                # 反转单本来逆大周期，所以不套日线闸门（和 rev_lab 回测口径一致）。
                ev = S.evaluate(f, {**mc, "signal_set": "sync15"})
                if ev.get("ok") and d1 and int(ev.get("side") or 0) * int(d1) < 0:
                    ev["ok"] = False
                    ev["blocked"] = "日线反向"
                if not ev.get("ok"):
                    evr = S.evaluate(f, {**mc, "signal_set": "rev"})
                    if evr.get("ok"):
                        ev = evr
                ev["d1"] = float(d1 or 0.0)
                return ev
            ev = S.evaluate(f, mc)
        # 日线方向闸门（2026-12-12）：大周期反向的信号丢弃，雷达显示「日线反向」。
        ev["d1"] = float(d1 or 0.0)
        # 反转单（signal_set="rev"）本来就是逆大周期做，日线闸门对它关闭。
        if (not rev) and ev.get("ok") and d1 and int(ev.get("side") or 0) * int(d1) < 0:
            ev["ok"] = False
            ev["blocked"] = "日线反向"
        return ev

    # ---------- 决策点 ----------
    def scan(self, ctx):
        frames, ids, pos = ctx["frames"], ctx["ids"], ctx["pos"]
        now = ctx["now"]
        seen = (ctx["st"].get(self.seen_key()) or {})
        meta = ctx.get("meta") or {}
        quiet = bool(ctx.get("quiet"))
        self._log = ctx.get("log")
        out = []
        for iid in ids:
            if iid in pos:
                continue
            row = frames.get(iid) or {}
            df = row.get("15m")
            if not hasattr(df, "columns") or len(df) < 260:
                continue
            if self.rev:
                try:
                    if float(df.index[-1].timestamp()) + 900 > float(now) + 30:
                        df = df.iloc[:-1]      # 最后一根还没收线，丢掉
                except Exception:
                    pass
            try:
                h1, h4 = _dirs_of(row)
                if h1 == 0 or h4 == 0:
                    continue
                ev = self._evaluate(df, h1, h4, iid, d1=_d1_of(row))
            except Exception as e:
                if self._log:
                    self._log(f"    {iid} 计算失败 {type(e).__name__}")
                continue
            # 合约最大杠杆 < 30x（股票/ETF 代币、多数新山寨）→ 违反红线 3，开不了。
            # 在**信号层**就判掉：否则它们会以「ADX 高、ATR 低」排在候选最前面白占名额，
            # 而雷达还会显示成「可开」。判掉后雷达的「卡住」列会写「杠杆」，面板能解释。
            if ev.get("ok"):
                lev_cap = float((meta.get(iid) or {}).get("maxLev") or 0)
                if lev_cap and lev_cap < float(self.mc.get("lev_min") or 0):
                    ev["ok"] = False
                    ev["blocked"] = "杠杆不足"
            if not quiet:
                import plugins as P
                P.emit("candidate", inst=iid, ev=ev, frames=frames,
                       ret24=(ctx.get("breadth") or {}).get("rets", {}).get(iid), now=now)
            if not ev.get("ok"):
                continue
            bar_ts = ev["bar_ts"]
            if seen.get(iid) == bar_ts:
                continue                       # 这根 bar 已经处理过
            lag = now - (bar_ts + 900)         # 信号 bar 收盘到现在过了多久
            out.append({"inst": iid, "bar_ts": bar_ts, "ev": ev, "df": df,
                        "lag_min": lag / 60.0,
                        "expired": lag > float(self.mc["max_gap_min"]) * 60,
                        "price": float(df["close"].iloc[-1])})
        return out

    def rank(self, cand):
        """名额不够时谁先上：ADX 高的优先，同 ADX 取 ATR 小的。

        2026-12-07 用 12 币 2 年数据验证过：ADX 越高期望越好（+0.044R/σ，t=2.49），
        ATR 越高越差（-0.045R/σ，t=-2.69），票数 6 vs 7 没有预测力（+0.041 vs +0.006R）。
        """
        ev = cand["ev"]
        return (float(ev.get("adx") or 0), -float(ev.get("atr_pct") or 0))

    def plan(self, cand, ctx):
        ev = cand["ev"]
        return S.plan(int(ev["side"]), cand["price"], ev["atr_pct"], ctx["equity"],
                      ctx["meta"][cand["inst"]], self._mc_for(cand["inst"]))

    def tune(self, breadth):
        import plugins as P
        base = int(self.mc["need"])
        need, why = P.need(base, breadth)
        if need != base:
            self.mc = {**self.mc, "need": need}
            return f"  决策插件调整门槛：{base}/7 → {need}/7  {'；'.join(why)}"
        return None

    def scale(self, mult):
        import copy
        obj = copy.copy(self)
        obj.mc = {**self.mc, "risk_pct": float(self.mc["risk_pct"]) * float(mult),
                  "margin_pct": float(self.mc.get("margin_pct") or 0.0) * float(mult)}
        return obj

    def describe(self, cand):
        ev = cand["ev"]
        return (f"{int(ev['valid'])} 票同向（门槛 {int(ev['need'])}）"
                f" 得分 {ev['score']:+.1f} {ev.get('bar_close_utc')}Z")

    def annotate(self, cand, log):
        detail = (cand.get("ev") or {}).get("detail") or {}
        if log and detail:
            log("     指标：" + " ".join(f"{k}{v:+d}" for k, v in detail.items()))

    def entry_fields(self, cand, ctx, verdict):
        ev = cand["ev"]
        return {"atr_pct": ev.get("atr_pct"), "bar_ts": ev.get("bar_ts"),
                "hits": int(abs(ev.get("score") or 0)), "score": ev.get("score"),
                "valid": int(ev.get("valid") or 0), "votes": ev.get("detail"),
                "need": int(ev.get("need") or 0),
                # 归因/插件展示用：引擎与分组（profiles 覆盖生效时知道是哪个组）
                "signal_set": ev.get("signal_set") or self.mc.get("signal_set"),
                "group": self._group(cand["inst"])}

    def exit_reason(self, info, ctx):
        t0 = float(info.get("t") or 0)
        if not t0:
            return None
        if ctx["now"] - t0 >= float(self.mc["hold_bars"]) * 900.0:
            return "时间止损"
        return None
