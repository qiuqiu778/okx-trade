"""横截面动量（XSM）：每天 00:00Z 调仓，多「过去 36 小时最强」1 个、空「最弱」1 个。

为什么换这套：实盘那套「7 因子 ≥6 票」55 笔期望 -0.40R（t=-2.04），旧研究也证明
扣费后负期望。`strat_search.py` 逐个试了 10 个入场信号族（投票/EMA 交叉/回调/突破/
RSI 反转/布林回归/收缩突破/动量爆发/4H 趋势），在 12 币 × 2 年 15m 上扣 9bp 后
**全部 ~0 或负**，且「按日聚类」的 t 大多是负的。`panel_test.py` 换到组合口径，
试了「横截面动量/反转」「时序趋势」两类新策略：

| 配置（12 币，2024-12→2026-12，含 9bp 成本） | 每期收益 | t | 前后两段 |
|---|---|---|---|
| 横截面动量 36h 排名 k=1 持 48h | +80bp | +2.50 | +73 / +88bp |
| **横截面动量 36h 排名 k=1 持 24h** | **+31bp** | **+2.03** | **+25 / +37bp** |
| 横截面动量 24h 排名 k=1 持 24h | +18bp | +1.22 | +27 / +9bp |
| 时序趋势（4H EMA48 只多/多空） | -10 / -5bp | -1.3 / -0.4 | 全负 |
| 12 币等权买入持有（基准） | -15bp/日 | -1.22 | 年化 -52% |

选它的理由：**换了一类**（横截面相对强弱，不是逐币择时），前后两段同号、
成本已扣、t≈2。诚实的限制：只有 12 个币、t 刚过 2、48h 版本回撤 -45%，
所以先配 `strategy=xsm` 在模拟盘跑真实样本，不放真钱。

红线仍然满足：每单必挂 TP+SL（5% 价格止损 / 10% 止盈 = 2R），持满 24h 或被打止损出场。
"""
import time

from . import register
from .base import Strategy

LOOK_H = 36          # 排名用过去 36 小时收益
K = 1                # 多/空各 1 个
HOLD_BARS = 96       # 96 × 15m = 24h
SL_PCT = 0.05        # 价格止损 5%（10x 下 = 50% 保证金）
TP_R = 2.0           # 止盈 = 2R
LEV = 10


def _rnd_down(x, step):
    if step <= 0:
        return float(x)
    return float(int(x / step) * step)


@register
class XSMStrategy(Strategy):
    name = "xsm"
    label = "横截面动量（36h 排名 / 日频调仓）"

    def params(self):
        return {"look_h": LOOK_H, "k": K, "hold_h": HOLD_BARS * 0.25,
                "sl_pct": SL_PCT, "tp_r": TP_R, "lev": LEV,
                "max_pos": int((self.cfg or {}).get("max_pos") or 0)}

    def daily_cap(self):
        return None

    # ---- 扫一轮：只在每天 00:00Z 那根 15m 收线后调仓 ----
    def scan(self, ctx):
        now = int(ctx["now"])
        bar_ts = int(now // 900 * 900 - 900)      # 上一根已收线 15m bar 的起点
        # 首次启用（还没有任何 xsm 处理过的 bar）→ 立刻建一次仓，不用等下一个 00:00Z，
        # 否则切策略后要空等最多 19 小时才拿到第一笔样本；之后恢复「一天调一次」。
        bootstrap = not ((ctx.get("st") or {}).get(self.seen_key()) or {})
        if time.gmtime(bar_ts).tm_hour != 0 and not bootstrap:
            return []
        pos = ctx.get("pos") or {}
        frames = ctx.get("frames") or {}
        rows = []
        for iid in ctx.get("ids") or []:
            if iid in pos:
                continue
            r = frames.get(iid) or {}
            h1 = r.get("1H")
            d15 = r.get("15m")
            if not hasattr(h1, "columns") or len(h1) < LOOK_H + 2:
                continue
            if not hasattr(d15, "columns") or len(d15) < 20:
                continue
            try:
                c1 = h1["close"].values
                base = float(c1[-1 - LOOK_H])
                last = float(c1[-1])
                price = float(d15["close"].values[-1])
            except Exception:
                continue
            if base <= 0 or last <= 0 or price <= 0:
                continue
            rows.append({"inst": iid, "ret": last / base - 1.0, "price": price})
        if len(rows) < 3:
            return []
        rows.sort(key=lambda x: x["ret"])
        out = []
        for r in rows[-K:]:                        # 最强 → 做多
            out.append(self._cand(r, 1, bar_ts))
        for r in rows[:K]:                         # 最弱 → 做空
            out.append(self._cand(r, -1, bar_ts))
        return out

    def _cand(self, r, side, bar_ts):
        ret = float(r["ret"])
        return {"inst": r["inst"], "bar_ts": bar_ts, "price": float(r["price"]),
                "side": side,
                "ev": {"side": side, "score": round(abs(ret) * 100, 3),
                       "valid": 1, "need": 1, "adx": 0.0, "atr_pct": 0.02,
                       "ret_36h": round(ret, 5),
                       "bar_close_utc": time.strftime("%Y-%m-%d %H:%M",
                                                      time.gmtime(bar_ts))}}

    def rank(self, cand):
        ev = cand.get("ev") or {}
        return (float(ev.get("score") or 0),)

    def plan(self, cand, ctx):
        """价格止损 5%，止盈 2R，10x，单笔风险 = 权益 × risk_pct（默认 0.4%）。"""
        ev = cand["ev"]
        meta = (ctx.get("meta") or {})[cand["inst"]]
        equity = float(ctx.get("equity") or 0)
        price = float(cand.get("price") or 0)
        risk_pct = 0.004
        try:
            risk_pct = float((ctx.get("cfg", {}).get("m15") or {}).get("risk_pct")
                             or risk_pct)
        except (TypeError, ValueError):
            pass
        if equity <= 0 or price <= 0:
            return None, "参数异常"
        lev = int(min(max(LEV, 1), int(meta.get("maxLev") or LEV)))
        sl_pct, tp_pct = SL_PCT, SL_PCT * TP_R
        risk = equity * risk_pct
        notional = risk / sl_pct
        sz = _rnd_down(notional / (price * float(meta["ctVal"])), float(meta["lotSz"]))
        if sz < float(meta["minSz"]):
            sz = float(meta["minSz"])
        notional = sz * float(meta["ctVal"]) * price
        return {"sig": int(ev["side"]), "sz": sz, "lev": lev, "notional": notional,
                "margin": notional / lev, "sl_pct": sl_pct, "tp_pct": tp_pct,
                "sl_dist": price * sl_pct, "tp_dist": price * tp_pct,
                "sl_roi": sl_pct * lev, "tp_roi": tp_pct * lev,
                "sl_loss": notional * sl_pct, "kind": "xsm", "price": price}, ""

    def exit_reason(self, info, ctx):
        t0 = float(info.get("t") or 0)
        if not t0:
            return None
        if float(ctx["now"]) - t0 >= HOLD_BARS * 900:
            return "日频调仓（持满 24h）"
        return None

    def describe(self, cand):
        ev = cand.get("ev") or {}
        return (f"36h 收益 {float(ev.get('ret_36h') or 0):+.2%}"
                f"（{'多最强' if int(ev['side']) > 0 else '空最弱'}）")

    def entry_fields(self, cand, ctx, verdict):
        ev = cand.get("ev") or {}
        return {"atr_pct": ev.get("atr_pct"), "bar_ts": ev.get("bar_ts"),
                "hits": 1, "score": ev.get("score"), "valid": 1, "need": 1}
