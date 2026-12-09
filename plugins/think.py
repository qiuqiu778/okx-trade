"""决策插件：在「信号成立」和「真的下单」之间加一层**有证据的**否决。

为什么需要它：m15 信号本身是「7 个指标 6 个同向」，它只回答「这一刻趋势强不强」，
不回答「今天该不该下注」。历史数据里亏钱的三类原因，信号层完全看不见：

  1. **同向堆仓**：山寨之间相关性 0.8+，6 个多单其实是 1 个 BTC 多单，止损一起来；
  2. **策略衰减**：最近 20 笔都在亏，说明行情结构变了，但信号照样 6/7；
  3. **单币失效**：某个币今天专治这个策略（反复被扫），样本 3 笔就该停一小会儿。

所以这里只做三件可验证的事（每条都能在 state/trades 里找到数字依据，
没有依据就不拦——不猜、不玄学）：

  - `edge_gate`：最近 N 笔真实成交的平均 R。< 0 仓位减半，< -0.2R 暂停开新仓（自动恢复）
  - `corr_gate`：同方向持仓数 ≥ 4 → 不再加同方向（相关性）
  - `coin_gate`：某币最近 3 笔平均 < -0.6R → 该币停 24 小时

外加一个**只会更严**的门槛调整：震荡市（24h 平均涨幅 < 0.6% 且上涨占比 40%-60%）
把「6/7 同向」提到「7/7」——趋势策略在震荡里最容易连续被扫。

所有参数在 CFG["plugins"]["think"] 里，可以单独关掉任何一条。
"""
import time

from anomaly import clean
from .base import Plugin, pos_is_long


def r_of(trade):
    """一笔成交的 R 倍数：亏多少 ÷ 止损金额（risk 1R = 打到止损的亏损）。

    优先用开仓时记下的 sl_loss（真实金额）；老数据没有就按
    roi ÷ 30% 反推（部署参数 sl_margin_frac=0.30，止损打掉 = 保证金 30%）。
    """
    try:
        sl_loss = float(trade.get("sl_loss") or 0)
        pnl = float(trade.get("pnl") or 0)
        if sl_loss > 0:
            return pnl / sl_loss
        roi = trade.get("roi")
        if roi is not None:
            return float(roi) / 0.30
    except (TypeError, ValueError):
        pass
    return None


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


class Think(Plugin):
    name = "think"
    order = 20
    version = "1.0"
    desc = "滚动期望 / 同向相关 / 单币失效 三道闸门 + 震荡市提高门槛"

    # ---------- 门槛调整：震荡市更严 ----------
    def on_need(self, base=6, breadth=None, **kw):
        if not breadth:
            return {}
        c = self.cfg
        avg = float(breadth.get("avg24") or 0.0)
        up = float(breadth.get("up_ratio") or 0.5)
        # 震荡：整体没方向（平均涨跌幅小）而且涨跌家数接近各半
        if abs(avg) < float(c.get("chop_avg24", 0.006)) and 0.40 <= up <= 0.60:
            want = int(c.get("chop_need", 7))
            if want > base:
                self.count("chop_upgrade")
                return {"need": want,
                        "why": f"震荡市（24h 平均 {avg:+.2%} / 上涨 {up:.0%}）→ 提到 {want}/7"}
        return {}

    # ---------- 开单裁决 ----------
    def _is_demo(self):
        """模拟盘（OKX_DEMO=1 / Okx(demo=True)）返回 True。"""
        try:
            return bool(getattr(getattr(self.bus, "api", None), "demo", False))
        except Exception:
            return False

    def on_decide(self, inst="", side=0, score=0, equity=0.0, pos=None,
                  state=None, atr_pct=None, **kw):
        c = self.cfg
        state = state if state is not None else (self.bus.state if self.bus else None)
        pos = pos or {}
        # 模拟盘：用户 2026-12-08 要求「取消冷静期、先多拿样本」。
        # 只关「停机 / 停币」这两道**只会减少成交**的闸门；仓位缩放、同向敞口、
        # 当日亏损/回撤熔断照旧（那些是金额风险，不是数据闸门）。
        # 换真钱（OKX_DEMO=0）时自动恢复，不需要改代码。
        demo = self._is_demo()
        gates_off = demo and bool(c.get("demo_gates_off", True))
        out = {"reasons": [], "demo": demo, "gates_off": gates_off}

        # 1) 单币失效：最近 N 笔都亏 → 停一段时间
        if c.get("coin_gate", True) and not gates_off:
            ban = self._coin_ban(inst, state)
            if ban:
                out["veto"] = (f"{inst.split('-')[0]} 近期 {ban['n']} 笔平均 "
                               f"{ban['mean']:+.2f}R → 停盘中")
                self.count("veto_coin")
                return out

        # 2) 同向相关：6 个多单 ≈ 1 个 BTC 多单
        same = 0
        for iid, p in pos.items():
            s = 1 if pos_is_long(p) else -1
            if s == int(side):
                same += 1
        # 0 或负数 = 不限数量（用户 2026-12-07 要求：开仓多空不可限制，
        # 方向交给 sense 按盘感裁决，这里只留一个可选的硬上限开关）
        cap = int(c.get("max_same_side", 0) or 0)
        if cap > 0 and same >= cap:
            out["veto"] = f"同方向已 {same} 仓（上限 {cap}，相关性太高）"
            self.count("veto_corr")
            return out

        # 3) 策略衰减：最近真实成交的平均 R
        # 异常成交（模拟盘数据异常）不进滚动统计，见 anomaly.py
        trades = clean((state or {}).get("trades"))
        rs = [r_of(t) for t in trades]
        rs = [r for r in rs if r is not None][-int(c.get("edge_min_n", 12)) * 2:]
        n = len(rs)
        if n >= int(c.get("edge_min_n", 12)):
            mean = sum(rs) / n
            out["edge_r"] = round(mean, 4)
            out["edge_n"] = n
            halt_r = float(c.get("edge_halt_r", -0.20))
            warn_r = float(c.get("edge_warn_r", 0.0))
            if mean < halt_r and c.get("edge_gate", True):
                if gates_off:
                    # 模拟盘不停机：只记一笔，日志/状态里能看到「本来会被拦」。
                    out["reasons"].append(
                        f"模拟盘不拦：最近 {n} 笔平均 {mean:+.2f}R < {halt_r:+.2f}R")
                    self.count("demo_skip_edge")
                else:
                    out["veto"] = (f"最近 {n} 笔平均 {mean:+.2f}R < {halt_r:+.2f}R "
                                   f"→ 暂停开新仓")
                    self.count("veto_edge")
                    return out
            if mean < warn_r and c.get("risk_scale", True):
                out["size_mult"] = 0.5
                out["reasons"].append(f"最近 {n} 笔平均 {mean:+.2f}R → 仓位减半")
                self.count("scale_edge")

        return out

    # ---------- 单币停盘表 ----------
    def _coin_ban(self, inst, state):
        """返回该币的停盘信息（在停就返回 dict），不停返回 None。"""
        c = self.cfg
        if state is None:
            return None
        now = time.time()
        think = state.setdefault("think", {})
        bans = think.setdefault("coin_ban", {})
        row = bans.get(inst)
        if isinstance(row, dict):
            if float(row.get("until") or 0) > now:
                return {"n": int(row.get("n") or 0),
                        "mean": float(row.get("mean") or 0.0),
                        "until": float(row["until"])}
            bans.pop(inst, None)          # 到期就清掉，state 不会越滚越大
            return None
        if row is not None:               # 兼容旧格式（只存时间戳）
            bans.pop(inst, None)
        min_n = int(c.get("coin_min_n", 3))
        halt_r = float(c.get("coin_halt_r", -0.60))
        rs = [r_of(t) for t in (state.get("trades") or []) if t.get("inst") == inst]
        rs = [r for r in rs if r is not None][-max(min_n, 1):]
        if len(rs) >= min_n:
            mean = sum(rs) / len(rs)
            if mean < halt_r:
                bans[inst] = {"until": now + float(c.get("coin_halt_h", 24)) * 3600,
                              "n": len(rs), "mean": round(mean, 4)}
                self.count("ban_coin")
                return {"n": len(rs), "mean": mean, "until": bans[inst]["until"]}
        return None

    # ---------- 状态 ----------
    def on_status(self, payload=None, state=None, **kw):
        st = state if state is not None else (self.bus.state if self.bus else None)
        think = ((st or {}).get("think") or {})
        if payload is not None:
            trades = (st or {}).get("trades") or []
            rs = [r_of(t) for t in trades]
            rs = [r for r in rs if r is not None][-24:]
            demo = self._is_demo()
            payload["think"] = {
                "coin_ban": {k: v for k, v in (think.get("coin_ban") or {}).items()},
                "stats": dict(self.stats),
                # 面板要看得到「为什么没开单 / 现在是不是关着闸门」
                "rolling_r": round(sum(rs) / len(rs), 4) if rs else None,
                "rolling_n": len(rs),
                "demo": demo,
                "gates_off": demo and bool(self.cfg.get("demo_gates_off", True)),
                "edge_gate": bool(self.cfg.get("edge_gate", True)),
                "coin_gate": bool(self.cfg.get("coin_gate", True)),
            }
        return {}

    def summary(self):
        s = super().summary()
        b = self.bus
        st = b.state if b else None
        rs = [r_of(t) for t in ((st or {}).get("trades") or [])]
        rs = [r for r in rs if r is not None]
        s["rolling_r"] = round(sum(rs) / len(rs), 4) if rs else None
        s["rolling_n"] = len(rs)
        return s


PLUGIN = Think
