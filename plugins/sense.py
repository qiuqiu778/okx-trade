"""盘感插件 —— 大盘往哪走 + 现在仓位多重：两个 0-100 指数，并让开单方向跟盘感配合。

背景（用户 2026-12-07 08:38 要求）：
  「开仓多空不可限制；多空方向要和盘感配合；盘感面板要显示当前仓位指数，显示要包含指标。」

原来的方向控制只有 think 的「同向最多 4 仓」：它只数数量，不看大盘方向——
普跌里照样能堆 4 个多单，而普涨里做空恰恰是被反弹打爆的主因。现在拆开：
  1. 同向数量上限去掉（`think.max_same_side = 0` 表示不限）
  2. 方向改由本插件按「盘感」裁决：
     强多头（24h 平均 ≥ +1.2% 且上涨占比 ≥ 60%）→ 不做空
     强空头（24h 平均 ≤ -1.2% 且上涨占比 ≤ 40%）→ 不做多
     轻度逆盘感（方向与 24h 平均相反且 |平均| ≥ 0.4%）→ 仓位 ×0.5，不否决
     其余 → 1.0
  3. `status.pulse` 推送两个指数和它们的组成指标，手机「盘感面板」直接显示

两个指数的口径（都能用已有数据算出来，不额外加请求）：
  sense     盘感指数 0-100 = 50 + 50 × ½(tanh(avg24/1.5%) + (2×上涨占比-1))
            50 = 中性，>60 偏多，<40 偏空
  pos_index 仓位指数 0-100 = 100 × (½×名义敞口/敞口上限 + ½×已用名额/名额上限)
            敞口上限 = 权益 × gross_mult（默认 18，和 CFG.max_gross_hi 一致）

为什么指数要拆成两项看：敞口高但名额没用完 = 单笔重仓；名额满但敞口低 = 多笔小仓，
两者风险完全不同，只报一个数会看不出区别。
"""
import math
import time

import universe as U

from .base import Plugin, pos_is_long


def _tanh(x):
    try:
        return math.tanh(float(x))
    except (TypeError, ValueError):
        return 0.0


def sense_score(avg24=0.0, up_ratio=0.5, scale=0.015):
    """0-100 盘感指数：50 中性。两个分量各占一半，避免单指标极端值主导。"""
    drift = _tanh(float(avg24 or 0.0) / float(scale or 0.015))
    breadth = 2.0 * float(up_ratio or 0.5) - 1.0
    return round(50.0 + 50.0 * (0.5 * drift + 0.5 * breadth), 1)


def sense_label(score):
    if score >= 60:
        return "偏多"
    if score <= 40:
        return "偏空"
    return "中性"


def pos_index_of(exposure, equity, gross_mult=18.0, slots=0, max_pos=10,
                 w_exp=0.5, w_slot=0.5):
    """0-100 仓位指数：名义敞口占上限 + 名额占用，各占一半权重。"""
    try:
        cap = max(1e-9, float(equity or 0.0) * float(gross_mult or 18.0))
        exp_use = float(exposure or 0.0) / cap
    except (TypeError, ValueError, ZeroDivisionError):
        exp_use = 0.0
    try:
        slot_use = float(slots or 0) / max(1.0, float(max_pos or 1))
    except (TypeError, ValueError, ZeroDivisionError):
        slot_use = 0.0
    exp_use = min(1.0, max(0.0, exp_use))
    slot_use = min(1.0, max(0.0, slot_use))
    return round(100.0 * (float(w_exp) * exp_use + float(w_slot) * slot_use), 1)


class Sense(Plugin):
    name = "sense"
    order = 25
    version = "1.0"
    desc = "盘感指数 / 仓位指数（0-100）+ 多空方向跟大盘配合"

    def __init__(self, cfg=None):
        super().__init__(cfg)
        self.last = {}
        self.t_last = 0.0

    # ---------- 开单裁决：方向跟盘感 ----------
    def on_decide(self, side=0, breadth=None, **kw):
        c = self.cfg
        if not breadth or not side:
            return {}
        try:
            avg = float(breadth.get("avg24") or 0.0)
            up = float(breadth.get("up_ratio") or 0.5)
        except (TypeError, ValueError):
            return {}
        side = int(side)
        bull_avg = float(c.get("bull_avg24", 0.012))
        bull_up = float(c.get("bull_up", 0.60))
        bear_avg = float(c.get("bear_avg24", -0.012))
        bear_up = float(c.get("bear_up", 0.40))
        mild_avg = float(c.get("mild_avg24", 0.004))
        out = {"reasons": []}

        if avg >= bull_avg and up >= bull_up and side < 0:
            self.count("veto_bull_short")
            out["veto"] = (f"盘感偏多（24h 平均 {avg:+.2%} / 上涨 {up:.0%}）"
                           f"→ 不做空")
            return out
        if avg <= bear_avg and up <= bear_up and side > 0:
            self.count("veto_bear_long")
            out["veto"] = (f"盘感偏空（24h 平均 {avg:+.2%} / 上涨 {up:.0%}）"
                           f"→ 不做多")
            return out
        # 轻度逆盘感：不否决，只打折
        if (side < 0 and avg >= mild_avg) or (side > 0 and avg <= -mild_avg):
            mult = float(c.get("mild_scale", 0.5))
            if 0 < mult < 1:
                out["size_mult"] = mult
                out["reasons"].append(
                    f"轻度逆盘感（24h 平均 {avg:+.2%}）→ 仓位 ×{mult:g}")
                self.count("scale_mild_counter")
        return out

    # ---------- 状态推送：两个指数 + 组成指标 ----------
    def on_status(self, payload=None, state=None, api=None, pos=None,
                  equity=None, cfg=None, **kw):
        if not isinstance(payload, dict):
            return {}
        c = self.cfg
        pos = pos or {}
        eq = float(equity if equity is not None else (payload.get("equity") or 0.0))
        gross_mult = float((cfg or {}).get("max_gross_hi")
                           or c.get("gross_mult", 18.0))
        max_pos = int((cfg or {}).get("max_pos") or payload.get("max_pos") or 10)

        breadth = self._breadth(state, api)
        exposure, exp_ok = self._exposure(pos, api)

        long_n = sum(1 for p in pos.values() if pos_is_long(p))
        short_n = len(pos) - long_n
        long_gross, short_gross = self._gross_by_side(pos, api)
        slots = len(pos)
        sense = sense_score(breadth.get("avg24"), breadth.get("up_ratio"))
        pidx = pos_index_of(exposure, eq, gross_mult, slots, max_pos)
        cap = round(eq * gross_mult, 4)

        pulse = {
            "sense": sense,
            "sense_label": sense_label(sense),
            "pos_index": pidx,
            "regime": breadth.get("regime") or "中性",
            "avg24": round(float(breadth.get("avg24") or 0.0), 5),
            "up_ratio": round(float(breadth.get("up_ratio") or 0.0), 4),
            "n": int(breadth.get("n") or 0),
            "exposure": round(exposure, 4) if exp_ok else None,
            "exposure_pct": (round(exposure / eq, 4) if exp_ok and eq > 0 else None),
            "gross_cap": gross_mult,
            "gross_cap_u": cap,
            "slots": slots,
            "max_pos": max_pos,
            "longs": long_n,
            "shorts": short_n,
            # 同向名义敞口（护栏口径：同方向 ≤ 权益 × side_cap_mult）
            "long_gross": round(long_gross, 4),
            "short_gross": round(short_gross, 4),
            "side_cap_mult": float(((cfg or {}).get("m15") or {}).get(
                "max_side_gross_mult") or 0.0),
            "need": kw.get("need"),
            "t": int(time.time()),
        }
        payload["pulse"] = pulse
        self.last = pulse
        self.t_last = time.time()
        self.count("push")
        return {"pulse": pulse}

    # ---------- 内部 ----------
    def _breadth(self, state, api):
        """优先复用 fast 插件缓存的大盘状态；拿不到就返回空值，不编数字。"""
        try:
            from . import get  # 延迟 import，避免循环依赖
            fast = get("fast")
            ids = set((state or {}).get("pool") or [])
            if fast is not None and api is not None:
                b = fast.breadth(ids=ids or None, api=api)
                if b:
                    return b
        except Exception:
            pass
        return {"avg24": 0.0, "up_ratio": 0.5, "n": 0, "regime": "中性"}

    def _gross_by_side(self, pos, api):
        """多/空各自的名义敞口，和 m15_live 的同向敞口护栏同口径。"""
        try:
            meta = U.swap_meta(api) if api is not None else {}
        except Exception:
            return 0.0, 0.0
        long_g = short_g = 0.0
        for iid, p in pos.items():
            m = meta.get(iid) or {}
            try:
                ntl = abs(float(p.get("pos") or 0)) * float(m.get("ctVal") or 0) \
                    * float(p.get("mark") or 0)
            except (TypeError, ValueError):
                ntl = 0.0
            if pos_is_long(p):
                long_g += ntl
            else:
                short_g += ntl
        return long_g, short_g

    def _exposure(self, pos, api):
        """名义敞口 = Σ |张数| × 每张面值(ctVal) × 标记价。拿不到 ctVal 就返回 (0, False)。"""
        if not pos or api is None:
            return 0.0, False
        try:
            meta = U.swap_meta(api)
        except Exception:
            return 0.0, False
        total = 0.0
        for iid, p in pos.items():
            m = meta.get(iid)
            if not m:
                continue
            try:
                total += abs(float(p.get("pos") or 0)) * float(m["ctVal"]) \
                    * float(p.get("mark") or 0)
            except (KeyError, TypeError, ValueError):
                continue
        return total, True

    def summary(self):
        s = super().summary()
        s["last"] = dict(self.last)
        return s


PLUGIN = Sense
