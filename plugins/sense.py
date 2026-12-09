"""盘感插件 —— 大盘往哪走 + 现在仓位多重：两个 0-100 指数，并让开单方向跟盘感配合。

背景（用户 2026-12-07 08:38 要求）：
  「开仓多空不可限制；多空方向要和盘感配合；盘感面板要显示当前仓位指数，显示要包含指标。」

原来的方向控制只有 think 的「同向最多 4 仓」：它只数数量，不看大盘方向——
普跌里照样能堆 4 个多单，而普涨里做空恰恰是被反弹打爆的主因。现在拆开：
  1. 同向数量上限去掉（`think.max_same_side = 0` 表示不限）
  2. 方向改由本插件按「盘感」裁决（2026-12-09 加入阶段判断）：
     强多头（24h 平均 ≥ +1.2% 且上涨占比 ≥ 60% 且 **4H 同向**）→ 不做空
     强空头（24h 平均 ≤ -1.2% 且上涨占比 ≤ 40% 且 **4H 同向**）→ 不做多
     轻度逆盘感（方向与 24h 平均相反且 |平均| ≥ 0.4%）→ 仓位 ×0.5，不否决
     阶段=末端（24h 已大涨/大跌但 1H 转弱、高位滞涨或缩量）→ 收回 24h 的方向否决权：
       顺势单不追高（×0.5），逆势单放行（可能是反转起点）
     其余 → 1.0

  **为什么加阶段**：24h 是固定回溯窗口，行情走完还要亮很久。回测 data/ 12 币 2 年
  1H 数据（phase_lab.py）：老口径报「普涨」的时段里 65% 的时间 4H 动能已不在普涨；
  4H 动能结束后老口径还亮中位 6h / P75 14h / 最长 48h；老口径首次点亮时价格已在
  24h 区间 80% 位置。指标本身对未来 6h 收益几乎没预测力（普涨时 +0.04%、上涨占比 47%），
  所以它只当「别逆势重仓」的护栏，不当择时。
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


def sense_score(avg24=0.0, up_ratio=0.5, scale=0.015, avg4=None, up4=None):
    """0-100 盘感指数：50 中性。

    2026-12-09 起主方向改用 4H（占 65%），24h 只做背景（35%）：24h 是固定回溯窗口，
    行情走完后还要亮很久，单用它指数会「慢半拍」。没有 4H 数据时退回老公式，
    保证数据缺失时行为不变。
    """
    drift24 = _tanh(float(avg24 or 0.0) / float(scale or 0.015))
    breadth24 = 2.0 * float(up_ratio or 0.5) - 1.0
    if avg4 is None:
        return round(50.0 + 50.0 * (0.5 * drift24 + 0.5 * breadth24), 1)
    drift = 0.65 * _tanh(float(avg4 or 0.0) / float(scale or 0.015)) + 0.35 * drift24
    breadth = (0.6 * (2.0 * float(up4 if up4 is not None else up_ratio) - 1.0)
               + 0.4 * breadth24)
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
    version = "1.1"
    desc = "盘感指数 / 仓位指数（0-100）+ 阶段感知的多空配合"

    def __init__(self, cfg=None):
        super().__init__(cfg)
        self.last = {}
        self.t_last = 0.0

    # ---------- 开单裁决：方向跟盘感 ----------
    def on_decide(self, side=0, breadth=None, **kw):
        """盘感只做「别逆势重仓」的护栏，不做择时。

        2026-12-09 用户报「普涨显示出来时行情已经结束」：24h 固定窗口的回溯性导致
        标签过期（回测 2 年 12 币：老口径报普涨的时段里 65% 时间 4H 已不在普涨；
        4H 动能结束后老口径还亮中位 6h / P75 14h / 最长 48h）。所以：
          - 硬否决（不做逆势）只在 24h 与 4H **同向**时生效；
          - 阶段=末端时不再否决逆势单，顺势单改为降仓（不追高）；
          - 数据缺失（没有 4H 层）时退回老口径，行为不变。
        """
        c = self.cfg
        if not breadth or not side:
            return {}
        try:
            avg = float(breadth.get("avg24") or 0.0)
            up = float(breadth.get("up_ratio") or 0.5)
        except (TypeError, ValueError):
            return {}
        try:
            avg4 = (float(breadth["avg4"])
                    if breadth.get("avg4") is not None else None)
        except (KeyError, TypeError, ValueError):
            avg4 = None
        side = int(side)
        out = {"reasons": []}
        phase = str(breadth.get("phase") or "未知")
        label = str(breadth.get("phase_label") or phase)

        # 末端：24h 标签开始过期，收回它的方向否决权
        if phase == "末端":
            late_scale = float(c.get("late_trend_scale", 0.5))
            follow = (side > 0 and avg > 0) or (side < 0 and avg < 0)
            if follow:
                if 0 < late_scale < 1:
                    out["size_mult"] = late_scale
                    out["reasons"].append(
                        f"{label}（24h {avg:+.2%}）：顺势单不追高 → 仓位 ×{late_scale:g}")
                    self.count("scale_late_trend")
            else:
                out["reasons"].append(f"{label}：不再按 24h 方向否决逆势单")
                self.count("pass_late_counter")
            return out

        bull_avg = float(c.get("bull_avg24", 0.012))
        bull_up = float(c.get("bull_up", 0.60))
        bear_avg = float(c.get("bear_avg24", -0.012))
        bear_up = float(c.get("bear_up", 0.40))
        mild_avg = float(c.get("mild_avg24", 0.004))
        # 4H 必须同向才算「趋势确认」；拿不到 4H 时按老口径（不因为缺数据就不拦）
        same4_up = avg4 is None or avg4 > 0
        same4_dn = avg4 is None or avg4 < 0

        if avg >= bull_avg and up >= bull_up and side < 0 and same4_up:
            self.count("veto_bull_short")
            out["veto"] = (f"盘感偏多（24h 平均 {avg:+.2%} / 上涨 {up:.0%}"
                           + (f" / 4H {avg4:+.2%}" if avg4 is not None else "")
                           + "）→ 不做空")
            return out
        if avg <= bear_avg and up <= bear_up and side > 0 and same4_dn:
            self.count("veto_bear_long")
            out["veto"] = (f"盘感偏空（24h 平均 {avg:+.2%} / 上涨 {up:.0%}"
                           + (f" / 4H {avg4:+.2%}" if avg4 is not None else "")
                           + "）→ 不做多")
            return out
        # 轻度逆盘感：不否决，只打折（4H 已反向时不打折，那可能是转折）
        same4 = avg4 is None or (avg4 >= 0) == (avg >= 0)
        if same4 and ((side < 0 and avg >= mild_avg) or (side > 0 and avg <= -mild_avg)):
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
        sense = sense_score(breadth.get("avg24"), breadth.get("up_ratio"),
                            avg4=breadth.get("avg4"), up4=breadth.get("up4"))
        pidx = pos_index_of(exposure, eq, gross_mult, slots, max_pos)
        cap = round(eq * gross_mult, 4)
        phase = breadth.get("phase") or "未知"
        phase_label = breadth.get("phase_label") or phase
        base_label = sense_label(sense)
        # 面板标签：方向 + 阶段（「偏多·多头末端」比单说「偏多」诚实，也解释为什么不再拦空单）
        if phase in ("启动", "延续", "中段", "末端"):
            dir_txt = "偏多" if phase_label.startswith("多头") else "偏空"
            pulse_label = f"{dir_txt}·{phase}"
        else:
            pulse_label = base_label

        def _rnd(x, nd=5):
            return None if x is None else round(float(x), nd)

        pulse = {
            "sense": sense,
            "sense_label": pulse_label,
            "pos_index": pidx,
            "regime": breadth.get("regime") or "中性",
            "phase": phase,
            "phase_label": phase_label,
            "avg24": round(float(breadth.get("avg24") or 0.0), 5),
            "up_ratio": round(float(breadth.get("up_ratio") or 0.0), 4),
            "avg4": _rnd(breadth.get("avg4")),
            "up4": _rnd(breadth.get("up4"), 4),
            "avg1": _rnd(breadth.get("avg1")),
            "up1": _rnd(breadth.get("up1"), 4),
            "pos": _rnd(breadth.get("pos"), 4),
            "volr": _rnd(breadth.get("volr"), 3),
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
