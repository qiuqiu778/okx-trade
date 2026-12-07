"""插件基类。

设计原则（很重要，别改坏）：
  1. **插件出错绝不能影响交易**。所有钩子由 Bus 包 try/except，异常只计数不上抛。
  2. 插件只实现自己关心的事件，没实现的事件直接跳过（getattr 拿到 None）。
  3. 钩子返回 dict 会被 Bus 合并；约定字段见 EVENTS。
  4. 插件之间不直接互相调用，只通过 Bus + 共享 state 通信，避免耦合。

可用事件（钩子名 = on_<event>）：
  start       插件加载完成，参数：cfg, api
  cycle_start 一轮扫描开始，参数：now
  need        扫信号前决定「几个指标同向」的门槛，参数：base, tickers, need
  candidate   每个币的评估结果（**包括被过滤掉的**），参数：inst, ev, frames, ret24
  decide      开单前的最后裁决，参数：inst, side, score, meta, equity, pos, need
  opened      开仓成功，参数：inst, side, detail, t
  trade_closed 平仓记录生成，参数：trade
  tick        常驻循环每轮心跳，参数：pos, equity, rounds, api_err
  status      推送 status.json 之前，参数：payload, state, api, pos, equity
  exit        进程退出，参数：reason
"""
import time


def pos_is_long(p):
    """判断一个持仓是不是多头。

    为什么不能只 `float(pos) > 0`：账号是**双向(对冲)模式**时，OKX 的 pos 永远是
    正数（张数），方向在 posSide（long/short）里。2026-12-07 盘感指数就是这么错的：
    6 个仓位里 3 个空单被算成多头（面板会显示「多 6 · 空 0」）。
    """
    p = p or {}
    side = str(p.get("side") or "").lower()
    if side in ("long", "short"):
        return side == "long"
    try:
        return float(p.get("pos") or 0) > 0
    except (TypeError, ValueError):
        return True


class Plugin:
    """所有插件继承它。name 必须唯一，order 越小越先执行（决定合并顺序）。"""

    name = "plugin"
    order = 100
    version = "0.1"
    desc = ""

    def __init__(self, cfg=None):
        self.cfg = cfg or {}
        self.bus = None
        self.t_start = time.time()
        self.stats = {}          # 插件自己的计数器，会进 status.json 的 health.plugins

    # ---- 便捷方法 ----
    def log(self, msg):
        if self.bus is not None and self.bus.log is not None:
            self.bus.log(msg)

    def count(self, key, n=1):
        self.stats[key] = self.stats.get(key, 0) + n

    def summary(self):
        return {"name": self.name, "version": self.version, "desc": self.desc,
                "stats": dict(self.stats)}
