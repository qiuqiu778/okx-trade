"""策略插件基类。

和 plugins/base.py 的分工：
  - plugins 里的 fast / think / radar / analysis 是「辅助」，挂掉也不影响下单；
  - strategies 里的策略是「主体」，决定开什么、怎么开、什么时候走。

三条红线（改之前先读）：
  1. **策略只算不下单**：不调下单接口、不改 state 里的仓位表、不挂止盈止损。
     执行层（m15_live.trade）统一负责风控名额、下单、追单、补挂、平仓。
     这样策略写错最多是「不开单」，不会出现裸仓。
  2. **策略抛异常 = 这一轮不开新仓**，但已有仓位的止盈止损巡检照常跑。
  3. **只读已收线的 K 线**，不许看未来；scan() 在同一批数据上必须可重放。
"""
from plugins.base import Plugin


class Strategy(Plugin):
    """所有策略继承它。name 唯一，CFG["strategy"] 用它选主动略。"""

    kind = "strategy"
    label = ""

    # ---- 元信息 ----
    def params(self):
        """进 status.json 给面板看的参数摘要。"""
        return {}

    def seen_key(self):
        """state 里「这根 bar 处理过没有」的表名。"""
        return f"{self.name}_seen"

    def daily_cap(self):
        """每日最多开几笔；None = 不限（影子策略本来就不下单）。"""
        return None

    # ---- 三个决策点 ----
    def scan(self, ctx):
        """扫一轮，返回候选列表（已按规则过滤，未排序）。

        ctx: ids / frames / meta / pos / equity / breadth / now / st / cfg / quiet
        每个候选至少带：inst、bar_ts、price，以及策略自己的额外字段。
        quiet=True 时（影子策略）不要 emit 雷达事件。
        """
        raise NotImplementedError

    def rank(self, cand):
        """名额不够时的择优顺序，返回可比较的 tuple，越大越优先。"""
        return (0.0,)

    def plan(self, cand, ctx):
        """把候选变成下单计划；返回 (t, "") 或 (None, 原因)。"""
        return None, "策略没有实现 plan()"

    def exit_reason(self, info, ctx):
        """该不该主动平仓：返回原因字符串或 None。info 是 state["pos"][inst]。"""
        return None

    # ---- 可选扩展点（策略不实现就用默认） ----
    def tune(self, breadth):
        """每轮按大盘状态调参（比如震荡市提高门槛）。返回一句日志或 None。"""
        return None

    def scale(self, mult):
        """决策插件要求缩仓时，返回一个把仓位乘 mult 的策略副本。"""
        return self

    def describe(self, cand):
        """日志里「信号」后面那句话，比如「6 票同向（门槛 6）得分 +6.0」。"""
        return ""

    def annotate(self, cand, log):
        """开仓日志的附加行（指标明细之类）。"""
        return None

    def entry_fields(self, cand, ctx, verdict):
        """写进 state["pos"][inst] 的归因字段（票数/ATR/信号价等）。"""
        return {}
