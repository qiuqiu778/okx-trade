"""异常成交剔除（2026-12-09）。

场景：模拟盘出现一笔「信号异常」成交（SPK 空单，价格/撮合数据异常，计划 1R≈27U
却亏了 -1348U），直接把回撤打到 30% 熔断。这种亏损不是策略的统计证据，
如果留在 `state.trades` 里，会：

  * 污染 think 插件的滚动期望（edge_gate）和单币失效（coin_gate）；
  * 污染 analysis/attr 的胜率、按币/按票数/按时段的归因；
  * 让「策略到底行不行」的判断失真。

所以给成交记录加一个 `excluded: True` 标记（以及 `exclude_why` 原因），
所有**统计消费者**都先过 `clean()` 把它剔掉；仓位管理、display 列表照旧保留，
事后还能在 `state["anomaly"]` 里查到原始记录。

用法：
    from anomaly import clean, excluded
    trades = clean(state.get("trades"))          # 统计用
    if excluded(t): continue                     # 单笔判断
"""
__all__ = ["excluded", "clean"]


def excluded(trade):
    """这笔成交是否被标记为异常（不参与统计）。"""
    return bool(isinstance(trade, dict) and (trade.get("excluded") or trade.get("anomaly")))


def clean(trades):
    """过滤掉异常成交，返回用于统计的列表（保持原顺序）。"""
    return [t for t in (trades or []) if not excluded(t)]
