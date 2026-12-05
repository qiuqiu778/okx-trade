"""回测引擎：逐 bar 撮合 + 手续费/滑点/资金费率 + 绩效统计。

设计要点（都是为了别把回测做得太漂亮）：
  * 手续费区分 maker / taker，网格用 maker(限价)，信号策略用 taker(市价)
  * 市价单带滑点，限价单按档位原价成交
  * 永续合约逐 8 小时结算资金费率，做多吃负、做空吃正
  * 权益曲线按 bar 收盘 mark-to-market，浮亏浮盈全部计入回撤
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

BARS_PER_YEAR = 24 * 365


@dataclass
class Broker:
    cash: float
    taker_fee: float = 0.0005   # OKX 永续 taker 约 0.05%
    maker_fee: float = 0.0002   # maker 约 0.02%
    slippage: float = 0.0002    # 市价单滑点 0.02%
    pos: float = 0.0            # 持仓（币本位数量，负数为空）
    price: float = 0.0
    fee_paid: float = 0.0
    funding_paid: float = 0.0
    fills: list = field(default_factory=list)   # (time, qty, price, fee)
    realized: list = field(default_factory=list)  # 每笔平仓已实现盈亏

    def equity(self) -> float:
        return self.cash + self.pos * self.price

    def notional(self) -> float:
        return abs(self.pos) * self.price

    def trade(self, qty: float, price: float, t, maker=False, note=""):
        if qty == 0:
            return
        slip = 0.0 if maker else self.slippage
        px = price * (1 + slip) if qty > 0 else price * (1 - slip)
        fee = abs(qty) * px * (self.maker_fee if maker else self.taker_fee)
        self.cash -= qty * px + fee
        self.pos += qty
        self.fee_paid += fee
        self.fills.append((t, qty, px, fee, note))

    def apply_funding(self, rate: float):
        if self.pos == 0 or rate == 0:
            return
        # 费率>0：多头付给空头
        pay = self.pos * self.price * rate
        self.cash -= pay
        self.funding_paid += pay


@dataclass
class Result:
    name: str
    equity: pd.Series
    fills: int
    fee: float
    funding: float
    turnover: float
    realized: np.ndarray
    stats: dict

    def __repr__(self):
        s = self.stats
        return (f"<{self.name} ret={s['total_return']:+.1%} "
                f"cagr={s['cagr']:+.1%} mdd={s['max_dd']:.1%} "
                f"sharpe={s['sharpe']:.2f}>")


def metrics(eq: pd.Series) -> dict:
    ret = eq / eq.iloc[0] - 1
    n = len(eq)
    # 按实际 bar 间隔算年化，4h/1d 数据也能用
    dt = pd.Series(eq.index).diff().dt.total_seconds().median()
    bpy = 365 * 24 * 3600 / dt if dt and dt > 0 else BARS_PER_YEAR
    years = n / bpy
    total = float(ret.iloc[-1])
    cagr = (1 + total) ** (1 / years) - 1 if years > 0 and total > -1 else -1.0
    roll_max = eq.cummax()
    dd = (eq / roll_max - 1)
    mdd = float(dd.min())
    r = eq.pct_change(fill_method=None).dropna()
    sharpe = float(r.mean() / r.std() * np.sqrt(bpy)) if r.std() > 0 else 0.0
    downside = r[r < 0].std()
    sortino = float(r.mean() / downside * np.sqrt(bpy)) if downside and downside > 0 else 0.0
    calmar = cagr / abs(mdd) if mdd < 0 else 0.0
    return {
        "total_return": total, "cagr": cagr, "max_dd": mdd,
        "sharpe": sharpe, "sortino": sortino, "calmar": calmar,
        "final_equity": float(eq.iloc[-1]), "bars": n,
        "dd_series": dd,
    }


def run(df: pd.DataFrame, strategy, broker: Broker,
        funding: pd.Series | None = None) -> Result:
    o = df["open"].to_numpy(); h = df["high"].to_numpy()
    l = df["low"].to_numpy();  c = df["close"].to_numpy()
    idx = df.index
    # 资金费只在真实结算点收取：做成 {时间戳: 费率} 精确查表，
    # 不能 ffill 到每根 bar——那样一小时扣一次，等于放大 8 倍。
    fmap = dict(funding.items()) if funding is not None and len(funding) else {}

    equity = np.empty(len(df))
    strategy.on_start(df, broker)
    for i in range(len(df)):
        broker.price = c[i]
        if strategy.ready(i):
            strategy.on_bar(i, o[i], h[i], l[i], c[i], idx[i], broker)
        rate = fmap.get(idx[i])
        if rate:
            broker.apply_funding(rate)
        equity[i] = broker.equity()
    strategy.on_end(broker)

    eq = pd.Series(equity, index=idx, name=strategy.name)
    st = metrics(eq)
    turnover = sum(abs(q) * p for _, q, p, _, _ in broker.fills)
    return Result(
        name=strategy.name, equity=eq, fills=len(broker.fills),
        fee=broker.fee_paid, funding=broker.funding_paid,
        turnover=turnover, realized=np.array(broker.realized or []), stats=st,
    )


class BuyHold:
    """基准：开局满仓吃现货，永续则 1x 多单"""
    name = "buy&hold"

    def __init__(self, frac=1.0):
        self.frac = frac
        self._started = False

    def ready(self, i): return True

    def on_start(self, df, broker): pass

    def on_bar(self, i, o, h, l, c, t, broker):
        if not self._started and c > 0:
            qty = broker.cash * self.frac / c
            broker.trade(qty, c, t, maker=False, note="init")
            self._started = True

    def on_end(self, broker): pass
