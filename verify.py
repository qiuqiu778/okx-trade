"""交叉验证：换成交价（当根收盘 vs 下根开盘）、换币种，看均线信号是不是真信号。"""
import pandas as pd

import data
from engine import Broker, BuyHold, run
from strategies import EMACross
from sweep import resample

CASH = 10_000.0
OOS_ST = pd.Timestamp("2025-01-01", tz="UTC")


def yearly(eq: pd.Series) -> pd.Series:
    e = eq.resample("YE").last()
    prev = pd.concat([pd.Series([eq.iloc[0]], index=[eq.index[0]]), e])
    return (prev.pct_change().dropna() * 100).round(1)


def main():
    for sym in ["BTCUSDT", "ETHUSDT", "SOLUSDT"]:
        df1 = data.load_klines(sym)
        fund = data.load_funding(sym)
        df = resample(df1, "4h")
        print(f"\n{'='*66}\n{sym}  4h  {df.index[0]:%Y-%m-%d} → {df.index[-1]:%Y-%m-%d}")
        bh = run(df, BuyHold(), Broker(cash=CASH), fund)
        print(f"  基准 buy&hold : {bh.stats['total_return']:+.1%}  mdd {bh.stats['max_dd']:.1%}")

        for label, kw in [
            ("信号当根收盘成交", dict(delay=False)),
            ("信号下根开盘成交", dict(delay=True)),
            ("下根开盘 + 2ATR止损", dict(delay=True, atr_n=14, atr_mult=2.0)),
        ]:
            x = run(df, EMACross(fast=48, slow=144, band=0.0, **kw),
                    Broker(cash=CASH), fund)
            s = x.stats
            print(f"  {label:18s} ret={s['total_return']:+7.1%}  cagr={s['cagr']:+6.1%}  "
                  f"mdd={s['max_dd']:6.1%}  sharpe={s['sharpe']:5.2f}  换手{x.fills}次  "
                  f"费{x.fee:,.0f} 资{x.funding:+,.0f}")

        # 分年
        x = run(df, EMACross(fast=48, slow=144, band=0.0, delay=True), Broker(cash=CASH), fund)
        print("  分年收益:", dict(zip(yearly(x.equity).index.year, yearly(x.equity).values)))
        print("  分年基准:", dict(zip(yearly(bh.equity).index.year, yearly(bh.equity).values)))

        # 样本外单独看
        oos = run(df.loc[OOS_ST:], EMACross(fast=48, slow=144, band=0.0, delay=True),
                  Broker(cash=CASH), fund.loc[OOS_ST:])
        print(f"  样本外 25-26 : {oos.stats['total_return']:+.1%}  mdd {oos.stats['max_dd']:.1%}  "
              f"sharpe {oos.stats['sharpe']:.2f}")


if __name__ == "__main__":
    main()
