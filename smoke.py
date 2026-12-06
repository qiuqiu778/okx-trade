"""离线冒烟测试：用本地 Binance 数据假装成 OKX，把 run_once 完整跑一遍。

不联网、不下单，只验证新逻辑（减半杠杆 / 保证金收益率止盈止损 / 顺势+反转分流）
能不能正常走完，不抛异常、数字合理。
"""
import pandas as pd

import trader as T

SYMS = ["BTC", "ETH", "SOL", "DOGE", "XRP", "BNB"]
BAR = {"4H": "4h", "1H": "1h"}


def load(sym, bar):
    df = pd.read_csv(f"data/{sym}USDT_{bar}_2023-01_2026-11.csv.gz",
                     parse_dates=["time"])
    return df.set_index("time")[["open", "high", "low", "close", "volume"]].astype(float)


_4h = {s: load(s, "1h").resample("4h").agg(
    {"open": "first", "high": "max", "low": "min",
     "close": "last", "volume": "sum"}).dropna() for s in SYMS}
_1h = {s: load(s, "1h") for s in SYMS}


class FakeOkx:
    """按 OKX 的接口形状回放本地数据。"""

    def __init__(self, equity=13.74):
        self.equity = equity
        self.sent = []

    # 公开接口
    def public(self, path, params=None):
        if path == "/api/v5/public/instruments":
            out = []
            for s in SYMS:
                out.append({"instId": f"{s}-USDT-SWAP", "ctVal": "0.01"
                            if s == "BTC" else "1", "lotSz": "1", "minSz": "1",
                            "tickSz": "0.0001", "lever": "50", "state": "live"})
            return out
        return []

    def candles(self, inst_id, bar="4H", limit=300):
        s = inst_id.split("-")[0]
        # 本地只有 1h 数据，15m 用 1h 顶替，只验证代码路径不是验证信号质量
        df = _4h[s] if bar == "4H" else _1h[s]
        return df.tail(limit).copy()

    # 私有接口
    def private(self, method, path, params=None, body=None):
        self.sent.append((method, path, body))
        if path == "/api/v5/account/balance":
            return [{"details": [{"ccy": "USDT", "eq": str(self.equity)}]}]
        if path == "/api/v5/account/config":
            return [{"posMode": "long_short_mode", "acctLv": "2"}]
        if path == "/api/v5/account/positions":
            return []
        if path == "/api/v5/trade/orders-algo-pending":
            return []
        return [{}]

    def balance_usdt(self):
        return self.equity

    def set_leverage(self, inst_id, lev, mgn_mode="cross"):
        self.sent.append(("POST", "set-leverage", {"instId": inst_id, "lever": lev}))
        return [{}]


def main():
    T.CFG["lev_mode"] = "max"
    api = FakeOkx()
    print("=" * 60)
    print("1) 空仓扫描（DRY-RUN）")
    print("=" * 60)
    T.run_once(api, T.CFG, send=False, pretend=13.74)
    print()
    print("=" * 60)
    print("2) plan_trade 逐个检查")
    print("=" * 60)
    rows = T.scan(api, T.CFG, [f"{s}-USDT-SWAP" for s in SYMS])
    for r in sorted(rows, key=lambda x: -abs(x["score"])):
        sig, kind, why = T.decide(r, T.CFG)
        t, err = T.plan_trade(r, 13.74, T.CFG)
        head = (f"{r['instId']:16} score {r['score']:+5.2f} rev {r.get('rev',0):+5.2f} "
                f"ADX {r.get('adx',0):4.0f}")
        if sig == 0:
            print(f"{head} → 不做（{why or '无信号'}）")
            continue
        if t is None:
            print(f"{head} → 跳过：{err}")
            continue
        print(f"{head} → {'多' if sig>0 else '空'}[{'反转' if kind=='rev' else '顺势'}] "
              f"{t['lev']}x 止损{t['sl_roi']:.0%} 止盈{t['tp_roi']:.0%} 保证金 "
              f"RR{t['tp_roi']/max(t['sl_roi'],1e-9):.2f}")
    print(f"\n发送到 API 的写操作：{len(api.sent)} 次（DRY-RUN 应该基本是 0）")


if __name__ == "__main__":
    main()
