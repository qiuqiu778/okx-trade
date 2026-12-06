"""ema_live 的离线冒烟测试：用假 API 把开仓 / 止盈止损 / 24 小时时间止损完整走一遍。

为什么要有它：实盘每一笔都是真钱，而 4H 交叉一天才一两次，
等真信号来了才发现代码报错，代价太高。这里把 API 换成本地假实现，
把「下 maker 单 → 成交 → 挂 TP/SL → 持满 24 小时平仓」整条链路跑通。

用法：python3 ema_smoke.py
"""
import json
import os
import tempfile
import time

import trader as T

T.STATE_FILE = tempfile.mktemp(suffix=".json")
json.dump({"hwm": 0.0}, open(T.STATE_FILE, "w"))

import ema_live  # noqa: E402  （必须在 STATE_FILE 改完之后导入）

INSTRUMENTS = [
    {"instId": "ARB-USDT-SWAP", "ctVal": "10", "lotSz": "1", "minSz": "1",
     "tickSz": "0.00001", "lever": "50", "state": "live", "maxLev": "50"},
    {"instId": "BTC-USDT-SWAP", "ctVal": "0.01", "lotSz": "0.1", "minSz": "0.1",
     "tickSz": "0.1", "lever": "50", "state": "live", "maxLev": "50"},
]


class FakeOkx:
    """只实现 ema_live 用到的接口，行为尽量贴近 OKX。"""

    def __init__(self, equity=13.0, price=0.115):
        self.equity = equity
        self.price = price
        self.pos = {}          # instId -> 持仓
        self.algos = []        # 挂着的条件单
        self.orders = []
        self.fail_algo = False

    # ---- 公开 ----
    def public(self, path, params=None):
        if path == "/api/v5/public/instruments":
            return INSTRUMENTS
        if path == "/api/v5/market/ticker":
            return [{"bidPx": f"{self.price:.6g}", "askPx": f"{self.price * 1.001:.6g}"}]
        return []

    # ---- 私有 ----
    def private(self, method, path, params=None, body=None):
        params = params or {}
        if path == "/api/v5/account/balance":
            return [{"details": [{"ccy": "USDT", "eq": str(self.equity)}]}]
        if path == "/api/v5/account/config":
            return [{"posMode": "long_short_mode", "acctLv": "2"}]
        if path == "/api/v5/account/positions":
            return list(self.pos.values())
        if path == "/api/v5/trade/orders-algo-pending":
            return list(self.algos)
        if path == "/api/v5/trade/order":
            self.orders.append(dict(body or {}))
            b = body or {}
            sz = float(b.get("sz") or 0)
            if sz > 0:
                iid = b["instId"]
                side = b.get("posSide") or ("long" if b.get("side") == "buy" else "short")
                self.pos[iid] = {
                    "instId": iid, "pos": str(sz if side == "long" else -sz),
                    "posSide": side, "avgPx": f"{self.price:.6g}",
                    "markPx": f"{self.price:.6g}", "lever": "5",
                    "upl": "0", "liqPx": "0", "margin": "0.2",
                }
            return [{"ordId": "1"}]
        if path == "/api/v5/trade/cancel-order":
            return [{"ordId": "1"}]
        if path == "/api/v5/trade/order-algo":
            if self.fail_algo:
                raise RuntimeError("模拟挂止损失败")
            self.algos.append({**dict(body or {}), "sz": (body or {}).get("sz", "0")})
            return [{"algoId": "a1"}]
        if path == "/api/v5/trade/cancel-algos":
            self.algos = []
            return [{}]
        return [{}]

    def set_leverage(self, inst_id, lev, mgn_mode="cross"):
        return [{}]

    def balance_usdt(self):
        return self.equity

    def close_position(self, inst_id, td_mode="cross", pos_side=None):
        self.pos.pop(inst_id, None)
        return [{}]


def row(inst, cross, price=0.115, ctval=10.0, minsz=1.0, score=1.0):
    return {"instId": inst, "price": price, "ema_cross": cross, "bar_ts": 1796580000,
            "score": score,
            "meta": {"ctVal": ctval, "lotSz": 1.0, "minSz": minsz,
                     "tickSz": 0.00001, "maxLev": 50.0}}


def main():
    ok = True

    def check(name, cond, extra=""):
        nonlocal ok
        print(f"  [{'OK ' if cond else 'FAIL'}] {name} {extra}")
        ok = ok and bool(cond)

    cfg = dict(T.CFG)
    cfg["entry_mode"] = "ema_trend"

    print("=" * 66)
    print("1) 金叉 → 应该开多仓，并挂上止盈和止损")
    api = FakeOkx()
    res = ema_live.trade(api, [row("ARB-USDT-SWAP", +1)], cfg, send=True)
    check("开仓 1 笔", res["opened"] == 1, res)
    check("持仓已建立", "ARB-USDT-SWAP" in api.pos)
    check("挂了 2 条条件单(TP+SL)", len(api.algos) == 2, f"实际 {len(api.algos)}")
    st = T.load_state()
    info = (st.get("pos") or {}).get("ARB-USDT-SWAP") or {}
    check("state 记了开仓时间", info.get("t"))
    check("state 记了 ema_seen", (st.get("ema_seen") or {}).get("ARB-USDT-SWAP"))
    check("多单方向正确", api.pos["ARB-USDT-SWAP"]["posSide"] == "long")

    print("\n2) 同一根 4H bar 重复出现 → 不能重复开仓")
    res2 = ema_live.trade(api, [row("ARB-USDT-SWAP", +1)], cfg, send=True)
    check("不重复开", res2["opened"] == 0, res2)

    print("\n3) 死叉 → 应该开空仓")
    api2 = FakeOkx()
    res3 = ema_live.trade(api2, [row("ARB-USDT-SWAP", -1)], cfg, send=True)
    check("开空 1 笔", res3["opened"] == 1, res3)
    check("空单方向正确", api2.pos["ARB-USDT-SWAP"]["posSide"] == "short")

    print("\n4) 持满 24 小时 → 时间止损平仓")
    api4 = FakeOkx()
    api4.pos["ARB-USDT-SWAP"] = {
        "instId": "ARB-USDT-SWAP", "pos": "1", "posSide": "long",
        "avgPx": "0.115", "markPx": "0.115", "lever": "5",
        "upl": "0", "liqPx": "0", "margin": "0.2"}
    st = T.load_state()
    st.setdefault("pos", {})["ARB-USDT-SWAP"] = {"t": int(time.time() - 25 * 3600)}
    T.save_state(st)
    res4 = ema_live.trade(api4, [], cfg, send=True)
    check("平掉 1 笔", res4["closed"] == 1, res4)
    check("持仓已清空", "ARB-USDT-SWAP" not in api4.pos)

    print("\n5) 未到 24 小时 → 不能平")
    api5 = FakeOkx()
    api5.pos["ARB-USDT-SWAP"] = dict(api4.pos.get("ARB-USDT-SWAP") or {
        "instId": "ARB-USDT-SWAP", "pos": "1", "posSide": "long",
        "avgPx": "0.115", "markPx": "0.115", "lever": "5",
        "upl": "0", "liqPx": "0", "margin": "0.2"})
    st = T.load_state()
    st.setdefault("pos", {})["ARB-USDT-SWAP"] = {"t": int(time.time() - 3 * 3600)}
    T.save_state(st)
    res5 = ema_live.trade(api5, [], cfg, send=True)
    check("没有平仓", res5["closed"] == 0, res5)
    check("仓位还在", "ARB-USDT-SWAP" in api5.pos)

    print("\n6) 最小下单额太大（BTC 46U > 2.17U 目标）→ 跳过而不是硬开")
    api6 = FakeOkx()
    res6 = ema_live.trade(api6, [row("BTC-USDT-SWAP", +1, price=46000.0,
                                     ctval=0.01, minsz=0.1)], cfg, send=True)
    check("跳过没开仓", res6["opened"] == 0, res6)
    check("没有真实下单", len(api6.orders) == 0, f"实际 {len(api6.orders)} 次")

    print("\n7) 挂止盈止损失败 → 必须立即平仓保命")
    api7 = FakeOkx()
    api7.fail_algo = True
    try:
        ema_live.trade(api7, [row("ARB-USDT-SWAP", +1)], cfg, send=True)
    except Exception as e:
        print(f"  （下单抛异常 {type(e).__name__}，已记录）")
    check("失败后没有裸仓", "ARB-USDT-SWAP" not in api7.pos,
          f"持仓={list(api7.pos)}")

    print("\n8) DRY-RUN（send=False）→ 一个真实下单都不能发")
    api8 = FakeOkx()
    res8 = ema_live.trade(api8, [row("ARB-USDT-SWAP", +1)], cfg, send=False)
    check("没有下单", len(api8.orders) == 0, f"实际 {len(api8.orders)} 次")

    print("=" * 66)
    print("全部通过" if ok else "有失败项，先修再上实盘")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
