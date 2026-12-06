"""m15_live 的离线冒烟测试：假 API 跑完整链路，不上真钱。

覆盖：开仓 / 止盈挂单 + 止损条件单 / 同一根 bar 不重复开 / 过期信号不追 /
持满 24 小时时间止损 / 未满不平 / 最小下单太大跳过 / 挂保护失败必须平仓 /
缺保护自动补 / 无记录仓位立刻平 / 每日笔数上限 / 残留挂单清理 / DRY-RUN 不下单

用法：python3 m15_smoke.py
"""
import json
import tempfile
import time

import pandas as pd

import trader as T

T.STATE_FILE = tempfile.mktemp(suffix=".json")
json.dump({"hwm": 0.0}, open(T.STATE_FILE, "w"))

import m15_live  # noqa: E402
import m15_sig as S  # noqa: E402
from okx import OkxError  # noqa: E402

INSTRUMENTS = [
    {"instId": "ARB-USDT-SWAP", "ctVal": "10", "lotSz": "1", "minSz": "1",
     "tickSz": "0.00001", "lever": "75", "state": "live"},
    {"instId": "BTC-USDT-SWAP", "ctVal": "0.001", "lotSz": "1", "minSz": "1",
     "tickSz": "0.1", "lever": "75", "state": "live"},
]
PRICE = 0.115


def fake_candles(n, end_ts):
    idx = pd.date_range(end=pd.Timestamp(end_ts, unit="s", tz="UTC"),
                        periods=n, freq="15min")
    px = PRICE * (1 + 0.0001 * pd.RangeIndex(n))
    return pd.DataFrame({"open": px, "high": px * 1.001, "low": px * 0.999,
                         "close": px, "volume": 1000.0}, index=idx)


class FakeOkx:
    def __init__(self, equity=13.0):
        self.equity = equity
        self.pos = {}
        self.algos = []
        self.pending = []          # 普通挂单（止盈）
        self.orders = []
        self.fail_algo = False
        self.now = int(time.time())

    # ---- 公开 ----
    def public(self, path, params=None):
        if path == "/api/v5/public/instruments":
            return INSTRUMENTS
        if path == "/api/v5/market/ticker":
            return [{"bidPx": f"{PRICE:.6g}", "askPx": f"{PRICE * 1.001:.6g}"}]
        return []

    def candles(self, inst_id="", bar="15m", limit=300):
        n = {"15m": 300, "1H": 200, "4H": 120}.get(bar, 300)
        step = {"15m": 900, "1H": 3600, "4H": 14400}.get(bar, 900)
        end = (self.now // step) * step
        idx = pd.date_range(end=pd.Timestamp(end, unit="s", tz="UTC"),
                            periods=n, freq=f"{step}s")
        base = PRICE if "ARB" in inst_id else 46000.0
        px = pd.Series([base * (1 + 0.0002 * i) for i in range(n)], index=idx)
        return pd.DataFrame({"open": px, "high": px * 1.001, "low": px * 0.999,
                             "close": px, "volume": 1000.0})

    # ---- 私有 ----
    def private(self, method, path, params=None, body=None):
        body = body or {}
        if path == "/api/v5/account/balance":
            return [{"details": [{"ccy": "USDT", "eq": str(self.equity)}]}]
        if path == "/api/v5/account/config":
            return [{"posMode": "net_mode", "acctLv": "2"}]
        if path == "/api/v5/account/positions":
            return list(self.pos.values())
        if path == "/api/v5/trade/orders-algo-pending":
            return list(self.algos)
        if path == "/api/v5/trade/orders-pending":
            return list(self.pending)
        if path == "/api/v5/trade/order":
            if body.get("ordType") == "limit" and body.get("reduceOnly") == "true":
                self.pending.append({"instId": body["instId"], "ordId": "o1",
                                     "reduceOnly": "true", "px": body["px"]})
                return [{"ordId": "o1"}]
            # 开仓（post_only 或市价）
            self.orders.append(dict(body))
            sz = float(body.get("sz") or 0)
            if sz > 0:
                iid = body["instId"]
                long_ = body.get("side") == "buy"
                self.pos[iid] = {"instId": iid,
                                 "pos": str(sz if long_ else -sz),
                                 "posSide": "net", "avgPx": f"{PRICE:.6g}",
                                 "markPx": f"{PRICE:.6g}", "lever": "50",
                                 "upl": "0", "liqPx": "0", "margin": "0.2"}
            return [{"ordId": "1"}]
        if path == "/api/v5/trade/cancel-order":
            self.pending = [o for o in self.pending if o.get("ordId") != body.get("ordId")]
            return [{}]
        if path == "/api/v5/trade/order-algo":
            if self.fail_algo:
                raise OkxError("50000", "模拟挂止损失败")
            self.algos.append({"instId": body["instId"], "sz": body.get("sz", "1"),
                               "algoId": f"a{len(self.algos) + 1}", **dict(body)})
            return [{"algoId": f"a{len(self.algos)}"}]
        if path == "/api/v5/trade/cancel-algos":
            ids = {b.get("algoId") for b in (body or [])}
            self.algos = [a for a in self.algos if a.get("algoId") not in ids]
            return [{}]
        return [{}]

    def set_leverage(self, inst_id, lev, mgn_mode="cross"):
        self.last_lev = lev
        return [{}]

    def balance_usdt(self):
        return self.equity

    def close_position(self, inst_id, td_mode="cross", pos_side=None):
        self.pos.pop(inst_id, None)
        return [{}]


def prep_state(**kw):
    import trader as _T
    st = {"hwm": 0.0, "pool_day": time.strftime("%Y-%m-%d", time.gmtime()),
          "pool": ["ARB-USDT-SWAP"],
          "pool_sig": ("all" if _T.CFG.get("scan_all")
                       else f"{_T.CFG['n_major']}+{_T.CFG['n_alt']}"),
          "m15_day": time.strftime("%Y-%m-%d", time.gmtime()), "m15_n": 0}
    st.update(kw)
    T.save_state(st)
    return st


NOW = int(time.time() // 900) * 900 + 60      # 固定「刚收线 1 分钟」的当前时刻


def canned_signal(side=1, score=6.0, lag_min=1.0, bar_ts=None,
                  blocked="", ok=True, need=6):
    """伪造 S.evaluate 的返回值（m15_live 现在按 evaluate 的 ok/blocked 判定）。

    N2 之后信号判定统一走 S.evaluate：它既给出信号，也给出「被哪道闸挡住」，
    雷达插件靠这个做归因。所以冒烟测试伪造的也是 evaluate 的形状。
    """
    # 信号 bar 开始时间；lag_min = 这根 bar 收盘后过了多少分钟
    bar_ts = bar_ts or (NOW - int(lag_min * 60) - 900)
    return {"ok": ok, "blocked": blocked, "side": side, "score": side * score,
            "valid": 6, "need": need, "atr": PRICE * 0.008, "atr_pct": 0.008,
            "bar_ts": bar_ts,
            "bar_close_utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime(bar_ts)),
            "price": PRICE, "adx": 30.0, "vol_r": 1.5,
            "detail": {"EMA12/48": 1, "MACD": 1, "RSI": 1, "ADX方向": 1,
                       "布林位置": 1, "1H方向": 1, "量能": 0}}


def main():
    ok = True

    def check(name, cond, extra=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"  [{'OK ' if cond else 'FAIL'}] {name} {extra}")

    import trader
    cfg = dict(trader.CFG)
    cfg["m15"] = {**S.P, "risk_pct": 0.004}

    orig_eval = S.evaluate
    real_sig = S.last_signal

    print("=" * 70)
    print("0) 指标代码能跑通（真实 m15_sig，不 mock）")
    api0 = FakeOkx()
    f = S.build(api0.candles("ARB-USDT-SWAP", "15m", 300), htf=1.0, htf4=1.0)
    v = S.vote_matrix(f)
    check("vote_matrix 形状 7×N", v.shape[0] == 7 and v.shape[1] == 300, v.shape)
    check("last_signal 能返回 None 或 dict",
          real_sig(f, cfg["m15"]) is None or isinstance(real_sig(f, cfg["m15"]), dict))

    print("\n1) 信号 → 开多仓 + 止损条件单 + 止盈挂单")
    prep_state()
    S.evaluate = lambda f, c: canned_signal(1)
    api = FakeOkx()
    res = m15_live.trade(api, cfg, send=True, now=NOW)
    check("开仓 1 笔", res["opened"] == 1, res)
    check("有持仓", "ARB-USDT-SWAP" in api.pos)
    check("止损条件单 1 条", len(api.algos) == 1 and api.algos[0].get("slTriggerPx"),
          f"algos={api.algos}")
    check("止盈是减仓挂单", len(api.pending) == 1 and api.pending[0]["reduceOnly"] == "true",
          f"pending={api.pending}")
    st = T.load_state()
    info = st["pos"]["ARB-USDT-SWAP"]
    check("state 记了 strategy=m15", info.get("strategy") == "m15", info.get("strategy"))
    check("state 记了 sl_pct/tp_pct", info.get("sl_pct") and info.get("tp_pct"))
    check("杠杆 30~75", 30 <= info["lev"] <= 75, info["lev"])
    check("当日笔数 +1", st.get("m15_n") == 1, st.get("m15_n"))

    print("\n2) 同一根 bar 再出现 → 不重复开")
    res2 = m15_live.trade(api, cfg, send=True, now=NOW)
    check("不重复开", res2["opened"] == 0, res2)

    print("\n3) 信号已过期（收盘 30 分钟）→ 不追")
    prep_state(m15_seen={})
    S.evaluate = lambda f, c: canned_signal(1, lag_min=30)
    api3 = FakeOkx()
    res3 = m15_live.trade(api3, cfg, send=True, now=NOW)
    check("没有开仓", res3["opened"] == 0, res3)

    print("\n4) 持满 24 小时 → 时间止损")
    prep_state(pos={"ARB-USDT-SWAP": {"t": int(time.time() - 25 * 3600),
                                      "strategy": "m15", "sl_pct": 0.008,
                                      "tp_pct": 0.024}})
    S.evaluate = lambda f, c: canned_signal(ok=False, blocked="票数不足")
    api4 = FakeOkx()
    api4.pos["ARB-USDT-SWAP"] = {"instId": "ARB-USDT-SWAP", "pos": "5", "posSide": "net",
                                 "avgPx": f"{PRICE}", "markPx": f"{PRICE}",
                                 "lever": "40", "margin": "0.2"}
    res4 = m15_live.trade(api4, cfg, send=True, now=NOW)
    check("平掉 1 笔", res4["closed"] == 1, res4)
    check("仓位已清", "ARB-USDT-SWAP" not in api4.pos)

    print("\n5) 未到 24 小时 → 不平")
    prep_state(pos={"ARB-USDT-SWAP": {"t": int(time.time() - 3 * 3600),
                                      "strategy": "m15", "sl_pct": 0.008,
                                      "tp_pct": 0.024}})
    api5 = FakeOkx()
    api5.pos["ARB-USDT-SWAP"] = {"instId": "ARB-USDT-SWAP", "pos": "5", "posSide": "net",
                                 "avgPx": f"{PRICE}", "markPx": f"{PRICE}",
                                 "lever": "40", "margin": "0.2"}
    api5.algos = [{"instId": "ARB-USDT-SWAP", "algoId": "a1", "sz": "5",
                   "slTriggerPx": "0.1"}]
    api5.pending = [{"instId": "ARB-USDT-SWAP", "ordId": "o1", "reduceOnly": "true"}]
    res5 = m15_live.trade(api5, cfg, send=True, now=NOW)
    check("没有平仓", res5["closed"] == 0, res5)
    check("仓位还在", "ARB-USDT-SWAP" in api5.pos)

    print("\n6) 最小下单额太大（BTC 46U > 目标 6.5U）→ 跳过，不发单")
    prep_state(pool=["BTC-USDT-SWAP"])
    S.evaluate = lambda f, c: canned_signal(1)
    api6 = FakeOkx()
    res6 = m15_live.trade(api6, cfg, send=True, now=NOW)
    check("跳过", res6["opened"] == 0, res6)
    check("没有下真单", len(api6.orders) == 0, len(api6.orders))

    print("\n7) 挂止损失败 → 不能留裸仓")
    prep_state(pool=["ARB-USDT-SWAP"])
    api7 = FakeOkx()
    api7.fail_algo = True
    try:
        m15_live.trade(api7, cfg, send=True, now=NOW)
    except Exception as e:
        print(f"  （抛异常 {type(e).__name__}，已记录）")
    check("没有裸仓", "ARB-USDT-SWAP" not in api7.pos, f"pos={list(api7.pos)}")

    print("\n8) 缺保护的仓位 → 自动补止损 + 止盈挂单")
    prep_state(pos={"ARB-USDT-SWAP": {"t": int(time.time() - 3600), "strategy": "m15",
                                      "sl_pct": 0.008, "tp_pct": 0.024}})
    api8 = FakeOkx()
    api8.pos["ARB-USDT-SWAP"] = {"instId": "ARB-USDT-SWAP", "pos": "5", "posSide": "net",
                                 "avgPx": f"{PRICE}", "markPx": f"{PRICE}",
                                 "lever": "40", "margin": "0.2"}
    m15_live.trade(api8, cfg, send=True, now=NOW)
    check("补了止损", any(a.get("slTriggerPx") for a in api8.algos), api8.algos)
    check("补了止盈挂单", any(o.get("reduceOnly") == "true" for o in api8.pending),
          api8.pending)

    print("\n9) 有仓位但没有开仓记录 → 立刻平仓")
    prep_state(pos={})
    api9 = FakeOkx()
    api9.pos["ARB-USDT-SWAP"] = {"instId": "ARB-USDT-SWAP", "pos": "5", "posSide": "net",
                                 "avgPx": f"{PRICE}", "markPx": f"{PRICE}",
                                 "lever": "40", "margin": "0.2"}
    m15_live.trade(api9, cfg, send=True, now=NOW)
    check("已平仓", "ARB-USDT-SWAP" not in api9.pos)

    print("\n10) 每日不限：已开 6 笔仍然继续开（总上限只有 max_pos=10）")
    prep_state(m15_n=6)
    S.evaluate = lambda f, c: canned_signal(1)
    api10 = FakeOkx()
    res10 = m15_live.trade(api10, cfg, send=True, now=NOW)
    check("照常开仓", res10["opened"] == 1, res10)
    check("额度标记清成 0（雷达不报额度用完）",
          T.load_state().get("m15_cap") == 0, T.load_state().get("m15_cap"))

    print("\n11) 已平仓币种的残留挂单 → 清理")
    prep_state()
    api11 = FakeOkx()
    api11.pending = [{"instId": "ARB-USDT-SWAP", "ordId": "o9", "reduceOnly": "true"}]
    api11.algos = [{"instId": "ARB-USDT-SWAP", "algoId": "a9", "sz": "5",
                    "slTriggerPx": "0.1"}]
    S.evaluate = lambda f, c: canned_signal(ok=False, blocked="票数不足")
    m15_live.trade(api11, cfg, send=True, now=NOW)
    check("清掉了残留挂单", not api11.pending, api11.pending)
    check("清掉了残留条件单", not api11.algos, api11.algos)

    print("\n12) DRY-RUN（send=False）→ 一个真单都不发")
    prep_state()
    S.evaluate = lambda f, c: canned_signal(1)
    api12 = FakeOkx()
    res12 = m15_live.trade(api12, cfg, send=False, now=NOW)
    check("没有下单", len(api12.orders) == 0, len(api12.orders))
    check("有计划输出", res12["opened"] == 0)

    S.evaluate = orig_eval
    print("=" * 70)
    print("全部通过" if ok else "有失败项，先修再上实盘")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
