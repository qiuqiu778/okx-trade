"""影子账本 v2（100u）与知名币白名单的回归测试。跑：python3 shadow100_test.py"""
import time

import numpy as np
import pandas as pd

import shadow100 as S100
import universe as U


OK = 0
BAD = []


def ok(name, cond, info=""):
    global OK
    if cond:
        OK += 1
        print(f"  ✅ {name}")
    else:
        BAD.append(name)
        print(f"  ❌ {name} {info}")


def _frame(n=40, start=100.0, step=0.5, end=None):
    e = pd.Timestamp(end or time.time(), unit="s", tz="UTC").floor("15min")
    idx = pd.date_range(e - pd.Timedelta(minutes=15 * (n - 1)), periods=n,
                        freq="15min", tz="UTC")
    c = start + np.arange(n) * step
    df = pd.DataFrame({"open": c, "high": c + 0.2, "low": c - 0.2,
                       "close": c, "volume": np.full(n, 1000.0)}, index=idx)
    return df


def test_whitelist():
    print("[1] 知名币白名单")
    ok("BTC 在名单", U.is_well_known("BTC-USDT-SWAP"))
    ok("SPK 不在名单", not U.is_well_known("SPK-USDT-SWAP"))
    ok("股票代币不在名单", not U.is_well_known("SPCX-USDT-SWAP"))
    ok("名单规模合理", 50 <= len(U.WELL_KNOWN) <= 150, len(U.WELL_KNOWN))


def test_shadow_open_close():
    print("[2] 影子 100u：开仓 → 止盈")
    st = {}
    now0 = time.time()
    df = _frame(end=now0)
    frames = {"BTC-USDT-SWAP": {"15m": df}}
    meta = {"BTC-USDT-SWAP": {"ctVal": 0.01, "lotSz": 1.0, "minSz": 1.0, "maxLev": 100}}
    cfg = {"risk_pct": 0.006, "hold_bars": 96, "lev_mode": "max"}
    now = now0 + 1
    cands = [{"inst": "BTC-USDT-SWAP", "price": float(df["close"].iloc[-1]),
              "bar_ts": int(df.index[-1].timestamp()),
              "ev": {"side": 1, "atr_pct": 0.006, "adx": 30.0,
                     "score": 6.0, "bar_ts": int(df.index[-1].timestamp())}}]
    r = S100.step(st, cands, frames, meta, cfg, now)
    ok("开了 1 笔影子仓", r["opened"] == 1, r)
    sh = st["shadow100"]
    ok("初始资金 100u", abs(sh["equity"] - 100.0) < 1e-9)
    p = sh["open"][0]
    ok("杠杆拉满到 100x", p["lev"] == 100, p["lev"])
    ok("止损距离约 0.45%（< 强平 1%）", p["sl_pct"] <= 0.0046, p["sl_pct"])
    # 造一根冲到止盈价的 bar（下一根 15m）
    tp_px = p["tp_px"]
    df2 = _frame(end=now0 + 900, n=41)
    df2.iloc[-1, df2.columns.get_loc("high")] = tp_px * 1.02
    df2.iloc[-1, df2.columns.get_loc("close")] = tp_px * 1.01
    frames2 = {"BTC-USDT-SWAP": {"15m": df2}}
    r2 = S100.step(st, [], frames2, meta, cfg, now + 900)
    ok("止盈平仓 1 笔", r2["closed"] == 1, r2)
    s = S100.stats(st["shadow100"])
    ok("统计 n=1", s["n"] == 1, s)
    ok("权益 > 100（止盈）", s["equity"] > 100.0, s["equity"])
    pl = S100.payload(st)
    ok("payload 有 stats/recent", pl["stats"]["n"] == 1 and len(pl["recent"]) == 1)


def test_shadow_sl_first():
    print("[3] 同一根 bar 双触发 → 按止损（保守）")
    st = {}
    t0 = time.time()
    df = _frame(end=t0)
    frames = {"ETH-USDT-SWAP": {"15m": df}}
    meta = {"ETH-USDT-SWAP": {"ctVal": 0.1, "lotSz": 1.0, "minSz": 1.0, "maxLev": 50}}
    cfg = {"risk_pct": 0.006, "hold_bars": 96, "lev_mode": "max"}
    now = t0 + 1
    cands = [{"inst": "ETH-USDT-SWAP", "price": float(df["close"].iloc[-1]),
              "bar_ts": 1, "ev": {"side": -1, "atr_pct": 0.006, "adx": 25.0,
                                  "score": -6.0, "bar_ts": 1}}]
    S100.step(st, cands, frames, meta, cfg, now)
    p = st["shadow100"]["open"][0]
    df2 = _frame(end=t0 + 900, n=41)
    df2.iloc[-1, df2.columns.get_loc("high")] = p["sl_px"] * 1.02
    df2.iloc[-1, df2.columns.get_loc("low")] = p["tp_px"] * 0.98
    r = S100.step(st, [], {"ETH-USDT-SWAP": {"15m": df2}}, meta, cfg, now + 900)
    ok("平仓了", r["closed"] == 1, r)
    ok("按止损平", st["shadow100"]["trades"][-1]["why"] == "止损",
       st["shadow100"]["trades"][-1])
    ok("亏损约 1R（含手续费略超 1R）", -1.3 < st["shadow100"]["trades"][-1]["r"] < -0.9,
       st["shadow100"]["trades"][-1]["r"])


def test_shadow_partial_trail():
    """分批止盈 → 余仓移动止盈（用户 2026-12-12 23:04 的要求）：
    一笔仓只出一条成交、余仓止损跟着峰值抬高、回落时标「移动止盈」而不是「止损」。"""
    print("[4] 分批止盈 + 余仓移动止盈")
    st = {}
    t0 = time.time()
    df = _frame(end=t0)
    frames = {"SOL-USDT-SWAP": {"15m": df}}
    meta = {"SOL-USDT-SWAP": {"ctVal": 1.0, "lotSz": 1.0, "minSz": 1.0, "maxLev": 50}}
    cfg = {"risk_pct": 0.006, "hold_bars": 96, "lev_mode": "max"}
    cands = [{"inst": "SOL-USDT-SWAP", "price": float(df["close"].iloc[-1]),
              "bar_ts": 1, "ev": {"side": 1, "atr_pct": 0.006, "adx": 30.0,
                                  "score": 5.0, "bar_ts": 1}}]
    S100.step(st, cands, frames, meta, cfg, t0 + 1)
    p = st["shadow100"]["open"][0]
    entry, sl = p["entry"], p["sl_pct"]
    part = entry * (1 + 0.5 * sl)
    d1 = _frame(end=t0 + 900, n=41)
    d1.iloc[-1, d1.columns.get_loc("high")] = part * 1.001
    d1.iloc[-1, d1.columns.get_loc("close")] = part
    r = S100.step(st, [], {"SOL-USDT-SWAP": {"15m": d1}}, meta, cfg, t0 + 900)
    ok("分批止盈执行（不另出成交）", r["closed"] == 1 and len(st["shadow100"]["trades"]) == 0, r)
    p = st["shadow100"]["open"][0]
    ok("余仓止损先移到保本", abs(p["sl_px"] - entry) < 1e-9, p["sl_px"])

    d2 = _frame(end=t0 + 1800, n=42)
    d2.iloc[-1, d2.columns.get_loc("high")] = entry * (1 + 2.2 * sl)
    d2.iloc[-1, d2.columns.get_loc("close")] = entry * (1 + 2.0 * sl)
    S100.step(st, [], {"SOL-USDT-SWAP": {"15m": d2}}, meta, cfg, t0 + 1800)
    p = st["shadow100"]["open"][0]
    ok("余仓止损跟着峰值抬高", p["sl_px"] > entry, p["sl_px"])

    d3 = _frame(end=t0 + 2700, n=43)
    d3.iloc[-1, d3.columns.get_loc("low")] = entry * (1 + 0.2 * sl)
    d3.iloc[-1, d3.columns.get_loc("close")] = entry * (1 + 0.3 * sl)
    S100.step(st, [], {"SOL-USDT-SWAP": {"15m": d3}}, meta, cfg, t0 + 2700)
    trs = st["shadow100"]["trades"]
    ok("平仓记录只有 1 条（分批合并）", len(trs) == 1, trs)
    ok("标注为移动止盈", trs and trs[0]["why"] == "移动止盈", trs)
    ok("整笔 R 为正", trs and trs[0]["r"] > 0, trs)
    ok("成交里标记过分批", trs and trs[0]["partial"] is True, trs)


if __name__ == "__main__":
    test_whitelist()
    test_shadow_open_close()
    test_shadow_sl_first()
    test_shadow_partial_trail()
    print("=" * 50)
    print(f"通过 {OK} 项，失败 {len(BAD)} 项")
    if BAD:
        print("失败项：", BAD)
        raise SystemExit(1)
    print("全部通过 ✅")
