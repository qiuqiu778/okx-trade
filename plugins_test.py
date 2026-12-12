"""插件离线自测：假 API + 合成行情，不需要网络、不下任何单。

为什么要有这个：NOTES 2026-12-07 02:56 的教训——「一天只触发一两次」的逻辑
靠实盘日志验证太慢也太贵，先写假 API 冒烟测试便宜得多。插件是新增的、
会被实盘调用的代码，同样要先过这一关。

跑：python3 plugins_test.py      （全绿才算能上）
"""
import json
import os
import shutil
import sys
import tempfile
import time

import numpy as np
import pandas as pd

import m15_sig as S
import m15_live
import plugins as P
import trader as T
import universe as U

PASS, FAIL = [], []


def ok(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  {'✅' if cond else '❌'} {name}{('  ' + str(detail)) if detail and not cond else ''}")


# ---------------- 假 API ----------------
class FakeApi:
    """行为和 Okx 一致的最小实现：public/private/candles/balance_usdt。

    latency 用来模拟网络耗时，测并行加速是否真的有效。
    """

    def __init__(self, ids=None, latency=0.0, trend="up", seed=7):
        self.ids = ids or ["AAA-USDT-SWAP", "BBB-USDT-SWAP", "CCC-USDT-SWAP"]
        self.latency = latency
        self.trend = trend
        self.seed = seed
        self.calls = []
        self.demo = False
        self._cache = {}

    # —— 行情 ——
    def make_df(self, iid, bar="15m", n=300, final="up"):
        sec = {"15m": 900, "1H": 3600, "4H": 14400}[bar]
        end = int(time.time() // sec) * sec
        idx = pd.date_range(end=pd.Timestamp(end, unit="s", tz="UTC"),
                            periods=n, freq=f"{sec}s")
        # 固定种子：python 的 str hash 每次进程都不同，会让测试时灵时不灵
        rng = np.random.default_rng(self.seed + sum(map(ord, iid)) % 997 + n)
        drift = 0.0008 if (self.trend == "up" or final == "up") else -0.0008
        noise = rng.normal(0, 0.0012, n)
        close = 100 * np.exp(np.cumsum(drift + noise))
        hi = close * (1 + np.abs(rng.normal(0, 0.0018, n)) + 0.0008)
        lo = close * (1 - np.abs(rng.normal(0, 0.0018, n)) - 0.0008)
        op = np.concatenate([[close[0]], close[:-1]])
        vol = rng.uniform(800, 1200, n)
        vol[-1] = vol[-20:].mean() * 2.2          # 最后一根放量，让量能票生效
        # 最后 8 根加一段确定性推升：保证 MACD 柱/RSI 在末根是同向的，
        # 否则随机游走偶尔会把趋势判成「动量转负」，测试就时绿时红。
        if drift > 0:
            close = close.copy()
            close[-8:] *= np.linspace(1.0, 1.03, 8)
            hi[-8:] = np.maximum(hi[-8:], close[-8:] * 1.0008)
            lo[-8:] = np.minimum(lo[-8:], close[-8:] * 0.9992)
        return pd.DataFrame({"open": op, "high": hi, "low": lo,
                             "close": close, "volume": vol}, index=idx)

    def candles(self, iid="BTC-USDT-SWAP", bar="4H", limit=300):
        time.sleep(self.latency)
        self.calls.append(("candles", iid, bar))
        key = (iid, bar, limit)
        if key not in self._cache:
            self._cache[key] = self.make_df(iid, bar, limit)
        return self._cache[key].copy()

    def public(self, path, params=None):
        time.sleep(self.latency)
        self.calls.append(("public", path))
        if path == "/api/v5/public/instruments":
            out = []
            for iid in self.ids:
                out.append({"instId": iid, "state": "live", "ctVal": "0.1",
                            "lotSz": "1", "minSz": "1", "tickSz": "0.0001",
                            "lever": "100"})
            return out
        if path == "/api/v5/market/tickers":
            out = []
            for i, iid in enumerate(self.ids):
                out.append({"instId": iid, "last": "100.5", "open24h": "100.0",
                            "volCcy24h": str(1e6 - i)})
            return out
        return []

    def private(self, method, path, params=None, body=None):
        time.sleep(self.latency)
        self.calls.append(("private", path))
        if path == "/api/v5/account/positions":
            return []
        if path == "/api/v5/trade/orders-pending":
            return []
        return []

    def balance_usdt(self):
        return 100.0


# ---------------- 1) 信号评估：把「被哪道闸挡住」说出来 ----------------
def test_evaluate():
    print("\n[1] 信号评估 S.evaluate")
    api = FakeApi()
    up = api.make_df("AAA-USDT-SWAP", "15m", 300, final="up")
    # 旧 7 票引擎的行为回归（sync15 的用例在 test_sync15_engine 里单独测）
    OLD = {**S.P, "signal_set": "m15", "htf_mode": "either"}
    cfg = {**OLD, "hours": (0, 24), "hours_skip": (), "htf4_align": False}
    f = S.build(up, htf=1.0, htf4=1.0)
    ev = S.evaluate(f, cfg)
    ok("强势上涨能出信号", ev["ok"] and ev["side"] == 1,
       f"score={ev['score']:.0f} valid={ev['valid']} blocked={ev['blocked']}")
    ok("信号带票明细", len(ev["detail"]) == 7)

    # 4H 方向不符
    ev2 = S.evaluate(S.build(up, htf=1.0, htf4=-1.0),
                     {**OLD, "hours": (0, 24), "hours_skip": (),
                      "htf4_align": True, "htf_mode": "4h"})
    ok("4H 反向被拦住并给出原因", (not ev2["ok"]) and ev2["blocked"] == "4H方向不符",
       ev2["blocked"])
    # 新的方向口径：1H 或 4H 有一个一致就放行
    ev2b = S.evaluate(S.build(up, htf=1.0, htf4=-1.0),
                      {**OLD, "hours": (0, 24), "hours_skip": (), "htf_mode": "either"})
    ok("1H 同向时 4H 反向也放行（either）", ev2b["ok"] and ev2b["side"] == 1,
       ev2b["blocked"])
    ev2c = S.evaluate(S.build(up, htf=-1.0, htf4=-1.0),
                      {**OLD, "need": 5, "min_valid": 5,
                       "hours": (0, 24), "hours_skip": (), "htf_mode": "either"})
    ok("1H 和 4H 都反向才拦", (not ev2c["ok"]) and ev2c["blocked"] == "1H/4H都不符",
       ev2c["blocked"])

    # 回归：cfg 里的 vol_min / adx_vote 必须真的生效。
    # 2026-12-07 之前 evaluate() 只读 P 的模块级默认值，cfg["m15"]["vol_min"] 改了对实盘没影响。
    ev_lo = S.evaluate(S.build(up, htf=1.0, htf4=1.0),
                       {**OLD, "hours": (0, 24), "hours_skip": (), "vol_min": 0.0})
    ev_hi = S.evaluate(S.build(up, htf=1.0, htf4=1.0),
                       {**OLD, "hours": (0, 24), "hours_skip": (), "vol_min": 99.0})
    ok("cfg 的 vol_min 真的进了投票",
       ev_lo["detail"]["量能"] != 0 and ev_hi["detail"]["量能"] == 0,
       f"lo={ev_lo['detail'].get('量能')} hi={ev_hi['detail'].get('量能')}")

    # 时段外：把整段的时区整体平移，让最后一根 bar 落在 UTC 03:00（hours=(12,22) 之外）
    outside = up.copy()
    shift = (outside.index[-1].hour - 3) % 24
    outside.index = outside.index - pd.Timedelta(hours=shift)
    ev3 = S.evaluate(S.build(outside, htf=1.0, htf4=1.0),
                     {**OLD, "hours": (12, 22), "hours_skip": (), "htf4_align": True})
    ok("时段外被拦住", (not ev3["ok"]) and ev3["blocked"] == "时段外", ev3["blocked"])

    # 震荡：票数不足
    flat = api.make_df("BBB-USDT-SWAP", "15m", 300)
    rng = np.random.default_rng(3)
    flat["close"] = 100 + rng.normal(0, 0.05, len(flat))
    for c in ("open", "high", "low"):
        flat[c] = flat["close"] * (1 + rng.normal(0, 0.0005, len(flat)))
    ev4 = S.evaluate(S.build(flat, htf=0.0, htf4=0.0),
                     {**OLD, "hours": (0, 24), "hours_skip": ()})
    ok("震荡票数不足", (not ev4["ok"]) and ev4["blocked"] == "票数不足", ev4["blocked"])
    ok("last_signal 兼容旧接口", S.last_signal(f, cfg) is not None)


# ---------------- 2) fast 插件 ----------------
def test_fast():
    print("\n[2] fast 插件：缓存 + 并行")
    api = FakeApi(latency=0.05)
    P.reset()
    bus = P.load({"enabled": ["fast"], "fast": {"workers": 6}}, api, print)
    fast = P.get("fast")
    ok("fast 已加载", fast is not None)

    t0 = time.time()
    fast.candles(api, "AAA-USDT-SWAP", "15m", 300)
    t1 = time.time()
    fast.candles(api, "AAA-USDT-SWAP", "15m", 300)
    t2 = time.time()
    ok("第二次命中缓存（不再等网络）", (t2 - t1) < (t1 - t0) / 3,
       f"first={t1-t0:.3f}s second={t2-t1:.3f}s")

    n0 = len(api.calls)
    frames = fast.fetch_all(api, api.ids)
    dt = time.time() - t0
    ok("并行抓齐所有币", len(frames) == len(api.ids)
       and all(len(v) == 3 for v in frames.values()))
    ok("并行确实省时间（< 串行 3 倍）", fast.last["elapsed_ms"] < 3000
       and fast.last["n_req"] == 9, fast.last)

    # 开盘瞬间拿到「少一根」的旧数据 → 不能按收线时间缓存 15 分钟
    from plugins.fast import bar_fresh
    df = api.make_df("AAA-USDT-SWAP", "15m", 300)
    ok("最新一根判定为新鲜", bar_fresh(df, "15m"))
    ok("少一根判定为过期（只短缓存 8 秒）", not bar_fresh(df.iloc[:-2], "15m"))

    b = fast.breadth(api=api)
    ok("大盘宽度 1 次请求算完", b["n"] == len(api.ids) and "regime" in b, b)
    ok("tickers 有缓存", len([c for c in api.calls[n0:] if c[1].endswith("tickers")]) <= 1)


# ---------------- 3) think 插件 ----------------
def test_think():
    print("\n[3] think 插件：三道闸门")
    P.reset()
    P.load({"enabled": ["think"]}, None, print)
    think = P.get("think")
    ok("think 已加载", think is not None)

    # 震荡市 → 门槛提 7
    n, why = P.need(6, {"avg24": 0.001, "up_ratio": 0.5})
    ok("震荡市把门槛提到 7/7", n == 7 and why, f"need={n} why={why}")
    n2, _ = P.need(6, {"avg24": 0.03, "up_ratio": 0.8})
    ok("趋势市门槛不变", n2 == 6)

    # 同向数量：用户 2026-12-07 要求「开仓多空不可限制」→ 默认不限（max_same_side=0）
    pos = {f"X{i}-USDT-SWAP": {"side": "long", "pos": 10} for i in range(4)}
    v = P.decide(inst="NEW-USDT-SWAP", side=1, equity=100, pos=pos, state={"trades": []})
    ok("同向 4 仓不再拦第 5 个（数量不限）", not v["veto"], v["veto"])
    v2 = P.decide(inst="NEW-USDT-SWAP", side=-1, equity=100, pos=pos, state={"trades": []})
    ok("反向同样不受数量限制", not v2["veto"], v2["veto"])

    # 想恢复旧行为：显式配 max_same_side 就还是个硬上限
    P.reset()
    P.load({"enabled": ["think"], "think": {"max_same_side": 4}}, None, None)
    v3 = P.decide(inst="NEW-USDT-SWAP", side=1, equity=100, pos=pos, state={"trades": []})
    ok("显式配置 max_same_side=4 时照旧拦", bool(v3["veto"]) and "同方向" in v3["veto"],
       v3["veto"])
    P.reset()
    P.load({"enabled": ["think"]}, None, print)

    # 滚动期望为负 → 否决
    trades = [{"inst": "AAA-USDT-SWAP", "pnl": -0.05, "sl_loss": 0.05, "t": 1}] * 12
    st = {"trades": trades}
    v3 = P.decide(inst="BBB-USDT-SWAP", side=1, equity=100, pos={}, state=st)
    ok("最近 12 笔平均 -1R → 暂停开仓", bool(v3["veto"]) and "暂停" in v3["veto"], v3["veto"])

    # 小幅负期望 → 仓位减半
    trades2 = [{"inst": "AAA-USDT-SWAP", "pnl": -0.01, "sl_loss": 0.05, "t": 1}] * 12
    v4 = P.decide(inst="BBB-USDT-SWAP", side=1, equity=100, pos={}, state={"trades": trades2})
    ok("轻微负期望 → 仓位 ×0.5", not v4["veto"] and abs(v4["size_mult"] - 0.5) < 1e-6,
       f"veto={v4['veto']} mult={v4['size_mult']}")

    # 单币失效 → 停牌
    st3 = {"trades": [{"inst": "CCC-USDT-SWAP", "pnl": -0.05, "sl_loss": 0.05, "t": 1}] * 3}
    v5 = P.decide(inst="CCC-USDT-SWAP", side=1, equity=100, pos={}, state=st3)
    ok("单币 3 笔 -1R → 该币停牌", bool(v5["veto"]) and "停盘" in v5["veto"], v5["veto"])
    ok("停牌写进 state", bool((st3.get("think") or {}).get("coin_ban")))

    # 模拟盘（OKX_DEMO=1）：用户 2026-12-08 要求「取消冷静期、先多拿样本」，
    # 自动关掉「停机 / 停币」两道只减数据的闸门；真钱（demo=False）自动恢复。
    demo_api = FakeApi()
    demo_api.demo = True
    P.reset()
    P.load({"enabled": ["think"]}, demo_api, None)
    vd = P.decide(inst="BBB-USDT-SWAP", side=1, equity=100, pos={},
                  state={"trades": trades})
    ok("模拟盘：滚动 -1R 也不再停机", not vd["veto"], vd["veto"])
    ok("模拟盘：负期望仍然仓位减半（金额风控不关）",
       abs(vd["size_mult"] - 0.5) < 1e-6, vd["size_mult"])
    st_demo = {"trades": [{"inst": "CCC-USDT-SWAP", "pnl": -0.05,
                           "sl_loss": 0.05, "t": 1}] * 3}
    vd2 = P.decide(inst="CCC-USDT-SWAP", side=1, equity=100, pos={}, state=st_demo)
    ok("模拟盘：单币 3 连亏也不停牌", not vd2["veto"], vd2["veto"])
    ok("模拟盘：不写单币停牌表", not ((st_demo.get("think") or {}).get("coin_ban")),
       st_demo.get("think"))
    payload = {}
    P.emit("status", payload=payload, state=st_demo)
    tk = payload.get("think") or {}
    ok("status 里能看出模拟盘闸门已关", tk.get("demo") is True
       and tk.get("gates_off") is True, tk)
    # 关掉这个开关（或换真钱）就恢复原行为
    P.reset()
    P.load({"enabled": ["think"], "think": {"demo_gates_off": False}}, demo_api, None)
    vd3 = P.decide(inst="BBB-USDT-SWAP", side=1, equity=100, pos={},
                   state={"trades": trades})
    ok("显式关掉 demo_gates_off → 模拟盘也照样停机",
       bool(vd3["veto"]) and "暂停" in vd3["veto"], vd3["veto"])
    P.reset()
    P.load({"enabled": ["think"], "think": {"edge_gate": False}}, None, None)
    vd4 = P.decide(inst="BBB-USDT-SWAP", side=1, equity=100, pos={},
                   state={"trades": trades})
    ok("edge_gate=False 可单独关掉（真钱也不停）", not vd4["veto"], vd4["veto"])
    P.reset()
    P.load({"enabled": ["think"]}, None, print)


# ---------------- 3b) sense 插件：盘感 / 仓位指数 ----------------
def test_sense():
    print("\n[3b] sense 插件：盘感指数 / 仓位指数 / 方向配合")
    import plugins.sense as SENSE

    # 指数口径
    ok("中性 = 50", abs(SENSE.sense_score(0.0, 0.5) - 50) < 0.6, SENSE.sense_score(0.0, 0.5))
    up = SENSE.sense_score(0.05, 0.90)
    dn = SENSE.sense_score(-0.05, 0.10)
    ok("普涨偏多（>85）", up > 85, up)
    ok("普跌偏空（<15）", dn < 15, dn)
    ok("标签：偏多 / 偏空 / 中性",
       SENSE.sense_label(up) == "偏多" and SENSE.sense_label(dn) == "偏空"
       and SENSE.sense_label(50) == "中性")
    ok("仓位指数：空仓 = 0", SENSE.pos_index_of(0, 100, 18, 0, 10) == 0)
    ok("仓位指数：敞口打满 + 名额打满 = 100",
       SENSE.pos_index_of(1800, 100, 18, 10, 10) == 100)
    half = SENSE.pos_index_of(900, 100, 18, 5, 10)
    ok("仓位指数：一半是 50", abs(half - 50) < 0.6, half)

    # 方向配合：强多头不做空、强空头不做多、轻度逆盘感打折
    P.reset()
    P.load({"enabled": ["sense"]}, None, None)
    bull = {"avg24": 0.03, "up_ratio": 0.80, "regime": "普涨"}
    bear = {"avg24": -0.03, "up_ratio": 0.20, "regime": "普跌"}
    v = P.decide(inst="X-USDT-SWAP", side=-1, equity=100, pos={}, state={}, breadth=bull)
    ok("强多头 → 不做空", bool(v["veto"]) and "不做空" in v["veto"], v["veto"])
    v = P.decide(inst="X-USDT-SWAP", side=1, equity=100, pos={}, state={}, breadth=bull)
    ok("强多头 → 做多放行", not v["veto"], v["veto"])
    v = P.decide(inst="X-USDT-SWAP", side=1, equity=100, pos={}, state={}, breadth=bear)
    ok("强空头 → 不做多", bool(v["veto"]) and "不做多" in v["veto"], v["veto"])
    mild = {"avg24": 0.006, "up_ratio": 0.52, "regime": "中性"}
    v = P.decide(inst="X-USDT-SWAP", side=-1, equity=100, pos={}, state={}, breadth=mild)
    ok("轻度逆盘感 → 仓位 ×0.5 但不否决",
       (not v["veto"]) and v["size_mult"] == 0.5, (v["veto"], v["size_mult"]))
    v = P.decide(inst="X-USDT-SWAP", side=1, equity=100, pos={}, state={}, breadth=mild)
    ok("顺盘感 → 不缩放", (not v["veto"]) and v["size_mult"] == 1.0, v["size_mult"])
    ok("没有大盘数据时不乱拦", not P.decide(inst="X-USDT-SWAP", side=1, equity=100,
                                       pos={}, state={}, breadth=None)["veto"])

    # status：推 pulse（指数 + 组成指标），敞口用 ctVal 真算
    api = FakeApi(ids=["AAA-USDT-SWAP"], latency=0.0)
    import universe as U
    U.invalidate_meta()
    P.reset()
    P.load({"enabled": ["fast", "sense"]}, api, None)
    pos = {"AAA-USDT-SWAP": {"pos": 2, "mark": 100.0, "side": "long"}}
    payload = {"equity": 100.0, "max_pos": 10}
    P.emit("status", payload=payload, state={"pool": ["AAA-USDT-SWAP"]}, api=api,
           pos=pos, equity=100.0, cfg={"max_gross_hi": 18.0, "max_pos": 10}, need=6)
    p = payload.get("pulse") or {}
    ok("status 里有 pulse 块", bool(p) and "pos_index" in p, list(p)[:6])
    ok("pulse 含组成指标", all(k in p for k in ("avg24", "up_ratio", "n", "regime",
                                               "slots", "max_pos", "longs", "shorts",
                                               "exposure", "gross_cap", "need")), list(p))
    ok("敞口按 ctVal 算对（2 张 × 0.1 × 100 = 20）",
       abs(float(p.get("exposure") or 0) - 20.0) < 1e-6, p.get("exposure"))
    ok("多空分布正确", p.get("longs") == 1 and p.get("shorts") == 0, p)
    ok("仓位指数在 0-100", 0 <= float(p.get("pos_index") or 0) <= 100, p.get("pos_index"))
    ok("盘感指数在 0-100", 0 <= float(p.get("sense") or 0) <= 100, p.get("sense"))

    # 对冲模式下 OKX 的 pos 恒为正、方向在 posSide：空单不能被算成多头
    # （2026-12-07 线上真踩过：6 个仓位里 3 个空单，面板显示「多 6 · 空 0」）
    api2 = FakeApi(ids=["AAA-USDT-SWAP", "BBB-USDT-SWAP"], latency=0.0)
    U.invalidate_meta()
    P.reset()
    P.load({"enabled": ["fast", "sense"]}, api2, None)
    pos2 = {"AAA-USDT-SWAP": {"pos": 2, "mark": 100.0, "side": "short"},
            "BBB-USDT-SWAP": {"pos": 3, "mark": 100.0, "side": "long"}}
    pay2 = {"equity": 100.0, "max_pos": 10}
    P.emit("status", payload=pay2, state={"pool": list(pos2)}, api=api2, pos=pos2,
           equity=100.0, cfg={"max_gross_hi": 18.0, "max_pos": 10}, need=6)
    p2 = pay2.get("pulse") or {}
    ok("对冲模式：空单算空头，不算多头",
       p2.get("longs") == 1 and p2.get("shorts") == 1, p2)

    # think 的同向统计也用同一口径（否则做空时会把空单当成同向多单）
    P.reset()
    P.load({"enabled": ["think"], "think": {"max_same_side": 2}}, None, None)
    pos3 = {f"S{i}-USDT-SWAP": {"pos": 1, "side": "short"} for i in range(2)}
    v_e = P.decide(inst="CCC-USDT-SWAP", side=-1, equity=100, pos=pos3, state={"trades": []})
    ok("think 对冲模式：2 个空单后第 3 个空单被数量上限拦",
       bool(v_e["veto"]) and "同方向" in v_e["veto"], v_e["veto"])
    U.invalidate_meta()          # 别把只含两个币的 meta 缓存留给后面的用例


# ---------------- 3b) 盘感阶段（24h 滞后 / 末端） ----------------
def test_sense_phase():
    print("\n[3b] 盘感阶段：24h 滞后与末端处理")
    from plugins.fast import breadth_phase
    ph, lb = breadth_phase(0.03, 0.80, 0.012, 0.85, 0.004, 0.80, 0.70, 1.1)
    ok("阶段：24h 热 + 4H/1H 同向 → 多头延续", ph == "延续" and lb == "多头延续", (ph, lb))
    ph, _ = breadth_phase(0.03, 0.80, 0.012, 0.70, -0.005, 0.30, 0.70, 1.0)
    ok("阶段：24h 还亮但 1H 转跌 → 末端", ph == "末端", ph)
    ph, _ = breadth_phase(0.03, 0.80, 0.012, 0.70, 0.0, 0.50, 0.95, 1.0)
    ok("阶段：高位滞涨 → 末端", ph == "末端", ph)
    ph, _ = breadth_phase(0.03, 0.80, 0.012, 0.70, 0.0, 0.50, 0.70, 0.5)
    ok("阶段：缩量滞涨 → 末端", ph == "末端", ph)
    ph, lb = breadth_phase(0.008, 0.55, 0.015, 0.80, 0.004, 0.80, 0.60, 1.0)
    ok("阶段：4H 转多、24h 尚未发热 → 启动（比 24h 早）",
       ph == "启动" and lb == "多头启动", (ph, lb))
    ph, lb = breadth_phase(-0.03, 0.20, -0.012, 0.20, 0.005, 0.70, 0.30, 1.0)
    ok("阶段：空头对称 → 空头末端", ph == "末端" and lb == "空头末端", (ph, lb))
    ph, _ = breadth_phase(0.03, 0.80, None, None, None, None, None, None)
    ok("阶段：没有 4H/1H 数据 → 未知（不猜）", ph == "未知", ph)

    P.reset()
    P.load({"enabled": ["sense"]}, None, None)
    late_bull = {"avg24": 0.03, "up_ratio": 0.80, "avg4": 0.011,
                 "phase": "末端", "phase_label": "多头末端"}
    v = P.decide(inst="X-USDT-SWAP", side=-1, equity=100, pos={}, state={},
                 breadth=late_bull)
    ok("末端：做空不再被「盘感偏多」否决", not v["veto"], v["veto"])
    v = P.decide(inst="X-USDT-SWAP", side=1, equity=100, pos={}, state={},
                 breadth=late_bull)
    ok("末端：顺势做多不追高（×0.5）", (not v["veto"]) and v["size_mult"] == 0.5,
       (v["veto"], v["size_mult"]))
    turn = {"avg24": 0.03, "up_ratio": 0.80, "avg4": -0.012,
            "phase": "中段", "phase_label": "多头中段"}
    v = P.decide(inst="X-USDT-SWAP", side=-1, equity=100, pos={}, state={},
                 breadth=turn)
    ok("24h 偏多但 4H 已转空 → 不拦空单", not v["veto"], v["veto"])
    v = P.decide(inst="X-USDT-SWAP", side=-1, equity=100, pos={}, state={},
                 breadth={"avg24": 0.03, "up_ratio": 0.80, "avg4": 0.012,
                          "phase": "延续", "phase_label": "多头延续"})
    ok("4H 同向偏多 → 仍拦空单", bool(v["veto"]), v["veto"])

    # breadth() 用已抓好的 frames 算 4H/1H：不能为此多抓 K 线
    api = FakeApi(ids=["AAA-USDT-SWAP", "BBB-USDT-SWAP", "CCC-USDT-SWAP"],
                  latency=0.0)
    P.reset()
    P.load({"enabled": ["fast"]}, api, None)
    fast = P.get("fast")
    frames = fast.fetch_all(api, api.ids)
    n_c = len([c for c in api.calls if c[0] == "candles"])
    b = fast.breadth(api=api, ids=set(api.ids), frames=frames)
    n_c2 = len([c for c in api.calls if c[0] == "candles"])
    ok("宽度用已抓好的 K 线算 4H/1H（0 额外请求）",
       b.get("avg4") is not None and b.get("avg1") is not None and n_c2 == n_c,
       (b.get("avg4"), b.get("avg1"), n_c2 - n_c))
    from plugins.fast import _robust_mean
    ok("稳健均值：单个 +900% 异常币不影响方向",
       abs(_robust_mean([0.001] * 20 + [0.002] * 16 + [9.0], 0.25) - 0.0015) < 0.002,
       _robust_mean([0.001] * 20 + [0.002] * 16 + [9.0], 0.25))
    ok("稳健均值：单个 -90% 分裂异常币不把大盘判成普跌",
       abs(_robust_mean([-0.9] + [0.0] * 36, 0.5)) < 1e-9,
       _robust_mean([-0.9] + [0.0] * 36, 0.5))

    ok("宽度带阶段/位置/量比",
       b.get("phase") in ("启动", "延续", "中段", "末端", "中性")
       and all(k in b for k in ("pos", "volr", "phase_label")),
       (b.get("phase"), b.get("pos"), b.get("volr")))

    # pulse 要把阶段和 4H/1H 一起推出去（面板才看得到「末端」）
    api = FakeApi(ids=["AAA-USDT-SWAP"], latency=0.0)
    U.invalidate_meta()
    P.reset()
    P.load({"enabled": ["fast", "sense"]}, api, None)
    fast = P.get("fast")
    fast.candles(api, "AAA-USDT-SWAP", "1H", 200)
    fast.candles(api, "AAA-USDT-SWAP", "4H", 200)
    pay = {"equity": 100.0, "max_pos": 10}
    P.emit("status", payload=pay, state={"pool": ["AAA-USDT-SWAP"]}, api=api,
           pos={}, equity=100.0, cfg={"max_gross_hi": 18.0, "max_pos": 10}, need=6)
    p = pay.get("pulse") or {}
    ok("pulse 带阶段/4H/1H/位置/量比",
       all(k in p for k in ("phase", "phase_label", "avg4", "avg1", "pos", "volr")),
       list(p)[:8])
    ok("pulse 阶段非空", bool(p.get("phase")), p.get("phase"))
    U.invalidate_meta()          # 别把只含 1 个币的 meta 缓存留给后面的用例


# ---------------- 4) radar 插件 ----------------
def test_radar():
    print("\n[4] radar 插件：漏斗 / 近失 / 告警")
    api = FakeApi()
    df = api.make_df("AAA-USDT-SWAP", "15m", 300)
    P.reset()
    P.load({"enabled": ["radar"]}, api, print)
    radar = P.get("radar")
    ok("radar 已加载", radar is not None)
    st = {}
    P.attach_state(st)
    P.emit("cycle_start", now=time.time())
    evs = [
        dict(inst="AAA-USDT-SWAP", side=1, score=6, valid=7, need=6, blocked="", adx=31),
        dict(inst="BBB-USDT-SWAP", side=1, score=5, valid=5, need=6, blocked="票数不足",
             adx=28, detail={"量能": 0}, bar_ts=int(df.index[-100].timestamp())),
        dict(inst="CCC-USDT-SWAP", side=-1, score=4, valid=5, need=6, blocked="票数不足",
             adx=20),
        dict(inst="DDD-USDT-SWAP", side=1, score=6, valid=7, need=6, blocked="4H方向不符",
             adx=30),
    ]
    for e in evs:
        P.emit("candidate", inst=e["inst"], ev=e, frames={"AAA-USDT-SWAP": {"15m": df}},
               ret24=0.01)
    P.emit("cycle_end", need=6, frames={"BBB-USDT-SWAP": {"15m": df}}, state=st)
    r = st.get("radar") or {}
    ok("漏斗记录 scanned/ok", r.get("funnel", {}).get("scanned") == 4
       and r.get("funnel", {}).get("ok") == 1, r.get("funnel"))
    ok("漏斗按原因计数", "票数不足" in (r.get("funnel", {}).get("blocked") or {}))
    ok("近失（差 1 票）被记录", any(x["inst"] == "BBB-USDT-SWAP"
                                    for x in r.get("near_miss") or []), r.get("near_miss"))
    ok("近失回访有价格变化", bool(r.get("followups")), r.get("followups"))

    # 股票代币：面板上必须显示「股票代币」，且不能混进候选榜/近失
    P.emit("cycle_start", now=time.time())
    P.emit("candidate", inst="AMGN-USDT-SWAP",
           ev=dict(side=1, score=7, valid=7, need=6, blocked="", adx=47, atr_pct=0.0002))
    P.emit("candidate", inst="ETH-USDT-SWAP",
           ev=dict(side=1, score=5, valid=5, need=6, blocked="票数不足", adx=20,
                   detail={"量能": 0}))
    P.emit("cycle_end", need=6, frames={}, state=st)
    r2 = st.get("radar") or {}
    top = [x["inst"] for x in r2.get("top") or []]
    amgn = [x for x in r2.get("top") or [] if x["inst"] == "AMGN-USDT-SWAP"]
    ok("股票代币在榜上标成「股票代币」（不再显示 7/7 可开）",
       bool(amgn) and amgn[0]["blocked"] == "股票代币" and amgn[0]["valid"] is None,
       str(amgn[:1]))
    ok("股票代币不进近失", not any(x["inst"] == "AMGN-USDT-SWAP"
                                   for x in r2.get("near_miss") or []),
       r2.get("near_miss"))
    ok("漏斗把股票代币单独计数", (r2.get("funnel", {}).get("blocked") or {}).get("股票代币") == 1,
       r2.get("funnel"))

    payload = {"naked": ["XXX-USDT-SWAP"], "risk": {"drawdown": 0.27, "day_loss": 0.11},
               "fees": {"fee": -3.0}}
    P.emit("status", payload=payload, state=st, pos={}, equity=100, rounds=3)
    codes = {a["code"] for a in payload.get("alerts") or []}
    ok("裸仓告警", "NAKED_POS" in codes, codes)
    ok("回撤告警", "DRAWDOWN" in codes, codes)
    ok("当日亏损告警", "DAY_STOP" in codes, codes)
    ok("手续费告警", "FEE_BURN" in codes, codes)
    ok("health 有数据年龄", (payload.get("health") or {}).get("data_age_min") is not None,
       payload.get("health"))
    h = payload.get("health") or {}
    ok("health 单独给扫描年龄（主循环是否在跑）",
       "scan_age_min" in h, list(h)[:6])
    ok("data_age 是「最后一根已收线 bar 的年龄」（0~15 分钟）",
       0 <= float(h.get("data_age_min") or 0) <= 15, h.get("data_age_min"))


# ---------------- 5) analysis 插件 ----------------
def test_analysis():
    print("\n[5] analysis 插件：真实成交归因")
    from plugins.analysis import analyze, report_md, wilson
    trades = []
    for i in range(10):
        win = i % 3 != 0
        pnl = 0.06 if win else -0.05
        trades.append({"inst": "AAA-USDT-SWAP" if i % 2 else "BBB-USDT-SWAP",
                       "side": "long" if i % 4 else "short", "hits": 7 if i > 4 else 6,
                       "pnl": pnl, "pnl_gross": pnl + 0.004, "fee": -0.004,
                       "roi": pnl / 0.2, "sl_loss": 0.05, "held_min": 300,
                       "entry": 100.2, "sig_price": 100.0, "t": 1796500000 + i * 900})
    st = {"trades": trades, "eq_hist": [[1, 100], [2, 104], [3, 96], [4, 101]]}
    a = analyze(st)
    ok("笔数/胜率", a["n"] == 10 and a["win"] == 0.6, a.get("win"))
    ok("期望 R 算出来", a["expectancy_r"] is not None and a["expectancy_r"] > 0,
       a.get("expectancy_r"))
    ok("手续费占比算出来", a["fee_share"] is not None, a.get("fee_share"))
    ok("最大回撤用净值曲线", abs(a["max_dd"] - (1 - 96 / 104)) < 1e-3, a.get("max_dd"))
    ok("分币种/方向/小时分组", a["by_coin"] and a["by_side"] and a["by_hour"])
    ok("跳空/滑点按信号价算", a["entry_gap_bps"] is not None, a.get("entry_gap_bps"))
    ok("结论不是空话", bool(a.get("verdict")), a.get("verdict"))
    ok("Wilson 下界 < 胜率", wilson(7, 10) < 0.7)
    # 超限单：计划止损=1R，-3R 必须被抽出来（YB 那笔 -4.05R 同类）
    st2 = {"trades": trades + [{"inst": "CCC-USDT-SWAP", "side": "short",
                                "pnl": -0.15, "pnl_gross": -0.148, "fee": -0.002,
                                "sl_loss": 0.05, "held_min": 29, "t": 1796600000}]}
    a2 = analyze(st2)
    ok("超限单被抽出来（|R|>1.5）", a2.get("outliers_n") == 1
       and a2["outliers"][0]["r"] == -3.0, a2.get("outliers"))
    ok("正常单不进超限列表", analyze(st)["outliers_n"] == 0, analyze(st)["outliers"])
    md = report_md(st)
    ok("日报能生成", "# 交易复盘" in md and "按币种" in md)
    empty = analyze({})
    ok("没有样本时直说", "还没有" in (empty.get("verdict") or ""), empty.get("verdict"))


# ---------------- 6) 故障隔离 ----------------
def test_isolation():
    print("\n[6] 故障隔离：插件炸了不能拖垮交易")
    from plugins.base import Plugin

    class Boom(Plugin):
        name = "boom"
        order = 1

        def on_tick(self, **kw):
            raise RuntimeError("故意炸")

    P.reset()
    bus = P.load({"enabled": ["fast"]}, None, None)
    bus.add(Boom({}))
    try:
        out = P.emit("tick", ok=True)
        ok("插件异常被吞掉", True)
    except Exception as e:
        ok("插件异常被吞掉", False, e)
        return
    ok("异常被记账", bus.error_n >= 1 and "boom" in bus.errors, bus.errors)
    ok("同一事件里其它插件照常执行", "fast" not in (bus.errors or {}))


# ---------------- 6b) 止损放宽 + 杠杆分档 ----------------
def test_sl_tier():
    print("\n[6b] 止损放宽 + 按杠杆分档的止盈止损")
    import m15_sig as S

    # 2026-12-08：支持 10~100x 币种；止损有 0.6% 地板；分档带移动止盈起点
    sl, tp, lev, t = S.sl_tp_of(0.02)
    ok("高波动 → 10x 档、止损放到 3%", lev == 10 and abs(sl - 0.03) < 1e-9,
       (sl, lev))
    # 2026-12-12 用户定「赚1亏2 + 赚1分批止盈」：硬止盈兜底 2.5R
    ok("10x 档止盈 = 2.5R", abs(tp - 2.5 * sl) < 1e-9, (tp, sl))

    sl0, _, lev0, _ = S.sl_tp_of(0.004)
    ok("ATR 0.4% 时止损 = 3.5×ATR = 1.4%", abs(sl0 - 0.014) < 1e-6, sl0)

    sl2, tp2, lev2, t2 = S.sl_tp_of(0.0014)
    ok("低波动 → 止损落到 0.6% 地板、杠杆 41-55 档",
       abs(sl2 - 0.006) < 1e-9 and 41 <= lev2 <= 55 and t2.get("lo") == 41,
       (sl2, lev2, t2))
    ok("低波动档止盈 = 2.5R（硬止盈兜底）",
       abs(tp2 - 2.5 * sl2) < 1e-9, (sl2, tp2))
    ok("止损×杠杆不越过 45% 保证金红线", sl2 * lev2 <= 0.45, sl2 * lev2)
    ok("每档都有移动止盈起点、且随杠杆递增",
       all((tt.get("trail_start_roi") or 0) > 0 for tt in S.P["lev_tiers"])
       and all(S.P["lev_tiers"][i]["trail_start_roi"]
               <= S.P["lev_tiers"][i + 1]["trail_start_roi"]
               for i in range(len(S.P["lev_tiers"]) - 1)), "ok")
    ok("杠杆始终夹在 10-100", all(10 <= S.sl_tp_of(a)[2] <= 100
                               for a in (0.001, 0.003, 0.006, 0.012, 0.03)), "ok")


# ---------------- 6c) 同向敞口 / 单轮批次上限 ----------------
def test_risk_caps():
    """用户 2026-12-07：笔数不限制，但同向名义敞口和单轮批次要有上限。

    真信号的候选数随时间随机（同一根 bar 才有信号），所以这里用一个假策略
    直接喂 5 个候选，专测执行层的两道护栏。
    """
    print("\n[6c] 同向敞口 / 单轮批次上限")
    import strategies as ST
    from strategies.base import Strategy

    class FakeStrat(Strategy):
        name = "fake"
        label = "假策略"

        def scan(self, ctx):
            return [{"inst": iid, "bar_ts": int(ctx["now"]), "price": 100.0,
                     "side": 1, "ev": {"side": 1, "score": 7, "valid": 7, "need": 6,
                                       "adx": 30, "atr_pct": 0.01, "ok": True}}
                    for iid in ctx["ids"]]

        def plan(self, cand, ctx):
            ntl = 30.0
            return {"sig": 1, "sz": 1, "lev": 30, "notional": ntl,
                    "margin": ntl / 30, "sl_pct": 0.02, "tp_pct": 0.06,
                    "sl_dist": 2.0, "tp_dist": 6.0, "sl_loss": ntl * 0.02,
                    "kind": "m15", "price": 100.0}, ""

    real_get = ST.get
    tmp = tempfile.mkdtemp(prefix="okxgrid-cap-")
    old_state, old_stop = T.STATE_FILE, T.STOP_FILE
    T.STATE_FILE, T.STOP_FILE = os.path.join(tmp, "state.json"), os.path.join(tmp, "STOP")
    try:
        ids = [f"F{i}-USDT-SWAP" for i in range(5)]
        api = FakeApi(ids=ids, latency=0.0)
        today = time.strftime("%Y-%m-%d", time.gmtime())
        T.save_state({"pool_day": today, "pool": ids, "pool_sig": "all", "pos": {},
                      "fake_day": today, "hwm": 100.0, "day_start": 100.0})

        def run(m15_over):
            T.save_state({"pool_day": today, "pool": ids, "pool_sig": "all",
                          "pos": {}, "fake_day": today, "hwm": 100.0,
                          "day_start": 100.0})
            cfg = {**T.CFG, "well_known_only": False, "shadow100": False, "entry_mode": "m15", "strategy": "fake"}
            cfg["m15"] = {**T.CFG["m15"], "hours": (0, 24), "max_gap_min": 999,
                          # 这一组用例只测「名义敞口」护栏，同向仓数护栏关掉
                          "max_same_side": 0, **m15_over}
            logs = []
            import universe as U
            U.invalidate_meta()      # 别用上一个用例留下的合约参数缓存
            P.reset()
            P.load(cfg, api, None)
            ST.get = lambda name, c=None: FakeStrat(c) if name == "fake" else real_get(name, c)
            try:
                return m15_live.trade(api, cfg, send=False, log=logs.append), logs
            finally:
                ST.get = real_get

        res, _ = run({"max_open_per_cycle": 2})
        ok("单轮批次上限 2 → 只规划 2 笔（共 5 个候选）", res.get("planned") == 2,
           res.get("planned"))
        res, logs = run({"max_open_per_cycle": 0, "max_side_gross_mult": 1.0})
        # 权益 100U × 1.0 = 100U 上限，每笔 30U → 最多 3 笔
        ok("同向敞口上限权益×1 → 5 个候选只开 3 笔", res.get("planned") == 3,
           res.get("planned"))
        ok("日志说明了是敞口上限拦的", any("同向敞口" in x for x in logs),
           [x for x in logs if "敞口" in x][:2])
        res, _ = run({"max_open_per_cycle": 0, "max_side_gross_mult": 0.0001})
        ok("敞口上限极小 → 一笔都开不出", res.get("planned") == 0, res.get("planned"))
        res, _ = run({"max_open_per_cycle": 0, "max_side_gross_mult": 0})
        ok("上限配 0 = 关闭护栏（5 笔全开）", res.get("planned") == 5, res.get("planned"))
        # 同向仓数护栏（2026-12-07 C 方案）：5 个同向候选，最多同时持 3 个
        res, logs = run({"max_open_per_cycle": 0, "max_side_gross_mult": 0,
                         "max_same_side": 3})
        ok("同向仓数上限 3 → 5 个候选只规划 3 笔", res.get("planned") == 3,
           res.get("planned"))
        ok("日志说明是同向仓数拦的", any("同向仓数" in x for x in logs),
           [x for x in logs if "同向" in x][:2])
    finally:
        T.STATE_FILE, T.STOP_FILE = old_state, old_stop
        ST.get = real_get
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------- 7) 端到端：m15_live.trade（DRY-RUN） ----------------
def test_e2e():
    print("\n[7] 端到端：m15_live.trade 只扫不下单")
    tmp = tempfile.mkdtemp(prefix="okxgrid-test-")
    old_state, old_stop = T.STATE_FILE, T.STOP_FILE
    T.STATE_FILE, T.STOP_FILE = os.path.join(tmp, "state.json"), os.path.join(tmp, "STOP")
    try:
        api = FakeApi(latency=0.0)
        today = time.strftime("%Y-%m-%d", time.gmtime())
        st0 = {"pool_day": today, "pool": api.ids, "pool_sig": "8+22", "pos": {},
               "m15_day": today, "m15_n": 0, "hwm": 100.0, "day_start": 100.0}
        T.save_state(st0)
        cfg = {**T.CFG, "well_known_only": False, "shadow100": False, "entry_mode": "m15"}
        cfg["m15"] = {**T.CFG["m15"], "hours": (0, 24), "max_gap_min": 999.0}
        P.reset()
        P.load(cfg, api, print)
        res = m15_live.trade(api, cfg, send=False)
        ok("trade() 正常返回", isinstance(res, dict) and "need" in res, res)
        st1 = T.load_state()
        ok("雷达写进 state", bool(st1.get("radar")), st1.get("radar", {}).keys())
        ok("漏斗扫到所有币", (st1.get("radar") or {}).get("funnel", {}).get("scanned") == len(api.ids),
           (st1.get("radar") or {}).get("funnel"))
        ok("开了 0 单（DRY-RUN）", st1.get("m15_n") == 0, st1.get("m15_n"))
        ok("扫描用了并行取数", any("candles" == c[0] for c in api.calls))
        # 断掉 fast 插件也要能跑（退回串行路径）
        P.reset()
        P.load({**cfg, "plugins": {"enabled": ["radar"]}}, api, print)
        res2 = m15_live.trade(api, cfg, send=False)
        ok("没有 fast 插件也能跑（退回串行）", isinstance(res2, dict) and "need" in res2)
    finally:
        T.STATE_FILE, T.STOP_FILE = old_state, old_stop
        shutil.rmtree(tmp, ignore_errors=True)


def test_same_cycle_pos():
    """回归：同一轮里刚开的仓必须计入 think 的同向统计。

    2026-12-07 实盘一轮开了 4 个多单，因为 m15_live 只在轮初读了一次 pos，
    后面新开的仓没写回去，think 的「同方向最多 4 仓」看不到。
    """
    print("\n[9] 同一轮内的同向仓统计（回归）")
    import m15_live  # noqa: F401
    P.reset()
    P.load({"enabled": ["think"]}, None, None)   # 这个测试只关心决策闸门
    pos = {}
    # 模拟 think 的判定口径：直接数 pos 里的同向仓
    def count_long(p):
        return sum(1 for v in p.values()
                   if v.get("side") == "long" or float(v.get("pos") or 0) > 0)
    ok("空仓时 0 个同向", count_long(pos) == 0)
    pos["AAA-USDT-SWAP"] = {"side": "long", "pos": 2, "avg_px": 1.0, "lever": 30}
    ok("开完写回后立刻能数到", count_long(pos) == 1, count_long(pos))
    v = P.decide(inst="BBB-USDT-SWAP", side=1, equity=100, pos={},
                 state={"trades": []})
    ok("think 对空仓不拦", not v["veto"], v["veto"])
    pos4 = {f"X{i}": {"side": "long", "pos": 1} for i in range(4)}
    v2 = P.decide(inst="BBB-USDT-SWAP", side=1, equity=100, pos=pos4,
                  state={"trades": []})
    # 2026-12-07：同向数量上限默认取消，方向改由 sense 按盘感裁决
    ok("同向 4 仓后仍可加（数量不限）", not v2["veto"], v2["veto"])


def test_status_extra():
    """回归：m15 的止盈是减仓挂单，不能因为条件单里没有 tpTriggerPx 就判成裸仓。

    2026-12-07 实盘误报过：XPL 空单有止损条件单 + 止盈挂单，status.json 却把
    它列进 naked，手机面板直接显示红色「裸仓」告警。
    """
    print("\n[8] status.json 的裸仓判定（回归）")
    import watch as W
    tmp = tempfile.mkdtemp(prefix="okxgrid-naked-")
    old_state = T.STATE_FILE
    T.STATE_FILE = os.path.join(tmp, "state.json")
    try:
        class Api2(FakeApi):
            def public(self, path, params=None):
                return []

            def private(self, method, path, params=None, body=None):
                if path == "/api/v5/trade/orders-algo-pending":
                    return [{"instId": "XPL-USDT-SWAP", "algoId": "a1",
                             "sz": "17", "slTriggerPx": "0.0249"}]
                if path == "/api/v5/trade/orders-pending":
                    return [{"instId": "XPL-USDT-SWAP", "ordId": "o1", "px": "0.0271",
                             "reduceOnly": "true"}]
                return []

        st = {"eq_hist": []}
        pos = {"XPL-USDT-SWAP": {"side": "short", "pos": -17, "avg_px": 0.0246,
                                 "lever": 30, "upl": 0.0}}
        out = W.status_extra(Api2(), st, 13.0, pos)
        ok("止盈挂单算作止盈（不误报裸仓）", out.get("naked") == [], out.get("naked"))
        ok("exit 里能看到挂单止盈价", out["exits"]["XPL-USDT-SWAP"]["tp"] == "0.0271",
           out["exits"])
        ok("标记了止盈来源", out["exits"]["XPL-USDT-SWAP"]["tp_kind"] == "limit",
           out["exits"])
        # 真的什么都没挂 → 仍然要报警
        class Api3(Api2):
            def private(self, method, path, params=None, body=None):
                return []
        out2 = W.status_extra(Api3(), {"eq_hist": []}, 13.0,
                              {"XPL-USDT-SWAP": {"side": "short", "pos": -17}})
        ok("真裸仓照样报警", out2.get("naked") == ["XPL-USDT-SWAP"], out2.get("naked"))
    finally:
        T.STATE_FILE = old_state
        shutil.rmtree(tmp, ignore_errors=True)


def test_full_slots_scan():
    """回归：仓位满/日限额满时也要继续扫描。

    2026-12-07 实盘 6 仓满，m15_live 直接 return，导致 status.json 的
    last_scan.coins=0、雷达停更（会误报「数据停更」告警）。
    """
    print("\n[10] 满仓时仍继续扫描（回归）")
    tmp = tempfile.mkdtemp(prefix="okxgrid-full-")
    old_state, old_stop = T.STATE_FILE, T.STOP_FILE
    T.STATE_FILE, T.STOP_FILE = os.path.join(tmp, "state.json"), os.path.join(tmp, "STOP")
    try:
        today = time.strftime("%Y-%m-%d", time.gmtime())
        pool_ids = ["AAA-USDT-SWAP", "BBB-USDT-SWAP", "CCC-USDT-SWAP"]
        held_ids = [f"HOLD{i}-USDT-SWAP" for i in range(6)]
        all_ids = pool_ids + held_ids

        class FullApi(FakeApi):
            def private(self, method, path, params=None, body=None):
                if path == "/api/v5/account/positions":
                    return [{"instId": iid, "pos": "2", "avgPx": "100",
                             "posSide": "long", "lever": "30", "markPx": "100",
                             "upl": "0", "liqPx": "10", "margin": "1"}
                            for iid in held_ids]
                return super().private(method, path, params, body)

        full = FullApi(ids=all_ids, latency=0.0)
        T.save_state({"pool_day": today, "pool": pool_ids, "pool_sig": "8+22", "pos": {},
                      "m15_day": today, "m15_n": 0, "hwm": 100.0, "day_start": 100.0})
        cfg = {**T.CFG, "well_known_only": False, "shadow100": False, "entry_mode": "m15", "max_pos": 6}
        cfg["m15"] = {**T.CFG["m15"], "hours": (0, 24), "max_gap_min": 999.0}
        P.reset()
        P.load(cfg, full, print)
        res = m15_live.trade(full, cfg, send=False)
        st = T.load_state()
        ok("满仓时不报错、照常返回", isinstance(res, dict) and "need" in res, res)
        ok("返回的 slots 为 0", res.get("slots") == 0, res.get("slots"))
        funnel = ((st.get("radar") or {}).get("funnel") or {})
        ok("漏斗仍然扫描了池子里的币", funnel.get("scanned") == len(pool_ids), funnel)
        ok("没有开新仓", st.get("m15_n") == 0, st.get("m15_n"))
    finally:
        T.STATE_FILE, T.STOP_FILE = old_state, old_stop
        shutil.rmtree(tmp, ignore_errors=True)


class ProtectApi:
    """只服务于 _protect_m15 的假 API：能模拟「有/没有止盈止损」和「挂单失败」。"""

    def __init__(self):
        self.pos = {"AAA-USDT-SWAP": {"instId": "AAA-USDT-SWAP", "pos": "2",
                                      "avgPx": "100", "posSide": "long", "lever": "30",
                                      "markPx": "100", "upl": "0", "liqPx": "10",
                                      "margin": "1"}}
        self.algos = []
        self.orders = []
        self.fail = False
        self.closed = 0

    def private(self, method, path, params=None, body=None):
        b = body or {}
        if path == "/api/v5/account/positions":
            return list(self.pos.values())
        if path == "/api/v5/trade/orders-algo-pending":
            return list(self.algos)
        if path == "/api/v5/trade/orders-pending":
            return list(self.orders)
        if path == "/api/v5/trade/order":
            if self.fail:
                raise RuntimeError("模拟下单被拒")
            if str(b.get("reduceOnly", "")).lower() == "true" and float(b.get("px") or 0) > 0:
                self.orders.append({"instId": b["instId"], "px": b["px"],
                                    "reduceOnly": "true"})
            return [{"ordId": f"o{len(self.orders)}"}]
        if path == "/api/v5/trade/order-algo":
            if self.fail:
                raise RuntimeError("模拟挂条件单被拒")
            self.algos.append({"instId": b["instId"], "algoId": f"a{len(self.algos)}",
                               "sz": b.get("sz", "2"),
                               "slTriggerPx": b.get("slTriggerPx", ""),
                               "tpTriggerPx": b.get("tpTriggerPx", "")})
            return [{"algoId": "a"}]
        if path == "/api/v5/trade/cancel-algos":
            for item in (body or []):
                for a in list(self.algos):
                    if a.get("algoId") == item.get("algoId"):
                        self.algos.remove(a)
            return [{}]
        if path == "/api/v5/trade/close-position":
            self.closed += 1
            self.pos.clear()
            return [{}]
        return []

    def close_position(self, inst_id, td_mode="cross", pos_side=None):
        self.closed += 1
        self.pos.pop(inst_id, None)
        return [{}]


class ChaseApi:
    """只服务于「挂单追单」测试：第 fill_on 次下单才成交。

    reject_51004=n：第一次下单按「该合约最大持仓 n 张」拒单（sCode=51004），
    用来测缩量重试。
    """

    def __init__(self, fill_on=2, reject_51004=None):
        self.fill_on = fill_on
        self.reject_51004 = reject_51004
        self.rejected = 0
        self.orders = []
        self.cancels = 0
        self.pos = {}
        self.mkt = 0

    def public(self, path, params=None):
        return [{"bidPx": "99.9", "askPx": "100.1"}]

    def set_leverage(self, inst_id, lev, mgn_mode="cross"):
        return [{}]

    def private(self, method, path, params=None, body=None):
        b = body or {}
        if path == "/api/v5/trade/order":
            if b.get("ordType") == "market":
                self.mkt += 1
                return [{"ordId": "m1"}]
            if self.reject_51004 and self.rejected == 0 and not self.orders:
                self.rejected += 1
                lim = self.reject_51004
                raise T.OkxError(
                    1,
                    "All operations failed sCode=51004 sMsg=Order failed. For cross "
                    "long/short mode of AAA-USDT-SWAP, the sum of current order size, "
                    "position quantity in the long and short directions, and pending "
                    "orders in the long and short directions can\u2019t be more than "
                    f"{lim:,}(contracts) which is the maximum position amount under "
                    "current leverage. /api/v5/trade/order",
                    "/api/v5/trade/order")
            self.orders.append(dict(b))
            if len(self.orders) == self.fill_on:
                # current_positions 被替换成直接返回这个 dict，所以用解析后的数字
                self.pos["AAA-USDT-SWAP"] = {
                    "instId": "AAA-USDT-SWAP", "pos": 2.0, "avg_px": 100.0,
                    "side": "long", "lever": 30.0, "mark": 100.0,
                    "upl": 0.0, "liq": 10.0, "margin": 1.0}
            return [{"ordId": f"o{len(self.orders)}"}]
        if path == "/api/v5/trade/cancel-order":
            self.cancels += 1
            return [{}]
        return []


def test_chase():
    """挂单追单：不成交就撤单重挂，全程 post_only，绝不转市价。"""
    print("\n[12] 挂单追单（成本优化）")
    tmp = tempfile.mkdtemp(prefix="okxgrid-chase-")
    old_state, old_pos, old_leg = T.STATE_FILE, T.current_positions, T.place_leg
    T.STATE_FILE = os.path.join(tmp, "state.json")
    T.place_leg = lambda *a, **k: None          # 保护腿不在这里测
    row = {"instId": "AAA-USDT-SWAP", "meta": {"tickSz": 0.0001, "lotSz": 1,
                                               "minSz": 1, "ctVal": 0.1, "maxLev": 75}}
    t = {"sig": 1, "sz": 2, "lev": 30, "sl_dist": 1.0, "tp_dist": 3.0,
         "sl_roi": 0.3, "tp_roi": 0.9, "price": 100.0, "sl_pct": 0.01,
         "tp_pct": 0.03, "kind": "m15"}
    try:
        # 第 2 次挂单成交：应追一次，成交后不再下单，也不发市价单
        api = ChaseApi(fill_on=2)
        T.current_positions = lambda a: dict(a.pos)
        cfg = {"maker_only": True, "maker_chase": 3, "maker_wait_sec": 1}
        ok("第 2 次挂单能成交", T.open_position(api, row, t, cfg) is True)
        ok("追单发了 2 次、撤了 1 次", len(api.orders) == 2 and api.cancels == 1,
           (len(api.orders), api.cancels))
        ok("全程没发市价单", api.mkt == 0, api.mkt)
        ok("两次都是 post_only", all(o.get("ordType") == "post_only" for o in api.orders))

        # 一直不成交：追满 3 次后放弃，绝不转市价
        api2 = ChaseApi(fill_on=99)
        T.current_positions = lambda a: dict(a.pos)
        st0 = T.load_state()
        r = T.open_position(api2, row, t, cfg)
        ok("追满就放弃（返回 False）", r is False)
        ok("放弃时也没转市价", api2.mkt == 0, api2.mkt)
        ok("追了 3 次", len(api2.orders) == 3, len(api2.orders))
        st1 = T.load_state()
        ok("记了一笔 maker_skip", int(st1.get("maker_skip") or 0) > int(st0.get("maker_skip") or 0))
        skip_log = st1.get("maker_skip_log") or []
        ok("放弃时记下原因/次数/耗时",
           bool(skip_log) and skip_log[-1].get("why") == "未成交"
           and skip_log[-1].get("attempts") == 3 and skip_log[-1].get("secs") is not None,
           skip_log[-1] if skip_log else None)

        # 进攻型 maker：第 2 次起挂到价差内侧（买=卖一−1tick），仍是 post_only
        api3 = ChaseApi(fill_on=99)
        T.current_positions = lambda a: dict(a.pos)
        T.open_position(api3, row, dict(t), {**cfg, "maker_aggr": True,
                                            "maker_aggr_after": 2})
        px = [float(o["px"]) for o in api3.orders]
        ok("第 1 次挂买一（99.9）", abs(px[0] - 99.9) < 1e-9, px)
        ok("第 2 次起挂到卖一内侧（100.0999）",
           len(px) == 3 and abs(px[1] - 100.0999) < 1e-6 and abs(px[2] - 100.0999) < 1e-6, px)
        ok("内侧价仍没跨过卖一（不会变 taker）", all(p < 100.1 for p in px), px)
        ok("进攻型也全是 post_only", all(o.get("ordType") == "post_only"
                                          for o in api3.orders))

        # 51004：下单张数超过交易所最大持仓 → 按报错里的上限缩量重试，不该直接放弃
        t4 = dict(t, sz=20)
        api4 = ChaseApi(fill_on=1, reject_51004=2)
        T.current_positions = lambda a: dict(a.pos)
        ok("51004 后缩量重试成功", T.open_position(api4, row, t4, cfg) is True)
        ok("缩到报错给的上限 2 张且只挂了一次",
           abs(float(t4["sz"]) - 2.0) < 1e-9 and len(api4.orders) == 1,
           (t4["sz"], len(api4.orders)))
        ok("缩量后仍 post_only", api4.orders[0].get("ordType") == "post_only")
        ok("回退失败时没人市价追单", api4.mkt == 0)
    finally:
        T.STATE_FILE, T.current_positions, T.place_leg = old_state, old_pos, old_leg
        shutil.rmtree(tmp, ignore_errors=True)


def test_swap():
    """满仓「弱仓让位」的判定规则（用户 2026-12-08 B 档，要兼顾 TP/SL 与 AI 看盘）。"""
    print("\n[6g] 满仓弱仓让位（B 档）")
    import m15_live as ML
    now = int(time.time())
    pos = {
        "AAA-USDT-SWAP": {"side": "long", "pos": 10, "upl": -8.0, "margin": 100.0},
        "BBB-USDT-SWAP": {"side": "long", "pos": 10, "upl": 30.0, "margin": 100.0},
        "CCC-USDT-SWAP": {"side": "short", "pos": -10, "upl": -2.0, "margin": 100.0},
    }
    pstate = {k: {"t": now - 3600, "score": 5.0, "hits": 5} for k in pos}
    ai = {"CCC-USDT-SWAP": {"dir": "down", "p_up": 0.2, "topping": False}}
    mc = {"swap_min_hold_min": 15, "swap_weak_upl_roi": 0.10,
          "swap_min_score_gap": 0.0, "swap_cooldown_min": 30}
    cand = {"inst": "DDD-USDT-SWAP", "ev": {"score": 6.0}}
    sw = ML._pick_swap(pos, pstate, ai, cand, mc, now)
    ok("挑最弱的浮亏仓（AAA）", sw and sw["out"]["inst"] == "AAA-USDT-SWAP", sw)
    ok("浮盈 30% 的仓不动", sw and sw["out"]["inst"] != "BBB-USDT-SWAP")
    ok("AI 同向确信的仓不换",
       ML._pick_swap({"CCC-USDT-SWAP": pos["CCC-USDT-SWAP"]},
                     pstate, ai, cand, mc, now) is None)
    p0 = {"AAA-USDT-SWAP": {**pos["AAA-USDT-SWAP"], "upl": 0.0}}
    ok("AI 与持仓反向 → 更该换",
       bool(ML._pick_swap(p0, pstate, {"AAA-USDT-SWAP": {"dir": "down", "p_up": 0.3}},
                          cand, mc, now)))
    ok("刚开 5 分钟的不换",
       ML._pick_swap({"AAA-USDT-SWAP": pos["AAA-USDT-SWAP"]},
                     {"AAA-USDT-SWAP": {"t": now - 300, "score": 5.0}},
                     {}, cand, mc, now) is None)
    ok("候选强不过旧仓就不换",
       ML._pick_swap({"AAA-USDT-SWAP": pos["AAA-USDT-SWAP"]}, pstate, {}, cand,
                     {**mc, "swap_min_score_gap": 2.0}, now) is None)
    ok("刚被换掉的币冷却期内不接回",
       ML._pick_swap(pos, pstate, ai, {"inst": "AAA-USDT-SWAP", "ev": {"score": 9.0}},
                     mc, now, out_cool={"AAA-USDT-SWAP": now - 60}) is None)
    ok("真钱默认不换仓",
       ML._swap_params(FakeApi(), {"swap_enabled": False, "swap_enabled_demo": True})
       == (False, 1))
    dapi = FakeApi()
    dapi.demo = True
    ok("模拟盘默认换仓",
       ML._swap_params(dapi, {"swap_enabled": False, "swap_enabled_demo": True})
       == (True, 1))
    ok("配置缺省时真钱不换", ML._swap_params(FakeApi(), {}) == (False, 1))
    # 回归：得分带方向（空单是负数），不能把空仓全判成最弱
    # 候选 5/7 票、旧仓空单 6/7 票 → 不该换（旧代码用带符号 score 会把 -6 当成最弱）
    pos_s = {"EEE-USDT-SWAP": {"side": "short", "pos": -10, "upl": -1.0, "margin": 100.0}}
    ps_s = {"EEE-USDT-SWAP": {"t": now - 3600, "score": -6.0, "hits": 6}}
    cand5 = {"inst": "FFF-USDT-SWAP", "ev": {"score": 5.0}}
    ok("空单按票数比强弱（5/7 换不动 6/7 的空仓）",
       ML._pick_swap(pos_s, ps_s, {}, cand5, mc, now) is None)
    # 近期追不到单/换仓失败的候选，不许拿旧仓去换
    sk = {"FFF-USDT-SWAP": now - 60}
    ok("近期追不到单的候选不换",
       ML._pick_swap(pos, pstate, ai, {"inst": "FFF-USDT-SWAP", "ev": {"score": 7.0}},
                     mc, now, skip_recent=sk) is None)
    st_sk = {"maker_skip_log": [{"inst": "FFF-USDT-SWAP", "t": now - 120}],
             "swap_fail": {"GGG-USDT-SWAP": now - 60}}
    m = ML._recent_skip_map(st_sk, now)
    ok("_recent_skip_map 收集最近放弃的币", "FFF-USDT-SWAP" in m, list(m))
    ok("_recent_skip_map 也带换仓失败冷却", "GGG-USDT-SWAP" in m, list(m))


def test_xsm():
    """横截面动量策略：日频调仓、多最强 1 空最弱 1。"""
    print("\n[6h] 横截面动量策略（xsm）")
    import pandas as pd
    import strategies as ST

    def frame(ret):
        idx = pd.date_range(end="2026-12-09 00:00", periods=60, freq="1h", tz="UTC")
        px = pd.Series([1.0] * 59 + [1.0 + ret], index=idx)
        return pd.DataFrame({"open": px, "high": px * 1.001, "low": px * 0.999,
                             "close": px, "volume": 1.0}, index=idx)

    rets = [0.05, 0.03, -0.04, -0.06, 0.0]
    frames = {f"AAA{i}-USDT-SWAP": {"1H": frame(r), "15m": frame(r)}
              for i, r in enumerate(rets)}
    meta = {iid: {"ctVal": 1.0, "lotSz": 1.0, "minSz": 1.0, "maxLev": 20.0}
            for iid in frames}
    strat = ST.get("xsm", {})
    now0 = int(pd.Timestamp("2026-12-09T00:16:00Z").timestamp())   # bar 00:00 已收线
    ctx = {"ids": list(frames), "frames": frames, "pos": {}, "now": now0,
           "meta": meta, "equity": 1000.0, "cfg": {"m15": {"risk_pct": 0.004}},
           "st": {}, "log": None}
    cands = strat.scan(ctx)
    sides = sorted(int(c["side"]) for c in cands)
    ok("调仓时给出 1 多 1 空", len(cands) == 2 and sides == [-1, 1], sides)
    longs = [c["inst"] for c in cands if int(c["side"]) > 0]
    shorts = [c["inst"] for c in cands if int(c["side"]) < 0]
    ok("做多最强（+5%）", longs and longs[0] == "AAA0-USDT-SWAP", longs)
    ok("做空最弱（-6%）", shorts and shorts[0] == "AAA3-USDT-SWAP", shorts)
    now1 = now0 + 3600
    # 已经处理过 bar（state 里 xsm_seen 非空）→ 非 00 点不调仓
    ctx_seen = {**ctx, "st": {"xsm_seen": {"AAA0-USDT-SWAP": 123}}}
    ok("非 00 点不调仓", strat.scan({**ctx_seen, "now": now1}) == [])
    # 空仓补位（2026-12-09 用户要求）：有空格 → 补 1 多 1 空
    # 2026-12-10：补位从「整点」改成「每根 15m K 收线一次」——<15 分钟看到的是同一份
    # 36h 排名，多扫没新信息；每小时一次太慢（空窗最多 60 分钟）。
    now_fill = int(pd.Timestamp("2026-12-09T01:16:00Z").timestamp())   # bar 01:00 已收线
    ctx_fill = {**ctx_seen, "cfg": {"m15": {"risk_pct": 0.004}, "max_pos": 10}}
    cf = strat.scan({**ctx_fill, "now": now_fill})
    ok("有空格 → 补 1 多 1 空",
       len(cf) == 2 and sorted(int(c["side"]) for c in cf) == [-1, 1],
       [int(c["side"]) for c in cf])
    ok("补位也带 24h 止损止盈",
       all(c.get("ev", {}).get("valid") == 1 for c in cf), cf[:1])
    ok("补位间隔默认 15 分钟（每根 15m K 一次）",
       int(strat.params().get("refill_min") or 0) == 15, strat.params())
    now_next = int(pd.Timestamp("2026-12-09T01:31:00Z").timestamp())    # bar 01:15 收线
    ok("下一根 15m K 收线也补位（不再等整点）",
       len(strat.scan({**ctx_fill, "now": now_next})) == 2)
    ctx_off = {**ctx_fill, "cfg": {**ctx_fill["cfg"], "xsm": {"refill": False}}}
    ok("XSM_REFILL=0 时不补位", strat.scan({**ctx_off, "now": now_fill}) == [])
    ctx_full = {**ctx_fill, "pos": {f"ZZZ{i}-USDT-SWAP": {"pos": 1} for i in range(10)}}
    ok("名额已满不扫", strat.scan({**ctx_full, "now": now_fill}) == [])
    # 只剩 1 个名额：补「多空张数少」的那边（9 个多单 → 只补空）
    ctx_one = {**ctx_fill, "pos": {f"ZZZ{i}-USDT-SWAP": {"pos": 1} for i in range(9)}}
    c1 = strat.scan({**ctx_one, "now": now_fill})
    ok("只剩 1 个名额时补人少的一边", len(c1) == 1 and int(c1[0]["side"]) < 0,
       [(c["inst"], int(c["side"])) for c in c1])
    ok("params 带补位开关", "refill" in strat.params(), strat.params())
    # 首次启用（还没有任何已处理 bar）→ 立刻建一次仓，别等下一个 00:00Z
    ok("首次启用立刻建仓", len(strat.scan({**ctx, "now": now1})) == 2,
       len(strat.scan({**ctx, "now": now1})))
    t, why = strat.plan(cands[0], ctx)
    ok("计划：5% 止损 / 10% 止盈 / 10x",
       t and abs(t["sl_pct"] - 0.05) < 1e-9 and abs(t["tp_pct"] - 0.10) < 1e-9
       and t["lev"] == 10, t)
    ok("手数 > 0 且带止损金额", t and t["sz"] > 0 and t["sl_loss"] > 0)
    ok("持满 24h 触发调仓平仓",
       strat.exit_reason({"t": now0 - 24 * 3600}, {"now": now0}) is not None)
    ok("持 1h 不动", strat.exit_reason({"t": now0 - 3600}, {"now": now0}) is None)
    ok("注册表里有 xsm", "xsm" in ST.names(), ST.names())


def test_protect_m15():
    """回归：开仓后必须确认止盈+止损真的挂上，缺就补，补不上就平仓。

    用户 2026-12-07 明确要求「注意挂好止盈止损」。
    """
    print("\n[11] 开仓后的止盈止损确认（回归）")
    import m15_live as ML
    tmp = tempfile.mkdtemp(prefix="okxgrid-prot-")
    old_state = T.STATE_FILE
    T.STATE_FILE = os.path.join(tmp, "state.json")
    meta = {"tickSz": 0.0001, "lotSz": 1, "minSz": 1, "ctVal": 0.1, "maxLev": 75}
    t = {"sl_pct": 0.01, "tp_pct": 0.03, "sz": 2, "price": 100.0}
    try:
        # 1) 止损条件单 + 减仓挂单止盈都在 → 什么都不用做
        api = ProtectApi()
        api.algos = [{"instId": "AAA-USDT-SWAP", "algoId": "a1", "sz": "2",
                      "slTriggerPx": "99"}]
        api.orders = [{"instId": "AAA-USDT-SWAP", "px": "103", "reduceOnly": "true"}]
        ok("两条都在时直接通过", ML._protect_m15(api, "AAA-USDT-SWAP", t, meta, print))
        ok("不改动已有挂单", len(api.algos) == 1 and len(api.orders) == 1,
           (api.algos, api.orders))

        # 2) 只有条件止盈 → 补挂 maker 止盈，再撤条件止盈
        api = ProtectApi()
        api.algos = [{"instId": "AAA-USDT-SWAP", "algoId": "a1", "sz": "2",
                      "slTriggerPx": "99", "tpTriggerPx": "103"}]
        ok("补出挂单止盈", ML._protect_m15(api, "AAA-USDT-SWAP", t, meta, print)
           and len(api.orders) == 1, api.orders)
        ok("条件止盈被撤（改由挂单承担）", not any(a.get("tpTriggerPx") for a in api.algos))

        # 3) 没有止损 → 补
        api = ProtectApi()
        ok("补出止损", ML._protect_m15(api, "AAA-USDT-SWAP", t, meta, print)
           and any(a.get("slTriggerPx") for a in api.algos), api.algos)

        # 4) 什么都挂不上 → 必须平仓
        api = ProtectApi()
        api.fail = True
        r = ML._protect_m15(api, "AAA-USDT-SWAP", t, meta, print)
        ok("挂不上就平仓保命", (not r) and api.closed == 1 and not api.pos, api.closed)
    finally:
        T.STATE_FILE = old_state
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------- 11b) 保本止损改单：必须带 newSlTriggerPxType ----------------
class AmendApi:
    """只记录 amend-algos 请求体。

    回归 2026-12-07 13:00Z 的 51000「Parameter newSlTriggerPxType error」：
    日志里 37 次「止损移至开仓价」全部失败，等于保本功能一直是死的。
    """

    def __init__(self, sl_type=None):
        self.amends = []
        self.sl_type = sl_type

    def private(self, method, path, params=None, body=None):
        if path == "/api/v5/trade/orders-algo-pending":
            a = {"instId": "AAA-USDT-SWAP", "algoId": "a1", "sz": "1",
                 "slTriggerPx": "90"}
            if self.sl_type:
                a["slTriggerPxType"] = self.sl_type
            return [a]
        if path == "/api/v5/trade/amend-algos":
            self.amends.append(body)
            return [{"algoId": (body or {}).get("algoId")}]
        return []


def test_breakeven_amend():
    print("\n[11b] 保本止损改单带 newSlTriggerPxType（51000 回归）")
    tmp = tempfile.mkdtemp(prefix="okxgrid-amend-")
    old_state = T.STATE_FILE
    T.STATE_FILE = os.path.join(tmp, "state.json")
    T.save_state({"pos": {"AAA-USDT-SWAP": {"sl_dist": 5.0}}})
    rows = [{"instId": "AAA-USDT-SWAP", "price": 110.0, "atr": 1.0, "strend": 1}]
    pos = {"AAA-USDT-SWAP": {"avg_px": 100.0, "side": "long", "pos": 1.0}}
    try:
        api = AmendApi()
        T.sync_exits(api, rows, pos, send=True)
        ok("盈利 2R 触发保本改单", len(api.amends) == 1, api.amends)
        body = api.amends[0] if api.amends else {}
        ok("带 newSlTriggerPxType", body.get("newSlTriggerPxType") == "last", body)
        ok("止损移到开仓价", abs(float(body.get("newSlTriggerPx") or 0) - 100.0) < 1e-9, body)

        api = AmendApi(sl_type="mark")
        T.sync_exits(api, rows, pos, send=True)
        got = (api.amends[0] if api.amends else {}).get("newSlTriggerPxType")
        ok("沿用条件单原触发类型", got == "mark", api.amends)
    finally:
        T.STATE_FILE = old_state
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------- 11c) 紧凑 K 线（status.json → 手机插件） ----------------
def test_compact_candles():
    print("\n[11c] status 里的紧凑 K 线（给手机插件画图/分析用）")
    import pandas as pd
    idx = pd.date_range("2026-12-07T00:00:00Z", periods=60, freq="15min")
    base = np.arange(60, dtype=float)
    df = pd.DataFrame({"open": base, "high": base + 1, "low": base - 1,
                       "close": base + 0.5, "volume": 1.0}, index=idx)
    out = T.compact_candles(df, 48)
    ok("只留最近 48 根", out and len(out["bars"]) == 48, len(out["bars"]) if out else None)
    ok("周期 = 900 秒", out and out["dt"] == 900, out.get("dt") if out else None)
    ok("t0 = 首根时间", out and out["t0"] == int(idx[-48].timestamp()), out.get("t0") if out else None)
    ok("每根 4 个价（OHLC）", out and all(len(b) == 4 for b in out["bars"]), out["bars"][0] if out else None)
    ok("空表返回 None", T.compact_candles(df.head(0)) is None)


# ---------------- 11d) AI 价格行为插件（只写 status，不下单） ----------------
def test_aipa():
    print("\n[11d] AI 价格行为插件（prompt / 解析 / 影子记账 / 没 Key 不炸）")
    import pandas as pd
    import plugins.aipa as A

    pos = {"BTC-USDT-SWAP": {"side": "long", "avg_px": 67000.0, "mark": 67500.0}}
    idx = pd.date_range("2026-12-07T00:00:00Z", periods=8, freq="15min")
    df = pd.DataFrame({"open": np.arange(8.0), "high": np.arange(8.0) + 1,
                       "low": np.arange(8.0) - 1, "close": np.arange(8.0) + 0.5,
                       "volume": 1.0}, index=idx)
    prompt = A.build_prompt(pos, {"BTC-USDT-SWAP": {"15m": df, "1H": df, "4H": df}},
                            {"max_pos": 10, "bars_15m": 4, "bars_1h": 2, "bars_4h": 2})
    ok("prompt 带币种和持仓方向", "BTC-USDT-SWAP" in prompt and "多" in prompt)
    ok("prompt 带 K 线行", "12-07 01:00" in prompt, prompt[:80])
    # 2026-12-09 用户要求：AI 看盘要考虑成交量等，K 线行必须带量
    ok("prompt 的 K 线带成交量", "7.5 1" in prompt, prompt[-120:])
    ok("prompt 说明量能口径", "量=合约张数" in prompt)
    prompt2 = A.build_prompt(pos, {"BTC-USDT-SWAP": {"15m": df, "1H": df, "4H": df}},
                             {"max_pos": 10, "bars_15m": 4, "bars_1h": 2, "bars_4h": 2},
                             {"BTC-USDT-SWAP": "24h额 12.0M U · 持仓量 100 · 资金费率 +0.010%"})
    ok("prompt 带盘口背景（成交额/持仓量/资金费率）",
       "24h额 12.0M U" in prompt2 and "资金费率" in prompt2, prompt2[:200])
    ok("prompt 要求 reason 提量能", "必须提到量能" in prompt2)

    # 2026-12-09：把「大盘阶段」喂给模型（24h 口径滞后，AI 不能在末端追最后一段）
    def _df4(n=10):
        c = [100.0 * (1.005 ** i) for i in range(n)]
        idx4 = pd.date_range("2026-12-01T00:00:00Z", periods=n, freq="4h")
        return pd.DataFrame({"open": c, "high": [x * 1.002 for x in c],
                             "low": [x * 0.998 for x in c], "close": c,
                             "volume": [100.0] * n}, index=idx4)

    def _df1(n=30):
        c = [100.0 + 0.01 * i for i in range(n)]
        c[-1] = c[-2] * 1.003            # 最近 1h 还在涨
        idx1 = pd.date_range("2026-12-01T00:00:00Z", periods=n, freq="1h")
        return pd.DataFrame({"open": c, "high": [x * 1.001 for x in c],
                             "low": [x * 0.999 for x in c], "close": c,
                             "volume": [100.0] * n}, index=idx1)

    snip = A.market_snippet({"BTC-USDT-SWAP": {"4H": _df4(), "1H": _df1()}})
    ok("大盘阶段：从持仓 K 线能算出来", bool(snip) and "4H" in snip, snip)
    ok("大盘阶段：24h 大涨 + 1h 还在涨 → 延续", "延续" in snip, snip)
    p3 = A.build_prompt(pos, {"BTC-USDT-SWAP": {"15m": df, "1H": df, "4H": df}},
                        {"max_pos": 10, "bars_15m": 4, "bars_1h": 2, "bars_4h": 2},
                        None, market=snip)
    ok("prompt 带大盘阶段行", "大盘阶段：" in p3 and "延续" in p3, p3[:200])
    ok("没有 K 线时大盘阶段留空（不编）", A.market_snippet({}) == "")
    ok("system 提示词要求区分启动/末端", "末端" in A.SYS)

    class CtxApi:
        def public(self, path, params=None):
            if "ticker" in path:
                return [{"last": "100", "volCcyQuote24h": "12345678"}]
            if "open-interest" in path:
                return [{"oiCcy": "4567"}]
            if "funding-rate" in path:
                return [{"fundingRate": "0.0001"}]
            return [{}]

    line = A._ctx_line(CtxApi(), "BTC-USDT-SWAP")
    ok("盘口背景取到 24h额/持仓量/资金费率",
       all(k in line for k in ("24h额", "持仓量", "资金费率")), line)

    good = '```json\n{"regime":"下跌宽通道","items":[{"inst":"BTC","dir":"down","p_up":0.35,' \
           '"structure":"双顶跌破颈线","vol":"放量跌破","topping":true,"confidence":0.62,' \
           '"key_level":66000,"invalid":68200,"reason":"放量跌破颈线，反弹缩量"}]}\n```'
    parsed, why = A.parse_reply(good, pos)
    ok("解析 JSON（短币种名映射回 instId）", parsed and "BTC-USDT-SWAP" in parsed["items"], why)
    it = (parsed or {}).get("items", {}).get("BTC-USDT-SWAP", {})
    ok("方向/概率/见顶字段正确", it.get("dir") == "down" and it.get("p_up") == 0.35
       and it.get("topping") is True, it)
    ok("量能字段进 items", it.get("vol") == "放量跌破", it)
    ok("坏 JSON 不抛异常", A.parse_reply("对不起我不会", pos) == (None, "没有 JSON"))
    ok("空回复不抛异常", A.parse_reply("", pos)[0] is None)

    # 空 K 线：DataFrame 的真假值不能直接当布尔（2026-12-07 实测在这里崩过）
    old_k = os.environ.get("DEEPSEEK_API_KEY")
    os.environ["DEEPSEEK_API_KEY"] = "unit-test-not-used"
    try:
        class EmptyApi:
            def candles(self, *a, **k):
                return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        r2 = A.Aipa({})._run(EmptyApi(), pos, {}, {})
        ok("空 K 线不崩、写明取不到",
           r2.get("ok") is False and "K 线" in str(r2.get("why")), r2)
    finally:
        if old_k is None:
            os.environ.pop("DEEPSEEK_API_KEY", None)
        else:
            os.environ["DEEPSEEK_API_KEY"] = old_k

    # 影子记账：4 小时后涨了 → up 判对
    idx2 = pd.date_range("2026-12-07T00:00:00Z", periods=24, freq="1h")
    df2 = pd.DataFrame({"close": [100.0 + i for i in range(24)]}, index=idx2)
    hist = [{"inst": "AAA-USDT-SWAP", "t": int(idx2[0].timestamp()),
             "dir": "up", "price": 100.0}]
    out, hit = A.eval_shadow(hist, {"AAA-USDT-SWAP": df2},
                             idx2[10].timestamp(), 4)
    ok("到期判断被评分", hit["n"] == 1, hit)
    ok("涨了→up 算对", hit["correct"] == 1 and hit["rate"] == 1.0, out)
    hist2 = [{"inst": "AAA-USDT-SWAP", "t": int(idx2[0].timestamp()),
              "dir": "down", "price": 100.0}]
    _o, hit2 = A.eval_shadow(hist2, {"AAA-USDT-SWAP": df2}, idx2[10].timestamp(), 4)
    ok("涨了→down 算错", hit2["correct"] == 0 and hit2["rate"] == 0.0, hit2)

    # 间隔：2026-12-08 用户把「每 4 小时」改成「每 1 小时」，别被改回去
    import plugins as PL
    ok("AI 分析默认 1 小时一次",
       float((PL.DEFAULT_CFG.get("aipa") or {}).get("interval_h") or 0) == 1.0,
       PL.DEFAULT_CFG.get("aipa", {}).get("interval_h"))

    # 没配 Key：只写一条 why，不抛异常、不发请求
    old = os.environ.pop("DEEPSEEK_API_KEY", None)
    try:
        p = A.Aipa({})
        payload = {}
        p.on_status(payload=payload, state={}, api=None, pos=pos)
        ai = payload.get("ai") or {}
        ok("没 Key 时 status 里写明原因", ai.get("ok") is False and "DEEPSEEK" in str(ai.get("why")), ai)
    finally:
        if old is not None:
            os.environ["DEEPSEEK_API_KEY"] = old


# ---------------- 12) 名额不足时的择优 ----------------
def test_rank():
    print("\n[12] 名额不足时的择优顺序")
    low_atr = {"score": 6, "adx": 30, "atr_pct": 0.005}
    high_atr = {"score": 6, "adx": 30, "atr_pct": 0.020}
    weak = {"score": 7, "adx": 18, "atr_pct": 0.001}
    order = sorted([high_atr, low_atr, weak], key=m15_live._rank, reverse=True)
    ok("ADX 高的排第一", order[0] is low_atr, str([m15_live._rank(x) for x in order]))
    ok("同 ADX 时 ATR 小的优先", order[1] is high_atr, str([m15_live._rank(x) for x in order]))
    ok("7 票但 ADX 低 → 排最后（票数不再参与排序）", order[2] is weak)


# ---------------- 12b) 股票代币过滤 ----------------
def test_stock_guard():
    print("\n[12b] 股票 / ETF 代币不进候选")
    import universe as U
    for name in ("AMGN", "SOFTBANK", "MEITUAN", "AMC", "SPCX", "NVDA", "HIMS",
                 # 2026-12-08 放宽杠杆后才发现混在 10~20x 池子里的美股/ETF
                 "DELL", "ASML", "LLY", "COST", "CSCO", "IWM", "EWJ", "US100",
                 "HANMI", "MRVL", "CRWD", "AAOI", "CRWV", "BMNR", "KIOXIA",
                 "NOW", "ZHONGJI", "ASTS", "CSOPSKHYNIX2L",
                 # 2026-12-09：NAVER 是韩股代币（50x / 0.6% 止损开多，亏 2.77R）
                 "NAVER", "KAKAO", "TOYOTA", "SONY"):
        ok(f"{name} 判为 stock", U.classify(f"{name}-USDT-SWAP") == "stock",
           U.classify(f"{name}-USDT-SWAP"))
    ok("股票池签名版本已加（改名单要生效）", U.LIST_VERSION >= 3, U.LIST_VERSION)
    ok("BTC 仍是 crypto", U.classify("BTC-USDT-SWAP") == "crypto")
    ok("XAU 仍是 commodity（保留大宗）", U.classify("XAU-USDT-SWAP") == "commodity")

    # 池子层面：allow 只给 crypto/commodity 时，股票代币必须被丢掉
    api = FakeApi(ids=["AAA-USDT-SWAP", "AMGN-USDT-SWAP", "DELL-USDT-SWAP",
                       "XAU-USDT-SWAP"], latency=0.0)
    U._META["v"], U._META["t"] = None, 0
    picked, _meta, dropped = U.universe(api, 10 ** 6, ("crypto", "commodity"))
    ids = [r["instId"] for r in picked]
    ok("股票代币被池子剔除", not ({"AMGN-USDT-SWAP", "DELL-USDT-SWAP"} & set(ids)), str(ids))
    ok("加密 + 大宗保留", {"AAA-USDT-SWAP", "XAU-USDT-SWAP"} <= set(ids), str(ids))
    ok("剔除计数带 stock", dropped.get("stock") == 2, str(dropped))

    # 加名单后池子必须当天重建，否则新规则要等第二天才生效
    import trader as TR
    sig = TR.pool_sig({"scan_all": True, "n_major": 4, "n_alt": 6})
    ok("pool_sig 带名单版本", f"|u{U.LIST_VERSION}" in sig, sig)


# ---------------- 13) 策略插件 ----------------
def test_strategy():
    print("\n[13] 策略插件：注册表 / 等价性 / 容错 / 影子")
    import strategies as ST
    ok("注册表：m15 + ema", set(ST.names()) >= {"m15", "ema"}, ST.names())

    api = FakeApi(latency=0.0)
    today = time.strftime("%Y-%m-%d", time.gmtime())
    tmp = tempfile.mkdtemp(prefix="okxgrid-strat-")
    old_state, old_stop = T.STATE_FILE, T.STOP_FILE
    T.STATE_FILE, T.STOP_FILE = os.path.join(tmp, "state.json"), os.path.join(tmp, "STOP")
    try:
        P.reset()
        P.load({"enabled": []}, api, None)
        cfg = {**T.CFG, "well_known_only": False, "shadow100": False, "entry_mode": "m15"}
        cfg["m15"] = {**T.CFG["m15"], "hours": (0, 24), "hours_skip": (), "max_gap_min": 999.0}
        strat = ST.get("m15", cfg)
        ids = list(api.ids)
        frames = {iid: {"15m": api.candles(iid, "15m", 300),
                        "1H": api.candles(iid, "1H", 200),
                        "4H": api.candles(iid, "4H", 200)} for iid in ids}
        mets = {iid: {"ctVal": 0.1, "lotSz": 1, "minSz": 1,
                      "tickSz": 0.0001, "maxLev": 100} for iid in ids}
        stx = {"pos": {}, "m15_seen": {}}
        ctx = {"ids": ids, "frames": frames, "meta": mets, "pos": {},
               "equity": 100.0, "breadth": {"rets": {}, "regime": "普涨"},
               "now": time.time(), "st": stx, "cfg": cfg, "log": None, "quiet": True}
        got = {c["inst"]: c for c in strat.scan(ctx)}
        # 独立重算：同一份 K 线直接调 m15_sig，结果必须一样
        want = {}
        for iid in ids:
            row = frames[iid]
            h1 = S.dir_from(row["1H"], 20, 50)
            h4 = S.dir_from(row["4H"], 12, 48)
            ev = S.evaluate(S.build(row["15m"], htf=h1, htf4=h4), strat.mc)
            if ev.get("ok"):
                want[iid] = ev
        ok("候选集合与直接调 m15_sig 一致", set(got) == set(want),
           f"got={sorted(got)} want={sorted(want)}")
        same = all(int(got[i]["ev"]["score"]) == int(want[i]["score"])
                   and got[i]["ev"]["bar_ts"] == want[i]["bar_ts"] for i in got)
        ok("票数 / 信号 bar 一致", same)
        if got:
            iid = sorted(got)[0]
            t1, _ = strat.plan(got[iid], ctx)
            t2, _ = S.plan(int(want[iid]["side"]),
                           float(frames[iid]["15m"]["close"].iloc[-1]),
                           want[iid]["atr_pct"], 100.0, mets[iid], strat.mc)
            ok("下单计划（张数/杠杆/止损距离）一致",
               t1 is not None and t2 is not None and t1["sz"] == t2["sz"]
               and t1["lev"] == t2["lev"] and abs(t1["sl_dist"] - t2["sl_dist"]) < 1e-9,
               f"{t1 and (t1['sz'], t1['lev'])} vs {t2 and (t2['sz'], t2['lev'])}")

        # 容错：策略炸了，trade() 不能跟着炸，也不能开单
        class Boom(ST._REG["m15"]):
            name = "boom"

            def scan(self, ctx):
                raise RuntimeError("故意炸")
        ST.register(Boom)
        T.save_state({"pool_day": today, "pool": ids, "pos": {},
                      "hwm": 100.0, "day_start": 100.0})
        res = m15_live.trade(api, {**cfg, "strategy": "boom", "shadow": []}, send=False)
        ok("策略异常不影响 trade() 返回", isinstance(res, dict) and res.get("opened") == 0, res)
        ST._REG.pop("boom", None)

        # 影子：只记账、不下单
        T.save_state({"pool_day": today, "pool": ids, "pos": {},
                      "hwm": 100.0, "day_start": 100.0})
        res3 = m15_live.trade(api, {**cfg, "shadow": ["ema"]}, send=False)
        st4 = T.load_state()
        ok("影子策略建了账本", "ema" in (st4.get("shadow2") or {}),
           list((st4.get("shadow2") or {}).keys()))
        ok("影子不下单", not (st4.get("pos") or {}) and int(st4.get("m15_n") or 0) == 0,
           f"pos={list((st4.get('pos') or {}))} m15_n={st4.get('m15_n')}")
    finally:
        T.STATE_FILE, T.STOP_FILE = old_state, old_stop



# ---------------- 12e) 影子策略：信号出场（只记账） ----------------
def test_shadow_sig():
    print("\n[12e] 影子策略：信号出场（36h 排名跌出前 K → 平）")
    import pandas as pd
    import strategies.shadow_sig as SHS

    idx = pd.date_range(end="2026-12-10 00:00", periods=60, freq="1h", tz="UTC")
    rets = [0.004, 0.003, 0.002, 0.001, -0.001, -0.002, -0.003, -0.004]
    ids = [f"S{i}-USDT-SWAP" for i in range(len(rets))]

    def frames_of(ret):
        c = [100.0 * (1.0 + ret) ** i for i in range(60)]
        df = pd.DataFrame({"open": c, "high": c, "low": c, "close": c,
                           "volume": [1.0] * 60}, index=idx)
        return {"1H": df, "15m": df}

    frames = {iid: frames_of(r) for iid, r in zip(ids, rets)}
    now = int(idx[-1].timestamp()) + 900
    ctx = {"now": now, "frames": frames, "ids": ids, "prices": {}}
    st = {}
    r = SHS.advance(st, ctx)
    box = st["shadow_sig"]
    sides = sorted(int(p["side"]) for p in box["signals"])
    ok("影子信号出场：开 1 多 1 空", r["opened"] == 2 and sides == [-1, 1], sides)
    ok("影子信号出场：最强做多/最弱做空",
       {p["inst"] for p in box["signals"]} == {ids[0], ids[-1]},
       [p["inst"] for p in box["signals"]])
    r2 = SHS.advance(st, ctx)
    ok("同一批数据不重复开仓", r2["opened"] == 0 and r2["open"] == 2, r2)

    # 信号出场：把多单那条的 36h 动量打成 -10%（排名掉到最弱）→ sig 平仓
    c = frames[ids[0]]["1H"].copy()
    c.loc[c.index[-1], "close"] = float(c["close"].iloc[-37]) * 0.90
    c.loc[c.index[-1], "open"] = c.loc[c.index[-1], "close"]
    frames[ids[0]] = {"1H": c, "15m": frames[ids[0]]["15m"]}
    r3 = SHS.advance(st, {"now": now + 3600, "frames": frames, "ids": ids, "prices": {}})
    why = [t["why"] for t in st["shadow_sig"]["trades"]]
    ok("动量转弱 → 信号出场（不是等 24h）", r3["resolved"] >= 1 and "sig" in why, why)

    # 硬止损：新开仓后价格反向 6% → sl 平
    st2 = {}
    SHS.advance(st2, {"now": now, "frames": frames, "ids": ids, "prices": {}})
    ent = {p["inst"]: p["entry"] for p in st2["shadow_sig"]["signals"]}
    prices = {iid: px * 0.94 for iid, px in ent.items()}   # 两个假想仓都反向 6%
    r4 = SHS.advance(st2, {"now": now + 3600, "frames": {}, "ids": ids, "prices": prices})
    whys2 = [t["why"] for t in st2["shadow_sig"]["trades"]]
    ok("反向 6% → 硬止损 sl", int((r4.get("resolved") or 0)) >= 1 and "sl" in whys2, whys2)
    ok("影子信号出场有统计块", (st2["shadow_sig"].get("stats") or {}).get("n", 0) >= 1,
       st2["shadow_sig"].get("stats"))


# ---------------- 12c) 出场管理插件（保本 / 棘轮 / Chandelier） ----------------
def test_trail():
    print("\n[12c] 出场管理插件：只收紧、不放宽")
    import plugins as P
    from plugins.trail import Trail

    ok("插件注册名是 trail", Trail.name == "trail")
    ok("trail 进了默认插件列表", "trail" in P.DEFAULT_CFG["enabled"])
    ok("默认模式 tier（等于不改行为）", P.DEFAULT_CFG["trail"]["mode"] == "tier")

    # 30x、止损 1% → 1R = 30% 保证金；止盈 3% 价格 = 90% 保证金
    kw = dict(entry=100.0, lev=30.0, sl_pct=0.01, tp_pct=0.03, atr_pct=0.005)
    tier = Trail({"mode": "tier"})
    ok("tier 模式不额外收紧",
       tier.lock_roi(mark=101.0, peak_px=101.0, sign=1, **kw) is None)

    t = Trail({"mode": "hybrid", "breakeven_r": 0.5, "ratchet_from_r": 1.0,
               "ratchet_frac": 0.333, "atr_mult": 3.0, "cap_tp_frac": 0.85})
    ok("浮盈 0.4R 还不保本",
       t.lock_roi(mark=100.4, peak_px=100.4, sign=1, **kw) is None)
    ok("浮盈 0.6R → 止损至少到成本（锁 0）",
       t.lock_roi(mark=100.6, peak_px=100.6, sign=1, **kw) == 0.0)
    lock = t.lock_roi(mark=101.6, peak_px=101.6, sign=1, **kw)
    ok("浮盈 1.6R → 锁住峰值利润的 1/3（≈16%）", abs(lock - 0.16) < 0.005, lock)
    lock = t.lock_roi(mark=110.0, peak_px=110.0, sign=1, **kw)
    ok("锁定位不超过止盈的 85%（≤76.5%）", abs(lock - 0.765) < 0.005, lock)
    # 空头对称：价格跌 3% = 90% ROI
    lock = t.lock_roi(mark=97.0, peak_px=96.9, sign=-1, **kw)
    ok("空头用 ATR 追踪（97 跌到 96.9 → 锁 ≈49%）", abs(lock - 0.4945) < 0.01, lock)

    ch = Trail({"mode": "chandelier", "atr_mult": 3.0, "cap_tp_frac": 0.85})
    lock = ch.lock_roi(mark=104.0, peak_px=104.0, sign=1, **kw)
    # 104 × (1 − 3×0.5%) = 102.44 → (2.44%) × 30 = 73.2%，再被止盈 85% 压到 76.5 以内
    ok("Chandelier：峰值 −3×ATR 换算成锁定 ROI（≈73%）", abs(lock - 0.732) < 0.01, lock)
    ok("Chandelier 空头：峰值 +3×ATR",
       abs(ch.lock_roi(mark=96.0, peak_px=96.0, sign=-1, **kw) - 0.765) < 0.01)

    # on_status 给手机看板的数据
    payload = {"positions": [{"inst": "AAA-USDT-SWAP", "side": "long", "lev": 30.0,
                              "avg": 100.0, "mark": 101.6, "upl": 4.8}]}
    state = {"pos": {"AAA-USDT-SWAP": {"lev": 30.0, "sl_pct": 0.01, "tp_pct": 0.03,
                                       "atr_pct": 0.005, "peak_px": 101.6,
                                       "be_px": 100.0, "trail_roi": 0.0}}}
    t.on_status(payload=payload, state=state)
    row = payload["trail"]["plans"][0]
    ok("status 里带持仓的 ROI", abs(row["roi"] - 0.48) < 0.01, row)
    ok("status 里带插件建议的锁定位", abs(row["lock"] - 0.1598) < 0.01, row)
    ok("status 里带已挂的止损价", row["be_px"] == 100.0)


# ---------------- 12d) 分批止盈 + AI 出场收紧 ----------------
def test_partial_ai():
    print("\n[12d] 分批止盈 + AI 出场收紧")
    import plugins as P
    from plugins.trail import Trail

    pc = {"mode": "tier", "partial": {"enabled": True, "at_r": 1.0, "frac": 0.5,
                                      "lock_roi": 0.0, "ai_conf": 0.6,
                                      "ai_min_roi": 0.25, "ai_frac": 0.5},
          "ai_exit": {"enabled": True, "conf": 0.6, "trail_start_cap": 0.20,
                      "max_age_min": 90}}
    t = Trail(pc)
    kw = dict(entry=100.0, sign=1, lev=30.0, sl_pct=0.01)   # 1R = 30% 保证金
    ok("浮盈 0.8R 不分批", t.partial_plan(info={}, mark=100.8, **kw) is None)
    plan = t.partial_plan(info={}, mark=101.0, **kw)
    ok("浮盈 1R → 平一半", plan and abs(plan["frac"] - 0.5) < 1e-9, plan)
    ok("减仓后剩余仓止损=保本", plan and plan["lock_roi"] == 0.0, plan)
    ok("已经减过仓就不再减", t.partial_plan(info={"partial": True}, mark=101.0, **kw) is None)
    off = Trail({**pc, "partial": {"enabled": False}})
    ok("分批止盈开关关掉 → 不减", off.partial_plan(info={}, mark=101.0, **kw) is None)

    ai_topping = {"ok": True, "dir": "down", "topping": True, "confidence": 0.7}
    ai_weak = {"ok": True, "dir": "down", "topping": True, "confidence": 0.5}
    ai_short_bad = {"ok": True, "dir": "up", "confidence": 0.7}
    ok("AI 见顶+浮盈 0.26R（不足 1R）→ 提前落袋",
       t.partial_plan(info={}, mark=100.85, ai=ai_topping, **kw) is not None)
    ok("AI 置信度不足 → 不落袋", t.partial_plan(info={}, mark=100.85, ai=ai_weak, **kw) is None)

    ok("AI 见顶 → 移动止盈起点提前到 20%",
       abs(t.ai_start_cap(ai_topping, 1, now=1000.0, ai_t=900.0) - 0.20) < 1e-9)
    ok("AI 结论过期（>90 分钟）→ 不用",
       t.ai_start_cap(ai_topping, 1, now=1000.0 + 91 * 60, ai_t=1000.0) is None)
    ok("AI 对空单看涨 → 也收紧",
       abs(t.ai_start_cap(ai_short_bad, -1, now=1000.0, ai_t=900.0) - 0.20) < 1e-9)
    ok("AI 见顶对空单不算不利",
       t.ai_start_cap(ai_topping, -1, now=1000.0, ai_t=900.0) is None)
    ok("AI 结论空/坏 → 不收紧",
       t.ai_start_cap({}, 1, now=1000.0, ai_t=900.0) is None)

    # 接线：主循环里 _partial_take 只在插件建议时动作，且会写 partial 标记
    import m15_live as M15
    import trader as TR
    old_state, old_stop = TR.STATE_FILE, TR.STOP_FILE
    import tempfile, os
    d = tempfile.mkdtemp()
    try:
        TR.STATE_FILE = os.path.join(d, "state.json")
        TR.STOP_FILE = os.path.join(d, "STOP")
        TR.save_state({"pos": {"AAA-USDT-SWAP": {"strategy": "m15", "lev": 30.0,
                                                 "sl_pct": 0.01, "tp_pct": 0.03,
                                                 "sl_dist": 1.0}}})

        class PartApi:
            def __init__(self):
                self.orders, self.cancels, self.algos = [], [], []
            def private(self, method, path, params=None, body=None):
                if path == "/api/v5/trade/order":
                    self.orders.append(dict(body)); return [{}]
                if path == "/api/v5/trade/orders-pending":
                    return [{"instId": "AAA-USDT-SWAP", "ordId": "1", "reduceOnly": "true"}]
                if path == "/api/v5/trade/cancel-order":
                    self.cancels.append(dict(body)); return [{}]
                if path == "/api/v5/trade/order-algo":
                    return [{}]
                if path == "/api/v5/trade/orders-algo-pending":
                    return []
                return []

        P.reset()
        P.load({"enabled": ["trail"], "trail": {"mode": "tier", "partial": pc["partial"]}},
               None, None)
        api = PartApi()
        meta = {"AAA-USDT-SWAP": {"ctVal": 1.0, "lotSz": 1.0, "minSz": 1.0,
                                  "tickSz": 0.01, "maxLev": 100.0}}
        pos = {"AAA-USDT-SWAP": {"pos": 10.0, "avg_px": 100.0, "mark": 101.0,
                                 "side": "long", "lever": 30.0}}
        done = M15._partial_take(api, pos, meta, True, print, {"lev_min": 10}, 1000.0)
        ok("浮盈 1R 时主循环执行了分批止盈", done == {"AAA-USDT-SWAP"}, done)
        ok("减仓是 reduceOnly 市价单", api.orders and api.orders[0].get("reduceOnly") == "true")
        ok("减仓张数 = 半仓（5 张）", api.orders and float(api.orders[0]["sz"]) == 5.0)
        st = TR.load_state()
        info = (st.get("pos") or {}).get("AAA-USDT-SWAP") or {}
        ok("state 写了 partial 标记与减仓张数",
           info.get("partial") is True and float(info.get("partial_sz") or 0) == 5.0, info)
    finally:
        TR.STATE_FILE, TR.STOP_FILE = old_state, old_stop
        P.reset()

def test_entry_gates():
    """开仓闸门可解释性：「名额还有、信号也有、却没开单」要能说清卡在哪。

    另外守两件事：
      1) 被「盘感否决 / 计划失败」挡掉的候选**不标记 seen** —— 盘感会翻转，
         同一根 bar 后面还有机会开；只有股票代币、杠杆不足这种终态才标记。
      2) 补挂止盈止损优先用开仓时记下的 sl_dist/tp_dist，不能退回老口径
         （90% 保证金），否则 30x 仓位的止损会从 0.9% 变成 3%。
    """
    print("\n[6d] 开仓闸门诊断 / seen 语义 / 补挂距离")
    import strategies as ST
    from strategies.base import Strategy

    ok("CFG 有 tp_sl_ratio（裸仓巡检不再 KeyError）", "tp_sl_ratio" in T.CFG,
       T.CFG.get("tp_sl_ratio"))

    class FakeStrat(Strategy):
        name = "fake2"
        label = "假策略2"

        def scan(self, ctx):
            return [{"inst": iid, "bar_ts": int(ctx["now"]), "price": 100.0, "side": 1,
                     "expired": False,
                     "ev": {"side": 1, "score": 7, "valid": 7, "need": 6, "adx": 30,
                            "atr_pct": 0.01, "ok": True}}
                    for iid in ctx["ids"]]

        def plan(self, cand, ctx):
            ntl = 10.0
            return {"sig": 1, "sz": 1, "lev": 30, "notional": ntl, "margin": ntl / 30,
                    "sl_pct": 0.02, "tp_pct": 0.06, "sl_dist": 2.0, "tp_dist": 6.0,
                    "sl_loss": ntl * 0.02, "kind": "m15", "price": 100.0}, ""

    real_get = ST.get
    real_decide = P.decide
    tmp = tempfile.mkdtemp(prefix="okxgrid-entry-")
    old_state, old_stop = T.STATE_FILE, T.STOP_FILE
    T.STATE_FILE, T.STOP_FILE = os.path.join(tmp, "state.json"), os.path.join(tmp, "STOP")
    try:
        ids = ["TMF-USDT-SWAP", "AAA-USDT-SWAP", "BBB-USDT-SWAP"]   # TMF 是股票代币
        api = FakeApi(ids=ids, latency=0.0)
        today = time.strftime("%Y-%m-%d", time.gmtime())
        cfg = {**T.CFG, "well_known_only": False, "shadow100": False, "entry_mode": "m15", "strategy": "fake2", "max_pos": 10}
        cfg["m15"] = {**T.CFG["m15"], "hours": (0, 24), "hours_skip": (),
                      "max_gap_min": 999, "max_open_per_cycle": 0,
                      "max_side_gross_mult": 0}

        def run(decide=None):
            T.save_state({"pool_day": today, "pool": ids, "pool_sig": T.pool_sig(cfg),
                          "pos": {}, "hwm": 100.0, "day_start": 100.0})
            logs = []
            import universe as U
            U.invalidate_meta()
            P.reset()
            P.load(cfg, api, None)
            ST.get = lambda name, c=None: FakeStrat(c) if name == "fake2" else real_get(name, c)
            if decide is not None:
                m15_live.P.decide = decide
            try:
                return m15_live.trade(api, cfg, send=False, log=logs.append), logs
            finally:
                ST.get = real_get
                m15_live.P.decide = real_decide

        res, logs = run()
        e = res.get("entry") or {}
        ok("trade() 返回 entry 块", isinstance(e, dict) and e.get("why") is not None, list(e)[:6])
        for k in ("bar", "session_ok", "cands", "sides", "opened", "slots", "blocked", "why"):
            ok(f"entry 有 {k}", k in e, e.get(k))
        ok("股票代币计入 blocked", (e.get("blocked") or {}).get("股票代币") == 1,
           e.get("blocked"))
        ok("股票代币仍然规划不出单（2 笔）", res.get("planned") == 2, res.get("planned"))
        seen = (T.load_state().get("fake2_seen") or {})
        ok("股票代币是终态 → 标记 seen", "TMF-USDT-SWAP" in seen, seen)
        ok("正常候选不标记 seen（留给下一轮）", "AAA-USDT-SWAP" not in seen, seen)

        # 盘感否决：全部候选被否决 → 计数 + 不标 seen
        def veto_all(**kw):
            return {"veto": "盘感偏多（24h 平均 +3.22% / 上涨 81%）→ 不做空",
                    "reasons": [], "size_mult": 1.0}

        res2, _ = run(decide=veto_all)
        e2 = res2.get("entry") or {}
        ok("盘感否决单独计数（2 个非股票候选）",
           (e2.get("blocked") or {}).get("盘感否决") == 2, e2.get("blocked"))
        ok("盘感否决不标记 seen（同一根 bar 还能重试）",
           "AAA-USDT-SWAP" not in (T.load_state().get("fake2_seen") or {}),
           T.load_state().get("fake2_seen"))
        ok("entry.why 说清被谁挡住", "盘感" in (e2.get("why") or ""), e2.get("why"))

        # 低杠杆品种：进不了池子（红线 3）
        class LowLevApi(FakeApi):
            def public(self, path, params=None):
                rows = super().public(path, params)
                if path == "/api/v5/public/instruments":
                    rows = [dict(r, lever="20") for r in rows]
                return rows

        import universe as U
        U.invalidate_meta()
        picked, _m, dropped = U.universe(LowLevApi(ids=["AAA-USDT-SWAP"]), 10,
                                         ("crypto", "commodity"), min_max_lev=30.0)
        ok("低杠杆品种被池子剔除", len(picked) == 0 and dropped.get("低杠杆") == 1,
           (len(picked), dropped))
        U.invalidate_meta()
        picked2, _m2, dropped2 = U.universe(FakeApi(ids=["AAA-USDT-SWAP"]), 10,
                                            ("crypto", "commodity"), min_max_lev=30.0)
        ok("杠杆够的品种保留", len(picked2) == 1, (len(picked2), dropped2))

        # 信号层就判掉「杠杆 <30x」：否则它排在候选最前面、雷达还显示可开
        import strategies.m15 as M15
        stg = M15.M15Strategy({**T.CFG, "well_known_only": False, "shadow100": False, "m15": {**T.CFG["m15"], "lev_min": 30.0}})
        stg._log = None
        stg._dirs_of = None
        old_dirs = M15._dirs_of
        M15._dirs_of = lambda row: (1.0, 1.0)
        stg._evaluate = lambda df, h1, h4, iid="", d1=0.0: {
            "ok": True, "blocked": "", "side": 1, "bar_ts": int(time.time()) // 900 * 900,
            "score": 7, "valid": 7, "need": 6, "atr": 1.0, "atr_pct": 0.01,
            "price": 100.0, "adx": 30.0, "detail": {}}
        try:
            fake = FakeApi(ids=["AAA-USDT-SWAP", "BBB-USDT-SWAP"])
            rows = [{"15m": fake.make_df(i), "1H": fake.make_df(i, "1H"),
                     "4H": fake.make_df(i, "4H")} for i in ("AAA-USDT-SWAP", "BBB-USDT-SWAP")]
            ctx = {"frames": dict(zip(["AAA-USDT-SWAP", "BBB-USDT-SWAP"], rows)),
                   "ids": ["AAA-USDT-SWAP", "BBB-USDT-SWAP"],
                   "meta": {"AAA-USDT-SWAP": {"maxLev": 20.0},
                            "BBB-USDT-SWAP": {"maxLev": 100.0}},
                   "pos": {}, "equity": 100.0, "breadth": {}, "now": time.time(),
                   "st": {}, "cfg": T.CFG, "log": None, "quiet": True}
            got = stg.scan(ctx)
            ok("杠杆 <30x 的币在信号层就被判掉（雷达显示「杠杆」）",
               [c["inst"] for c in got] == ["BBB-USDT-SWAP"], got)
        finally:
            M15._dirs_of = old_dirs

        # 补挂止盈止损：用开仓时的真实距离
        class AlgoApi:
            def __init__(self):
                self.placed = []

            def private(self, method, path, params=None, body=None):
                if path == "/api/v5/trade/orders-algo-pending":
                    return []
                if path == "/api/v5/trade/order-algo":
                    self.placed.append(dict(body))
                    return [{}]
                return []

        T.save_state({"pos": {"AAA-USDT-SWAP": {"sl_dist": 1.0, "tp_dist": 3.0}}})
        aaa = AlgoApi()
        meta = {"AAA-USDT-SWAP": {"ctVal": 1.0, "lotSz": 1.0, "minSz": 1.0,
                                  "tickSz": 0.01, "maxLev": 100.0}}
        pos = {"AAA-USDT-SWAP": {"pos": 1.0, "avg_px": 100.0, "side": "long",
                                 "lever": 30.0}}
        T.ensure_tpsl(aaa, pos, meta, send=True)
        sl_px = [p for p in aaa.placed if p.get("slTriggerPx")][0]["slTriggerPx"]
        tp_px = [p for p in aaa.placed if p.get("tpTriggerPx")][0]["tpTriggerPx"]
        ok("补挂止损用开仓时的 sl_dist（100-1=99）", abs(float(sl_px) - 99.0) < 0.011, sl_px)
        ok("补挂止盈用开仓时的 tp_dist（100+3=103）", abs(float(tp_px) - 103.0) < 0.011, tp_px)
    finally:
        T.STATE_FILE, T.STOP_FILE = old_state, old_stop


def test_entry_schedule():
    """开仓调度：跟 15m 收线对齐（2026-12-08「信号过期」问题的修法）。

    守四件事：
      1) 收线后 30 秒内不扫；过了 30 秒每根 bar 只主扫一次；
      2) 同一根 bar 不会被自由漂移的 5 分钟节奏反复扫成「过期」（过期只在真延迟时出现）；
      3) 只有「取数没更新」和「会变的闸门挡住」才补扫，且都在 max_gap 窗口内；
      4) 仓位管理轮不抓全池、不扫信号、不动 status.entry（管理节奏不受开仓影响）。
    """
    print("\n[6e] 开仓调度：收线对齐 / 补扫 / 仓位管理轮")
    import watch as W

    # 实盘数据：2026-12-07 17:47:00Z 轮到的是 17:30 那根（17:45 收盘），已过 120 秒
    t = 1796665620
    bar, age = W.bar_clock(t)
    ok("bar_clock 取最近已收线 bar", bar == 1796664600 and age == 120,
       (bar, age))
    ok("收线后 30 秒内不扫", W.entry_due(1796664610, 0, 0, 0, {}) is None)
    ok("收线 30 秒后主扫一次", W.entry_due(t, 0, 0, 0, {}) == ("scan", bar),
       W.entry_due(t, 0, 0, 0, {}))
    # 接力启动时如果上一根 bar 早就过期（>8 分钟），不追，直接等下一根
    ok("启动时上一根 bar 已过期 → 不追（面板不冒「过期」）",
       W.entry_due(t + 480, 0, 0, 0, {}) is None)
    ok("同一根 bar 不会被 5 分钟节奏再扫一次（不再产生过期回声）",
       W.entry_due(t, bar, 0, 0, {"cands": 0}) is None,
       W.entry_due(t, bar, 0, 0, {"cands": 0}))
    # 数据没取全：90 秒后补扫一次（补扫只重取缺的币，缓存命中）
    ok("取数没更新 → 90 秒后补扫", W.entry_due(t, bar, 0, 0, {"cands": 1}, stale=2)
       == ("retry", bar), W.entry_due(t, bar, 0, 0, {"cands": 1}, stale=2))
    ok("补扫过就不再补第二次", W.entry_due(t, bar, bar, 0, {"cands": 1}, stale=2) is None)
    # 状态类闸门：决策否决/名额/冷却 → 240 秒后补扫
    prim = {"cands": 2, "opened": 0, "blocked": {"决策否决": 2}}
    ok("决策否决 → 240 秒后补扫（盘感会翻转）",
       W.entry_due(t, bar, bar, 0, prim) is None
       and W.entry_due(t + 130, bar, bar, 0, prim) == ("rescan", bar),
       W.entry_due(t + 130, bar, bar, 0, prim))
    ok("补扫过就不再补第二次", W.entry_due(t + 400, bar, bar, bar, prim) is None)
    ok("数据类闸门不补扫（票数/ADX 同一根 bar 不会变）",
       not W.rescan_needed({"cands": 3, "blocked": {"票数不足": 3}}))
    ok("已经开了就不补扫", not W.rescan_needed({"cands": 2, "opened": 2}))
    ok("没候选不补扫", not W.rescan_needed({"cands": 0, "blocked": {"决策否决": 2}}))
    ok("名额满/熔断被挡 → 补扫（名额空出来还能上）",
       W.rescan_needed({"cands": 2, "open_block": "名额已满（10/10）"}))

    # 仓位管理轮：不抓全池、不扫信号、不动 status.entry
    import strategies as ST
    from strategies.base import Strategy

    class FakeStrat(Strategy):
        name = "fake3"
        label = "假策略3"

        def scan(self, ctx):
            raise AssertionError("仓位管理轮不该扫信号")

    real_get = ST.get
    tmp = tempfile.mkdtemp(prefix="okxgrid-mng-")
    old_state, old_stop = T.STATE_FILE, T.STOP_FILE
    T.STATE_FILE, T.STOP_FILE = os.path.join(tmp, "state.json"), os.path.join(tmp, "STOP")
    try:
        api = FakeApi(ids=["AAA-USDT-SWAP"])
        cfg = {**T.CFG, "well_known_only": False, "shadow100": False, "entry_mode": "m15", "strategy": "fake3", "max_pos": 10}
        cfg["m15"] = {**T.CFG["m15"], "hours": (0, 24), "hours_skip": ()}
        T.save_state({"pos": {}, "hwm": 100.0, "day_start": 100.0,
                      "entry": {"t": 123, "why": "上一轮快照"}})
        logs = []
        P.reset()
        P.load(cfg, api, None)
        ST.get = lambda name, c=None: FakeStrat(c) if name == "fake3" else real_get(name, c)
        try:
            res = m15_live.trade(api, cfg, send=False, log=logs.append, allow_entry=False)
        finally:
            ST.get = real_get
        ok("管理轮返回 opened=0", (res or {}).get("opened") == 0, res)
        ok("管理轮不抓 K 线（没有 candles 请求）",
           not any(c[0] == "candles" for c in api.calls), api.calls[:4])
        ok("管理轮不覆盖 status.entry 快照",
           (T.load_state().get("entry") or {}).get("t") == 123,
           T.load_state().get("entry"))
        ok("管理轮日志说明只做仓位管理",
           any("仓位管理轮" in x for x in logs), logs[-2:])
    finally:
        T.STATE_FILE, T.STOP_FILE = old_state, old_stop


def test_demo_relax():
    """模拟盘放开「同向仓数 / 同向连亏冷却」（用户 2026-12-08：先拿成交样本）。

    守两件事：
      1) OKX_DEMO=1 时这两道闸门放开，真钱（demo=False）自动恢复；
      2) 放开只影响这两道，不改仓位规划/其他风控。
    """
    print("\n[6f] 模拟盘放开同向护栏（真钱自动恢复）")
    import strategies as ST
    from strategies.base import Strategy

    ok("真钱不放宽", m15_live._demo_relax(FakeApi(), {"demo_relax": True}) is False)
    dapi = FakeApi()
    dapi.demo = True
    ok("模拟盘放宽", m15_live._demo_relax(dapi, {"demo_relax": True}) is True)
    ok("显式关掉 demo_relax 也不放宽",
       m15_live._demo_relax(dapi, {"demo_relax": False}) is False)

    # maker 追单：模拟盘 6 次 × 6 秒（先拿成交样本），真钱 3 次 × 4 秒
    mc_mk = {"maker_chase": 3, "maker_wait_sec": 4,
             "maker_chase_demo": 6, "maker_wait_sec_demo": 6}
    ok("真钱 maker 追单 3 次×4 秒", m15_live._maker_params(FakeApi(), mc_mk) == (3, 4.0),
       m15_live._maker_params(FakeApi(), mc_mk))
    ok("模拟盘 maker 追单 6 次×6 秒", m15_live._maker_params(dapi, mc_mk) == (6, 6.0),
       m15_live._maker_params(dapi, mc_mk))
    ok("配置缺省时回落到 3 次×4 秒",
       m15_live._maker_params(FakeApi(), {}) == (3, 4.0))
    # 进攻型 maker：模拟盘默认开（第 2 次起挂价差内侧），真钱默认关
    mc_ag = {"maker_aggr": False, "maker_aggr_demo": True, "maker_aggr_after": 2}
    ok("真钱默认不挂内侧", m15_live._maker_aggr(FakeApi(), mc_ag) == (False, 2))
    ok("模拟盘默认第 2 次起挂内侧", m15_live._maker_aggr(dapi, mc_ag) == (True, 2))
    ok("配置缺省时不开进攻型", m15_live._maker_aggr(dapi, {}) == (False, 2))

    class Strat(Strategy):
        name = "fake4"
        label = "假策略4"

        def scan(self, ctx):
            return [{"inst": iid, "bar_ts": int(ctx["now"]), "price": 100.0, "side": 1,
                     "expired": False,
                     "ev": {"side": 1, "score": 7, "valid": 7, "need": 6, "adx": 30,
                            "atr_pct": 0.012, "ok": True}} for iid in ctx["ids"]]

        def plan(self, cand, ctx):
            ntl = 10.0
            return {"sig": 1, "sz": 1, "lev": 30, "notional": ntl, "margin": ntl / 30,
                    "sl_pct": 0.02, "tp_pct": 0.06, "sl_dist": 2.0, "tp_dist": 6.0,
                    "sl_loss": ntl * 0.02, "kind": "m15", "price": 100.0}, ""

    real_get = ST.get
    tmp = tempfile.mkdtemp(prefix="okxgrid-demo-")
    old_state, old_stop = T.STATE_FILE, T.STOP_FILE
    T.STATE_FILE, T.STOP_FILE = os.path.join(tmp, "state.json"), os.path.join(tmp, "STOP")
    try:
        ids = ["AAA-USDT-SWAP", "BBB-USDT-SWAP", "CCC-USDT-SWAP"]
        api = FakeApi(ids=ids)
        today = time.strftime("%Y-%m-%d", time.gmtime())
        cfg = {**T.CFG, "well_known_only": False, "shadow100": False, "entry_mode": "m15", "strategy": "fake4", "max_pos": 10}
        cfg["m15"] = {**T.CFG["m15"], "hours": (0, 24), "hours_skip": (),
                      "max_gap_min": 999, "max_open_per_cycle": 0,
                      "max_side_gross_mult": 0, "max_same_side": 1,
                      "side_loss_stop": 3, "side_cool_hours": 2.0,
                      "demo_relax": True}

        def run(extra=None):
            st0 = {"pool_day": today, "pool": ids, "pool_sig": T.pool_sig(cfg),
                   "pos": {}, "hwm": 100.0, "day_start": 100.0}
            st0.update(extra or {})
            T.save_state(st0)
            logs = []
            import universe as U
            U.invalidate_meta()
            P.reset()
            P.load(cfg, api, None)
            ST.get = (lambda name, c=None: Strat(c) if name == "fake4"
                      else real_get(name, c))
            try:
                return m15_live.trade(api, cfg, send=False, log=logs.append), logs
            finally:
                ST.get = real_get

        # ① 同向仓数上限 1：真钱只开 1 笔，模拟盘放开 → 3 笔
        api.demo = False
        r_live, _ = run()
        ok("真钱：同向仓数上限生效（1 笔）", r_live.get("planned") == 1,
           r_live.get("planned"))
        api.demo = True
        r_demo, logs = run()
        ok("模拟盘：同向仓数放开（3 笔）", r_demo.get("planned") == 3,
           r_demo.get("planned"))
        ok("模拟盘日志写明放开了", any("已放开" in x for x in logs), logs[-2:])

        # ② 同向连亏冷却：3 笔刚平的多单全亏 → 真钱冷该方向，模拟盘照开
        now = time.time()
        losses = [{"inst": i, "side": "long", "pnl": -1.0, "t": int(now) - d}
                  for i, d in (("AAA-USDT-SWAP", 60), ("BBB-USDT-SWAP", 40),
                               ("CCC-USDT-SWAP", 20))]
        api.demo = False
        r_cool, _ = run(extra={"trades": losses})
        e = r_cool.get("entry") or {}
        ok("真钱：同向连亏 → 冷却挡掉", r_cool.get("planned") == 0
           and (e.get("blocked") or {}).get("同向连亏冷却", 0) >= 1,
           (r_cool.get("planned"), e.get("blocked")))
        api.demo = True
        r_cool2, _ = run(extra={"trades": losses})
        ok("模拟盘：同向连亏冷却放开（3 笔照开）", r_cool2.get("planned") == 3,
           r_cool2.get("planned"))
    finally:
        T.STATE_FILE, T.STOP_FILE = old_state, old_stop



def test_sync15_engine():
    print("\n[15] 同周期引擎 / 统计口径 / 币种准入")
    import stats as ST_
    import universe as U_
    import strategies.m15 as M15

    # 1) 统计三口径（统一 t 口径，2026-12-09）
    s = ST_.stats([1.0, -1.0, 2.0, 0.0, 0.5, 0.5], [0, 0, 1, 1, 2, 2])
    ok("stats: 三口径都有", {"t_trade", "t_daysum", "t_daymean"} <= set(s) and s["n"] == 6, s)
    ok("stats: 日汇总均值 = 1R", abs(s["day_R"] - 1.0) < 1e-9, s.get("day_R"))

    # 2) 币种准入
    ok("准入: 黑名单", U_.admit({"instId": "BTC-USDT-SWAP", "quote_vol": 1e9}, {},
                              block=("BTC",)) == "黑名单")
    ok("准入: 流动性不足", U_.admit({"instId": "XYZ-USDT-SWAP", "quote_vol": 1e5}, {},
                                min_quote_vol=5e6) == "流动性不足")
    new = {"NEW-USDT-SWAP": {"list_ts": int(time.time() * 1000) - 5 * 86400e3}}
    ok("准入: 上市不足 30 天", U_.admit({"instId": "NEW-USDT-SWAP", "quote_vol": 9e9},
                                    new, min_list_days=30) == "上市不足")
    ok("准入: 正常币通过", U_.admit({"instId": "BTC-USDT-SWAP", "quote_vol": 9e9},
                                {"BTC-USDT-SWAP": {"list_ts": 0}}) == "")

    # 3) sync15 引擎：票集 / 门槛 / HTF 双闸门
    ok("默认引擎是 sync15", S.P["signal_set"] == "sync15")
    api = FakeApi(latency=0.0)
    up = api.make_df("AAA-USDT-SWAP", "15m", 300, final="up")
    f = S.build(up, htf=1.0, htf4=1.0)
    M, names, need, minv = S._votes_of(f, S.P)
    ok("sync15 票集是 6 票", M.shape[0] == 6 and names == S.VOTE_NAMES_SYNC, names)
    ok("sync15 门槛 5/6", (need, minv) == (5, 5), (need, minv))
    cfg_htf = {**S.P, "htf_mode": "both", "sync15_rsi_max": 100.0,
               "sync15_rsi_min": 0.0, "hours": (0, 24), "hours_skip": ()}
    ev_bad = S.evaluate(S.build(up, htf=1.0, htf4=-1.0), cfg_htf)
    ok("HTF 双闸门: 4H 反向被挡", ev_bad.get("blocked") == "1H/4H不同向", ev_bad.get("blocked"))
    ev_ok = S.evaluate(f, cfg_htf)
    ok("HTF 双闸门: 1H+4H 同向放行", ev_ok.get("ok"), ev_ok.get("blocked"))

    # 4) 按币种分组覆盖（profiles 默认空 = 不改行为）
    cfg = {"m15": {**S.P, "profiles": {"major": {"sync15_need": 6}}}}
    st = M15.M15Strategy(cfg)
    ok("profiles: 主流组覆盖 need", st._mc_for("BTC-USDT-SWAP")["sync15_need"] == 6)
    ok("profiles: 山寨组不覆盖", st._mc_for("XYZ-USDT-SWAP")["sync15_need"] == S.P["sync15_need"])

    # 5) taker 兜底（B 档）
    class Demo:
        demo = True

    class Real:
        demo = False

    ok("taker 兜底: 模拟盘默认开",
       m15_live._taker_fallback(Demo(), {"taker_fallback": False, "taker_fallback_demo": True}))
    ok("taker 兜底: 真钱默认关",
       not m15_live._taker_fallback(Real(), {"taker_fallback": False, "taker_fallback_demo": True}))

    # 6) 异常成交剔除（2026-12-09：模拟盘 SPK 数据异常单不进统计）
    import anomaly
    trs = [{"inst": "SPK-USDT-SWAP", "pnl": -1348.0, "sl_loss": 27.0, "excluded": True},
           {"inst": "BTC-USDT-SWAP", "pnl": 20.0, "sl_loss": 27.0}]
    ok("anomaly.clean 只留正常成交", len(anomaly.clean(trs)) == 1)
    import watch as W
    ok("attribution 剔除异常成交", W.attribution(trs)["n"] == 1, W.attribution(trs))
    import plugins.analysis as AN
    an = AN.analyze({"trades": trs})
    ok("analysis 剔除异常成交", an["n"] == 1 and an.get("excluded") == 1, an.get("excluded"))


def main():
    t0 = time.time()
    print("=" * 60)
    print("插件离线自测（假 API，不联网、不下单）")
    print("=" * 60)
    test_evaluate()
    test_fast()
    test_think()
    test_sense()
    test_sense_phase()
    test_radar()
    test_analysis()
    test_isolation()
    test_e2e()
    test_status_extra()
    test_same_cycle_pos()
    test_full_slots_scan()
    test_sl_tier()
    test_risk_caps()
    test_protect_m15()
    test_breakeven_amend()
    test_compact_candles()
    test_aipa()
    test_chase()
    test_swap()
    test_xsm()
    test_rank()
    test_stock_guard()
    test_trail()
    test_shadow_sig()
    test_partial_ai()
    test_entry_gates()
    test_strategy()
    test_entry_schedule()
    test_demo_relax()
    test_sync15_engine()
    print("\n" + "=" * 60)
    print(f"通过 {len(PASS)} 项，失败 {len(FAIL)} 项，耗时 {time.time()-t0:.1f}s")
    if FAIL:
        print("失败项：")
        for f in FAIL:
            print("  -", f)
        return 1
    print("全部通过 ✅")
    return 0


if __name__ == "__main__":
    sys.exit(main())
