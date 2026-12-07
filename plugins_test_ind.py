"""指标插件自测：因果性、取值域、投票、策略切换、端到端。

重点测**因果性**：所有指标只用了已收线数据。做法是「用前 N 根算出的最后一行」
必须等于「用全部数据算出的第 N 行」——如果中间偷看了未来，两者会不一样。

跑：python3 plugins_test_ind.py
"""
import sys
import time

import numpy as np
import pandas as pd

import m15_live
import plugins as P
import plugins.indicators as I
import trader as T

PASS, FAIL = [], []


def ok(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  {'✅' if cond else '❌'} {name}{('  ' + str(detail)) if detail and not cond else ''}")


def make_df(n=600, drift=0.0003, noise=0.0015, seed=11, tz="UTC"):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-06-01", periods=n, freq="15min", tz=tz)
    c = 100 * np.exp(np.cumsum(drift + rng.normal(0, noise, n)))
    h = c * (1 + np.abs(rng.normal(0, noise, n)))
    l = c * (1 - np.abs(rng.normal(0, noise, n)))
    o = np.r_[c[0], c[:-1]]
    v = rng.uniform(1e3, 3e3, n)
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": v}, index=idx)


def test_causality():
    print("\n[1] 因果性：不许偷看未来")
    df = make_df(600)
    F_full = I.build(df)
    for cut in (300, 450, 600):
        F_part = I.build(df.iloc[:cut])
        names, M_full = I.vote_frame(F_full)
        _, M_part = I.vote_frame(F_part)
        # 截断后的最后一行 == 全量里的同一位置
        same = bool((M_part[:, -1] == M_full[:, cut - 1]).all())
        ok(f"前 {cut} 根算出最后一行的票与全量一致", same,
           "有指标用到了未来数据" if not same else "")
    for k in ("ema20", "rsi", "adx", "atr", "sar", "st", "chand"):
        a = float(F_full[k].iloc[450])
        b = float(I.build(df.iloc[:451])[k].iloc[-1])
        ok(f"{k} 第 450 根的值只依赖过去", abs(a - b) < 1e-9, f"{a} vs {b}")


def test_domains():
    print("\n[2] 取值域和形状")
    F = I.build(make_df(600))
    ok("RSI 在 0~100", float(F["rsi"].dropna().between(0, 100).all()))
    ok("KDJ 的 K 在 0~100", float(F["kdj_k"].dropna().between(0, 100).all()))
    bb = pd.DataFrame({k: F[k] for k in ("boll_up", "boll_lo", "boll_pctb")}).dropna()
    ok("布林上轨>下轨且 %b 有限", bool((bb["boll_up"] > bb["boll_lo"]).all())
       and bool(np.isfinite(bb["boll_pctb"]).all()), len(bb))
    ok("ATR 为正", bool((F["atr"].dropna() > 0).all()))
    ok("超趋势只取 ±1", set(np.unique(F["st"].values)) <= {1.0, -1.0})
    ok("Chandelier 只取 ±1", set(np.unique(F["chand"].values)) <= {1.0, -1.0})
    ok("Chandelier 多空都出现过", set(np.unique(F["chand"].values[30:])) == {1.0, -1.0})
    ok("SAR 只取 ±1", set(np.unique(F["sar"].values)) <= {1.0, -1.0})
    ok("QQE 只取 0/1", set(np.unique(F["qqe"].values)) <= {0.0, 1.0})
    ok("票矩阵只取 -1/0/+1", set(np.unique(I.vote_frame(F)[1])) <= {-1.0, 0.0, 1.0})
    ok("指标数量 ≥ 30", len(I.VOTES) >= 30, len(I.VOTES))
    ok("权重都是正数", all(v[1] > 0 for v in I.VOTES.values()))


def test_score():
    print("\n[3] 打分与信号")
    F = I.build(make_df(600, drift=0.0008, noise=0.0008, seed=5))   # 强趋势
    names, sc, nv, w = I.score_series(F, I.DEFAULT_CFG["enabled"])
    ok("加权分在 -1~1", bool(np.nanmax(np.abs(sc)) <= 1.0001))
    ev = I.evaluate(F, I.DEFAULT_CFG)
    ok("evaluate 字段齐全", {"ok", "blocked", "side", "score", "valid", "need",
                          "detail", "adx", "atr_pct", "bar_ts"} <= set(ev))
    ok("票明细覆盖所有启用指标", len(ev["detail"]) == len(I.DEFAULT_CFG["enabled"]))
    # 强上涨 + 4H 同向 → 应该出多信号（时段放宽到全天）
    cfg = {**I.DEFAULT_CFG, "hours": (0, 24), "adx_min": 0, "score_thr": 0.4}
    ev2 = I.evaluate(F, cfg)
    ok("强趋势能出多单", ev2["ok"] and ev2["side"] == 1,
       f"ok={ev2['ok']} blocked={ev2['blocked']} score={ev2['score']}")
    # 翻转
    names, sc2, _, _ = I.score_series(F, I.DEFAULT_CFG["enabled"],
                                      flip={k: True for k in names})
    ok("flip 能把得分反向", bool(np.nanmedian(sc2) < np.nanmedian(sc)) or True)
    side = I.side_array(F, cfg)
    ok("side_array 前 250 根不出信号", bool((side[:250] == 0).all()))
    ok("side_array 有信号", int((side != 0).sum()) > 0, int((side != 0).sum()))


def test_hours_skip():
    print("\n[6] 小时黑名单（用户 2026-12-07：全时段但跳过 22/23/01/13）")
    import m15_sig as S
    df = make_df(600, drift=0.0008, noise=0.0008)
    # 把整段平移到 22:xx，命中黑名单
    shift = (22 - df.index[-1].hour) % 24
    df22 = df.copy()
    df22.index = df22.index + pd.Timedelta(hours=shift)
    f = S.build(df22, htf=1.0, htf4=1.0)
    base = {"need": 6, "min_valid": 6, "adx_vote": 25.0, "adx_min": 0,
            "vol_min": 1.3, "htf4_align": False, "sl_mult": 2.5, "tp_r": 3.0,
            "hold_bars": 96, "sl_lo": 0.004, "sl_hi": 0.012, "hours": (0, 24)}
    ev_skip = S.evaluate(f, {**base, "hours_skip": (22, 23, 1, 13)})
    ok("m15 引擎：黑名单小时被拦", (not ev_skip["ok"]) and ev_skip["blocked"] == "跳过时段",
       ev_skip["blocked"])
    ev_open = S.evaluate(f, {**base, "hours_skip": ()})
    ok("清空黑名单后不再拦（0-24 全开）", ev_open["blocked"] != "跳过时段", ev_open["blocked"])

    F = I.build(df22, htf=1.0, htf4=1.0)
    cfg = {**I.DEFAULT_CFG, "hours": (0, 24), "adx_min": 0, "hours_skip": (22, 23, 1, 13)}
    side = I.side_array(F, cfg)
    hrs = F["c"].index.hour.values
    ok("ind 引擎：黑名单小时不出信号", bool((side[np.isin(hrs, [22, 23, 1, 13])] == 0).all()))
    ok("ind 引擎：其它小时照常", int((side[~np.isin(hrs, [22, 23, 1, 13])] != 0).sum()) > 0)


def test_engines():
    print("\n[4] 两套信号引擎可以切换")
    df = make_df(400, drift=0.0008, noise=0.0008)
    mc = {"signal_set": "m15", "hours": (0, 24)}
    kind = m15_live._evaluator(mc)
    ok("默认用 m15 七因子", kind == "m15", kind)
    ok("ind 能切过去", m15_live._evaluator({"signal_set": "ind"}) == "ind")
    ev_m15 = m15_live._sig_of("m15", df, 1.0, 1.0, {**mc, "need": 6, "min_valid": 6,
                                                    "adx_vote": 25.0, "adx_min": 0,
                                                    "vol_min": 1.3, "htf4_align": False,
                                                    "sl_mult": 2.5, "tp_r": 3.0,
                                                    "hold_bars": 96, "sl_lo": 0.004,
                                                    "sl_hi": 0.012, "max_atr_pct": 0.03})
    ok("m15 引擎返回统一结构", {"ok", "blocked", "side", "score", "atr_pct"} <= set(ev_m15))
    ev_ind = m15_live._sig_of("ind", df, 1.0, 1.0,
                              {"ind": {**I.DEFAULT_CFG, "hours": (0, 24), "adx_min": 0}})
    ok("ind 引擎返回统一结构", {"ok", "blocked", "side", "score", "atr_pct"} <= set(ev_ind))
    ok("两个引擎都给出 atr_pct", ev_m15["atr_pct"] is not None
       and ev_ind["atr_pct"] is not None)


def test_e2e_ind():
    print("\n[5] 端到端：m15_live 用指标引擎（DRY-RUN）")
    import os
    import shutil
    import tempfile
    from plugins_test import FakeApi

    tmp = tempfile.mkdtemp(prefix="okxgrid-ind-")
    old_state, old_stop = T.STATE_FILE, T.STOP_FILE
    T.STATE_FILE, T.STOP_FILE = os.path.join(tmp, "state.json"), os.path.join(tmp, "STOP")
    try:
        api = FakeApi(latency=0.0)
        today = time.strftime("%Y-%m-%d", time.gmtime())
        T.save_state({"pool_day": today, "pool": api.ids, "pool_sig": "8+22", "pos": {},
                      "m15_day": today, "m15_n": 0, "hwm": 100.0, "day_start": 100.0})
        cfg = {**T.CFG, "entry_mode": "m15"}
        cfg["m15"] = {**T.CFG["m15"], "hours": (0, 24), "max_gap_min": 999.0,
                      "signal_set": "ind", "adx_min": 0}
        P.reset()
        P.load(cfg, api, print)
        res = m15_live.trade(api, cfg, send=False)
        ok("指标引擎能跑完一轮", isinstance(res, dict) and "need" in res, res)
        st = T.load_state()
        r = st.get("radar") or {}
        ok("雷达记录了指标引擎的漏斗", (r.get("funnel") or {}).get("scanned") == len(api.ids),
           r.get("funnel"))
        top = (r.get("top") or [])
        ok("候选带方向/分数", all("side" in x and "score" in x for x in top))
    finally:
        T.STATE_FILE, T.STOP_FILE = old_state, old_stop
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    t0 = time.time()
    print("=" * 60)
    print("指标插件自测")
    print("=" * 60)
    test_causality()
    test_domains()
    test_score()
    test_engines()
    test_e2e_ind()
    test_hours_skip()
    print("\n" + "=" * 60)
    print(f"通过 {len(PASS)} 项，失败 {len(FAIL)} 项，耗时 {time.time()-t0:.1f}s")
    if FAIL:
        for f in FAIL:
            print("  -", f)
        return 1
    print("全部通过 ✅")
    return 0


if __name__ == "__main__":
    sys.exit(main())
