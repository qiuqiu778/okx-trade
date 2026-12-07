"""负期望排查：用实盘同一份 m15_sig 投票 + m15_final 的成交模拟，扫配置变体。

目的（2026-12-08，用户问「解决负期望」）：
  实盘 2026-12-07 的回测是 −3.57bp/笔（5 票 + 1H或4H + 100 币），今天实盘的 19 笔
  也是 2 胜 / 平均 −0.84R。这个脚本回答三件事：
    1) 在 12 币 2 年真实 15m 上，把「方向过滤 / 时段 / 门槛 / 止损宽度 / 币种过滤」
       逐个换掉，净期望能不能从负转正？前后半段是否同号（防样本内挑出来的花瓶）？
    2) 成本占比有多致命：止损距离 0.8% 时 9bp 成本 = 0.11R，止损 2% 时只有 0.045R。
       所以「少交易、止损更宽、只做流动性好的时段」大概率比「调指标」有效。
    3) 当前实盘配置（need=6/6、1H或4H、skip 22/23/01/13）在这份数据上到底多少。

口径和 m15_final 完全一致：只用已收线 bar、入场 = 下一根开盘、同一根 bar 两边都打到
按先打止损算、往返成本按名义百分比扣。跑：python3 bt_expect.py
"""
import time

import numpy as np
import pandas as pd

import m15_final as F
import m15_sig as S

# ===== 实盘当前参数（trader.CFG["m15"] / m15_sig.P）=====
LIVE = {
    "need": 6, "min_valid": 6, "adx_min": 12.0, "vol_min": 1.2, "adx_vote": 25.0,
    "htf_mode": "either", "hours": (0, 24), "hours_skip": (22, 23, 1, 13),
    "sl_mult": 3.5, "sl_lo": 0.006, "sl_hi": 0.020, "tp_r": 3.0, "hold_bars": 96,
    "max_atr_pct": 0.03,
}


def btc_dir(data):
    """BTC 4H 方向（只用已收线），拿来测「只做和大盘同向」的过滤。"""
    btc = data.get("BTCUSDT")
    if btc is None:
        return {}
    f, _ = btc
    # htf4 已经是 4H EMA12/48 的 sign 且 shift(1)，直接拿
    return {sym: f["htf4"].reindex(f2.index, method="ffill").fillna(0).values
            for sym, (f2, _) in data.items()}


def signals(f, cfg, btc4=None):
    """矢量版 m15_sig.evaluate：和实盘同一份投票 + 同一组闸门。"""
    M = S.vote_matrix(f, vol_min=cfg.get("vol_min"), adx_vote=cfg.get("adx_vote"))
    score = M.sum(axis=0)
    valid = (M != 0).sum(axis=0)
    need, mv = cfg["need"], cfg["min_valid"]
    side = np.where((score >= need) & (valid >= mv), 1,
                    np.where((score <= -need) & (valid >= mv), -1, 0)).astype(float)
    adx = f["adx"].values
    ap = f["atr_pct"].values
    ok = np.isfinite(ap) & (ap > 0) & (ap <= cfg.get("max_atr_pct", 0.03)) \
        & (adx > cfg["adx_min"])
    # 最小止损距离（成本/R 的杠杆）：sl = clamp(3.5*ATR, lo, hi)
    sl = np.clip(cfg["sl_mult"] * ap, cfg["sl_lo"], cfg["sl_hi"])
    req = float(cfg.get("sl_min_req") or 0)
    if req:
        ok &= sl >= req
    if cfg.get("atr_min"):
        ok &= ap >= cfg["atr_min"]
    h1 = f["htf"].values
    h4 = f["htf4"].values
    mode = cfg.get("htf_mode") or "4h"
    if mode == "either":
        ok &= ((h1 * side > 0) | (h4 * side > 0))
    elif mode == "both":
        ok &= ((h1 * side > 0) & (h4 * side > 0))
    else:                                   # "4h"
        ok &= (h4 * side > 0)
    if btc4 is not None and cfg.get("btc4"):
        ok &= (btc4 * side > 0)
    hr = f.index.hour.values
    if cfg.get("hours_skip"):
        ok &= ~np.isin(hr, list(cfg["hours_skip"]))
    h0, h1h = cfg.get("hours") or (0, 24)
    ok &= (hr >= h0) & (hr < h1h)
    side[~ok] = 0
    return side


def one(data, cfg, cost, btc4=None):
    allt, per = [], {}
    for sym, (f, _d) in data.items():
        side = signals(f, cfg, btc4=(btc4 or {}).get(sym))
        tr = F.simulate(f, side, cfg, cost)
        allt += tr
        if tr:
            per[sym] = np.mean([t["net"] for t in tr])
    return allt, per


def main():
    t0 = time.time()
    data = {}
    for sym in F.SYMS:
        df = F.load15(sym)
        if df is None or len(df) < 3000:
            continue
        f = S.build(df)
        data[sym] = (f, (df.index[-1] - df.index[0]).total_seconds() / 86400)
        print(f"{sym}: {len(df)} 根", flush=True)
    avg_days = sum(d for _, d in data.values()) / len(data)
    btc4 = btc_dir(data)
    COST = F.COSTS["maker+taker"]          # 9bp，实盘口径
    print(f"\n币种 {len(data)}，平均 {avg_days:.0f} 天，成本 {COST*1e4:.1f}bp\n")

    variants = [
        ("A 实盘现在（6/6 1H或4H skip4）", {**LIVE}),
        ("B 只 4H 方向", {**LIVE, "htf_mode": "4h"}),
        ("C 1H 和 4H 都同向", {**LIVE, "htf_mode": "both"}),
        ("D 只 4H + 12-22", {**LIVE, "htf_mode": "4h", "hours": (12, 22),
                             "hours_skip": ()}),
        ("E 1H或4H + 12-22", {**LIVE, "hours": (12, 22), "hours_skip": ()}),
        ("F D + need7", {**LIVE, "htf_mode": "4h", "hours": (12, 22),
                         "hours_skip": (), "need": 7, "min_valid": 7}),
        ("G D + 止损≥1.2%（降成本占比）", {**LIVE, "htf_mode": "4h",
                                          "hours": (12, 22), "hours_skip": (),
                                          "sl_min_req": 0.012}),
        ("H D + 只做和 BTC 4H 同向", {**LIVE, "htf_mode": "4h", "hours": (12, 22),
                                      "hours_skip": (), "btc4": True}),
        ("I E + need7", {**LIVE, "need": 7, "min_valid": 7,
                         "hours": (12, 22), "hours_skip": ()}),
        ("J D + 波动≥1.0%", {**LIVE, "htf_mode": "4h", "hours": (12, 22),
                             "hours_skip": (), "atr_min": 0.010}),
    ]
    rows = []
    for name, cfg in variants:
        allt, per = one(data, cfg, COST, btc4)
        m = F.metrics(allt, avg_days, name)
        if not m:
            print(f"{name}: 笔数太少"); continue
        m["pos_coins"] = f"{sum(1 for v in per.values() if v > 0)}/{len(per)}"
        rows.append(m)
    df = pd.DataFrame(rows)
    cols = ["label", "n", "mean", "win", "t", "h1", "h2", "per_day", "pos_coins",
            "dd", "mon_pos"]
    for c in ("mean", "h1", "h2"):
        df[c] = df[c] * 1e4                  # 换成 bp
    print("=== 净期望（bp/笔，扣 9bp；h1/h2 = 前半/后半段）===")
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    # 成本敏感性：同一套信号，maker+maker(4.5bp) vs taker(14bp)
    print("\n=== 成本敏感性（D 配置）===")
    for cname, cost in F.COSTS.items():
        cfg = {**LIVE, "htf_mode": "4h", "hours": (12, 22), "hours_skip": ()}
        allt, _ = one(data, cfg, cost, btc4)
        m = F.metrics(allt, avg_days, cname)
        if m:
            print(f"  {cname:22} {m['n']:6d} 笔  均值 {m['mean']*1e4:+7.2f}bp  "
                  f"t={m['t']:+.2f}  前半 {m['h1']*1e4:+6.2f} 后半 {m['h2']*1e4:+6.2f}")

    # 逐币（D 配置）
    print("\n=== 逐币（D 配置，9bp）===")
    cfg = {**LIVE, "htf_mode": "4h", "hours": (12, 22), "hours_skip": ()}
    _allt, per = one(data, cfg, COST, btc4)
    for sym, v in sorted(per.items(), key=lambda kv: -kv[1]):
        print(f"  {sym:10} {v*1e4:+8.2f}bp/笔")
    print(f"\n{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
