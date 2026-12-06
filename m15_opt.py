"""在部署版基础上再压榨边际：只找「扣掉真实费用后还为正」的子集。

已知事实（m15_final，12 币 2 年 ~1 万笔）：
  · 毛边际 ≈ +0.11R，往返成本 ≈ 0.09%/0.8% ≈ 0.11R —— 两者几乎完全抵消。
  · 所以唯一可能有正期望的路径是「降低成本的相对占比」：
      a) 止盈用挂单成交（maker 0.02%），往返 0.045% 而不是 0.09%
      b) 只在波动大的时候进场（R 更大，成本占比更小）
      c) 提高门槛（need 6/7），减少笔数
      d) 只做流动性好的时段（UTC 12-22 欧美盘）
"""
import time

import numpy as np
import pandas as pd

import m15_final as F
import m15_sig as S


def apply_filters(f, side, cfg):
    idx = f.index
    if cfg.get("atr_min"):
        side = np.where(f["atr_pct"].values >= cfg["atr_min"], side, 0)
    if cfg.get("atr_max"):
        side = np.where(f["atr_pct"].values <= cfg["atr_max"], side, 0)
    if cfg.get("hours"):
        hr = idx.hour.values
        ok = np.isin(hr, list(range(cfg["hours"][0], cfg["hours"][1])))
        side = np.where(ok, side, 0)
    return side


def run(data, cfg, cost, avg_days):
    allt = []
    per = {}
    for sym, (f, _d) in data.items():
        side = F.signals(f, cfg)
        side = apply_filters(f, side, cfg)
        tr = F.simulate(f, side, cfg, cost)
        allt += tr
        per[sym] = tr
    if len(allt) < 30:
        return None
    tr = sorted(allt, key=lambda x: x["ts"])
    net = np.array([t["net"] for t in tr])
    mid = tr[0]["ts"] + (tr[-1]["ts"] - tr[0]["ts"]) / 2
    a = np.array([t["net"] for t in tr if t["ts"] <= mid])
    b = np.array([t["net"] for t in tr if t["ts"] > mid])
    sd = net.std(ddof=1)
    eq, peak, dd = 1.0, 1.0, 0.0
    for t in tr:
        eq *= (1 + t["net"] / t["sl_pct"] * cfg["risk_pct"])
        peak = max(peak, eq)
        dd = min(dd, eq / peak - 1)
    posym = sum(1 for v in per.values() if len(v) >= 8 and np.mean([x["net"] for x in v]) > 0)
    return {"n": len(net), "mean": net.mean(), "win": (net > 0).mean(),
            "t": net.mean() / (sd / np.sqrt(len(net))) if sd > 0 else 0,
            "h1": a.mean() if len(a) else 0, "h2": b.mean() if len(b) else 0,
            "per_day": len(net) / avg_days, "eq": eq - 1, "dd": dd, "posym": posym}


def main():
    t0 = time.time()
    data = {}
    for sym in F.SYMS:
        df = F.load15(sym)
        if df is None or len(df) < 3000:
            continue
        data[sym] = (S.build(df), (df.index[-1] - df.index[0]).total_seconds() / 86400)
    avg_days = sum(d for _, d in data.values()) / len(data)
    print(f"{len(data)} 币，平均 {avg_days:.0f} 天", flush=True)

    base = {**S.P, "max_atr_pct": 0.03}
    variants = [
        ("部署版 need5", {}),
        ("need6", {"need": 6, "min_valid": 6}),
        ("need5+ATR>=1.0%", {"atr_min": 0.010}),
        ("need5+ATR>=1.5%", {"atr_min": 0.015}),
        ("need5+欧美盘 12-22UTC", {"hours": (12, 22)}),
        ("need6+ATR>=1.0%", {"need": 6, "min_valid": 6, "atr_min": 0.010}),
        ("need6+欧美盘", {"need": 6, "min_valid": 6, "hours": (12, 22)}),
        ("need6+ATR>=1.0%+欧美盘", {"need": 6, "min_valid": 6, "atr_min": 0.010, "hours": (12, 22)}),
        ("need5+ADX>35", {"adx_min": 35}),
        ("need6+ADX>35", {"need": 6, "min_valid": 6, "adx_min": 35}),
    ]
    rows = []
    for name, over in variants:
        cfg = {**base, **over}
        for cname, cost in (("maker+maker", 0.00045), ("maker+taker", 0.0009)):
            m = run(data, cfg, cost, avg_days)
            if m:
                rows.append({"label": f"{name} | {cname}", **m})
    df = pd.DataFrame(rows)
    df.to_csv("out/m15_opt.csv", index=False)
    cols = ["label", "n", "mean", "win", "t", "h1", "h2", "per_day", "eq", "dd", "posym"]
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\n{time.time()-t0:.0f}s → out/m15_opt.csv")


if __name__ == "__main__":
    main()
