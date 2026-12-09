"""盘感滞后诊断：老口径（24h 宽度）什么时候才报「普涨」，报的时候行情还剩多少。

只读 data/ 里的 1H K 线，不联网。目的：用数字说清「普涨出来时行情已结束」有多严重，
并挑一组能早报、且能识别「末端」的阈值。
"""
import glob
import os

import numpy as np
import pandas as pd

COINS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT",
         "FILUSDT", "ARBUSDT", "WLDUSDT", "STRKUSDT", "ZKUSDT", "TRUMPUSDT"]


def load():
    out = {}
    for f in sorted(glob.glob("data/*_1h_*.csv.gz")):
        iid = os.path.basename(f).split("_1h_")[0]
        if iid not in COINS:
            continue
        df = pd.read_csv(f, usecols=["time", "close", "volume", "quote_volume"])
        df["time"] = pd.to_datetime(df["time"], utc=True)
        df = df.set_index("time").sort_index()
        df = df[~df.index.duplicated()]
        df = df[~df.index.duplicated()]
        out[iid] = df
    return out


def build(d):
    close = pd.DataFrame({k: v["close"] for k, v in d.items()}).sort_index()
    vol = pd.DataFrame({k: v["quote_volume"] for k, v in d.items()}).reindex(close.index)
    ret1 = close.pct_change(1)
    ret4 = close.pct_change(4)
    ret24 = close.pct_change(24)
    b = pd.DataFrame(index=close.index)
    b["avg24"] = ret24.mean(axis=1)
    b["up24"] = (ret24 > 0).sum(axis=1) / ret24.notna().sum(axis=1).replace(0, np.nan)
    b["avg4"] = ret4.mean(axis=1)
    b["up4"] = (ret4 > 0).sum(axis=1) / ret4.notna().sum(axis=1).replace(0, np.nan)
    b["avg1"] = ret1.mean(axis=1)
    b["up1"] = (ret1 > 0).sum(axis=1) / ret1.notna().sum(axis=1).replace(0, np.nan)
    high24 = close.rolling(24, min_periods=18).max()
    low24 = close.rolling(24, min_periods=18).min()
    rng = (high24 - low24).replace(0, np.nan)
    pos = ((close - low24) / rng).clip(0, 1)
    b["pos"] = pos.mean(axis=1)
    vr = vol / vol.rolling(24, min_periods=18).mean()
    b["volr"] = vr.median(axis=1)
    # 未来 6h 等权篮子收益（每小时调仓的近似）
    fwd = close.shift(-6) / close - 1
    b["fwd6"] = fwd.mean(axis=1)
    b["fwd12"] = (close.shift(-12) / close - 1).mean(axis=1)
    b["up36"] = (fwd > 0).sum(axis=1) / fwd.notna().sum(axis=1).replace(0, np.nan)
    return b


OLD = lambda b: (b["avg24"] >= 0.025) & (b["up24"] >= 0.65)
FAST = lambda b: (b["avg4"] >= 0.010) & (b["up4"] >= 0.70)


def episodes(mask):
    """把 bool 序列切成连续区间 [(start, end)]。"""
    m = mask.fillna(False).astype(bool).values
    out, s = [], None
    for i, x in enumerate(m):
        if x and s is None:
            s = i
        elif not x and s is not None:
            out.append((s, i - 1))
            s = None
    if s is not None:
        out.append((s, len(m) - 1))
    return out


def report(name, b, idx):
    print(f"\n=== {name} ===")
    for y0, y1 in [("2023", "2024"), ("2025", "2026")]:
        sub = b[b.index.year.astype(str).isin([y0, y1])]
        old = OLD(sub)
        print(f"  {y0}-{y1}: 老口径普涨占比 {old.mean():.1%}", end="")
        if old.sum():
            print(f" | 普涨时未来6h均值 {sub['fwd6'][old].mean():+.2%}"
                  f" 上涨占比 {sub['up36'][old].mean():.0%}")
        else:
            print()


def main():
    d = load()
    b = build(d)
    print("样本", b.index.min(), "→", b.index.max(), "共", len(b), "小时，", len(d), "个币")
    report("全部", b, b.index)

    old, fast = OLD(b), FAST(b)
    # 滞后：快口径启动 → 老口径点亮，用中位数小时数
    delays, persist = [], []
    fi = episodes(fast)
    for s, e in fi:
        window = b.iloc[s:s + 48]
        hit = window.index[OLD(window).fillna(False)]
        if len(hit):
            delays.append(int((hit[0] - b.index[s]).total_seconds() // 3600))
    for s, e in fi:
        window = b.iloc[e:e + 48]
        keep = window.index[OLD(window).fillna(False)]
        if len(keep):
            persist.append(int((keep[-1] - b.index[e]).total_seconds() // 3600))
    if delays:
        print(f"\n快口径(4H 趋势)启动 → 老口径报普涨：中位 {np.median(delays):.0f}h，"
              f"P25 {np.percentile(delays,25):.0f}h / P75 {np.percentile(delays,75):.0f}h，n={len(delays)}")
    if persist:
        print(f"快口径结束后老口径还报普涨：中位 {np.median(persist):.0f}h，"
              f"P75 {np.percentile(persist,75):.0f}h，最长 {max(persist)}h，n={len(persist)}")


if __name__ == "__main__":
    main()


def phase_stats():
    b = build(load())
    old = OLD(b)
    fast = FAST(b)
    print("\n--- 快口径(4H) vs 老口径(24h) 预测力 ---")
    for name, m in (("快口径 4H 普涨", fast), ("老口径 24h 普涨", old),
                    ("快口径不在普涨", ~fast.fillna(False))):
        s = b[m.fillna(False)]
        print(f"  {name}: n={len(s):5d} 未来6h {s['fwd6'].mean():+.2%} "
              f"未来12h {s['fwd12'].mean():+.2%} 6h上涨占比 {s['up36'].mean():.0%}")

    print("\n--- 老口径普涨时段内，按 1h 动能/位置 分桶 ---")
    for label, cond in [
        ("最近1h还在涨(avg1≥+0.2%)", b["avg1"] >= 0.002),
        ("最近1h走平(|avg1|<0.2%)", b["avg1"].abs() < 0.002),
        ("最近1h转跌(avg1≤-0.2%)", b["avg1"] <= -0.002),
        ("位置靠近24h高点(pos≥0.9)", b["pos"] >= 0.9),
        ("位置落在中段(pos<0.75)", b["pos"] < 0.75),
        ("量能萎缩(volr<0.7)", b["volr"] < 0.7),
        ("量能放大(volr≥1.3)", b["volr"] >= 1.3),
    ]:
        s = b[old & cond.fillna(False)]
        if len(s):
            print(f"  {label}: n={len(s):5d} 未来6h {s['fwd6'].mean():+.2%} "
                  f"6h上涨占比 {s['up36'].mean():.0%}")

    print("\n--- 组合相位（24h 已大涨时）---")
    late = old & ((b["avg1"] <= -0.002) | ((b["pos"] >= 0.9) & (b["avg1"] < 0.001)))
    keep = old & (b["avg1"] >= 0.002) & (b["pos"] < 0.95) & (b["volr"] >= 0.8)
    for name, m in (("末端(转跌或高位滞涨)", late), ("延续(1h同向+未过热+量能)", keep)):
        s = b[m.fillna(False)]
        print(f"  {name}: n={len(s):5d} 未来6h {s['fwd6'].mean():+.2%} "
              f"6h上涨占比 {s['up36'].mean():.0%}")
