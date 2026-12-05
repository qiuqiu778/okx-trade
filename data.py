"""行情数据层：从 Binance 公开归档拉 USDT 永续合约 K 线 + 资金费率。

为什么用 Binance 数据而不是 OKX：
  本机网络到 OKX 的 TLS 握手被重置，但 data.binance.vision 可访问。
  Binance UM(BTCUSDT) 与 OKX BTC-USDT-SWAP 都是 USDT 本位永续，
  价格走势几乎一致（分钟级套利差），对回测结论影响可忽略。
  日后接 OKX 实盘只需换执行层，策略层不用动。
"""
import io
import os
import time
import urllib.request
import zipfile

import numpy as np
import pandas as pd

BASE = "https://data.binance.vision/data/futures/um/monthly"
COLS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore",
]
UA = {"User-Agent": "Mozilla/5.0"}


def months(start="2023-01", end="2026-11"):
    s = pd.Period(start, "M")
    e = pd.Period(end, "M")
    return [str(p) for p in pd.period_range(s, e, freq="M")]


def _get(url, timeout=40, retries=3):
    last = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            return urllib.request.urlopen(req, timeout=timeout).read()
        except Exception as exc:  # 404 交给调用方判断
            last = exc
            if "404" in str(exc):
                return None
            time.sleep(1.5 * (i + 1))
    raise last


def _one_month(kind, symbol, bar, ym):
    """kind: klines | fundingRate"""
    if kind == "klines":
        name = f"{symbol}-{bar}-{ym}.zip"
        url = f"{BASE}/klines/{symbol}/{bar}/{name}"
    else:
        name = f"{symbol}-fundingRate-{ym}.zip"
        url = f"{BASE}/{kind}/{symbol}/{name}"
    blob = _get(url)
    if blob is None:
        return None
    z = zipfile.ZipFile(io.BytesIO(blob))
    raw = z.read(z.namelist()[0]).decode()
    rows = [r for r in raw.strip().split("\n")
            if r and r.split(",")[0].lstrip("-").isdigit()]
    if kind == "klines":
        data = [r.split(",")[:12] for r in rows]
        df = pd.DataFrame(data, columns=COLS)
    else:
        # fundingRate csv: calc_time,funding_interval_hours,last_funding_rate
        data = [r.split(",")[:3] for r in rows]
        df = pd.DataFrame(data, columns=["calc_time", "interval_hours", "rate"])
    return df


def load_klines(symbol="BTCUSDT", bar="1h", start="2023-01", end="2026-11",
                cache_dir="data"):
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{symbol}_{bar}_{start}_{end}.csv.gz")
    if os.path.exists(path):
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        return df

    frames, missing = [], []
    for ym in months(start, end):
        df = _one_month("klines", symbol, bar, ym)
        if df is None:
            missing.append(ym)
            continue
        df["open_time"] = df["open_time"].astype("int64")
        frames.append(df)
    if not frames:
        raise RuntimeError(f"{symbol} 没有拿到任何数据")
    if missing:
        print(f"  跳过不存在的月份: {missing[0]}..{missing[-1]} 共{len(missing)}个")

    df = pd.concat(frames, ignore_index=True)
    df["time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    for c in ["open", "high", "low", "close", "volume", "quote_volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = (df.dropna(subset=["open", "high", "low", "close"])
            .drop_duplicates("time")
            .set_index("time")
            .sort_index()[["open", "high", "low", "close", "volume", "quote_volume"]])
    df.to_csv(path)
    return df


def load_funding(symbol="BTCUSDT", start="2023-01", end="2026-11", cache_dir="data"):
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{symbol}_funding_{start}_{end}.csv.gz")
    if os.path.exists(path):
        return pd.read_csv(path, index_col=0, parse_dates=True)["rate"]
    frames = []
    for ym in months(start, end):
        df = _one_month("fundingRate", symbol, None, ym)
        if df is not None:
            frames.append(df)
    if not frames:
        return pd.Series(dtype=float)
    df = pd.concat(frames, ignore_index=True)
    df["time"] = (pd.to_datetime(df["calc_time"].astype("int64"), unit="ms", utc=True)
                    .dt.floor("h"))          # 归档里有几毫秒偏移，对齐到整点才能和 K 线匹配
    s = (df.assign(rate=pd.to_numeric(df["rate"], errors="coerce"))
           .dropna(subset=["rate"]).drop_duplicates("time", keep="last")
           .set_index("time")["rate"].sort_index())
    s.to_frame().to_csv(path)
    return s


if __name__ == "__main__":
    for sym in ["BTCUSDT", "ETHUSDT"]:
        d = load_klines(sym)
        print(f"{sym}: {len(d)} bars  {d.index[0]} -> {d.index[-1]}")
        print(d.tail(2).round(2))
