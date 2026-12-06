"""并发下载 15m K 线到 data15x/（data-api.binance.vision 是这台手机唯一能通的行情源）。

用法：python3 dl15.py            # 默认 12 个币，24 个月
      python3 dl15.py BTCUSDT 12 # 指定币和前 12 个月
并发 8，按币种切片；已有文件从最后时间戳续传。
"""
import gzip
import json
import os
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = "https://data-api.binance.vision/api/v3/klines"
OUT = "data15x"
STEP = 900_000
SYMS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "XRPUSDT", "BNBUSDT",
        "ARBUSDT", "WLDUSDT", "STRKUSDT", "FILUSDT", "ZKUSDT", "TRUMPUSDT"]
_lock = threading.Lock()


def get(url, tries=4):
    for a in range(tries):
        try:
            return json.loads(urllib.request.urlopen(url, timeout=25).read())
        except Exception as e:
            if a == tries - 1:
                raise
            time.sleep(1.0 + a)


def fetch_span(sym, start_ms, end_ms):
    """[start, end) 一段，逐 1000 根往后翻。"""
    out, cur = [], start_ms
    while cur < end_ms:
        url = f"{BASE}?symbol={sym}&interval=15m&limit=1000&startTime={cur}"
        data = get(url)
        if not data:
            break
        rows = [k[:11] for k in data if int(k[0]) < end_ms]
        out += rows
        last = int(data[-1][0])
        if last < cur + STEP or len(data) < 1000:
            break
        cur = last + STEP
    return out


def load_old(path):
    if not os.path.exists(path):
        return []
    with gzip.open(path, "rt") as f:
        return [ln.rstrip("\n").split(",") for ln in f if ln.strip()]


def do_sym(sym, start_ms, end_ms):
    path = f"{OUT}/{sym}_15m.csv.gz"
    old = load_old(path)
    have = int(old[-1][0]) if old else 0
    from_ms = max(start_ms, have + STEP) if old else start_ms
    if have and have >= end_ms - STEP:
        print(f"{sym}: 已最新 {len(old)} 根", flush=True)
        return
    # 把要补的区间切成 8 段并发抓
    nseg = 8
    span = max(end_ms - from_ms, 1)
    cuts = [from_ms + span * k // nseg for k in range(nseg + 1)]
    new = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(fetch_span, sym, cuts[k], cuts[k + 1]) for k in range(nseg)]
        for f in futs:
            try:
                new += f.result()
            except Exception as e:
                print(f"{sym}: 段失败 {type(e).__name__}", flush=True)
    seen = {}
    for r in old + new:
        seen[int(r[0])] = r
    rows = [seen[k] for k in sorted(seen)]
    tmp = path + ".tmp"
    with gzip.open(tmp, "wt") as f:
        for r in rows:
            f.write(",".join(str(x) for x in r) + "\n")
    os.replace(tmp, path)          # 原子替换：回测不会读到写了一半的文件
    t0 = time.strftime("%Y-%m-%d", time.gmtime(int(rows[0][0]) / 1000))
    t1 = time.strftime("%Y-%m-%d", time.gmtime(int(rows[-1][0]) / 1000))
    print(f"{sym}: {len(rows)} 根 {t0} → {t1} (+{len(new)})", flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    args = sys.argv[1:]
    syms = SYMS
    months = 24
    if args:
        maybe = [a for a in args if a.endswith("USDT")]
        if maybe:
            syms = maybe
        nums = [int(a) for a in args if a.isdigit()]
        if nums:
            months = nums[0]
    now = int(time.time() * 1000)
    end = now - (now % STEP)
    start = now - months * 30 * 86400 * 1000
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=len(syms)) as ex:
        futs = [ex.submit(do_sym, sym, start, end) for sym in syms]
        for f in futs:
            try:
                f.result()
            except Exception as e:
                print(f"失败 {type(e).__name__} {str(e)[:80]}", flush=True)
    print(f"完成 {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
