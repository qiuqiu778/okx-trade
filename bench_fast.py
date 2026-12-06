"""加速对比：串行老路径 vs fast 插件并行路径。

用假 API + 固定网络延迟（默认 150ms，接近手机/CI 拉 OKX 的真实水平）
跑同一批币，量一遍耗时差多少。不需要网络、不下单。

跑：python3 bench_fast.py [--coins 15] [--latency 0.15]
"""
import argparse
import time

import plugins as P
from plugins_test import FakeApi


def old_path(api, ids):
    """改动前的取数方式：每个币 1H + 4H（算方向）+ 15m，全部串行。"""
    t0 = time.time()
    for iid in ids:
        d1 = api.candles(iid, "1H", 200)
        d4 = api.candles(iid, "4H", 120)
        d15 = api.candles(iid, "15m", 300)
        _ = (len(d1), len(d4), len(d15))
    return time.time() - t0


def new_path(api, ids):
    """fast 插件：一次并行抓 3 个周期。"""
    P.reset()
    P.load({"enabled": ["fast"], "fast": {"workers": 8}}, api, None)
    fast = P.get("fast")
    t0 = time.time()
    frames = fast.fetch_all(api, ids, (("15m", 300), ("1H", 200), ("4H", 120)))
    dt = time.time() - t0
    return dt, len(frames), fast.last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coins", type=int, default=15)
    ap.add_argument("--latency", type=float, default=0.15)
    args = ap.parse_args()
    ids = [f"COIN{i}-USDT-SWAP" for i in range(args.coins)]

    api = FakeApi(ids=ids, latency=args.latency)
    old = old_path(api, ids)
    api2 = FakeApi(ids=ids, latency=args.latency)
    new, n, last = new_path(api2, ids)

    req = args.coins * 3
    print(f"币种 {args.coins} 个 × 3 周期 = {req} 次请求，单次网络延迟 {args.latency*1000:.0f} ms")
    print(f"  老路径（串行） : {old:6.2f} s")
    print(f"  新路径（并行） : {new:6.2f} s   获取 {n} 个币")
    print(f"  加速           : {old/new:.1f}×   省 {old-new:.2f} s/轮")
    print(f"  并行明细       : 请求 {last['n_req']} 次，平均每次 {last['avg_req_ms']:.0f} ms，"
          f"总 {last['elapsed_ms']:.0f} ms")
    print(f"  一天按 96 根 15m bar 算，省 {96*(old-new)/60:.1f} 分钟等待")
    print("\n注意：真实环境的单次延迟是波动的（0.2~1.5s），并行收益只会比这里更大。")


if __name__ == "__main__":
    main()
