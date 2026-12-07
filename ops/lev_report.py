"""只读：打印当前池子里每个合约的最大杠杆，确认「杠杆不足」闸门还会挡谁。

用途（2026-12-08）：用户问「杠杆放宽到 10~100x 后，还会不会有杠杆不足不开仓」。
手机连不上 OKX，所以在 GitHub Actions 上跑：gh workflow run levreport.yml
"""
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import universe as U  # noqa: E402
from okx import Okx  # noqa: E402


def main():
    api = Okx()
    meta = U.swap_meta(api)
    print(f"OKX_DEMO={os.environ.get('OKX_DEMO')}  USDT 永续合约数={len(meta)}")

    pool = []
    try:
        st = json.load(open("state.json"))
        pool = st.get("pool") or []
        print(f"缓存池子 pool_day={st.get('pool_day')} sig={st.get('pool_sig')} n={len(pool)}")
    except Exception as e:
        print("没有可用的 state.json:", e)
    if not pool:
        picked, _m, dropped = U.universe(api, 10 ** 6, ("crypto", "commodity"))
        pool = [r["instId"] for r in picked]
        print(f"按规则重算池子 n={len(pool)} 过滤={dropped}")

    dist = collections.Counter()
    low = []
    for iid in pool:
        lev = float((meta.get(iid) or {}).get("maxLev") or 0)
        if lev <= 0:
            dist["无数据"] += 1
            continue
        b = ("<10" if lev < 10 else "10-19" if lev < 20 else
             "20-29" if lev < 30 else "30-49" if lev < 50 else "50+")
        dist[b] += 1
        if lev < 30:
            low.append((iid, lev, U.classify(iid)))

    print("杠杆分布：", dict(dist))
    print("maxLev<30（当前运行版本 lev_min=30 会挡）：")
    for iid, lev, c in sorted(low, key=lambda x: x[1]):
        print(f"  {iid:22} {lev:5.0f}x  {c}")
    hard = [(i, l, c) for i, l, c in low if l < 10]
    print(f"其中 <10x（改成 lev_min=10 后仍会被挡）：{len(hard)} 个")
    for iid, lev, c in hard:
        print(f"   {iid:22} {lev:5.0f}x  {c}")


if __name__ == "__main__":
    main()
