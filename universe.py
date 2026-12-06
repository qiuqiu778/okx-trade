"""币种池：从 OKX 全市场里挑出流动性最好的 N 个 USDT 永续。

只读公开接口，不需要 Key。
"""
import json


def swap_meta(api):
    """instId -> 合约参数（ctVal 每张面值、lotSz 步长、minSz 最小张数、tickSz 报价精度）"""
    rows = api.public("/api/v5/public/instruments", {"instType": "SWAP"})
    out = {}
    for d in rows:
        if not d["instId"].endswith("-USDT-SWAP"):
            continue
        if d.get("state") != "live":
            continue
        try:
            out[d["instId"]] = {
                "ctVal": float(d["ctVal"]),
                "lotSz": float(d["lotSz"]),
                "minSz": float(d["minSz"]),
                "tickSz": float(d["tickSz"]),
                "maxLev": float(d.get("lever") or 100),
            }
        except (KeyError, ValueError):
            continue
    return out


def rank_by_volume(api, meta):
    """按 24 小时成交额（USDT）从大到小排序。

    永续的 tickers 里 volCcy24h 是「币本位成交量」，
    乘最新价才是 USDT 口径的成交额。
    """
    ticks = api.public("/api/v5/market/tickers", {"instType": "SWAP"})
    rows = []
    for t in ticks:
        iid = t.get("instId", "")
        if iid not in meta:
            continue
        try:
            last = float(t.get("last") or 0)
            vol = float(t.get("volCcy24h") or 0)
        except ValueError:
            continue
        if last <= 0 or vol <= 0:
            continue
        rows.append({"instId": iid, "price": last, "quote_vol": vol * last})
    rows.sort(key=lambda r: r["quote_vol"], reverse=True)
    return rows


def universe(api, n=50):
    meta = swap_meta(api)
    ranked = rank_by_volume(api, meta)
    picked = ranked[:n]
    return picked, meta


if __name__ == "__main__":
    from okx import Okx
    api = Okx()
    picked, meta = universe(api, 50)
    print(f"全市场 USDT 永续 {len(meta)} 个，成交额前 50：")
    for i, r in enumerate(picked[:10], 1):
        print(f"{i:2d}. {r['instId']:20} {r['price']:>12,.4f}  "
              f"24h {r['quote_vol']/1e6:>10,.0f} 百万 USDT")
    print("...")
