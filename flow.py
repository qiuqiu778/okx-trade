"""交易大数据 / 订单流：持仓量、多空比、主动买卖、CVD。

价格只说明「发生了什么」，这些说明「谁在推」：

  OI（持仓量）   涨 + OI 增 = 新多进场（趋势可持续）
                 涨 + OI 减 = 空头回补（燃料烧完就掉头）
  多空比         大户账户/持仓方向；散户常和主力反着做
  主动买卖量     taker 主动买/卖，谁在吃单
  CVD            主动买卖累计差，近似资金净流入

OKX 的 rubik 接口按「币种」给数据，不是每个合约都有，所以拿不到就返回 None，
绝不编数字。主力币（BTC/ETH/SOL…）覆盖最好。

全部只读，不改任何仓位。
"""
import time

# rubik 接口支持的时间粒度
PERIOD = "5m"
CACHE_TTL = 60  # 秒
_cache = {}


def _cached(key, fn):
    now = time.time()
    hit = _cache.get(key)
    if hit and now - hit[0] < CACHE_TTL:
        return hit[1]
    try:
        val = fn()
    except Exception:
        val = None
    _cache[key] = (now, val)
    return val


def _last(rows, n=1):
    """rubik 返回按时间倒序的 [[ts, ...]]，取最近 n 条并转成数字。"""
    if not rows:
        return []
    out = []
    for r in rows[:n]:
        try:
            out.append([float(x) for x in r])
        except (TypeError, ValueError):
            continue
    return out


def open_interest(api, ccy):
    """持仓量：返回 (当前, 变化率)。变化率用最近 12 根（5m × 12 = 1 小时）。"""
    rows = _cached(("oi", ccy), lambda: api.public(
        "/api/v5/rubik/stat/contracts/open-interest-volume",
        {"ccy": ccy, "period": PERIOD}))
    vals = [r[1] for r in _last(rows, 13) if len(r) > 1]
    if len(vals) < 2 or vals[-1] <= 0:
        return None
    cur, old = vals[0], vals[-1]
    return {"oi": cur, "chg": (cur - old) / old if old > 0 else None}


def long_short(api, ccy):
    """账户多空人数比（散户口径）。>1 多头人多。"""
    rows = _cached(("ls", ccy), lambda: api.public(
        "/api/v5/rubik/stat/contracts/long-short-account-ratio",
        {"ccy": ccy, "period": PERIOD}))
    vals = [r[1] for r in _last(rows, 2) if len(r) > 1]
    return vals[0] if vals else None


def top_account_ratio(api, ccy, inst_id):
    """头部交易者账户多空比。"""
    rows = _cached(("ta", inst_id), lambda: api.public(
        "/api/v5/rubik/stat/contracts/long-short-account-ratio-contract-top-trader",
        {"ccy": ccy, "instId": inst_id, "period": PERIOD}))
    vals = [r[1] for r in _last(rows, 2) if len(r) > 1]
    return vals[0] if vals else None


def top_position_ratio(api, ccy, inst_id):
    """头部交易者持仓多空比（按仓位算，比账户数更接近真金白银）。"""
    rows = _cached(("tp", inst_id), lambda: api.public(
        "/api/v5/rubik/stat/contracts/long-short-position-ratio-contract-top-trader",
        {"ccy": ccy, "instId": inst_id, "period": PERIOD}))
    vals = [r[1] for r in _last(rows, 2) if len(r) > 1]
    return vals[0] if vals else None


def taker(api, inst_id):
    """主动买卖合约量：返回 (买, 卖, 净额占比)。CVD 的近似来源。"""
    rows = _cached(("tk", inst_id), lambda: api.public(
        "/api/v5/rubik/stat/taker-volume-contract",
        {"instId": inst_id, "period": PERIOD}))
    last = _last(rows, 1)
    if not last or len(last[0]) < 3:
        return None
    _ts, sell, buy = last[0][0], last[0][1], last[0][2]
    tot = sell + buy
    return {"buy": buy, "sell": sell,
            "net": (buy - sell) / tot if tot > 0 else None}


def snapshot(api, inst_id):
    """单个合约的完整订单流快照。拿不到的项就是 None。"""
    ccy = inst_id.split("-")[0]
    oi = open_interest(api, ccy)
    return {
        "inst": inst_id,
        "oi": oi,
        "ls_acct": long_short(api, ccy),
        "top_acct": top_account_ratio(api, ccy, inst_id),
        "top_pos": top_position_ratio(api, ccy, inst_id),
        "taker": taker(api, inst_id),
    }


def probe(api, log=print):
    """探一下这台机器能拿到哪些 rubik 数据。不能就明说，不编。"""
    tests = [
        ("OI 聚合(BTC)", "/api/v5/rubik/stat/contracts/open-interest-volume",
         {"ccy": "BTC", "period": PERIOD}),
        ("账户多空比(BTC)", "/api/v5/rubik/stat/contracts/long-short-account-ratio",
         {"ccy": "BTC", "period": PERIOD}),
        ("头部账户多空比", "/api/v5/rubik/stat/contracts/long-short-account-ratio-contract-top-trader",
         {"ccy": "BTC", "instId": "BTC-USDT-SWAP", "period": PERIOD}),
        ("头部持仓多空比", "/api/v5/rubik/stat/contracts/long-short-position-ratio-contract-top-trader",
         {"ccy": "BTC", "instId": "BTC-USDT-SWAP", "period": PERIOD}),
        ("主动买卖合约量", "/api/v5/rubik/stat/taker-volume-contract",
         {"instId": "BTC-USDT-SWAP", "period": PERIOD}),
        ("主动买卖量(币种)", "/api/v5/rubik/stat/taker-volume",
         {"ccy": "BTC", "instType": "CONTRACTS", "period": PERIOD}),
        ("持仓量汇总", "/api/v5/rubik/stat/contracts/open-interest-volume",
         {"ccy": "BTC", "period": "1H"}),
        ("公开持仓量(单合约)", "/api/v5/public/open-interest",
         {"instType": "SWAP", "instId": "BTC-USDT-SWAP"}),
    ]
    for name, path, params in tests:
        try:
            rows = api.public(path, params)
            n = len(rows) if isinstance(rows, list) else -1
            sample = rows[0] if isinstance(rows, list) and rows else None
            log(f"  [OK] {name:22} {n:4d} 行  {str(sample)[:110]}")
        except Exception as e:
            code = getattr(e, "code", "")
            log(f"  [--] {name:22} 失败 code={code} {type(e).__name__}: {str(e)[:80]}")


def oi_map(api):
    """全市场持仓量：一次请求覆盖所有 USDT 永续，按 instId 索引。"""
    rows = _cached(("oi_all",), lambda: api.public(
        "/api/v5/public/open-interest", {"instType": "SWAP"}))
    out = {}
    for r in rows or []:
        try:
            iid = r["instId"]
            if iid.endswith("-USDT-SWAP"):
                out[iid] = float(r["oi"])
        except (TypeError, ValueError, KeyError):
            continue
    return out


def oi_change(st, cur):
    """和上次快照对比，算每个币的持仓量变化率。st 里的 oi 快照会被更新。"""
    prev = ((st.get("oi") or {}).get("map") or {})
    out = {}
    for iid, v in cur.items():
        p = prev.get(iid)
        if p and p > 0:
            out[iid] = (v - p) / p
    return out


def market(api, ccy_list=("BTC", "ETH", "SOL")):
    """市场级资金流：散户多空比 vs 头部持仓多空比 + 主动买卖净额。"""
    out = {}
    for ccy in ccy_list:
        iid = f"{ccy}-USDT-SWAP"
        out[ccy] = {"ls_acct": long_short(api, ccy),
                    "top_pos": top_position_ratio(api, ccy, iid),
                    "taker": taker(api, iid)}
    return out
