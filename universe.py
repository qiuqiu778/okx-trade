"""币种池：从 OKX 全市场里挑出流动性最好的 N 个 USDT 永续。

只读公开接口，不需要 Key。
"""
import json
import time

# 合约参数缓存：一轮扫描里 swap_meta 会被调用 3~4 次（巡检/下单/扫描各一次），
# 但这份数据一天都不变，每次重拉纯属浪费 0.5~1 秒。默认缓存 5 分钟。
_META = {"t": 0.0, "v": None}


# 大宗商品：保留（黄金、白银、铂、钯、原油、天然气、铜）
COMMODITY = {
    "XAU", "XAG", "XPT", "XPD",                      # 贵金属
    "OIL", "USOIL", "UKOIL", "CL", "BRENT", "BZ",    # 原油（BZ = 布伦特）
    "NG", "NATGAS", "GAS",                           # 天然气
    "COPPER", "HG", "ALU", "ALUMINUM", "ZINC",       # 工业金属
}

# 股票 / ETF 代币：剔除（这些标的不在 24 小时连续交易，波动和流动性跟 crypto 完全不同，
# 也不在回测样本里）
#
# 教训（2026-12-07 06:40）：这份表最初是「按常见美股 ticker 猜的」，和 OKX 实际上架的
# instId 对不上——OKX 上叫 SPCX 不叫 SPACEX、叫 SKHY 不叫 SKHYNIX。结果股票代币
# SPCX/SAMSUNG/SKHY/MU/MSTU/SNXX 混进了成交额前 100 的池子，还被开过单。
# 以后再看到池子里有「价格很高、成交额不高、代码像美股」的品种，先加进这里。
STOCK = {
    "MSTR", "NVDA", "AAPL", "TSLA", "MSFT", "AMZN", "GOOGL", "GOOG", "META",
    "AMD", "INTC", "NFLX", "BABA", "TSM", "PLTR", "COIN", "HOOD", "SPY", "QQQ",
    "SNDK", "SKHYNIX", "CRCL", "SOXS", "SOXL", "TQQQ", "SQQQ",
    "IBIT", "BITO", "FBTC", "GBTC",                  # 加密 ETF 也是股票
    "ANTHROPIC", "OPENAI", "SPACEX", "STRIPE",
    # 2026-12-07 按 OKX 实际 instId 补齐（原来是猜的名字，漏掉了）：
    "SPCX", "SAMSUNG", "SKHY", "MU", "MSTU", "SNXX",
    # 2026-12-07 07:55 线上雷达抓到的漏网（7/7 通过、ATR 0.02~0.07%）：
    "AMGN", "SOFTBANK", "MEITUAN", "AMC",
    # 2026-12-07 09:20 再从开仓日志里抓到的漏网（都是 10~20x 杠杆的 ETF/个股，
    # 在普涨里 ADX 高、ATR 低，正好被 rank(adx_desc, atr_asc) 排到最前面占掉名额）：
    "TMF", "TLT", "BRKB", "JNJ", "WMT", "EIDO", "ADBE", "SMH", "ARM", "ORCL",
    "AMAT", "GE", "TWLO", "ZM", "FLNC", "CRDO", "GPRO", "UMC", "INFQ", "HYUNDAI",
    "MURATA", "ACN", "UNH", "EWZ", "BWET", "CSOPSAMSUNG2L", "SAMSUNG2L",
    # 2026-12-07 13:30 体检从雷达候选里抓到的漏网：HIMS 是美股（Hims & Hers），
    # 不是加密；7/7 票、ADX 43、ATR 0.39%，和上面那批股票代币同一个画像。
    "HIMS",
    # 2026-12-08 01:00 放宽杠杆（lev_min 30→10）前用 ops/lev_report.py 体检发现的漏网：
    # 这一批 maxLev 只有 10~20x，之前全靠「杠杆不足」闸门挡着，一旦放开就会开单。
    # 它们全是美股 / ETF / 日韩股 / 杠杆 ETF 代币，不是 crypto。
    "ASML", "COST", "CSCO", "DELL", "LLY", "MRVL", "CRWD", "NOW", "AAOI",
    "CRWV", "BMNR", "KIOXIA", "HANMI", "ZHONGJI", "ASTS",
    "IWM", "EWJ", "US100",              # 美股 ETF / 指数
    "CSOPSKHYNIX2L", "SKHYNIX2L", "SAMSUNG3L",
    # 名字和美股 / ETF 代码撞车的（宁可错过，不做股票代币；确认是 crypto 再移出）
    "ROBO", "SLX", "NES", "CAP",
    # 2026-12-09 08:20 复盘 12-08 亏损单抓到的漏网：NAVER（韩股，Naver 122U/股）
    # 当时以 50x / 0.6% 止损开多，持有 12.6 小时亏 2.77R（-39.4U）——
    # 股票代币在韩股休市时段盘口薄，市价止损直接滑出 1.6%，止损计划失效。
    # 顺手补一批日韩/美股常见代币名（宁可错过 crypto 同名，不再踩股票代币）。
    "NAVER", "KAKAO", "LG", "LGCHEM", "SK", "POSCO", "TOYOTA", "SONY",
    "NINTENDO", "MITSUBISHI", "HONDA", "HOYA", "NIDEK", "ADVANTEST",
    "KEYENCE", "FAST", "RECRUIT", "SHISEIDO", "KDDI", "NTT", "SOFTBANK2L",
}

# 名单版本：加品种后要 +1，池子缓存签名里带着它，否则当天沿用老池子、新规则不生效
LIST_VERSION = 4
# 准入规则版本（流动性下限 / 上市时长 / 黑名单）：规则变了也要重建池子，
# 否则当天继续用按老规则选的币（2026-12-09 加）。
ADMIT_VERSION = 1


def admit(row, meta, min_quote_vol=0.0, min_list_days=0.0, block=(), now=None):
    """单币准入检查（2026-12-09：「什么币满足信号都开」的补丁）。

    返回空字符串 = 通过；否则返回被拒原因，写进池子日志和雷达归因。
      * block：币种黑名单（instId 或 base 都行，例如 "BTCUSDT"/"BTC"）
      * min_quote_vol：24h 成交额下限（USDT），薄盘币市价止损会滑点吃穿止损
      * min_list_days：上市天数下限——新币前 30 天没有足够历史，指标全在拟合初期噪音
    拿不到 listTime 的品种（老接口）跳过上市时长检查，不误杀。
    """
    iid = str(row.get("instId") or "")
    base = iid.split("-")[0].upper()
    blocks = {str(b).upper() for b in (block or ())}
    if iid in blocks or base in blocks:
        return "黑名单"
    try:
        qv = float(row.get("quote_vol") or 0.0)
    except (TypeError, ValueError):
        qv = 0.0
    if min_quote_vol and qv < float(min_quote_vol):
        return "流动性不足"
    if min_list_days:
        try:
            ts = float((meta.get(iid) or {}).get("list_ts") or 0.0)
        except (TypeError, ValueError):
            ts = 0.0
        if ts > 0:
            age_d = ((time.time() * 1000.0 if now is None else float(now)) - ts) / 86400e3
            if age_d < float(min_list_days):
                return "上市不足"
    return ""


# 主流币：市值和流动性前几档
MAJOR = {"BTC", "ETH", "SOL", "XRP", "BNB", "ADA", "TRX", "AVAX", "LINK",
         "DOT", "LTC", "BCH", "TON", "SUI", "APT"}


def is_major(inst_id):
    return inst_id.split("-")[0].upper() in MAJOR


# 知名币白名单（2026-12-12 用户要求：只做主流币和知名山寨币）
# 口径：市值/成交量前列 + 上架满一年 + 有主流叙事、15m 盘口能撑住的高流动性品种。
# 不在表里的（新币、土狗、股票代币）一律不交易——用户明确「只做知名」。
# 想加/减：直接改这里，然后 LIST_VERSION +1 让当日池子重建。
WELL_KNOWN = {
    # 主流
    "BTC", "ETH", "SOL", "BNB", "XRP", "DOGE", "TRX", "AVAX", "LINK", "DOT",
    "LTC", "BCH", "TON", "SUI", "APT", "ADA", "NEAR", "ATOM", "ICP", "FIL",
    "ETC", "XLM", "HBAR", "ALGO", "VET", "MATIC", "POL", "STX",
    # 知名山寨（DeFi / L2 / 老牌公链 / 主流 meme）
    "UNI", "AAVE", "MKR", "CRV", "LDO", "COMP", "SNX", "1INCH", "DYDX", "GMX",
    "ARB", "OP", "IMX", "INJ", "TIA", "SEI", "RENDER", "FET", "TAO", "GRT",
    "SAND", "MANA", "AXS", "GALA", "CHZ", "PYTH", "JUP", "ONDO", "ENA", "WLD",
    "EIGEN", "ORDI", "SHIB", "PEPE", "WIF", "BONK", "FLOKI",
    # 2026-12-12 用户：「筛选的币种太少，加上狗狗币等 meme，最多 50 个」。
    #  1) 主流 meme 补齐（DOGE 本来就在上面主流里）：SHIB/PEPE/WIF/BONK/FLOKI 已有，
    #     再补这一轮里知名度够、OKX 有 USDT 永续的 meme；
    #  2) 二线知名币补齐，让「知名币池」够 50 个可选，按 24h 成交额取前 50。
    "TRUMP", "BOME", "POPCAT", "MEME", "MOG", "PNUT", "NEIRO", "GOAT",
    "CHILLGUY", "ACT", "FARTCOIN", "AI16Z", "VIRTUAL",
    # 二线知名公链 / DeFi / L2 / 老牌（OKX 有 USDT 永续的常见标的）
    "XTZ", "EGLD", "THETA", "IOTA", "ONE", "KAVA", "ROSE", "CFX", "AR", "W",
    "ZRO", "BLAST", "MANTA", "JTO", "ETHFI", "PENDLE", "STRK", "ARKM", "AEVO",
    "BLUR", "ENS", "LPT", "MASK", "ZIL", "SUSHI", "YFI", "BAL", "ZRX", "KNC",
    "BAND", "STORJ", "CKB", "MINA", "CELO", "IOTX", "ANKR", "JASMY", "BAT",
    "ENJ", "GMT", "APE", "RPL", "MORPHO", "AERO", "USUAL", "S", "TAIKO",
}


def is_well_known(inst_id):
    return inst_id.split("-")[0].upper() in WELL_KNOWN


def classify(inst_id):
    """按代码前缀分类：crypto / commodity / stock"""
    base = inst_id.split("-")[0].upper()
    if base in COMMODITY:
        return "commodity"
    if base in STOCK:
        return "stock"
    return "crypto"


def swap_meta(api, ttl=300):
    """instId -> 合约参数（ctVal 每张面值、lotSz 步长、minSz 最小张数、tickSz 报价精度）

    ttl>0 时走进程内缓存；拿缓存失败不会写空值（下一次照样重试）。
    """
    now = time.time()
    if ttl > 0 and _META["v"] is not None and now - _META["t"] < ttl:
        return _META["v"]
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
                # 上市时间（ms）：准入规则「上市不足 N 天」用；老接口没这个字段时给 0
                "list_ts": int(float(d.get("listTime") or 0)),
            }
        except (KeyError, ValueError):
            continue
    if ttl > 0 and out:
        _META["t"], _META["v"] = now, out
    return out


def invalidate_meta():
    """强制下次重新拉合约参数（换池子/测试用）。"""
    _META["t"], _META["v"] = 0.0, None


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


def pick_pool(api, n_major=4, n_alt=6, allow=("crypto", "commodity"),
              min_quote_vol=0.0, min_list_days=0.0, block=(), well_known=False):
    """按 4 主流 + 6 山寨 组池，各自取成交额最大的（含币种准入，2026-12-09）。

    well_known=True 时只保留 WELL_KNOWN 白名单里的知名币（2026-12-12 用户要求）。
    """
    meta = swap_meta(api)
    ranked = rank_by_volume(api, meta)
    majors, alts, dropped = [], [], {}
    for r in ranked:
        c = classify(r["instId"])
        if c not in allow:
            dropped[c] = dropped.get(c, 0) + 1
            continue
        if well_known and not is_well_known(r["instId"]):
            dropped["非知名币"] = dropped.get("非知名币", 0) + 1
            continue
        why = admit(r, meta, min_quote_vol=min_quote_vol,
                    min_list_days=min_list_days, block=block)
        if why:
            dropped[why] = dropped.get(why, 0) + 1
            continue
        (majors if is_major(r["instId"]) else alts).append(r)
    picked = majors[:n_major] + alts[:n_alt]
    return picked, meta, dropped


def universe(api, n=50, allow=("crypto", "commodity"), min_max_lev=0.0,
             min_quote_vol=0.0, min_list_days=0.0, block=(), well_known=False):
    """全市场 USDT 永续，按成交额排序，只留 allow 里的类别。

    min_max_lev > 0 时再把「合约最大杠杆低于这个值」的品种剔掉：
    它们违反「杠杆 30~75x」的红线，永远开不了单，却会在普涨里靠低 ATR
    被 rank(adx_desc, atr_asc) 排到候选最前面、白占名额（2026-12-07 09:00 的实证）。
    这类品种 90% 就是代币化股票/ETF（10~20x）。
    """
    meta = swap_meta(api)
    ranked = rank_by_volume(api, meta)
    seen, dropped = [], {}
    for r in ranked:
        c = classify(r["instId"])
        if c not in allow:
            dropped[c] = dropped.get(c, 0) + 1
            continue
        lev = float((meta.get(r["instId"]) or {}).get("maxLev") or 0)
        if min_max_lev > 0 and lev < min_max_lev:
            dropped["低杠杆"] = dropped.get("低杠杆", 0) + 1
            continue
        if well_known and not is_well_known(r["instId"]):
            dropped["非知名币"] = dropped.get("非知名币", 0) + 1
            continue
        why = admit(r, meta, min_quote_vol=min_quote_vol,
                    min_list_days=min_list_days, block=block)
        if why:
            dropped[why] = dropped.get(why, 0) + 1
            continue
        seen.append(r)
    return seen[:n], meta, dropped


if __name__ == "__main__":
    from okx import Okx
    api = Okx()
    picked, meta = universe(api, 50)
    print(f"全市场 USDT 永续 {len(meta)} 个，成交额前 50：")
    for i, r in enumerate(picked[:10], 1):
        print(f"{i:2d}. {r['instId']:20} {r['price']:>12,.4f}  "
              f"24h {r['quote_vol']/1e6:>10,.0f} 百万 USDT")
    print("...")
