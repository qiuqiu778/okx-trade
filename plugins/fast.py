"""加速插件：把「一串串行 HTTP」压成并行 + 命中缓存。

问题（实测过的事实）：
  - m15 模式每轮要对 30 个币各发 **3 次** K 线请求（15m + 1H + 4H）+ 1 次合约参数，
    串行跑一轮 90~120 次请求、20 秒以上；行情一动就错过下一根 15m bar 的开盘。
  - `universe.swap_meta()` 在一轮里被调用 3~4 次（巡检、下单、扫描各一次），
    每次都是同 1 份数据（合约参数一天都不变），纯浪费。
  - 15m K 线在一根 bar 内是**不会变的**，可缓存到下一根收线。

这个插件做四件事：
  1. `TTL`：按 key 的过期缓存 + 单飞（同一个 key 并发只发一次请求）。
  2. `candles()`：K 线缓存到「下一根收线 +2 秒」；同一轮里 15m/1H/4H 各只取一次。
  3. `fetch_all()`：线程池并行抓多币多周期，90 次请求压到 3~5 秒。
  4. `breadth()`：1 次 tickers 请求算出大盘状态，替代「30 币 ×2 根 4H K 线」的旧算法。

只读、不改仓位、不影响下单正确性。关掉它（CFG.plugins.enabled 去掉 "fast"）
调用方会自动退回原来的串行路径。
"""
import threading
import time

import universe as U
from .base import Plugin

BAR_SEC = {"1m": 60, "3m": 180, "5m": 300, "15m": 900, "30m": 1800,
           "1H": 3600, "2H": 7200, "4H": 14400, "6H": 21600, "12H": 43200, "1D": 86400}

# ---------- 盘感的多周期层（2026-12-09 用户报「普涨出来时行情已经结束」） ----------
# 根因：老口径只用 open24h 算 24h 平均涨幅，它是一个**回溯 24 小时**的固定窗口：
#   回测 2 年 12 币：老口径首次报「普涨」时，价格已在 24h 区间的 80% 位置、过去 24h
#   已涨 3.3%；老口径点亮的时段里 65% 的时间 4H 动能其实已经不在普涨。
# 改法：方向仍看 24h（慢、稳），但另算 4H/1H 两层（K 线本来就在缓存里，0 额外请求），
# 并把「方向」和「阶段」分开：阶段=启动/延续/中段/末端，末端时 24h 口径不再有方向否决权。
PHASE_CFG = {
    "hot_avg": 0.025, "hot_up": 0.65,     # 24h 已进入「普涨/普跌」的阈值
    "mid_avg": 0.010, "mid_up": 0.70,     # 4H 动能阈值（启动比 24h 早中位 4h 点亮）
    "fresh_avg": 0.002, "fresh_up": 0.60,  # 最近 1h 还在顺着走
    "fade_avg": -0.002, "fade_up": 0.40,   # 最近 1h 反向
    "extreme_pos": 0.90, "shrink_volr": 0.65,
}


def _ret_of(df, n=1):
    """最后 n 根 bar 的涨跌幅；数据不够返回 None（宁缺勿编）。"""
    try:
        c = df["close"]
        if c is None or len(c) <= n:
            return None
        a, b = float(c.iloc[-1 - n]), float(c.iloc[-1])
        if a <= 0 or b <= 0:
            return None
        return b / a - 1.0
    except Exception:
        return None


def _range_pos(df, n=24):
    """收盘价在最近 n 根 bar 高低区间里的位置 0~1。"""
    try:
        h = float(df["high"].iloc[-n:].max())
        l = float(df["low"].iloc[-n:].min())
        c = float(df["close"].iloc[-1])
        if h <= l:
            return None
        return min(1.0, max(0.0, (c - l) / (h - l)))
    except Exception:
        return None


def _robust_mean(xs, clip=None):
    """跨币收益的稳健均值：先按 ±clip 截尾，再去掉两端 10%，防 1~2 个币的异常 K 线。

    2026-12-09 线上实测：4H 平均涨幅一度算出 +25.9%（正常应是 0.x%）——池子里
    有币在换合约乘数/新上市首日出现 bar 间价格跳变，单个币 +900% 就能把 37 个币的
    算术均值拉到 +25%，盘感阶段会被直接带偏。截尾 + 切尾后单个异常币几乎不影响方向。
    """
    if not xs:
        return None
    v = sorted(float(x) for x in xs)
    if clip is not None:
        c = float(clip)
        v = sorted(max(-c, min(c, x)) for x in v)
    n = len(v)
    k = int(n * 0.1)
    if n - 2 * k >= 3:
        v = v[k:n - k]
    return sum(v) / len(v) if v else None


def _vol_ratio(df, n=24):
    """最后一根 bar 的量 / 前 n 根均量：>1 放量，<0.65 缩量。"""
    try:
        v = df["volume"]
        if v is None or len(v) < n + 2:
            return None
        base = float(v.iloc[-n - 1:-1].mean())
        if base <= 0:
            return None
        return float(v.iloc[-1]) / base
    except Exception:
        return None


def breadth_phase(avg24, up24, avg4, up4, avg1, up1, pos=None, volr=None, cfg=None):
    """把「方向」和「阶段」拆开，返回 (phase, label)。

    方向看 24h + 4H；阶段只看「这段行情走到哪了」：
      启动  4H 刚转多/空，24h 还没热（这时候 24h 口径是完全看不到的）
      延续  24h 已热、4H 同向、1h 还在顺着走、位置不过热、量能没明显缩
      末端  24h 已热，但 1h 反向 / 高位滞涨 / 缩量拉不动 → 标签开始过期
      中段  其他（已热但既没加速也没转弱）
    数据不足（没有 4H/1H 层）返回 "未知"：调用方退回老口径，不猜。
    """
    c = {**PHASE_CFG, **(cfg or {})}
    if avg24 is None or avg4 is None or avg1 is None:
        return "未知", "未知"
    try:
        avg24, avg4, avg1 = float(avg24), float(avg4), float(avg1)
    except (TypeError, ValueError):
        return "未知", "未知"
    u24 = 0.5 if up24 is None else float(up24)
    u4 = 0.5 if up4 is None else float(up4)
    u1 = 0.5 if up1 is None else float(up1)
    hot_up = avg24 >= c["hot_avg"] and u24 >= c["hot_up"]
    hot_dn = avg24 <= -c["hot_avg"] and u24 <= 1.0 - c["hot_up"]
    mid_up = avg4 >= c["mid_avg"] and u4 >= c["mid_up"]
    mid_dn = avg4 <= -c["mid_avg"] and u4 <= 1.0 - c["mid_up"]
    fresh_up = avg1 >= c["fresh_avg"] and u1 >= c["fresh_up"]
    fresh_dn = avg1 <= -c["fresh_avg"] and u1 <= 1.0 - c["fresh_up"]
    fade_up = avg1 <= c["fade_avg"] and u1 <= c["fade_up"]      # 上涨里 1h 转弱
    fade_dn = avg1 >= -c["fade_avg"] and u1 >= 1.0 - c["fade_up"]
    extreme_hi = pos is not None and pos >= c["extreme_pos"]
    extreme_lo = pos is not None and pos <= 1.0 - c["extreme_pos"]
    shrink = volr is not None and volr < c["shrink_volr"]

    if hot_up:
        if fade_up or (extreme_hi and not fresh_up) or (shrink and not fresh_up):
            return "末端", "多头末端"
        if fresh_up:
            return "延续", "多头延续"
        return "中段", "多头中段"
    if hot_dn:
        if fade_dn or (extreme_lo and not fresh_dn) or (shrink and not fresh_dn):
            return "末端", "空头末端"
        if fresh_dn:
            return "延续", "空头延续"
        return "中段", "空头中段"
    if mid_up:
        return ("启动", "多头启动") if fresh_up else ("中段", "多头中段")
    if mid_dn:
        return ("启动", "空头启动") if fresh_dn else ("中段", "空头中段")
    return "中性", "中性"


class TTL:
    """线程安全的小缓存：value + 过期时间，带单飞。"""

    def __init__(self):
        self._d = {}
        self._lk = {}
        self._glock = threading.Lock()
        self.hit = 0
        self.miss = 0

    def _keylock(self, key):
        with self._glock:
            lk = self._lk.get(key)
            if lk is None:
                lk = self._lk[key] = threading.Lock()
            return lk

    def get(self, key):
        row = self._d.get(key)
        if row is None:
            return None
        exp, val = row
        if time.time() >= exp:
            self._d.pop(key, None)
            return None
        return val

    def set(self, key, val, ttl):
        self._d[key] = (time.time() + max(0.5, float(ttl)), val)

    def get_or(self, key, ttl, fn):
        """命中就返回；未命中时同一个 key 只有一个线程真正去取，其它等结果。

        ttl 可以是数字，也可以是 callable(val) -> 数字（按取回来的内容决定缓存多久）。
        """
        v = self.get(key)
        if v is not None:
            self.hit += 1
            return v
        with self._keylock(key):
            v = self.get(key)
            if v is not None:
                self.hit += 1
                return v
            self.miss += 1
            val = fn()
            self.set(key, val, ttl(val) if callable(ttl) else ttl)
            return val

    def clear(self):
        self._d.clear()
        self._lk.clear()


def bar_open_ts(bar, now=None):
    """当前这根 bar 的开盘时间戳（对齐到周期）。"""
    sec = BAR_SEC.get(bar, 900)
    now = time.time() if now is None else now
    return int(now // sec) * sec


def expected_last_bar(bar, now=None):
    """现在「应该已经收线」的最后一根 bar 的开盘时间戳。"""
    sec = BAR_SEC.get(bar, 900)
    now = time.time() if now is None else now
    return int((now // sec) - 1) * sec


def bar_fresh(df, bar, now=None):
    """数据里的最后一根，是不是当前应该有的那根（防止开盘瞬间拿到少一根的旧数据）。"""
    try:
        last = float(df.index[-1].timestamp())
    except Exception:
        return True          # 判断不了就不惩罚缓存（但下一次仍会重取）
    return last >= expected_last_bar(bar, now) - 1


def bar_ttl(bar, now=None, pad=2.0):
    """缓存到「下一根收线 + pad 秒」：bar 内数据不会变，收线后才需要重取。"""
    sec = BAR_SEC.get(bar, 900)
    now = time.time() if now is None else now
    return (sec - (now % sec)) + pad


class RateLimiter:
    """匀速放行：OKX 行情接口限 40 次/2 秒（约 20 次/秒），8 线程并发很容易撞上。

    不撞限频比"再快一点"重要：一次 429 会让整轮扫描缺币、甚至被判成没信号。
    代价是 90 次请求从 3 秒变成 ~7 秒——仍然远快于串行 25 秒。
    """

    def __init__(self, per_sec=12.0):
        self.rate = max(1.0, float(per_sec))
        self.next_t = 0.0
        self.lk = threading.Lock()
        self.count = 0

    def wait(self):
        with self.lk:
            now = time.time()
            if self.next_t <= now:
                self.next_t = now + 1.0 / self.rate
                self.count += 1
                return
            delay = self.next_t - now
            self.next_t += 1.0 / self.rate
            self.count += 1
        time.sleep(delay)


class Fast(Plugin):
    name = "fast"
    order = 10
    version = "1.1"
    desc = "并行抓取 + TTL 缓存 + 大盘宽度（24h 方向 + 4H/1H 阶段）"

    def __init__(self, cfg=None):
        super().__init__(cfg)
        self.api = None
        self.cache = TTL()
        self.lim = RateLimiter(self.cfg.get("max_req_per_sec", 12))
        self.last = {}          # 上一轮的耗时/命中率，进 status.json
        self._tickers_at = 0.0
        self._tickers = None

    # ---------- 生命周期 ----------
    def on_start(self, cfg=None, api=None, **kw):
        self.api = api
        return {}

    # ---------- 基础缓存 ----------
    def meta(self, api=None):
        """合约参数：一天不变，缓存 5 分钟。"""
        api = api or self.api
        return U.swap_meta(api, ttl=float(self.cfg.get("meta_ttl", 300)))

    def candles(self, api, iid, bar, n):
        """单币单周期 K 线，缓存到下一根收线。

        **关键细节**：开盘后前几秒交易所可能还没发布刚收的那根 bar。如果这时
        拿到的是「少一根」的旧数据，按 bar 收线时间缓存 15 分钟 = 直接漏掉
        一整根 bar 的信号。所以拿到数据先校验「最后一根是不是当前该有那根」，
        不是就只缓存 8 秒，让下一轮立刻重取。
        """
        key = ("k", iid, bar, int(n))
        pad = float(self.cfg.get("bar_pad_sec", 2))

        def fetch():
            self.lim.wait()          # 缓存未命中才走这里，所以限的是真实请求
            return api.candles(iid, bar, n)

        def ttl_of(df):
            if not bar_fresh(df, bar):
                self.count("stale_bar")
                return 8.0
            return bar_ttl(bar, pad=pad)

        return self.cache.get_or(key, ttl_of, fetch)

    def tickers(self, api=None, ttl=None):
        api = api or self.api
        ttl = float(self.cfg.get("ticker_ttl", 60) if ttl is None else ttl)
        return self.cache.get_or(("tickers",), ttl,
                                 lambda: api.public("/api/v5/market/tickers",
                                                    {"instType": "SWAP"}) or [])

    # ---------- 并行 ----------
    def fetch_all(self, api, ids, specs=(("15m", 300), ("1H", 200), ("4H", 120))):
        """并行抓 ids 的多个周期。返回 {iid: {bar: DataFrame | Exception}}。

        单个币失败不影响别的币：失败的那个 bar 放异常对象，调用方自己判。
        """
        api = api or self.api
        t0 = time.time()
        workers = max(1, int(self.cfg.get("workers", 8)))
        out = {}
        lat = []

        def one(iid):
            row = {}
            for bar, n in specs:
                t1 = time.time()
                try:
                    row[bar] = self.candles(api, iid, bar, n)
                except Exception as e:          # 记下来，不炸整批
                    row[bar] = e
                lat.append((time.time() - t1) * 1000)
            return iid, row

        if not ids:
            return {}
        # 线程池：纯 IO 等待，GIL 不是瓶颈
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(workers, len(ids))) as ex:
            for iid, row in ex.map(one, ids):
                out[iid] = row
        elapsed = time.time() - t0
        self.last = {
            "n_coins": len(ids), "n_req": len(ids) * len(specs),
            "elapsed_ms": round(elapsed * 1000, 1),
            "avg_req_ms": round(sum(lat) / len(lat), 1) if lat else None,
            "hit": self.cache.hit, "miss": self.cache.miss,
        }
        self.stats["fetch_all"] = self.stats.get("fetch_all", 0) + 1
        return out

    # ---------- 大盘宽度 ----------
    def _dfs(self, iids, bar, n, frames):
        """取一批币某个周期的 K 线，**只读已有缓存/已抓好的 frames，不发新请求**。"""
        out = {}
        for iid in iids:
            df = None
            if frames is not None:
                row = frames.get(iid) if hasattr(frames, "get") else None
                if isinstance(row, dict):
                    df = row.get(bar)
            else:
                df = self.cache.get(("k", iid, bar, int(n)))
            if hasattr(df, "columns") and len(df) > 2:
                out[iid] = df
        return out

    def breadth(self, ids=None, api=None, frames=None):
        """一次 tickers 请求 + 缓存里的 1H/4H K 线，算大盘方向和阶段。

        返回：
          avg24 / up_ratio / n / regime / rets      老口径（24h，慢，背景用）
          avg4 / up4 / avg1 / up1                   4H 主方向、1H 快层（不额外发请求）
          pos / volr                                24h 区间位置、1h 量比
          phase / phase_label                       启动 / 延续 / 中段 / 末端 / 中性 / 未知

        **为什么加 4H/1H**：24h 是固定回溯窗口，行情走完它还要亮很久（回测中位 6h、
        P75 14h、最长 48h），所以老口径会把「上一段行情」当成「现在」，用户看到的
        就是「涨完了才显示普涨」。4H 口径点亮早中位 4h / P75 16h，1H 再快一层，
        用它们判断「还在不在动」，24h 只做背景和尾部风险。
        """
        rows = self.tickers(api)
        rets, poss = {}, []
        for t in rows:
            iid = t.get("instId", "")
            if ids is not None and iid not in ids:
                continue
            try:
                last = float(t.get("last") or 0)
                op = float(t.get("open24h") or 0)
            except (TypeError, ValueError):
                continue
            if last <= 0 or op <= 0:
                continue
            rets[iid] = last / op - 1.0
            try:
                hi = float(t.get("high24h") or 0)
                lo = float(t.get("low24h") or 0)
                if hi > lo:
                    poss.append(min(1.0, max(0.0, (last - lo) / (hi - lo))))
            except (TypeError, ValueError):
                pass
        if not rets:
            return {"avg24": 0.0, "up_ratio": 0.5, "n": 0, "regime": "中性",
                    "rets": {}, "avg4": None, "up4": None, "avg1": None,
                    "up1": None, "pos": None, "volr": None,
                    "phase": "未知", "phase_label": "未知", "short_n": 0}
        avg = _robust_mean(rets.values(), clip=0.5) or 0.0
        up = sum(1 for x in rets.values() if x > 0) / len(rets)
        regime = "中性"
        if avg >= 0.025 and up >= 0.65:
            regime = "普涨"
        elif avg <= -0.025 and up <= 0.35:
            regime = "普跌"

        iids = list(rets)
        need_n = max(3, int(len(iids) * 0.6))
        d1 = self._dfs(iids, "1H", 200, frames)
        d4 = self._dfs(iids, "4H", 200, frames)
        r1 = [x for x in (_ret_of(df, 1) for df in d1.values()) if x is not None]
        r4 = [x for x in (_ret_of(df, 1) for df in d4.values()) if x is not None]
        avg1 = _robust_mean(r1, clip=0.10) if len(r1) >= need_n else None
        up1 = (sum(1 for x in r1 if x > 0) / len(r1)) if avg1 is not None else None
        avg4 = _robust_mean(r4, clip=0.25) if len(r4) >= need_n else None
        up4 = (sum(1 for x in r4 if x > 0) / len(r4)) if avg4 is not None else None
        vrs = [x for x in (_vol_ratio(df) for df in d1.values()) if x is not None]
        volr = None
        if len(vrs) >= need_n:
            vrs.sort()
            volr = vrs[len(vrs) // 2]
        pos = (sum(poss) / len(poss)) if len(poss) >= need_n else None
        if pos is None:
            ps = [x for x in (_range_pos(df) for df in d1.values()) if x is not None]
            if len(ps) >= need_n:
                pos = sum(ps) / len(ps)
        phase, label = breadth_phase(avg, up, avg4, up4, avg1, up1, pos, volr)

        def rnd(x, nd=5):
            return None if x is None else round(float(x), nd)

        return {"avg24": avg, "up_ratio": up, "n": len(rets),
                "regime": regime, "rets": rets,
                "avg4": rnd(avg4), "up4": rnd(up4, 4),
                "avg1": rnd(avg1), "up1": rnd(up1, 4),
                "pos": rnd(pos, 4), "volr": rnd(volr, 3),
                "phase": phase, "phase_label": label,
                "short_n": min(len(r1), len(r4))}

    def summary(self):
        s = super().summary()
        s["last"] = dict(self.last)
        s["cache"] = {"hit": self.cache.hit, "miss": self.cache.miss,
                      "size": len(self.cache._d)}
        return s


PLUGIN = Fast


# ---------------- 给不经过 Bus 的地方用的便捷函数 ----------------
def cached_meta(api, ttl=300):
    return U.swap_meta(api, ttl=ttl)


def secs_to_next(bar, now=None, offset=0.0):
    """到下一条 bar 收盘还有多少秒（watch.py 用它准点跑，不靠轮询碰运气）。"""
    sec = BAR_SEC.get(bar, 900)
    now = time.time() if now is None else now
    return (sec - (now % sec)) + offset
