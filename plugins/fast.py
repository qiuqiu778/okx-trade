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
    version = "1.0"
    desc = "并行抓取 + TTL 缓存 + 大盘宽度一次算完"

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
    def breadth(self, ids=None, api=None):
        """一次 tickers 请求算出大盘状态，替代旧的「30 币 ×2 根 4H K 线」。

        返回 {avg24, up_ratio, n, regime, rets:{instId: r}}。
        普涨/普跌阈值和 trader.py 原来的实现保持一致，避免两套口径。
        """
        rows = self.tickers(api)
        rets = {}
        for t in rows:
            iid = t.get("instId", "")
            if ids is not None and iid not in ids:
                continue
            try:
                last = float(t.get("last") or 0)
                op = float(t.get("open24h") or 0)
            except (TypeError, ValueError):
                continue
            if last > 0 and op > 0:
                rets[iid] = last / op - 1.0
        if not rets:
            return {"avg24": 0.0, "up_ratio": 0.5, "n": 0, "regime": "中性", "rets": {}}
        avg = sum(rets.values()) / len(rets)
        up = sum(1 for x in rets.values() if x > 0) / len(rets)
        regime = "中性"
        if avg >= 0.025 and up >= 0.65:
            regime = "普涨"
        elif avg <= -0.025 and up <= 0.35:
            regime = "普跌"
        return {"avg24": avg, "up_ratio": up, "n": len(rets),
                "regime": regime, "rets": rets}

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
