"""策略层：网格 + 均线信号，另加 buy&hold 基准。

两个策略都刻意写得"不占便宜"：
  * 网格用回看窗口定区间（不看未来），突破区间就止损离场
  * 信号策略只在方向翻转时换仓，避免每根 bar 高频调仓刷手续费
"""
import numpy as np
import pandas as pd


class Grid:
    """区间网格。

    机制：在 [lo, hi] 之间等距布 n 个档位。价格每跌破一档买入一份，
    涨回上一档卖出那一份。开局按当前价把下方档位填上（模拟建仓）。
    区间来自过去 warmup 根 K 线的高低点，不用未来数据。
    价格突破区间超过 stop 比例 → 全部平仓、停止交易（网格最怕单边）。
    """
    name = "grid"

    def __init__(self, n_grids=24, warmup=24 * 30, max_lev=1.0,
                 init_frac=0.5, stop_breakout=0.12,
                 reanchor=True, cooldown=24 * 5):
        self.n = n_grids
        self.reanchor = reanchor
        self.cooldown = cooldown
        self.stopped_at = None
        self.n_setups = 0
        self.warmup = warmup
        self.max_lev = max_lev
        self.init_frac = init_frac
        self.stop_b = stop_breakout
        self.levels = None
        self.slot_px = np.full(n_grids, np.nan)
        self.qty = 0.0
        self.stopped = False
        self.setup_i = None
        self.trades = 0

    def ready(self, i):
        return i >= self.warmup

    def on_start(self, df, broker):
        self.df = df

    def _setup(self, i, c, broker):
        w = self.df.iloc[max(0, i - self.warmup):i]
        lo, hi = float(w["low"].min()), float(w["high"].max())
        lo, hi = min(lo, c * 0.97), max(hi, c * 1.03)
        self.slot_px[:] = np.nan
        self.levels = np.linspace(lo, hi, self.n)
        budget = broker.equity() * self.max_lev
        self.qty = budget / self.n / c
        # 开局把当前价下方的档位按市价建仓
        below = np.where(self.levels < c)[0]
        target = min(len(below), int(self.n * self.init_frac))
        for k in below[len(below) - target:]:
            broker.trade(self.qty, c, self.df.index[i], maker=False, note="init")
            self.slot_px[k] = c   # 成本就是建仓价，不假装买在更低的档位
        self.setup_i = i
        self.n_setups += 1

    def on_bar(self, i, o, h, l, c, t, broker):
        if self.stopped:
            # 突破止损后冷却一段时间，用新区间重新开网，而不是永久停摆
            if self.reanchor and i - self.stopped_at >= self.cooldown:
                self.stopped = False
                self.setup_i = None
            else:
                return
        if self.setup_i is None:
            self._setup(i, c, broker)
            return
        lo, hi = self.levels[0], self.levels[-1]
        if c > hi * (1 + self.stop_b) or c < lo * (1 - self.stop_b):
            if broker.pos > 0:
                broker.trade(-broker.pos, c, t, maker=False, note="breakout")
                self.trades += 1
                self.slot_px[:] = np.nan
            self.stopped = True
            self.stopped_at = i
            return

        for k in range(self.n):
            filled = not np.isnan(self.slot_px[k])
            # 卖出：本档有货且价格涨到上一档
            if filled and k + 1 < self.n and h >= self.levels[k + 1]:
                broker.trade(-self.qty, self.levels[k + 1], t, maker=True, note=f"sell{k}")
                broker.realized.append((self.levels[k + 1] - self.slot_px[k]) * self.qty)
                self.slot_px[k] = np.nan
                self.trades += 1
            # 买入：本档空着且价格跌到本档
            elif (not filled) and l <= self.levels[k]:
                if broker.notional() + self.qty * self.levels[k] <= broker.equity() * self.max_lev:
                    broker.trade(self.qty, self.levels[k], t, maker=True, note=f"buy{k}")
                    self.slot_px[k] = self.levels[k]
                    self.trades += 1

    def on_end(self, broker):
        pass


class EMACross:
    """双均线 + 偏离度滞回，多空都做。

    方向翻转才换仓。delay=True 时信号在下一根 bar 开盘执行，
    这样就没有"用收盘价信号、又按收盘价成交"的偷价问题。
    """
    name = "ema"

    def __init__(self, fast=48, slow=144, lev=1.0, band=0.0,
                 atr_n=14, atr_mult=0.0, delay=True):
        self.fast, self.slow, self.lev = fast, slow, lev
        self.band = band
        self.atr_n, self.atr_mult = atr_n, atr_mult
        self.delay = delay
        self.entry = 0.0
        self.pending = None
        self.n_flip = 0
        self.bars_long = 0
        self.bars_short = 0

    def ready(self, i):
        return i >= self.slow + 2

    def on_start(self, df, broker):
        c = df["close"]
        ef = c.ewm(span=self.fast, adjust=False).mean()
        es = c.ewm(span=self.slow, adjust=False).mean()
        self.bias = (ef / es - 1.0).to_numpy()
        tr = pd.concat([df["high"] - df["low"],
                        (df["high"] - c.shift()).abs(),
                        (df["low"] - c.shift()).abs()], axis=1).max(axis=1)
        self.atr = tr.rolling(self.atr_n).mean().to_numpy()

    def _exec(self, want, px, t, broker):
        cur = 1 if broker.pos > 1e-12 else (-1 if broker.pos < -1e-12 else 0)
        if self.atr_mult and cur != 0:
            k = self.atr_mult * self.atr_i
            if (cur > 0 and px < self.entry - k) or (cur < 0 and px > self.entry + k):
                broker.realized.append(broker.pos * (px - self.entry))
                broker.trade(-broker.pos, px, t, maker=False, note="atr_stop")
                cur = 0
        if want != cur:
            if cur != 0:
                broker.realized.append(broker.pos * (px - self.entry))
                broker.trade(-broker.pos, px, t, maker=False, note="flip")
                self.n_flip += 1
            if want != 0:
                qty = broker.equity() * self.lev / px * want
                broker.trade(qty, px, t, maker=False, note="open")
                self.entry = px

    def on_bar(self, i, o, h, l, c, t, broker):
        self.atr_i = 0.0 if np.isnan(self.atr[i]) else float(self.atr[i])
        if self.delay and self.pending is not None:
            self._exec(self.pending, o, t, broker)   # 上一根的决定，这根开盘执行
            self.pending = None
        b = self.bias[i]
        if np.isnan(b):
            return
        want = 1 if b > self.band else (-1 if b < -self.band else 0)
        if broker.pos > 0: self.bars_long += 1
        elif broker.pos < 0: self.bars_short += 1
        if self.delay:
            self.pending = want
        else:
            self._exec(want, c, t, broker)

    def on_end(self, broker):
        pass
