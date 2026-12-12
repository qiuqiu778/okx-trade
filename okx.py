"""OKX v5 API 客户端：签名、下单、查持仓、查余额。

只用标准库，不依赖 requests。支持模拟盘（demo trading）。

⚠️ 本文件是在一台连不上 OKX 的机器上写的，**未经过真实接口验证**。
   第一次用务必跑 `python3 okx.py` 自检，并且只用模拟盘。
"""
import base64
import hashlib
import hmac
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

BASE = "https://www.okx.com"
CREDS_FILE = os.path.expanduser("~/.okx/creds.env")


def load_creds(path=CREDS_FILE):
    """环境变量没配时，从本地受保护文件读。文件权限应为 600。"""
    if not os.path.exists(path):
        return
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


load_creds()


class OkxError(Exception):
    def __init__(self, code, msg, endpoint=""):
        self.code, self.msg = code, msg
        super().__init__(f"[{code}] {msg} {endpoint}")


class Okx:
    def __init__(self, key=None, secret=None, passphrase=None,
                 demo=False, base=BASE, timeout=10):
        self.key = key or os.getenv("OKX_API_KEY")
        self.secret = secret or os.getenv("OKX_SECRET_KEY")
        self.passphrase = passphrase or os.getenv("OKX_PASSPHRASE")
        self.demo = demo or os.getenv("OKX_DEMO", "0") == "1"
        self.base = base.rstrip("/")
        self.timeout = timeout

    # ---------- 底层 ----------
    def _sign(self, ts, method, reqpath, body):
        msg = f"{ts}{method.upper()}{reqpath}{body}"
        mac = hmac.new(self.secret.encode(), msg.encode(), hashlib.sha256)
        return base64.b64encode(mac.digest()).decode()

    def request(self, method, path, params=None, body=None, auth=False):
        reqpath = path + ("?" + urllib.parse.urlencode(params) if params else "")
        data = json.dumps(body, separators=(",", ":")) if body else ""
        headers = {"Content-Type": "application/json",
                   "User-Agent": "okxgrid/1.0"}
        if auth:
            if not (self.key and self.secret and self.passphrase):
                raise OkxError("NO_KEY", "缺少 API Key")
            # 时间戳必须是毫秒级 ISO8601 UTC
            ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
            headers["OK-ACCESS-KEY"] = self.key
            headers["OK-ACCESS-SIGN"] = self._sign(ts, method, reqpath, data)
            headers["OK-ACCESS-TIMESTAMP"] = ts
            headers["OK-ACCESS-PASSPHRASE"] = self.passphrase
        # 2026-12-12：模拟盘标记只发给**私有接口**。公开行情（K 线/ticker/合约参数）
        # 必须走真实盘口——之前混着发 x-simulated-trading，信号是拿模拟盘行情算的，
        # 用户报「模拟账号信号不准」、SPK 那笔 0.0106 的价格异常都出在这。
        if self.demo and auth:
            headers["x-simulated-trading"] = "1"

        url = self.base + reqpath
        last = None
        for attempt in range(2):
            try:
                req = urllib.request.Request(
                    url, data=data.encode() if data else None,
                    headers=headers, method=method.upper())
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    raw = r.read().decode()
                break
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf8", "ignore")
                raise OkxError(f"HTTP{e.code}", body[:300].replace("\n", " "), path)
            except Exception as e:            # 网络抖动重试
                last = e
                time.sleep(1.0 * (attempt + 1))
        else:
            raise OkxError("NET", str(last), path)

        try:
            js = json.loads(raw)
        except json.JSONDecodeError:
            raise OkxError("BADJSON", raw[:300].replace("\n", " "), path)
        if str(js.get("code")) != "0":
            # 下单类接口的顶层 code 常常是 "1"，真正的错误在 data[0].sCode
            detail = ""
            for d in (js.get("data") or [])[:1]:
                if isinstance(d, dict) and d.get("sCode"):
                    detail = f" sCode={d.get('sCode')} sMsg={d.get('sMsg')}"
            raise OkxError(js.get("code"), f"{js.get('msg','')}{detail}", path)
        return js.get("data", [])

    def public(self, path, params=None):
        return self.request("GET", path, params)

    def private(self, method, path, params=None, body=None):
        return self.request(method, path, params, body, auth=True)

    # ---------- 业务 ----------
    def server_time(self):
        return int(self.public("/api/v5/public/time")[0]["ts"])

    def instrument(self, inst_id):
        d = self.public("/api/v5/public/instruments",
                        {"instType": "SWAP", "instId": inst_id})[0]
        return {
            "ctVal": float(d["ctVal"]),        # 每张合约面值（BTC 数量）
            "lotSz": float(d["lotSz"]),        # 下单张数最小步长
            "minSz": float(d["minSz"]),
            "tickSz": float(d["tickSz"]),
            "maxLever": float(d.get("lever", 100)),
        }

    def candles(self, inst_id="BTC-USDT-SWAP", bar="4H", limit=300, forming=False):
        import pandas as pd
        rows = self.public("/api/v5/market/candles",
                           {"instId": inst_id, "bar": bar, "limit": limit})
        df = pd.DataFrame(rows, columns=[
            "ts", "open", "high", "low", "close", "vol",
            "volCcy", "volCcyQuote", "confirm"])
        # 默认只要收过盘的 bar（避免用未完成 K 线）；forming=True 时保留最后一根
        # 未收线 bar，供「盘中信号满足就开仓」的连续扫描用（2026-12-12 用户要求）。
        if not forming:
            df = df[df["confirm"] == "1"]
        df["time"] = pd.to_datetime(df["ts"].astype("int64"), unit="ms", utc=True)
        for c in ["open", "high", "low", "close", "vol"]:
            df[c] = df[c].astype(float)
        df = df.rename(columns={"vol": "volume"})
        return df.set_index("time").sort_index()[
            ["open", "high", "low", "close", "volume"]]

    def balance_usdt(self):
        d = self.private("GET", "/api/v5/account/balance", {"ccy": "USDT"})
        if not d:
            return 0.0
        for det in d[0].get("details", []):
            if det["ccy"] == "USDT":
                return float(det["eq"] or 0)
        return float(d[0].get("totalEq") or 0)

    def position(self, inst_id="BTC-USDT-SWAP"):
        """返回 (持仓数量 base 单位, 均价)。单向持仓模式下 posSide=net。"""
        d = self.private("GET", "/api/v5/account/positions", {"instId": inst_id})
        if not d:
            return 0.0, 0.0
        ct_val = self.instrument(inst_id)["ctVal"]
        return float(d[0]["pos"]) * ct_val, float(d[0].get("avgPx") or 0)

    def set_leverage(self, inst_id, lev, mgn_mode="cross"):
        return self.private("POST", "/api/v5/account/set-leverage",
                            body={"instId": inst_id, "lever": str(lev),
                                  "mgnMode": mgn_mode})

    def market_order(self, inst_id, side, sz, td_mode="cross", reduce_only=False):
        """sz 是张数（合约张），不是币数量。"""
        body = {
            "instId": inst_id, "tdMode": td_mode, "side": side,
            "ordType": "market", "sz": str(sz),
        }
        if reduce_only:
            body["reduceOnly"] = "true"
        return self.private("POST", "/api/v5/trade/order", body=body)

    def close_position(self, inst_id="BTC-USDT-SWAP", td_mode="cross", pos_side=None):
        body = {"instId": inst_id, "mgnMode": td_mode}
        if pos_side:
            body["posSide"] = pos_side      # 双向持仓模式必须指定方向
        return self.private("POST", "/api/v5/trade/close-position", body=body)

    def instruments_ok(self):
        return self.public("/api/v5/public/instruments", {"instType": "SWAP"}) != []


def _selftest():
    api = Okx(demo=os.getenv("OKX_DEMO", "0") == "1")
    print("模拟盘:", api.demo)
    print("服务器时间:", datetime.fromtimestamp(api.server_time() / 1000, timezone.utc))
    inst = api.instrument("BTC-USDT-SWAP")
    print("BTC-USDT-SWAP:", inst)
    df = api.candles(limit=5)
    print("\n最近 5 根已收盘 4h K 线:")
    print(df)
    if api.key:
        print("\n余额 USDT:", api.balance_usdt())
        print("持仓:", api.position())
    else:
        print("\n未配置 Key，跳过账户查询（公开接口已验证）")


if __name__ == "__main__":
    _selftest()
