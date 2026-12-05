"""网络诊断：判断 OKX 是 DNS 被污染、TLS 被阻断，还是已经通了。

开/关 VPN 各跑一次，对比结果就知道问题在哪一层。
"""
import json
import socket
import ssl
import sys
import urllib.request

TARGETS = ["www.okx.com", "okx.com", "ws.okx.com"]


def resolve(host):
    try:
        return socket.gethostbyname(host)
    except Exception as e:
        return f"FAIL({type(e).__name__})"


def tcp(host, port=443, timeout=6):
    try:
        ip = socket.gethostbyname(host)
        s = socket.create_connection((ip, port), timeout=timeout)
        s.close()
        return True
    except Exception:
        return False


def tls(host, timeout=8):
    try:
        ctx = ssl.create_default_context()
        with socket.create_connection((host, 443), timeout=timeout) as s:
            with ctx.wrap_socket(s, server_hostname=host) as ss:
                return ss.version()
    except Exception as e:
        return f"FAIL({type(e).__name__})"


def api():
    try:
        u = "https://www.okx.com/api/v5/public/time"
        req = urllib.request.Request(u, headers={"User-Agent": "okxgrid/1.0"})
        r = urllib.request.urlopen(req, timeout=10)
        return f"HTTP {r.status} {r.read()[:80].decode()}"
    except Exception as e:
        return f"FAIL({type(e).__name__})"


def main():
    print(f"{'host':16} {'DNS':20} {'TCP443':8} TLS")
    for h in TARGETS:
        ip = resolve(h)
        print(f"{h:16} {str(ip):20} {str(tcp(h)):8} {tls(h)}")

    print(f"\nAPI 实测: {api()}")

    ip = resolve("www.okx.com")
    if ip == "169.254.0.2":
        print("\n→ DNS 被污染（解析到无效地址）。VPN 的 DNS 没生效，")
        print("  试试把 VPN 切成全局模式 / TUN 模式。")
    elif tls("okx.com") != "FAIL(ConnectionResetError)":
        print("\n→ 看起来通了，可以跑 python3 okx.py 做账户自检。")
    else:
        print("\n→ TLS 握手被重置，属于域名级阻断，必须走代理。")


if __name__ == "__main__":
    sys.exit(main())
