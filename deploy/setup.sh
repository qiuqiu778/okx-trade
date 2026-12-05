#!/usr/bin/env bash
# 一键部署：在一台干净的 Ubuntu 22.04 / 24.04 VPS 上以 root 运行
#   bash deploy/setup.sh
set -euo pipefail

APP=/opt/okx-trade
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENVFILE=/etc/okx-trade.env

if [ "$(id -u)" -ne 0 ]; then
  echo "请用 root 运行：sudo bash deploy/setup.sh" >&2
  exit 1
fi

echo "==> 1/6 安装系统依赖"
apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
  python3 python3-venv python3-pip ca-certificates curl >/dev/null

echo "==> 2/6 部署代码到 $APP"
install -d -m 755 "$APP"
rm -rf "$APP/.venv" "$APP/__pycache__"
cp -a "$SRC/." "$APP/"

echo "==> 3/6 创建虚拟环境并装依赖"
python3 -m venv "$APP/.venv"
"$APP/.venv/bin/pip" install -q --upgrade pip
"$APP/.venv/bin/pip" install -q -r "$APP/requirements.txt"

echo "==> 4/6 生成配置模板"
if [ ! -f "$ENVFILE" ]; then
  cp "$APP/env.example" "$ENVFILE"
  chmod 600 "$ENVFILE"
  echo "    已生成 $ENVFILE（权限 600）"
else
  echo "    $ENVFILE 已存在，保留原文件"
fi

echo "==> 5/6 网络自检"
"$APP/.venv/bin/python" "$APP/netcheck.py" || true

echo "==> 6/6 安装 systemd 服务"
install -m 644 "$APP/deploy/okx-trade.service" /etc/systemd/system/
systemctl daemon-reload
systemctl enable okx-trade.service >/dev/null 2>&1 || true
chmod +x "$APP/deploy/ctl.sh"

cat <<'TXT'

============================================
 部署完成。按这个顺序来：

 1) 填密钥
    nano /etc/okx-trade.env
    先设 OKX_DEMO=1，EXTRA_ARGS= 留空

 2) 确认网络（一定要看到 TLS OK）
    /opt/okx-trade/.venv/bin/python /opt/okx-trade/netcheck.py

 3) 只看信号，不下单
    /opt/okx-trade/deploy/ctl.sh check

 4) 模拟盘账户对账
    /opt/okx-trade/deploy/ctl.sh check --demo

 5) 跑起来（默认 dry-run，只记录不下单）
    /opt/okx-trade/deploy/ctl.sh start
    /opt/okx-trade/deploy/ctl.sh logs

 6) 确认无误后，改 /etc/okx-trade.env：
      OKX_DEMO=1
      EXTRA_ARGS=--demo --send
    然后 restart 进入模拟盘下单
============================================
TXT
