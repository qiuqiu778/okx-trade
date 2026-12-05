#!/usr/bin/env bash
# 控制脚本：start / stop / resume / status / logs / check
set -euo pipefail
APP=/opt/okx-trade
ENVFILE=/etc/okx-trade.env

load_env() { [ -f "$ENVFILE" ] && set -a && . "$ENVFILE" && set +a; }

case "${1:-help}" in
  start)
    rm -f "$APP/STOP_TRADING"
    systemctl start okx-trade
    echo "已启动（参数见 $ENVFILE 的 EXTRA_ARGS）"
    ;;
  stop)
    touch "$APP/STOP_TRADING"
    systemctl stop okx-trade
    echo "已停止，并写入 STOP_TRADING（下次启动前需 resume 清除）"
    ;;
  resume)
    rm -f "$APP/STOP_TRADING"
    echo "熔断标记已清除，可以 start 了"
    ;;
  restart)
    systemctl restart okx-trade && echo "已重启"
    ;;
  status)
    systemctl status okx-trade --no-pager -l 2>&1 | head -20
    ;;
  logs)
    journalctl -u okx-trade -n "${2:-60}" --no-pager
    ;;
  check)
    load_env
    cd "$APP"
    exec ./.venv/bin/python live.py --check "${@:2}"
    ;;
  *)
    echo "用法: ctl.sh {start|stop|restart|resume|status|logs [行数]|check [--demo]}"
    ;;
esac
