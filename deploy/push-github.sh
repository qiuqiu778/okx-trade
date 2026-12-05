#!/usr/bin/env bash
# 把仓库推上 GitHub。Token 用交互输入，不会显示也不会进聊天记录。
# 用法: bash deploy/push-github.sh <GitHub用户名> <仓库名>
set -euo pipefail

USER="${1:?需要 GitHub 用户名}"
REPO="${2:?需要仓库名}"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

command -v git >/dev/null || { echo "没装 git"; exit 1; }

read -rsp "粘贴 GitHub Token（输入时不显示）: " TOKEN
echo
[ -n "$TOKEN" ] || { echo "Token 为空"; exit 1; }

cd "$DIR"
rm -rf .git
git init -q -b main
git add -A
git -c user.name=okxgrid -c user.email=okxgrid@localhost commit -qm "init okx trading bot"
git remote add origin "https://github.com/$USER/$REPO.git"
git push -q "https://$USER:$TOKEN@github.com/$USER/$REPO.git" main && \
  echo "推送成功: https://github.com/$USER/$REPO"
