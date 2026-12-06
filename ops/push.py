#!/usr/bin/env python3
"""把工作区改动推到 GitHub main（走 api.github.com，不需要 github.com 的 git 端口）。

为什么不用 `git push`：这台手机的网络到 github.com:443 时通时不通（实测 30 秒超时），
但 api.github.com 一直通。所以用 Git Data API 造一个提交：blob → tree → commit → 移动 ref。
提交内容和 git push 等价；本地 git 历史和远端会因为父提交不同而分叉（内容相同），
下次有网时 `git fetch && git reset --hard origin/main` 就能对齐。

用法:
  python3 ops/push.py -m "提交说明"          # 有改动就提交并推
  python3 ops/push.py -m "..." --dry-run     # 只打印要改哪些文件

跳过自动生成的文件（status.json / state.json 是 watch 每 5 分钟自己提交的，
本地这份是旧的，绝不能拿旧覆盖新的）。
"""
import argparse
import base64
import json
import os
import subprocess
import sys
import time

REPO = os.environ.get("OKX_REPO", "qiuqiu778/okx-trade")
BRANCH = "main"
SKIP = {"status.json", "state.json", "chain_ok"}


def run(args, **kw):
    return subprocess.run(args, capture_output=True, text=True, **kw)


def gh(*args, payload=None):
    cmd = ["gh", "api"] + list(args)
    if payload is not None:
        cmd += ["--input", "-"]
        r = run(cmd, input=json.dumps(payload))
    else:
        r = run(cmd)
    if r.returncode != 0:
        raise RuntimeError(f"gh api {args[0]} 失败: {r.stderr.strip()[:300]}")
    return r.stdout.strip()


def local_files():
    """工作区里该同步的文件（受 git 管理 + 未忽略的新文件）。"""
    r = run(["git", "ls-files", "-co", "--exclude-standard"])
    out = []
    for p in r.stdout.splitlines():
        if not p or p in SKIP or not os.path.isfile(p):
            continue
        out.append(p)
    return sorted(out)


def blob_sha(path):
    r = run(["git", "hash-object", "--", path])
    return r.stdout.strip()


def remote_tree(base_sha):
    commit = json.loads(gh(f"repos/{REPO}/git/commits/{base_sha}"))
    tree_sha = commit["tree"]["sha"]
    tree = json.loads(gh(f"repos/{REPO}/git/trees/{tree_sha}?recursive=1"))
    return tree_sha, {x["path"]: x["sha"] for x in tree["tree"]
                      if x["type"] == "blob"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--message", default="ops: 定时任务自动更新")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    # 先把本地改动记成提交，方便回滚和看历史
    if run(["git", "status", "--porcelain"]).stdout.strip():
        run(["git", "add", "-A"])
        r = run(["git", "commit", "-q", "-m", args.message])
        if r.returncode != 0:
            print(r.stderr.strip()[:400], file=sys.stderr)
            return 1

    for attempt in range(1, 5):
        try:
            base = json.loads(gh(f"repos/{REPO}/git/ref/heads/{BRANCH}"))["object"]["sha"]
            tree_sha, remote = remote_tree(base)
            files = local_files()
            entries, changed, upload = [], [], []
            for p in files:
                sha = blob_sha(p)
                if remote.get(p) != sha:
                    entries.append({"path": p, "mode": "100644", "type": "blob", "sha": sha})
                    changed.append(p)
                    upload.append((entries[-1], p))
            for p in remote:
                if p not in SKIP and p not in set(files):
                    entries.append({"path": p, "mode": "100644", "type": "blob", "sha": None})
                    changed.append(f"-{p}")
            if not entries:
                print("没有改动，不用推")
                return 0
            print(f"基线 {base[:8]}，改动 {len(changed)} 个文件：")
            for p in changed[:30]:
                print("  ", p)
            if args.dry_run:
                return 0
            # blob 上传（tree API 只收已存在的 blob sha，所以先传）
            for e, p in upload:
                data = open(p, "rb").read()
                b = json.loads(gh(f"repos/{REPO}/git/blobs", payload={
                    "content": base64.b64encode(data).decode(), "encoding": "base64"}))
                e["sha"] = b["sha"]
            new_tree = json.loads(gh(f"repos/{REPO}/git/trees", payload={
                "base_tree": tree_sha, "tree": entries}))
            new_commit = json.loads(gh(f"repos/{REPO}/git/commits", payload={
                "message": args.message, "tree": new_tree["sha"], "parents": [base]}))
            gh(f"repos/{REPO}/git/refs/heads/{BRANCH}", "--method", "PATCH",
               payload={"sha": new_commit["sha"], "force": False})
            print(f"已推送 {new_commit['sha'][:8]}（本地和远端内容一致，父提交不同）")
            return 0
        except RuntimeError as e:
            print(f"第 {attempt} 次失败：{e}", file=sys.stderr)
            time.sleep(3)
    return 1


if __name__ == "__main__":
    sys.exit(main())
