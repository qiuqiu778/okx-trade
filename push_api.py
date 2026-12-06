"""用 GitHub Contents API 直接更新文件（git push 被墙时的备用通道）。"""
import base64
import subprocess
import sys

REPO = "qiuqiu778/okx-trade"


def gh(*args):
    r = subprocess.run(["gh", "api", *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip()[:300])
    return r.stdout.strip()


def put(path):
    sha = ""
    try:
        sha = gh(f"/repos/{REPO}/contents/{path}", "--jq", ".sha")
    except RuntimeError:
        sha = ""            # 新文件
    content = base64.b64encode(open(path, "rb").read()).decode()
    args = ["-X", "PUT", f"/repos/{REPO}/contents/{path}",
            "-f", f"message=update {path}",
            "-f", f"content={content}",
            "-f", "branch=main"]
    if sha:
        args += ["-f", f"sha={sha}"]
    gh(*args)
    print(f"  pushed {path} ({len(content)} b64 chars, sha={'yes' if sha else 'new'})")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        put(p)
