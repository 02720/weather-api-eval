#!/usr/bin/env python3
"""把当前工作树发布为 main 分支末尾的单个数据快照提交，同时保留代码提交历史。

不变式（第一性原理：代码需要逐提交追溯，运行数据只需要当前快照）：
  main = 代码提交历史 + 末尾单个数据快照提交 D
  - D 由 weather-eval-bot 创建，标题固定以 ``chore: 数据快照`` 开头；
  - D 相对父提交的差异只包含 ``data/`` 与 ``reports/``（数据仍留在仓库中）。

每轮 Action 调用本脚本：
  1. 若 main 顶端就是 D（常态）：用当前工作树生成新的 D'（父提交 = D 的父提交）
     并 force-push 覆盖 main —— 代码提交历史的哈希与内容逐位不变，只替换数据快照。
  2. 若维护者把代码提交 C 推到了 D 之上（历史 ... P -> D -> C）：
     先把 C 重放到 P 上得到 C'（保留提交信息与作者），再生成新的 D'，force-push
     覆盖 main —— 代码变更持续留在 git 历史里，同时历史中始终只有一个数据快照提交。
  3. 若重放冲突（极少见，例如代码提交改动了 data/reports）：
     退回为把新 D' 追加在当前 tip 之上（不丢代码、不丢当轮快照），并打印警告。
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BOT_NAME = "weather-eval-bot"
BOT_EMAIL = "bot@weather-eval.local"
DATA_SUBJECT = "chore: 数据快照（单提交滚动）"
DATA_MESSAGE = DATA_SUBJECT + "\n\n由 GitHub Actions 自动更新；仅保留当前快照，不保留历史。"


def _run(args: list[str], cwd: Path, env: dict[str, str] | None = None,
         check: bool = True) -> subprocess.CompletedProcess:
    full_env = os.environ.copy()
    if env:
        full_env.update(env)
    return subprocess.run(args, cwd=str(cwd), env=full_env, check=check,
                          text=True, capture_output=True)


def _git(repo: Path, *args: str, env: dict[str, str] | None = None) -> str:
    return _run(["git", *args], cwd=repo, env=env).stdout.strip()


def _is_data_commit(repo: Path, sha: str) -> bool:
    out = _git(repo, "show", "-s", "--format=%an%x00%s", sha)
    name, _, subject = out.partition("\x00")
    return name == BOT_NAME and subject.startswith("chore: 数据快照")


def _find_data_commit(repo: Path, head: str) -> str | None:
    """在 HEAD 的最近历史里找最近的数据快照提交（找不到返回 None）。"""
    out = _git(repo, "log", "-n", "200", "--format=%H%x00%an%x00%s", head)
    for line in out.splitlines():
        sha, _, rest = line.partition("\x00")
        name, _, subject = rest.partition("\x00")
        if name == BOT_NAME and subject.startswith("chore: 数据快照"):
            return sha
    return None


def _parent(repo: Path, sha: str) -> str | None:
    out = _run(["git", "rev-parse", "--verify", f"{sha}^"], cwd=repo, check=False).stdout.strip()
    return out or None


def _rebase_code_commits(repo: Path, tip: str, data_commit: str, base: str) -> str | None:
    """把 data_commit..tip 的代码提交重放到 base 之上，返回新 tip；冲突返回 None。"""
    tmp = Path(tempfile.mkdtemp(prefix="weather-eval-rebase-"))
    try:
        _git(repo, "worktree", "add", "--detach", str(tmp), tip)
        ident = ["-c", f"user.name={BOT_NAME}", "-c", f"user.email={BOT_EMAIL}"]
        res = _run(["git", *ident, "rebase", "--onto", base, data_commit],
                   cwd=tmp, check=False)
        if res.returncode != 0:
            _run(["git", "rebase", "--abort"], cwd=tmp, check=False)
            return None
        return _git(tmp, "rev-parse", "HEAD")
    finally:
        _run(["git", "worktree", "remove", "--force", str(tmp)], cwd=repo, check=False)
        shutil.rmtree(tmp, ignore_errors=True)


def _clean_runtime_junk(repo: Path) -> None:
    for top in ("data", "reports"):
        root = repo / top
        if not root.is_dir():
            continue
        for p in root.rglob("*"):
            if p.is_file() and (p.name.endswith(".lock") or p.name.endswith(".tmp")):
                try:
                    p.unlink()
                except OSError:
                    pass


def _build_tree(repo: Path, base: str | None, whole_worktree: bool) -> str:
    """构造数据快照提交的树。

    - whole_worktree=True：本地工作树代码就是目标代码（常态 / 仅重放本 job 的
      历史），整棵工作树按 .gitignore 入树；
    - 否则：以远端最新代码树（base）为底，只把当前工作树里的 data/ 与 reports/
      覆盖进去——避免并发推送的代码提交被旧工作树代码回退。
    """
    _clean_runtime_junk(repo)
    index_dir = Path(tempfile.mkdtemp(prefix="weather-eval-index-"))
    index_file = index_dir / "index"
    env = {"GIT_INDEX_FILE": str(index_file)}
    try:
        if whole_worktree or not base:
            _git(repo, "read-tree", "--empty", env=env)
            _git(repo, "add", "-A", env=env)
        else:
            _git(repo, "read-tree", base, env=env)
            paths = [p for p in ("data", "reports") if (repo / p).exists()]
            if paths:
                _git(repo, "add", "-A", "--", *paths, env=env)
        return _git(repo, "write-tree", env=env)
    finally:
        shutil.rmtree(index_dir, ignore_errors=True)


def publish(repo: Path) -> str:
    # 先取远端最新 main：eval 可能跑很久，期间维护者可能推了代码提交。
    # 以远端 main 为代码基准，绝不用旧工作树的代码把新提交覆盖掉。
    _git(repo, "fetch", "origin", "main")
    head = _git(repo, "rev-parse", "HEAD")
    remote_tip = _git(repo, "rev-parse", "FETCH_HEAD")
    data_commit = (remote_tip if _is_data_commit(repo, remote_tip)
                   else _find_data_commit(repo, remote_tip))

    new_parent: str | None = remote_tip
    rebased = False
    fallback = False
    if data_commit:
        base = _parent(repo, data_commit)
        if data_commit == remote_tip:
            # 常态：远端 tip 就是数据快照提交，直接替换它，代码历史逐位不动。
            new_parent = base
        elif base is not None:
            rebased_tip = _rebase_code_commits(repo, remote_tip, data_commit, base)
            if rebased_tip is not None:
                new_parent = rebased_tip
                rebased = True
            else:
                print(f"::warning::代码提交重放冲突，退回追加模式（保留代码与快照，"
                      f"历史中暂时多一个旧数据提交 {data_commit[:8]}）", file=sys.stderr)
                new_parent = remote_tip
                fallback = True
        else:
            # 数据提交是根提交（没有代码历史可挂）：追加在当前 tip 之上
            new_parent = remote_tip
            fallback = True

    # 工作树代码与远端代码一致（常态）时直接整树入快照；远端在本次运行期间
    # 前进了（有新代码提交）时，以远端代码树为底只覆盖 data/reports。
    whole_worktree = (remote_tip == head) and not fallback
    tree = _build_tree(repo, new_parent, whole_worktree=whole_worktree)

    commit_env = {
        "GIT_AUTHOR_NAME": BOT_NAME,
        "GIT_AUTHOR_EMAIL": BOT_EMAIL,
        "GIT_COMMITTER_NAME": BOT_NAME,
        "GIT_COMMITTER_EMAIL": BOT_EMAIL,
    }
    args = ["commit-tree", tree, "-m", DATA_MESSAGE]
    if new_parent:
        args += ["-p", new_parent]
    commit = _git(repo, *args, env=commit_env)
    _git(repo, "push", "--force", "origin", f"{commit}:refs/heads/main")

    files = _git(repo, "ls-tree", "-r", "--name-only", commit).splitlines()
    n_files = len([f for f in files if f])
    mode = ("重放代码提交后替换" if rebased
            else "追加" if fallback
            else "替换" if data_commit == remote_tip
            else "替换（代码基准已更新）")
    print(f"main 已更新为单数据快照提交：{commit}（{mode}，{n_files} 个文件，"
          f"父提交 {new_parent[:8] if new_parent else '无'}）")
    return commit


def main() -> int:
    repo = Path(_git(Path.cwd(), "rev-parse", "--show-toplevel"))
    publish(repo)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
