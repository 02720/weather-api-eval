"""scripts/publish_snapshot.py 的行为测试：代码历史保留、数据快照单提交滚动。"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "publish_snapshot.py"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, text=True,
                          capture_output=True).stdout.strip()


def _init(tmp_path: Path):
    remote = tmp_path / "remote.git"
    _git(tmp_path, "init", "-q", "--bare", str(remote))
    repo = tmp_path / "repo"
    _git(tmp_path, "clone", "-q", str(remote), str(repo))
    _git(repo, "config", "user.name", "tester")
    _git(repo, "config", "user.email", "tester@example.com")
    (repo / ".gitignore").write_text("data/cache/\ndata/**/*.lock\n", encoding="utf-8")
    (repo / "src").mkdir()
    (repo / "src" / "app.py").write_text("v = 1\n", encoding="utf-8")
    (repo / "README.md").write_text("code\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "feat: 初始代码")
    _git(repo, "push", "-q", "origin", "HEAD:main")
    return remote, repo


def _publish(repo: Path) -> str:
    return subprocess.run([sys.executable, str(SCRIPT)], cwd=repo, check=True,
                          text=True, capture_output=True).stdout


def _sync(repo: Path) -> None:
    _git(repo, "fetch", "-q", "origin")
    _git(repo, "reset", "-q", "--hard", "origin/main")


def _write_data(repo: Path, value: str) -> None:
    (repo / "data" / "forecasts").mkdir(parents=True, exist_ok=True)
    (repo / "reports").mkdir(exist_ok=True)
    (repo / "data" / "forecasts" / "snap.json").write_text(value, encoding="utf-8")
    (repo / "reports" / "index.html").write_text(f"<p>{value}</p>", encoding="utf-8")
    (repo / "data" / "cache").mkdir(parents=True, exist_ok=True)
    (repo / "data" / "cache" / "derived.bin").write_text("cache", encoding="utf-8")
    (repo / "data" / "forecasts" / "x.lock").write_text("", encoding="utf-8")


def _subjects(repo: Path) -> list[str]:
    return _git(repo, "log", "--format=%s", "origin/main").splitlines()


def test_replace_data_commit_keeps_code_history_and_hash(tmp_path):
    remote, repo = _init(tmp_path)
    code_sha = _git(repo, "rev-parse", "HEAD")
    _write_data(repo, "d1")
    _publish(repo)
    _sync(repo)

    assert _subjects(repo) == ["chore: 数据快照（单提交滚动）", "feat: 初始代码"]
    assert _git(repo, "rev-parse", "origin/main^") == code_sha
    files = _git(repo, "ls-tree", "-r", "--name-only", "origin/main").splitlines()
    assert "data/forecasts/snap.json" in files
    assert "reports/index.html" in files
    assert "data/cache/derived.bin" not in files
    assert not any(f.endswith(".lock") for f in files)

    first_tip = _git(repo, "rev-parse", "origin/main")
    _write_data(repo, "d2")
    _publish(repo)
    _sync(repo)
    # 第二次发布只替换末尾数据提交：提交数不变、代码父提交哈希不变
    assert _subjects(repo) == ["chore: 数据快照（单提交滚动）", "feat: 初始代码"]
    assert _git(repo, "rev-parse", "origin/main^") == code_sha
    assert _git(repo, "rev-parse", "origin/main") != first_tip
    assert (repo / "data" / "forecasts" / "snap.json").read_text(encoding="utf-8") == "d2"
    assert _git(repo, "rev-list", "--count", "origin/main") == "2"


def test_code_commit_on_top_of_data_is_replayed_with_single_data_commit(tmp_path):
    remote, repo = _init(tmp_path)
    code_sha = _git(repo, "rev-parse", "HEAD")
    _write_data(repo, "d1")
    _publish(repo)
    _sync(repo)

    # 维护者在数据提交之上推一个普通代码提交
    (repo / "src" / "app.py").write_text("v = 2\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "fix: 更新代码")
    _git(repo, "push", "-q", "origin", "HEAD:main")
    code_commit = _git(repo, "rev-parse", "HEAD")

    _write_data(repo, "d2")
    _publish(repo)
    _sync(repo)

    assert _subjects(repo) == [
        "chore: 数据快照（单提交滚动）",
        "fix: 更新代码",
        "feat: 初始代码",
    ]
    assert _git(repo, "rev-list", "--count", "origin/main") == "3"
    assert _git(repo, "rev-parse", "origin/main~2") == code_sha
    assert (repo / "src" / "app.py").read_text(encoding="utf-8") == "v = 2\n"
    # 代码提交被重放到代码历史之上：内容/信息保留，且不再以旧数据提交为父
    assert _git(repo, "rev-parse", "origin/main~1") != code_commit
    changed = _git(repo, "diff-tree", "--no-commit-id", "--name-only", "-r", "origin/main").splitlines()
    assert changed and all(p.startswith(("data/", "reports/")) for p in changed)
    # 历史中只有一个数据快照提交
    assert _subjects(repo).count("chore: 数据快照（单提交滚动）") == 1


def test_remote_code_push_during_run_is_not_overwritten(tmp_path):
    """eval 运行期间维护者向远端推了代码提交：发布不能把新代码覆盖回旧工作树。"""
    remote, repo = _init(tmp_path)
    code_sha = _git(repo, "rev-parse", "HEAD")
    _write_data(repo, "d1")
    _publish(repo)
    _sync(repo)
    first_data = _git(repo, "rev-parse", "origin/main")

    # 另一个克隆在数据提交之上推代码提交 C
    other = tmp_path / "other"
    _git(tmp_path, "clone", "-q", "-b", "main", str(remote), str(other))
    _git(other, "config", "user.name", "other")
    _git(other, "config", "user.email", "other@example.com")
    (other / "src" / "app.py").write_text("v = 3\n", encoding="utf-8")
    _git(other, "add", "-A")
    _git(other, "commit", "-qm", "feat: 并发代码提交")
    _git(other, "push", "-q", "origin", "HEAD:main")
    remote_after_code = _git(other, "rev-parse", "HEAD")
    assert remote_after_code != first_data

    # 当前 runner 的工作树仍停留在旧数据提交上，只更新了数据
    _write_data(repo, "d2")
    _publish(repo)
    _sync(repo)

    assert _subjects(repo) == [
        "chore: 数据快照（单提交滚动）",
        "feat: 并发代码提交",
        "feat: 初始代码",
    ]
    assert _git(repo, "rev-list", "--count", "origin/main") == "3"
    assert _git(repo, "rev-parse", "origin/main~2") == code_sha
    assert (repo / "src" / "app.py").read_text(encoding="utf-8") == "v = 3\n"
    assert (repo / "data" / "forecasts" / "snap.json").read_text(encoding="utf-8") == "d2"
