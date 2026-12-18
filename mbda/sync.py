"""Send results to GitHub and Overleaf, and bring them back.

    python -m mbda.sync pull                 # results branch -> results/ on this machine
    python -m mbda.sync push [run ...]       # these runs (default: every local one) -> GitHub, then Overleaf

Environment (Kaggle Secrets); a part is skipped when its variables are missing:
    GITHUB_TOKEN           fine-grained token for this repository only, permission Contents: read and write
    GITHUB_REPO            owner/name (default: the `origin` remote of this checkout)
    OVERLEAF_TOKEN         Overleaf > Account settings > Git integration (needs a plan with Git integration)
    OVERLEAF_PROJECT_ID    the id in https://www.overleaf.com/project/<id>

Results live on their own branch (sync.results_branch), so pushing from Kaggle never collides with code on main.
Tokens reach git through the environment: never in a URL, in .git/config or in the notebook output.
"""
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile

from mbda import config as C
from mbda import report

HELPER = '!f() { test "$1" = get && echo "username=$SYNC_USER" && echo "password=$SYNC_TOKEN"; }; f'
IDENT = ["-c", "user.name=mbda-sync", "-c", "user.email=mbda-sync@localhost.invalid"]


class Remote:
    """A throw-away clone of one branch, in the temp folder so it never lands in a Kaggle output."""

    def __init__(self, url, user, token, branch):
        self.url, self.branch, self.token = url, branch, token
        self.env = {**os.environ, "SYNC_USER": user, "SYNC_TOKEN": token, "GIT_TERMINAL_PROMPT": "0"}
        self.dir = tempfile.mkdtemp(prefix="mbda_sync_")
        self.git("init", "-q")
        self.git("remote", "add", "origin", url)

    def git(self, *a, check=True):
        # the empty helper first drops the machine's own helpers, so none of them stores the token
        r = subprocess.run(["git", "-c", "credential.helper=", "-c", "credential.helper=" + HELPER,
                            "-c", "core.autocrlf=false", *IDENT, *a], cwd=self.dir, env=self.env,
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
        if check and r.returncode:
            msg = r.stderr.strip().replace(self.token, "***") if self.token else r.stderr.strip()
            raise RuntimeError(f"git {a[0]} failed for {self.url}: {msg[-400:]}")
        return r

    def checkout(self):
        """Working tree = the remote branch as it is now. False (and an empty tree) if it does not exist yet."""
        if self.branch is None:                                # Overleaf: whatever its default branch is called
            m = re.search(r"ref: refs/heads/(\S+)\s+HEAD", self.git("ls-remote", "--symref", "origin", "HEAD").stdout)
            self.branch = m.group(1) if m else "master"
        if not self.git("ls-remote", "--heads", "origin", f"refs/heads/{self.branch}").stdout.strip():
            self.git("symbolic-ref", "HEAD", f"refs/heads/{self.branch}")
            self.git("update-ref", "-d", "HEAD", check=False)
            self.git("read-tree", "--empty")
            self.git("clean", "-fdqx")
            return False
        self.git("fetch", "-q", "--depth", "1", "origin", self.branch)
        self.git("checkout", "-q", "-f", "-B", self.branch, "FETCH_HEAD")
        self.git("clean", "-fdqx")
        return True

    def publish(self, update, message, tries=5):
        """update(folder) edits the fresh tree; repeated on the new state when someone else pushed meanwhile.
        False = nothing changed."""
        for i in range(tries):
            self.checkout()
            update(self.dir)
            self.git("add", "-A")
            if not self.git("status", "--porcelain").stdout.strip():
                return False
            self.git("commit", "-q", "-m", message)
            last = i == tries - 1
            if self.git("push", "-q", "origin", f"HEAD:refs/heads/{self.branch}", check=last).returncode == 0:
                return True

    def close(self):
        def writable(fn, path, _):                             # git objects are read-only, Windows refuses to delete
            try:
                os.chmod(path, stat.S_IWRITE)
                fn(path)
            except OSError:                                    # a leftover temp folder is no reason to stop a sync
                pass
        shutil.rmtree(self.dir, onerror=writable)


def _origin():
    r = subprocess.run(["git", "-c", "safe.directory=*", "remote", "get-url", "origin"], cwd=C.PROJECT,
                       capture_output=True, text=True)
    m = re.search(r"github\.com[:/]([^/]+/[^/]+?)(?:\.git)?/?$", r.stdout.strip())
    return m.group(1) if m else None


def repo_name():
    return os.environ.get("GITHUB_REPO") or _origin()


def github_read(log=print):
    repo = repo_name()
    if not repo:
        log("sync: this folder is not a clone of a GitHub repository (or set GITHUB_REPO=owner/name)")
        return None
    return Remote(f"https://github.com/{repo}.git", "x-access-token", os.environ.get("GITHUB_TOKEN") or "",
                  C.load_base()["sync"]["results_branch"])


def github(log=print):
    token, repo = os.environ.get("GITHUB_TOKEN"), repo_name()
    if not token or not repo:
        log("sync: GITHUB_TOKEN or the repository is not set, GitHub skipped")
        return None
    return Remote(f"https://github.com/{repo}.git", "x-access-token", token, C.load_base()["sync"]["results_branch"])


def overleaf(log=print):
    token, pid = os.environ.get("OVERLEAF_TOKEN"), os.environ.get("OVERLEAF_PROJECT_ID")
    if not token or not pid:
        log("sync: OVERLEAF_TOKEN / OVERLEAF_PROJECT_ID not set, Overleaf skipped")
        return None
    return Remote(f"https://git.overleaf.com/{pid}", "git", token, None)


def _copy(src, dst):
    if os.path.isdir(src):
        shutil.copytree(src, dst, dirs_exist_ok=True)


def pull(results=report.RESULTS, log=print, gh=github_read):
    """Results of every session and account -> results/. A public repository needs no token."""
    r = gh(log)
    if r is None:
        return False
    try:
        if not r.checkout():
            log("sync: no results branch yet")
            return False
        _copy(os.path.join(r.dir, "runs"), os.path.join(results, "runs"))
        return True
    finally:
        r.close()


def push(names, results=report.RESULTS, log=print, gh=github, ol=overleaf):
    """Publish the given runs. The reports are built from the whole branch, so also from other sessions' runs."""
    def to_branch(tree):
        for n in names:
            _copy(os.path.join(results, "runs", n), os.path.join(tree, "runs", n))
        report.build(tree)
        _copy(os.path.join(tree, "runs"), os.path.join(results, "runs"))
        _copy(os.path.join(tree, "paper"), os.path.join(results, "paper"))

    r = gh(log)
    if r is None:
        report.build(results)
    else:
        try:
            changed = r.publish(to_branch, "results: " + ", ".join(names))
            log(f"sync: GitHub {'updated' if changed else 'up to date'}")
        finally:
            r.close()

    r = ol(log)
    if r is not None:
        folder = C.load_base()["sync"]["overleaf_dir"]
        try:
            changed = r.publish(lambda tree: _copy(os.path.join(results, "paper"), os.path.join(tree, folder)),
                                "Update generated results")
            log(f"sync: Overleaf {'updated' if changed else 'up to date'}")
        finally:
            r.close()


if __name__ == "__main__":
    cmd, args = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if cmd == "pull":
        pull()
        report.build()
    elif cmd == "push":
        d = os.path.join(report.RESULTS, "runs")
        push(args or (sorted(os.listdir(d)) if os.path.isdir(d) else []))
    else:
        sys.exit(__doc__)
