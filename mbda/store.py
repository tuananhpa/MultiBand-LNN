"""Checkpoints in the assets of one GitHub release, so a paused run continues in any later Kaggle session.

One file per run, <run>--step<step>.tar (last.pt, best.pt, curves, log), in the release `sync.checkpoint_tag` of the
user's own repository. A new file is complete before the older one of the same run is deleted. Files up to 2 GB are
allowed there; git itself refuses files over 100 MB. In a public repository the checkpoints are public too.

Needs GITHUB_TOKEN (Contents: read and write), the same one that mbda/sync.py uses.
"""
import os
import re
import tarfile
import time

from mbda import config as C

FILES = ("last.pt", "best.pt", "train.csv", "valid.csv", "log.txt", "log.csv")
ASSET = re.compile(r"(?P<run>.+)--step(?P<step>\d+)\.tar")


class Store:
    def __init__(self, repo, token, tag, log=print, tries=3, wait=5):
        self.api = f"{os.environ.get('GITHUB_API_URL', 'https://api.github.com')}/repos/{repo}"
        self.repo, self.token, self.tag, self.log, self.tries, self.wait = repo, token, tag, log, tries, wait

    def call(self, method, url, ok=(200, 201, 204), **k):
        import requests
        head = {"Authorization": f"Bearer {self.token}", "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28", **k.pop("headers", {})}
        r = requests.request(method, url, headers=head, timeout=(20, 600), **k)   # drops the token on a redirect
        if r.status_code not in ok:
            raise RuntimeError(f"GitHub {method} {url.split('?')[0]}: {r.status_code} {r.text[:200]}")
        return r

    def release(self, create=False):
        r = self.call("GET", f"{self.api}/releases/tags/{self.tag}", ok=(200, 404))
        if r.status_code == 404 and create:
            r = self.call("POST", f"{self.api}/releases", ok=(201, 422), json={
                "tag_name": self.tag, "name": "Checkpoints", "prerelease": True,
                "body": "Written by mbda/store.py: the newest checkpoint of every run. Do not edit."})
            if r.status_code == 422:                           # the run on the other GPU created it first
                r = self.call("GET", f"{self.api}/releases/tags/{self.tag}")
        return r.json() if r.status_code in (200, 201) else None

    def assets(self, rel, run):
        """[(step, asset)] of one run, oldest first."""
        out, page = [], 1
        while True:
            got = self.call("GET", f"{self.api}/releases/{rel['id']}/assets?per_page=100&page={page}").json()
            for a in got:
                m = ASSET.fullmatch(a["name"])
                if m and m["run"] == run:
                    out.append((int(m["step"]), a))
            if len(got) < 100:
                return sorted(out, key=lambda x: x[0])
            page += 1

    def _retry(self, what, fn):
        for i in range(self.tries):
            try:
                return fn()
            except Exception as e:  # noqa: BLE001 -- a network error must never stop a training
                self.log(f"checkpoint: {what} failed ({type(e).__name__}: {str(e).replace(self.token, '***')[:250]})")
                if i < self.tries - 1:
                    time.sleep(self.wait * 3 ** i)
        return None

    def check(self):
        """True if the token may write; also creates the release once, before two trainings need it."""
        def go():
            rel = self.release(create=True)
            self.call("PATCH", f"{self.api}/releases/{rel['id']}", json={"name": "Checkpoints"})   # reading proves nothing
            return True
        return self._retry("access", go) is True

    def save(self, run, step, folder):
        """Upload the checkpoint in `folder`; True when it is on GitHub."""
        name, path = f"{run}--step{step:07d}.tar", os.path.join(folder, "upload.tar")

        def go():
            rel = self.release(create=True)
            old = self.assets(rel, run)
            if not any(a["name"] == name and a["state"] == "uploaded" for _, a in old):
                for _, a in old:
                    if a["name"] == name:                      # left over from an upload that broke off
                        self.call("DELETE", f"{self.api}/releases/assets/{a['id']}")
                with open(path, "rb") as f:
                    self.call("POST", rel["upload_url"].split("{")[0] + f"?name={name}", data=f,
                              headers={"Content-Type": "application/x-tar"})
            for _, a in old:
                if a["name"] != name:
                    self.call("DELETE", f"{self.api}/releases/assets/{a['id']}", ok=(204, 404))
            return True

        try:
            with tarfile.open(path, "w") as t:
                for f in FILES:
                    if os.path.exists(os.path.join(folder, f)):
                        t.add(os.path.join(folder, f), f)
            return self._retry("upload", go) is True
        except OSError as e:                                   # e.g. disk full: training goes on
            self.log(f"checkpoint: packing failed ({e})")
            return False
        finally:
            if os.path.exists(path):
                os.remove(path)

    def newest(self, run):
        """(step, asset) or None."""
        def go():
            rel = self.release()
            return [x for x in self.assets(rel, run) if x[1]["state"] == "uploaded"] if rel else []
        found = self._retry("lookup", go)
        if found is None:                                      # not "no checkpoint": starting over would replace it
            raise RuntimeError(f"cannot read the checkpoints on GitHub, so it is unknown whether {run} was started "
                               "before. Run the same command again.")
        return found[-1] if found else None

    def fetch(self, asset, folder):
        """Unpack a checkpoint into `folder`."""
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, "download.tar")

        def go():
            with self.call("GET", f"{self.api}/releases/assets/{asset['id']}", stream=True,
                           headers={"Accept": "application/octet-stream"}) as r, open(path, "wb") as f:
                for block in r.iter_content(1 << 20):
                    f.write(block)
            if os.path.getsize(path) != asset["size"]:
                raise RuntimeError("incomplete download")
            return True

        try:
            if not self._retry("download", go):
                raise RuntimeError(f"cannot download {asset['name']} from GitHub. Run the same command again.")
            with tarfile.open(path) as t:
                for m in t.getmembers():
                    if m.name in FILES and m.isfile():         # only the known files, never a path from the archive
                        with t.extractfile(m) as src, open(os.path.join(folder, m.name), "wb") as dst:
                            while block := src.read(1 << 20):
                                dst.write(block)
        finally:
            if os.path.exists(path):
                os.remove(path)


def open_store(log=print):
    """The store of this checkout, or None without GITHUB_TOKEN."""
    from mbda.sync import repo_name
    token, repo = os.environ.get("GITHUB_TOKEN"), repo_name()
    return Store(repo, token, C.load_base()["sync"]["checkpoint_tag"], log) if token and repo else None
