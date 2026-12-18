"""Find the newest checkpoint of a run, wherever an earlier session left it."""
import glob
import os
import shutil
import tempfile

import torch

from mbda import config as C
from mbda.store import FILES, open_store
from mbda.tracking import Tracker


def step_of(path):
    if not os.path.exists(path):
        return -1
    return int(torch.load(path, map_location="cpu", weights_only=False, mmap=True)["step"])


def compatible(old, new):
    """Refuse to continue a run under a changed recipe: its result would belong to neither config."""
    pick = lambda c: C.flatten({**C.conditions(c), "model": c["model"], "loss": c["loss"],  # noqa: E731
                                "seed": c["run"]["seed"]})
    a, b = pick(old), pick(new)
    diff = [f"{k}: {a.get(k)} -> {b.get(k)}" for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
    if diff:
        raise RuntimeError("last.pt was trained with another config (" + "; ".join(diff) +
                           "). Use another --name, or, to start again, delete the run folder "
                           "and the run's file in the `checkpoints` release on GitHub.")


def prepare(name, cfg, log=print):
    """Put the newest last.pt (and its logs) in runs/<name>/. Order: this machine, /kaggle/input, GitHub, MLflow server."""
    run = os.path.join(C.project_path(cfg["run"]["out"]), name)
    best = step_of(os.path.join(run, "last.pt"))
    for path in glob.glob(f"/kaggle/input/**/runs/{name}/last.pt", recursive=True):
        s = step_of(path)
        if s > best:
            os.makedirs(run, exist_ok=True)
            for f in FILES:
                src = os.path.join(os.path.dirname(path), f)
                if os.path.exists(src):
                    shutil.copy(src, run)
            best = s
            log(f"checkpoint: step {s} from {path}")
    store = open_store(log)
    found = store.newest(name) if store else None
    if found and found[0] > best:
        store.fetch(found[1], run)
        best = step_of(os.path.join(run, "last.pt"))
        log(f"checkpoint: step {best} from GitHub ({found[1]['name']})")
    t = Tracker(cfg, log)
    if t.on and t.remote and best < 0:                         # a fresh machine: look on the server
        rid = t.find(name)
        if rid:
            tmp = run + ".download"
            ok = t.download(rid, "checkpoints/last.pt", tmp)
            if ok:
                os.makedirs(run, exist_ok=True)
                for art in ("checkpoints/best.pt", "train.csv", "valid.csv", "log.txt", "log.csv"):
                    t.download(rid, art, tmp)
                for d, _, files in os.walk(tmp):
                    for f in files:
                        shutil.copy(os.path.join(d, f), run)
                best = step_of(os.path.join(run, "last.pt"))
                trim(run, best)
                log(f"checkpoint: step {best} from MLflow run {rid}")
            shutil.rmtree(tmp, ignore_errors=True)
    # log.csv only grows, so the longer copy has every row: the published one may be newer than the checkpoint
    size = lambda p: os.path.getsize(p) if os.path.exists(p) else 0  # noqa: E731
    mine, published = os.path.join(run, "log.csv"), os.path.join(C.PROJECT, "results", "runs", name, "log.csv")
    if size(published) > size(mine):
        os.makedirs(run, exist_ok=True)
        shutil.copy(published, mine)
    return best


def fetch_results(name, cfg, log=print):
    """Test results of a run finished in another session, from the MLflow server -> results/runs/<name>/."""
    out, t = os.path.join(C.PROJECT, "results", "runs", name), Tracker(cfg, log)
    rid = t.find(name) if t.on and t.remote else None
    if not rid or not t.has(rid, "test/summary.json"):
        return False
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        if not t.download(rid, "test", tmp):
            return False
        os.makedirs(out, exist_ok=True)
        for art in ("config.yaml", "train.csv", "valid.csv", "log.csv"):
            t.download(rid, art, tmp)
        for d, _, files in os.walk(tmp):
            for f in sorted(files, key=lambda f: f == "summary.json"):
                shutil.copy(os.path.join(d, f), out)
    return True


def trim(run, step):
    """The csv files are uploaded every epoch, last.pt less often: drop the rows that will be trained again."""
    for f in ("train.csv", "valid.csv"):
        path = os.path.join(run, f)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                lines = fh.read().splitlines()
            keep = lines[:1] + [x for x in lines[1:] if int(x.split(",")[0]) <= step]
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("\n".join(keep) + "\n")
