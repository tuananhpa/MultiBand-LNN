"""Which configs are trained, which are not, and which group each belongs to.

    python -m mbda.status            # reads GitHub (no token for a public repository) and the MLflow server first
    python -m mbda.status --local    # only what is on this machine

The same table is README.md on the `results` branch of the repository.
"""
import os
import sys

from mbda import config as C
from mbda import report, sync
from mbda.tracking import Tracker

MARK = {"done": "[x]", "failed": "[!]", "tested next": "[~]", "training": "[~]", "new": "[ ]"}


def rows(results=report.RESULTS, online=True):
    runs_dir, seen = os.path.join(results, "runs"), Tracker(C.load_base()).overview() if online else {}
    return report.states(runs_dir, report.load(runs_dir), C.list_exps(), seen)


def show(table):
    for g, title in report.TITLES.items():
        part = [r for r in table if r["group"] == g]
        if part:
            print(f"\n{g}: {title}  ({sum(r['key'] == 'done' for r in part)}/{len(part)} xong)")
            for r in part:
                sdr = "" if r["test"] is None else f"test SDR {r['test']:.2f}"
                print(f"  {MARK[r['key']]} {r['run']:22s} {r['state']:20s} {sdr}".rstrip())
    print(flush=True)


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(errors="replace")                        # old Windows code pages
    local = "--local" in sys.argv
    if not local:
        try:
            sync.pull()
        except Exception as e:  # noqa: BLE001
            print(f"GitHub could not be read, showing only local results ({e})")
    show(rows(online=not local))
