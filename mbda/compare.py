"""Test scores of every finished run next to each other, from all sessions.

    python -m mbda.compare            # fetches the finished runs from GitHub and the MLflow server first
    python -m mbda.compare --local    # only what is on this machine

The runner prints the same table at the end of a session. The files for the paper are in results/paper/ (mbda/report.py).
"""
import os
import sys

from mbda import config as C
from mbda import report, sync
from mbda.resume import fetch_results
from mbda.tracking import Tracker


def fetch(results=report.RESULTS):
    """Bring the test results of runs finished elsewhere to this machine."""
    cfg = C.load_base()
    for name, r in Tracker(cfg).overview().items():
        if r["scores"] and C.exp_of(name) and not os.path.exists(os.path.join(results, "runs", name, "summary.json")):
            fetch_results(name, cfg)


def table(results=report.RESULTS):
    """Lines of text, best average first. `delta` is paired per track, so it is not the difference of two `avg`."""
    exps, (runs, cmp) = C.list_exps(), report.build(results)
    rows, sources = report.by_exp(runs, exps), [*C.load_base()["data"]["sources"], "avg"]
    if not rows:
        return ["chưa có run nào test xong để so sánh"]
    L = [f"{'SDR (dB)':18s}" + "".join(f"{s:>8s}" for s in sources) + f"{'params':>9s}   delta so với run gốc"]
    for n, r in sorted(rows.items(), key=lambda x: -x[1]["summary"]["scores"]["SDR"]["avg"]):
        s, c = r["summary"], cmp.get(n)
        tail = "" if c is None else f"{c['delta']:+.2f} so với {exps[n]['exp']['ref']} (p {'<0.001' if c['p'] < 1e-3 else format(c['p'], '.3f')})" + \
            ("" if c["same"] else "  KHÁC điều kiện train/test")
        L.append(f"{n:18s}" + "".join(f"{s['scores']['SDR'][k]:8.2f}" for k in sources)
                 + f"{s['params'] / 1e6:8.1f}M   {tail}".rstrip())
    return L


def show(online=True):
    if online:
        fetch()
    print("\nSo sánh trên tập test (delta âm = kém hơn run gốc, tính theo từng bài):")
    print("\n".join("  " + x for x in table()), flush=True)


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(errors="replace")                        # old Windows code pages
    local = "--local" in sys.argv
    if not local:
        try:
            sync.pull()
        except Exception as e:  # noqa: BLE001
            print(f"GitHub could not be read ({e})")
    show(online=not local)
