"""MLflow (https://github.com/mlflow/mlflow) on your own machine, filled from the `results` branch on GitHub.

    python -m mbda.mlflow_ui                 # then open http://127.0.0.1:5000

While it is open it looks for new results every 5 minutes, so it follows the runs on Kaggle (which send their curves
every 30 minutes). No MLflow account or server is needed. Everything it writes is in mlflow_view/: delete that folder
to rebuild it. Needs: pip install mlflow matplotlib pyyaml requests   (no torch)
"""
import argparse
import csv
import json
import math
import os
import pathlib
import subprocess
import sys
import time

from mbda import config as C
from mbda import report, sync

VIEW = os.path.join(C.PROJECT, "mlflow_view")


def rows_of(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fill(results=report.RESULTS, view=VIEW, log=print):
    """results/runs/* -> MLflow runs; only what is new since the last call. Returns the tracking URI."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    from mlflow.entities import Metric, Param, RunTag
    from mlflow.tracking import MlflowClient
    os.makedirs(view, exist_ok=True)
    uri = "sqlite:///" + os.path.join(view, "mlflow.db").replace("\\", "/")
    c, name = MlflowClient(tracking_uri=uri), C.load_base()["mlflow"]["experiment"]
    exp = c.get_experiment_by_name(name)
    eid = exp.experiment_id if exp else c.create_experiment(
        name, artifact_location=pathlib.Path(view, "artifacts").absolute().as_uri())
    have = {r.data.tags.get("run"): r for r in c.search_runs([eid], max_results=1000)}

    for run in report._listdir(os.path.join(results, "runs")):
        d = os.path.join(results, "runs", run)
        if not os.path.exists(os.path.join(d, "config.yaml")):
            continue
        cfg = C._read(os.path.join(d, "config.yaml"))
        curves = {k: rows_of(os.path.join(d, k + ".csv")) for k in ("train", "valid")}
        last, tested = max([int(r["step"]) for v in curves.values() for r in v], default=0), ""
        if os.path.exists(os.path.join(d, "summary.json")):
            with open(os.path.join(d, "summary.json"), encoding="utf-8") as f:
                summary = json.load(f)
            tested = f"{summary['scores']['SDR']['avg']:.6f}"
        old = have.get(run)
        seen, seen_test = (int(old.data.tags.get("step", 0)), old.data.tags.get("tested", "")) if old else (0, "")
        if old and (last < seen or (seen_test and seen_test != tested)):     # trained again from the start
            c.delete_run(old.info.run_id)
            old, seen, seen_test = None, 0, ""
        if old and (last, tested) == (seen, seen_test):
            continue
        now = int(time.time() * 1000)
        if not old:
            old = c.create_run(eid, run_name=run, tags={"run": run})
            c.log_batch(old.info.run_id, params=[Param(k, str(v)[:500]) for k, v in C.flatten(cfg).items()])
        rid = old.info.run_id
        metrics = [(f"{k}/{m}", float(v), int(r["step"])) for k, rs in curves.items() for r in rs
                   if int(r["step"]) > seen for m, v in r.items() if m not in ("step", "epoch") and v != ""]
        if tested and not seen_test:
            at = int(summary["best_step"])
            metrics += [(f"test/{m}_{src}", float(v), at) for m, x in summary["scores"].items()
                        for src, v in x.items() if v is not None]
            metrics.append(("test/rtf", float(summary["rtf"]), at))
        metrics = [Metric(k, v, now, s) for k, v, s in metrics if math.isfinite(v)]
        for i in range(0, len(metrics), 1000):                 # the limit of one MLflow request
            c.log_batch(rid, metrics=metrics[i:i + 1000])
        for f in ("config.yaml", "summary.json", "test_tracks.csv", "tau.npz"):
            if os.path.exists(os.path.join(d, f)):
                c.log_artifact(rid, os.path.join(d, f))
        if tested:
            c.set_terminated(rid, "FINISHED")
        c.log_batch(rid, tags=[RunTag("step", str(last)), RunTag("tested", tested),
                               RunTag("group", str(cfg["exp"]["group"])),
                               RunTag("state", "done" if tested else f"step {last}/{cfg['train']['steps']}")])
        log(f"mlflow: {run} at step {last}" + (", tested" if tested else ""))
    return uri


def refresh():
    try:
        sync.pull()
    except Exception as e:  # noqa: BLE001 -- offline: show what is here
        print(f"GitHub could not be read, showing only local results ({e})")
    return fill()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default="5000")
    ap.add_argument("--minutes", type=float, default=5)
    a = ap.parse_args()
    uri = refresh()
    ui = subprocess.Popen([sys.executable, "-m", "mlflow", "ui", "--backend-store-uri", uri, "--port", a.port])
    print(f"open http://127.0.0.1:{a.port}  (Ctrl+C to stop)", flush=True)
    try:
        while True:
            try:
                return ui.wait(a.minutes * 60)
            except subprocess.TimeoutExpired:
                refresh()
    except KeyboardInterrupt:
        return 0
    finally:
        ui.terminate()


if __name__ == "__main__":
    sys.exit(main())
