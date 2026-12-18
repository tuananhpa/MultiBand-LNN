"""MLflow tracking (https://github.com/mlflow/mlflow), after lrf-research-mss: logging can fail, training goes on.

Where it is written, credentials from the environment only:
    DAGSHUB_USER + DAGSHUB_TOKEN                     the MLflow server mlflow.dagshub_uri, live
    MLFLOW_TRACKING_URI (+ _USERNAME / _PASSWORD)    any other MLflow server
Neither: the local database mlflow.local_db. On Kaggle that file ends with the session; `python -m mbda.mlflow_ui` then
shows the runs of the `results` branch in MLflow on your own machine.
"""
import os

from mbda.config import flatten, project_path


def server_uri(cfg):
    e = os.environ
    if e.get("DAGSHUB_USER") and e.get("DAGSHUB_TOKEN"):
        e["MLFLOW_TRACKING_USERNAME"], e["MLFLOW_TRACKING_PASSWORD"] = e["DAGSHUB_USER"], e["DAGSHUB_TOKEN"]
        return cfg["mlflow"]["dagshub_uri"]
    return e.get("MLFLOW_TRACKING_URI")


class Tracker:
    def __init__(self, cfg, log=print):
        self.cfg, self.log, self.on, self.mf = cfg, log, bool(cfg["mlflow"]["enabled"]), None
        self.remote = False
        if not self.on:
            return
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")     # unreadable in a notebook log
        # a dead server must cost seconds, not the minutes of MLflow's default retries
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "3")
        try:
            import mlflow
        except ImportError:
            self.on = False
            log("mlflow: not installed (pip install mlflow), tracking off")
            return
        self.mf, uri = mlflow, server_uri(cfg)
        # not bool(uri): set_tracking_uri puts the local database in the environment of child processes
        self.remote = bool(uri) and not uri.startswith(("sqlite:", "file:"))
        if not uri:
            uri = "sqlite:///" + project_path(cfg["mlflow"]["local_db"]).replace("\\", "/")
        self.uri = uri
        mlflow.set_tracking_uri(uri)

    def _try(self, what, fn, *a, **k):
        if not self.on:
            return None
        try:
            return fn(*a, **k)
        except Exception as e:  # noqa: BLE001 -- logging must never stop a run
            self.log(f"mlflow: {what} failed ({type(e).__name__}: {(str(e).splitlines() or [''])[0][:160]})")
            return None

    def check(self):
        """Reach the server and create the experiment; True if tracking works."""
        ok = self._try("connection", lambda: bool(self.mf.set_experiment(self.cfg["mlflow"]["experiment"])))
        if ok:
            self.log(f"mlflow: {self.uri} · experiment {self.cfg['mlflow']['experiment']}")
        return bool(ok)

    def find(self, name):
        """Newest MLflow run of this experiment name, or None."""
        def go():
            exp = self.mf.get_experiment_by_name(self.cfg["mlflow"]["experiment"])
            if exp is None:
                return None
            runs = self.mf.search_runs([exp.experiment_id], f"tags.run = '{name}'", max_results=1,
                                       order_by=["attributes.start_time DESC"], output_format="list")
            return runs[0].info.run_id if runs else None
        return self._try("lookup", go)

    def overview(self):
        """{run: {step, steps, valid, scores}} of every run on the server, newest first wins."""
        def go():
            exp, out = self.mf.get_experiment_by_name(self.cfg["mlflow"]["experiment"]), {}
            for r in self.mf.search_runs([exp.experiment_id], order_by=["attributes.start_time DESC"],
                                         output_format="list") if exp else []:
                m, name = r.data.metrics, r.data.tags.get("run")
                if name and "step" in m:
                    out.setdefault(name, {
                        "step": int(m["step"]), "steps": int(r.data.params["train.steps"]), "valid": m.get("valid/best"),
                        "group": r.data.params.get("exp.group"),
                        "scores": {k[len("test/SDR_"):]: v for k, v in m.items() if k.startswith("test/SDR_")}})
            return out
        return (self._try("overview", go) if self.remote else None) or {}

    def start(self, name, tags, resume):
        def go():
            self.mf.set_experiment(self.cfg["mlflow"]["experiment"])
            old = self.find(name) if resume else None
            if old:
                return self.mf.start_run(run_id=old)
            run = self.mf.start_run(run_name=name, tags={"run": name, **{k: str(v) for k, v in tags.items()}})
            self.mf.log_params({k: str(v)[:500] for k, v in flatten(self.cfg).items()})
            return run
        run = self._try("start", go)
        if run is None:
            self.on = False
        else:
            self.log(f"mlflow: run {run.info.run_id} on {self.uri}")

    def metrics(self, values, step):
        if self.on:
            self._try("metrics", self.mf.log_metrics, {k: float(v) for k, v in values.items()}, step=step)

    def files(self, paths, folder=None):
        """True if every existing file arrived."""
        ok = self.on
        for p in paths:
            if self.on and os.path.exists(p):
                ok &= self._try(f"upload {os.path.basename(p)}", lambda: self.mf.log_artifact(p, folder) or True) is True
        return ok

    def has(self, run_id, artifact):
        folder = os.path.dirname(artifact)
        files = self._try("listing", lambda: self.mf.artifacts.list_artifacts(run_id=run_id, artifact_path=folder))
        return any(f.path == artifact for f in files or [])

    def download(self, run_id, artifact, dst):
        return self._try(f"download {artifact}", self.mf.artifacts.download_artifacts, run_id=run_id,
                         artifact_path=artifact, dst_path=dst)

    def end(self, status="FINISHED"):
        if self.on:
            self._try("end", self.mf.end_run, status)
