"""Keeps two sessions (two Kaggle notebooks, Kaggle + Colab, two accounts) from training the same run.

Both would write into the same MLflow run and replace each other's checkpoint. So a session claims a run before it starts:
a tag `claim/<run>` = "<session> <unix time>" on the MLflow experiment, renewed while the run trains and tests. Another
session that sees a fresh claim takes the next run of its list. A killed session stops renewing, and STALE seconds later
its run is free again.

Only with a shared MLflow server (DAGSHUB_USER + DAGSHUB_TOKEN, or MLFLOW_TRACKING_URI): sessions that cannot see each
other need different runs (--shard). If the server does not answer, training goes on without the protection and says so.
"""
import os
import tempfile
import threading
import time
import uuid

from mbda.tracking import Tracker

RENEW, STALE = 120, 900


def session_id():
    """The same for every command of one machine, so a cell that was stopped and started again finds its own claim."""
    path = os.path.join(tempfile.gettempdir(), "mbda_session_id")
    if not os.path.exists(path):
        with open(path, "w") as f:
            f.write(uuid.uuid4().hex[:12])
    with open(path) as f:
        return f.read().strip()


class Claims:
    def __init__(self, cfg, log=print, session=None, settle=5):
        t = Tracker(cfg, log)
        self.on, self.log, self.settle, self.held = t.on and t.remote, log, settle, set()
        self.session, self.name, self.lock = session or session_id(), cfg["mlflow"]["experiment"], threading.Lock()
        if self.on:
            self.client = t.mf.MlflowClient()
            threading.Thread(target=self._renew, daemon=True).start()

    def _exp(self):
        return self.client.get_experiment_by_name(self.name)

    def _write(self, run, value):
        exp = self._exp()
        self.client.set_experiment_tag(exp.experiment_id if exp else self.client.create_experiment(self.name),
                                       f"claim/{run}", value)

    def _other(self, run):
        """True if another session holds a fresh claim."""
        exp = self._exp()
        who, _, when = (exp.tags.get(f"claim/{run}", "") if exp else "").partition(" ")
        return bool(when) and who != self.session and time.time() - float(when) < STALE

    def take(self, run):
        """False if another session is working on this run."""
        if not self.on:
            return True
        try:
            if self._other(run):
                return False
            with self.lock:
                self._write(run, f"{self.session} {time.time():.0f}")
                self.held.add(run)
            time.sleep(self.settle)                            # both wrote at the same moment: the later one keeps it
            if self._other(run):
                self.held.discard(run)
                return False
        except Exception as e:  # noqa: BLE001 -- a network error must never stop a training
            self.log(f"WARNING: {run} could not be claimed on the MLflow server ({type(e).__name__}): "
                     "do not start the same run in another session")
        return True

    def release(self, run):
        with self.lock:                                        # not while _renew is writing it
            if run in self.held:
                self.held.discard(run)
                try:
                    self._write(run, "")
                except Exception as e:  # noqa: BLE001
                    self.log(f"claim of {run} not released ({type(e).__name__}), it ends by itself in {STALE // 60} min")

    def _renew(self):
        while True:
            time.sleep(RENEW)
            with self.lock:
                for run in sorted(self.held):
                    try:
                        self._write(run, f"{self.session} {time.time():.0f}")
                    except Exception:  # noqa: BLE001 -- tried again in RENEW seconds
                        pass
