"""One CSV with everything that happens in a run, sent live to a Google Sheet.

runs/<run>/log.csv, one row per event, same columns everywhere. `kind` says what the row is:
    start, resume, pause, trained    the life of the run
    step          every sync.log_every steps: losses averaged since the previous row
    epoch         averaged losses and the validation SDR (global SDR of 60 s excerpts)
    test_track    BSSEval v4 of one test track (its name is in `message`)
    test          the scores of the paper
    warning       something failed but the run went on (upload, network)
    error         the run stopped; `message` has the end of its output with the traceback
All runs together: log.csv on the `results` branch.

The sheet (script/google_sheet.gs, env SHEET_URL) has three tabs: `status` (one row per run), `log` (these rows) and
`errors` (only warnings and errors). Sending happens in a background thread: without network the training goes on, the
rows wait for the next attempt, and the CSV is complete in any case.

    python -m mbda.journal           # test the connection and fill the `status` tab
"""
import csv
import json
import os
import sys
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone

from mbda import config as C

SOURCES = ("vocals", "drums", "bass", "other")
COLUMNS = ["time", "run", "group", "kind", "step", "epoch", "loss", "mask", "spec", "mixcons", "grad", "skipped", "lr",
           "s_per_step", *(f"SDR_{s}" for s in SOURCES), "SDR_avg", "SIR_avg", "SAR_avg", "ISR_avg", "L1_avg",
           "uSDR_avg", "gpu_mem_mb", "message"]
SECRETS = ("GITHUB_TOKEN", "OVERLEAF_TOKEN", "DAGSHUB_TOKEN", "MLFLOW_TRACKING_PASSWORD", "SHEET_URL")
MAX_WAITING = 5000                                             # rows kept in memory while the sheet does not answer


def now():
    return datetime.now(timezone(timedelta(hours=7))).strftime("%Y-%m-%d %H:%M:%S")     # Vietnam


def clean(text, limit=3000):
    """The CSV and the sheet may be public: no tokens, and only the end of a long output."""
    for k in SECRETS:
        if os.environ.get(k):
            text = text.replace(os.environ[k], "***")
    return text[-limit:]


def tidy(v):
    if isinstance(v, float):
        return None if v != v or v in (float("inf"), float("-inf")) else float(f"{v:.6g}")     # JSON has no nan
    return v


class Sheet:
    def __init__(self, url, log=print, every=60, timeout=60):
        self.url, self.log, self.every, self.timeout = url, log, every, timeout
        self.lock, self.sending = threading.Lock(), threading.RLock()
        self.wake, self.stop = threading.Event(), False
        self.waiting, self.message, self.told = [], None, False
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def send(self, tab, rows, key=None):
        """Append rows, or with `key` change the row that has the same value in that column."""
        with self.lock:
            self.waiting = (self.waiting + [(tab, key, {k: tidy(v) for k, v in r.items()}) for r in rows])[-MAX_WAITING:]

    def flush(self):
        """One attempt to send everything that waits; '' or the reason why it failed."""
        with self.sending:
            return self._flush()

    def _flush(self):
        with self.lock:
            if self.message is None and self.waiting:
                tabs = {}
                for tab, key, row in self.waiting:
                    tabs.setdefault((tab, key), []).append(row)
                # the id lets the script ignore a message whose answer got lost and that is sent again
                self.message = {"id": uuid.uuid4().hex,
                                "tabs": [{"name": t, "key": k, "rows": r} for (t, k), r in tabs.items()]}
                self.waiting = []
        if self.message is None:
            return ""
        try:
            import requests
            r = requests.post(self.url, data=json.dumps(self.message).encode(), timeout=self.timeout,
                              headers={"Content-Type": "text/plain;charset=utf-8"})
            try:
                answer = r.json()
            except ValueError:
                return f"HTTP {r.status_code}, not an answer of google_sheet.gs (deploy it with access: Anyone)"
            if not answer.get("ok"):
                return str(answer.get("error"))[:200]
        except Exception as e:  # noqa: BLE001 -- its text would contain the address, which is a secret
            return type(e).__name__
        self.message = None
        return self._flush()                                   # rows that came in meanwhile

    def _loop(self):
        while not self.stop:
            self.wake.wait(self.every)
            if self.stop:
                return
            why = self.flush()
            if why and not self.told:
                self.told = True                               # once, not every minute
                self.log(f"google sheet: not reached ({why}), trying again every {self.every:.0f} s")
            elif not why:
                self.told = False

    def close(self, tries=3):
        if self.stop:
            return
        self.stop = True
        self.wake.set()
        self.thread.join(self.timeout + 5)
        for i in range(tries):
            why = self.flush()
            if not why:
                return
            time.sleep(2 * i)
        self.log(f"google sheet: last rows not sent ({why}); they are in log.csv")


def open_sheet(log=print):
    url = os.environ.get("SHEET_URL")
    return Sheet(url, log, float(C.load_base()["sync"]["sheet_seconds"])) if url else None


class Journal:
    def __init__(self, run, group, folder, sheet=None):
        self.run, self.group, self.sheet = run, group, sheet
        os.makedirs(folder, exist_ok=True)
        self.path = os.path.join(folder, "log.csv")

    def add(self, kind, message="", **values):
        row = {"time": now(), "run": self.run, "group": self.group, "kind": kind, "message": clean(str(message)),
               **{k: tidy(v) for k, v in values.items() if k in COLUMNS}}
        new = not os.path.exists(self.path)
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, COLUMNS)
            if new:
                w.writeheader()
            w.writerow(row)
        if self.sheet:
            self.sheet.send("log", [{c: row.get(c) for c in COLUMNS}])
            if kind in ("error", "warning"):
                self.sheet.send("errors", [{k: row.get(k) for k in ("time", "run", "group", "kind", "step", "message")}])

    def status(self, **values):
        """Change these cells of the run's row in the `status` tab."""
        if self.sheet:
            self.sheet.send("status", [{"run": self.run, **values, "updated": now()}], key="run")

    def close(self):
        if self.sheet:
            self.sheet.close()


def send_states(sheet, rows):
    """rows: report.states(...). Sent at once: a minute later it could overwrite what a training has reported since."""
    sheet.send("status", [{"run": r["run"], "group": r["group"],
                           "state": r["state"],
                           "step": r["step"], "steps": r["steps"], "valid_SDR_best": r["valid"],
                           **{f"test_SDR_{s}": r["scores"].get(s) for s in (*SOURCES, "avg")},
                           "updated": now(), "what": r["desc"]} for r in rows], key="run")
    return sheet.flush()


def last_kind(folder):
    """kind of the newest row of a run's log.csv, or None."""
    p = os.path.join(folder, "log.csv")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8", newline="") as f:
        return ([r["kind"] for r in csv.DictReader(f) if r["kind"] != "warning"] or [None])[-1]


def merge(runs_dir, path):
    """Every runs/*/log.csv -> one file."""
    rows = []
    for run in sorted(os.listdir(runs_dir)) if os.path.isdir(runs_dir) else []:
        p = os.path.join(runs_dir, run, "log.csv")
        if os.path.exists(p):
            with open(p, encoding="utf-8", newline="") as f:
                rows += csv.DictReader(f)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLUMNS, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    from mbda import status
    s = open_sheet()
    if s is None:
        sys.exit("SHEET_URL is not set")
    s.stop = True                                              # no thread needed, one answer now
    s.wake.set()
    problem = send_states(s, status.rows())
    sys.exit(f"google sheet: {problem}" if problem else print("  google sheet: connected, tab `status` filled"))
