"""Work through a list of experiments in one session: one run per GPU, train -> test -> sync, then the next.

    python -m mbda.runner --group core                  # every config in configs/exp/core/
    python -m mbda.runner --group ablation --hours 11.5
    python -m mbda.runner mbda_4dec ab_lstm --seeds 0 1
    python -m mbda.runner mbda_4dec --name mbda_1layer_s0 --set model.bottleneck.layers=1
    python -m mbda.runner --list

script/run.sh is the same with the options of lrf-research-mss.

Start it again in the next session with the same arguments: finished runs are skipped (they are on the results
branch), a paused one continues from its last checkpoint. Before --hours is over, running trainings pause at the
end of an epoch and upload their checkpoint.
"""
import argparse
import collections
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import traceback

import torch

from mbda import config as C
from mbda import report, status, sync
from mbda.journal import Journal, open_sheet, send_states
from mbda.resume import fetch_results
from mbda.train import PAUSED

# less time than this left: do not start (a session killed in the middle may lose its output). Testing is mostly
# BSSEval on the CPU, about 17 s per minute of music and process, 3.5 hours of music
MIN_TRAIN_HOURS, MIN_TEST_HOURS = 0.25, 1.25


def finished(name):
    return os.path.exists(os.path.join(report.RESULTS, "runs", name, "summary.json"))


def copy_curves(names, out):
    """Curves of unfinished runs, so the results branch shows how far they are."""
    for n in names:
        for f in ("config.yaml", "train.csv", "valid.csv", "log.csv"):
            src = os.path.join(out, n, f)
            if os.path.exists(src):
                os.makedirs(os.path.join(report.RESULTS, "runs", n), exist_ok=True)
                shutil.copy(src, os.path.join(report.RESULTS, "runs", n))


class Runner:
    def __init__(self, jobs, gpus, stop_at, train_end, sets, do_sync, every, sheet=None):
        self.sheet = sheet
        self.jobs, self.gpus, self.stop_at, self.train_end, self.sets = queue.Queue(), gpus, stop_at, train_end, sets
        for j in jobs:
            self.jobs.put(j)
        self.do_sync, self.every, self.lock = do_sync, every, threading.Lock()
        self.out = C.project_path(C.load_base()["run"]["out"])
        hours = (stop_at - time.time()) / 3600
        self.min_train, self.min_test = min(MIN_TRAIN_HOURS, hours / 8), min(MIN_TEST_HOURS, hours / 4)
        self.active, self.state, self.unsent = set(), {}, set()

    def say(self, msg):
        print(f"{time.strftime('%H:%M:%S')} == {msg}", flush=True)

    def call(self, name, gpu, module, *args):
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"}
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        p = subprocess.Popen([sys.executable, "-m", module, *args], cwd=C.PROJECT, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        tail = collections.deque(maxlen=40)
        for line in p.stdout:
            print(f"[{name}] {line}", end="", flush=True)
            tail.append(line)
        code = p.wait()
        if code not in (0, PAUSED):                            # also when the system killed it and Python could say nothing
            j = Journal(name, C.group_of(name),
                        os.path.join(self.out, name), self.sheet)
            j.add("error", f"{module} stopped with exit code {code}\n" + "".join(tail))
            j.status(state=report.FAILED)
        return code

    def sync(self, names):
        if not self.do_sync:
            return
        with self.lock:                                        # one git operation at a time
            self.unsent.update(names)
            try:
                names = sorted(self.unsent)
                copy_curves([n for n in names if not finished(n)], self.out)
                sync.push(names, log=self.say)
                self.unsent.clear()
            except Exception as e:  # noqa: BLE001 -- a network error must not stop training
                self.say(f"sync failed, will be retried: {type(e).__name__}: {e}")

    def one(self, exp, seed, name, gpu):
        """Train (or continue) and test one run; returns its state."""
        sets = [x for s in self.sets for x in ("--set", s)]
        if (self.train_end - time.time()) / 3600 < self.min_train:
            return "waiting for the next session"
        self.say(f"{name} on {'cpu' if gpu is None else f'gpu {gpu}'}, "
                 f"{(self.stop_at - time.time()) / 3600:.1f} h left in the session")
        code = self.call(name, gpu, "mbda.train", exp, "--name", name, "--set", f"run.seed={seed}",
                         "--stop-at", str(self.train_end), *sets)
        if code == PAUSED:
            return "paused, continues in the next session"
        if code:
            return f"FAILED in training (exit {code}), see the log above"
        if (self.stop_at - time.time()) / 3600 < self.min_test:
            return "trained, tested in the next session"
        return "FAILED in testing, see the log above" if self.call(name, gpu, "mbda.evaluate", name) else "done"

    def work(self, gpu):
        while True:
            try:
                exp, seed, name = self.jobs.get_nowait()
            except queue.Empty:
                return
            self.active.add(name)
            try:
                self.state[name] = self.one(exp, seed, name, gpu)
            except Exception:  # noqa: BLE001 -- one broken run must not stop the queue
                traceback.print_exc()
                self.state[name] = "FAILED, see the log above"
            self.active.discard(name)
            if not self.state[name].startswith("waiting"):
                self.sync([name])

    def run(self):
        threads = [threading.Thread(target=self.work, args=(g,), daemon=True) for g in self.gpus]
        for t in threads:
            t.start()
        last = time.time()
        while any(t.is_alive() for t in threads):
            time.sleep(1)
            if time.time() - last > self.every * 60 and self.active:
                self.sync(sorted(self.active))
                last = time.time()
        if self.unsent:
            self.sync([])
        self.say("session finished" + (f", NOT published: {sorted(self.unsent)}. Run `python -m mbda.sync push`"
                                       if self.unsent else ""))
        for n, s in self.state.items():
            self.say(f"  {n}: {s}")
        return 1 if any(s.startswith("FAILED") for s in self.state.values()) else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("exps", nargs="*", help="experiment names; or use --group")
    ap.add_argument("--group", nargs="+", default=[], choices=C.GROUPS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--name", help="run name, for one experiment and one seed (default <exp>_s<seed>)")
    ap.add_argument("--hours", type=float, default=11.5, help="session length from now")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="applied to every run")
    ap.add_argument("--sync-minutes", type=float, default=30)
    ap.add_argument("--no-sync", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args(argv)
    exps = C.list_exps()
    if a.list:
        for n, c in exps.items():
            print(f"{n:18s} {c['exp']['group']:9s} {c['exp']['desc']}")
        return 0
    names = list(dict.fromkeys(a.exps + [n for g in a.group for n, c in exps.items() if c["exp"]["group"] == g]))
    unknown = [n for n in names if n not in exps]
    if unknown or not names:
        ap.error(f"unknown experiments {unknown}" if unknown else "name experiments or use --group")
    if a.name and len(names) * len(a.seeds) != 1:
        ap.error("--name needs exactly one experiment and one seed")
    jobs = [(n, s, a.name or C.run_name(n, s)) for s in a.seeds for n in names]
    try:
        for exp, _, name in jobs:
            C.load_exp(exp, a.set)                             # a typo stops here, not after the first run
            C.check_name(name, exp, a.set)
    except (KeyError, ValueError) as e:
        ap.error(e.args[0])
    if not a.no_sync:
        try:
            sync.pull()
        except Exception as e:  # noqa: BLE001
            print(f"sync: pull failed ({e}); only local results are known")
        for exp, _, name in jobs:
            if not finished(name):
                fetch_results(name, C.load_exp(exp, a.set))
    todo = [j for j in jobs if not finished(j[2])]
    n_gpu, stop = torch.cuda.device_count(), time.time() + a.hours * 3600
    # training stops early enough for a paused run to upload its checkpoint
    sheet = open_sheet(lambda m: print(m, flush=True))
    r = Runner(todo, list(range(n_gpu)) or [None], stop, stop - min(0.15, a.hours / 10) * 3600, a.set,
               not a.no_sync, a.sync_minutes, sheet)
    r.say(f"{len(jobs) - len(todo)} finished, {len(todo)} to do on {n_gpu} GPU(s): "
          + ", ".join(j[2] for j in todo))
    if sheet:
        send_states(sheet, status.rows())
    if not n_gpu:
        r.say("NO GPU: on Kaggle choose Accelerator > GPU T4 x2")
    code = r.run()
    table = status.rows(online=not a.no_sync)
    if sheet:
        send_states(sheet, table)
        sheet.close()
    status.show(table)
    return code


if __name__ == "__main__":
    sys.exit(main())
