"""Train one experiment.

    python -m mbda.train mbda_4dec
    python -m mbda.train ab_no_multiband --set run.seed=1
    python -m mbda.train mbda_4dec --stop-at 1766000000     # unix time: pause cleanly before it

Running the same command again continues from the newest last.pt (this machine, a Kaggle input, or GitHub).
Exit code 0 = all steps done, 3 = paused by --stop-at.

runs/<name>/: config.yaml, log.txt, log.csv (mbda/journal.py), train.csv, valid.csv, last.pt (everything needed to continue), best.pt (weights)
"""
import argparse
import csv
import math
import os
import sys
import time

import torch
from torch.utils.data import DataLoader

from mbda import config as C
from mbda.data import RemixDataset, TrackSet, split_tracks
from mbda.journal import Journal, open_sheet
from mbda.losses import SeparationLoss
from mbda.metrics import usdr
from mbda.model import MBDALiquidUNet, count_params
from mbda.resume import compatible, prepare
from mbda.stft import Frontend, separate
from mbda.store import open_store
from mbda.tracking import Tracker

PAUSED = 3


def pick_device(name):
    return torch.device(("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else name)


def use_amp(cfg, dev):
    """GTX 16xx cards return NaN from some float16 convolutions (seen on a 1650), so they train in float32."""
    return bool(cfg["train"]["amp"]) and dev.type == "cuda" and "GTX 16" not in torch.cuda.get_device_name(dev)


def _worker_init(_):
    torch.set_num_threads(1)


def append_csv(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, row.keys())
        if new:
            w.writeheader()
        w.writerow(row)


class Trainer:
    def __init__(self, cfg, name, stop_at=None):
        self.cfg, self.name, self.stop_at = cfg, name, stop_at
        self.dir = os.path.join(C.project_path(cfg["run"]["out"]), name)
        os.makedirs(self.dir, exist_ok=True)
        self.tr, self.va = cfg["train"], cfg["valid"]
        self.step, self.epoch, self.best = 0, 0, -math.inf
        self.journal = Journal(name, C.group_of(name), self.dir, open_sheet(self.log))
        torch.manual_seed(int(cfg["run"]["seed"]))
        self.dev = pick_device(cfg["run"]["device"])
        self.amp = use_amp(cfg, self.dev)
        torch.backends.cudnn.benchmark = True

        self.net = MBDALiquidUNet(cfg).to(self.dev)
        self.front = Frontend(cfg).to(self.dev)
        self.loss = SeparationLoss(cfg).to(self.dev)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=float(self.tr["lr"]), betas=tuple(self.tr["betas"]),
                                    weight_decay=float(self.tr["weight_decay"]))
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)

        self.steps, self.epoch_steps = int(self.tr["steps"]), int(self.tr["epoch_steps"])
        self.epochs = math.ceil(self.steps / self.epoch_steps)
        self.sources, bs = cfg["data"]["sources"], int(self.tr["batch_size"])
        tracks = split_tracks(cfg)
        self.train_set = RemixDataset(cfg, tracks["train"], self.epoch_steps * bs)
        nw = int(cfg["data"]["workers"])
        self.loader = DataLoader(self.train_set, bs, num_workers=nw, pin_memory=self.dev.type == "cuda",
                                 drop_last=True, persistent_workers=nw > 0, worker_init_fn=_worker_init)
        valid = tracks["valid"][:self.va["limit"]]
        self.valid_set = TrackSet(cfg, valid, self.va["seconds"], cache=True)
        self.n_tracks = {k: len(v) for k, v in tracks.items()}
        self.track, self.store = Tracker(cfg, self.log), open_store(self.log)

    def log(self, msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(os.path.join(self.dir, "log.txt"), "a", encoding="utf-8") as f:
            f.write(line + "\n")
        if "WARNING" in msg or "failed" in msg:
            self.journal.add("warning", msg, step=self.step, epoch=self.epoch)

    # checkpoints ------------------------------------------------------------------------------------------------
    def _write(self, obj, name):
        path = os.path.join(self.dir, name)
        torch.save(obj, path + ".tmp")
        os.replace(path + ".tmp", path)                        # never a half-written file

    def save(self, improved):
        meta = {"step": self.step, "epoch": self.epoch, "best": self.best, "config": self.cfg}
        if improved:
            self._write({**meta, "model": self.net.state_dict()}, "best.pt")
        self._write({**meta, "model": self.net.state_dict(), "optim": self.opt.state_dict(),
                     "scaler": self.scaler.state_dict(), "loss": self.loss.state_dict()}, "last.pt")

    def resume(self):
        path = os.path.join(self.dir, "last.pt")
        ck = torch.load(path, map_location="cpu", weights_only=False)
        compatible(ck["config"], self.cfg)
        self.net.load_state_dict(ck["model"])
        self.opt.load_state_dict(ck["optim"])
        self.scaler.load_state_dict(ck["scaler"])
        self.loss.load_state_dict(ck["loss"])
        self.step, self.epoch, self.best = ck["step"], ck["epoch"], ck["best"]
        self.log(f"resumed at step {self.step}, epoch {self.epoch}, best {self.best:.2f} dB")

    def memory(self):
        return round(torch.cuda.max_memory_allocated(self.dev) / 2 ** 20) if self.dev.type == "cuda" else None

    # training ---------------------------------------------------------------------------------------------------
    def lr_at(self, step):
        f = float(self.tr["lr_floor"])
        return float(self.tr["lr"]) * (f + (1 - f) * 0.5 * (1 + math.cos(math.pi * step / self.steps)))

    def train_step(self, stems):
        for g in self.opt.param_groups:
            g["lr"] = self.lr_at(self.step)
        with torch.no_grad():
            src = self.front.stft(stems.to(self.dev, non_blocking=True))
            mix = src.sum(1)
            feats = self.front.features(mix)
            F_ = self.front.n_freq
            mix_mag, src_mag = mix.abs()[..., :F_, :], src.abs()[..., :F_, :]
        with torch.autocast(self.dev.type, dtype=torch.float16, enabled=self.amp):
            masks = self.net(feats)
        loss, parts = self.loss(masks.float(), mix_mag, src_mag)
        self.opt.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.opt)
        parts["grad"] = torch.nn.utils.clip_grad_norm_(self.net.parameters(), float(self.tr["grad_clip"]))
        if self.amp or torch.isfinite(parts["grad"]):          # with AMP the scaler skips non-finite steps itself
            self.scaler.step(self.opt)
        self.scaler.update()
        return parts

    @torch.no_grad()
    def validate(self):
        self.net.eval()
        rows = []
        for i in range(len(self.valid_set)):
            ref = self.valid_set[i][0].to(self.dev)
            est = separate(self.net, self.front, ref.sum(0), self.cfg["data"]["frames"], float(self.va["overlap"]),
                           int(self.va["batch"]), self.amp)
            rows.append([usdr(e, r) for e, r in zip(est, ref)])
        self.net.train()
        mean = torch.tensor(rows).nanmean(0).tolist()          # nan = the source is silent in that excerpt
        return {**dict(zip(self.sources, mean)), "avg": sum(mean) / len(mean)}

    def run_epoch(self):
        self.train_set.epoch[0] = self.epoch
        n, sums, good = min(self.epoch_steps, self.steps - self.step), {}, 0
        every, part, t0 = int(self.cfg["sync"]["log_every"]), {"n": 0, "skipped": 0}, time.time()
        t1 = t0
        for i, stems in enumerate(self.loader):
            if i == n:
                break
            parts = self.train_step(stems)
            self.step += 1
            if torch.isfinite(parts["grad"]):                  # skipped steps stay out of the averages
                good += 1
                part["n"] += 1
                for k, v in parts.items():
                    sums[k], part[k] = sums.get(k, 0) + v, part.get(k, 0) + v
            else:
                part["skipped"] += 1
            if self.step % every == 0 or i + 1 == n:
                m, skipped, t = part.pop("n"), part.pop("skipped"), time.time()
                self.journal.add("step", step=self.step, epoch=self.epoch + 1, lr=self.lr_at(self.step), skipped=skipped,
                                 s_per_step=(t - t1) / (m + skipped), gpu_mem_mb=self.memory(),
                                 **{k: float(v) / m for k, v in part.items()})
                self.journal.status(state=f"đang train {100 * self.step // self.steps}%", step=self.step, steps=self.steps)
                part, t1 = {"n": 0, "skipped": 0}, t
            if (i + 1) % max(1, n // 4) == 0:
                self.log(f"  step {self.step}/{self.steps} loss {float(parts['loss']):.4f} "
                         f"{(time.time() - t0) / (i + 1):.2f} s/step")
        if not good:
            raise RuntimeError("every gradient of this epoch was non-finite: lower train.lr or set train.amp=false")
        self.epoch += 1
        row = {"step": self.step, "epoch": self.epoch, **{k: round(float(v) / good, 6) for k, v in sums.items()},
               "skipped": n - good, "lr": self.lr_at(self.step), "s_per_step": round((time.time() - t0) / n, 3)}
        row.update({k: round(v, 4) for k, v in self.loss.end_epoch().items()})
        return row

    def fit(self):
        if os.path.exists(os.path.join(self.dir, "last.pt")):
            self.resume()
        C.save(self.cfg, os.path.join(self.dir, "config.yaml"))
        if self.step >= self.steps:
            self.log("already finished")
            return True
        n = count_params(self.net)
        self.log(f"{self.name}: {n / 1e6:.2f}M params, {self.dev}, amp {self.amp}, tracks {self.n_tracks}, "
                 f"{self.steps} steps in {self.epochs} epochs")
        self.track.start(self.name, {"group": self.cfg["exp"]["group"], "params": n, "seed": self.cfg["run"]["seed"]},
                         resume=self.step > 0)
        self.journal.add("resume" if self.step else "start", f"{self.dev}, {n} params, {self.steps} steps, "
                         f"tracks {self.n_tracks}", step=self.step, epoch=self.epoch)
        status = "FAILED"
        try:
            done = self._loop()
            status = "FINISHED" if done else "KILLED"
        finally:
            self.track.end(status)
        kind, state = ("trained", "train xong, chờ test") if done else ("pause", f"tạm dừng {100 * self.step // self.steps}%")
        self.journal.add(kind, step=self.step, epoch=self.epoch)
        self.journal.status(state=state, step=self.step, steps=self.steps)
        return done

    def _loop(self):
        longest, every = 0.0, int(self.cfg["sync"]["checkpoint_every"])
        while self.step < self.steps:
            if self.stop_at and time.time() + 1.15 * longest > self.stop_at:
                self.log(f"paused at step {self.step}: not enough session time for another epoch")
                self.upload(checkpoints=True)
                return False
            t0 = time.time()
            row = self.run_epoch()
            val = self.validate()
            improved = val[self.va["select"]] > self.best
            self.best = max(self.best, val[self.va["select"]])
            self.save(improved)
            append_csv(os.path.join(self.dir, "train.csv"), row)
            append_csv(os.path.join(self.dir, "valid.csv"),
                       {"step": self.step, "epoch": self.epoch, **{k: round(v, 4) for k, v in val.items()},
                        "best": int(improved)})
            self.track.metrics({**{f"train/{k}": v for k, v in row.items() if k not in ("step", "epoch")},
                                **{f"valid/{k}": v for k, v in val.items()}, "valid/best": self.best, "step": self.step}, self.step)
            self.journal.add("epoch", **{**{f"SDR_{k}": v for k, v in val.items()}, **row})
            self.journal.status(valid_SDR_best=self.best)
            last = self.step >= self.steps
            self.upload(checkpoints=last or self.epoch % every == 0)
            longest = max(longest, time.time() - t0)
            left = (self.steps - self.step) / self.epoch_steps * (time.time() - t0)
            self.log(f"epoch {self.epoch}/{self.epochs} loss {row['loss']:.4f} | valid SDR "
                     + " ".join(f"{k} {v:.2f}" for k, v in val.items()) + (" *" if improved else "")
                     + f" | {row['s_per_step']:.2f} s/step, {left / 3600:.1f} h left")
        return True

    def upload(self, checkpoints):
        p = lambda f: os.path.join(self.dir, f)  # noqa: E731
        self.track.files([p("config.yaml"), p("log.txt"), p("train.csv"), p("valid.csv"), p("log.csv")])
        if not checkpoints or not os.path.exists(p("last.pt")):        # paused before the first epoch
            return
        sent = bool(self.store) and self.store.save(self.name, self.step, self.dir)
        if not sent and self.track.remote:
            sent = self.track.files([p("last.pt"), p("best.pt")], "checkpoints")
        if sent:
            self.log(f"checkpoint: step {self.step} saved online")
        elif self.store or os.path.isdir("/kaggle"):           # on your own machine runs/ stays, nothing to worry about
            self.log("WARNING: the checkpoint is only on this machine. To continue in a new Kaggle session, use Save "
                     "Version and add this notebook's output as an input.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("exp", help="configs/exp/*/<exp>.yaml")
    ap.add_argument("--name", help="run name (default: <exp>_s<seed>)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--stop-at", type=float)
    a = ap.parse_args(argv)
    cfg = C.load_exp(a.exp, a.set)
    name = a.name or C.run_name(a.exp, cfg["run"]["seed"])
    C.check_name(name, a.exp, a.set)
    prepare(name, cfg)
    trainer = Trainer(cfg, name, a.stop_at)
    try:
        return 0 if trainer.fit() else PAUSED
    finally:
        trainer.journal.close()


if __name__ == "__main__":
    sys.exit(main())
