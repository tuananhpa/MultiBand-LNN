"""Test a finished run on the 50 test tracks with best.pt.

    python -m mbda.evaluate mbda_4dec_s0

Writes results/runs/<name>/: test_tracks.csv (one row per track and source), summary.json, tau.npz (the learned time
constants on one track, liquid runs only) and copies of config.yaml, train.csv, valid.csv. Scores are pooled as
in SiSEC 2018: median over 1 s frames, then median over tracks; avg = mean over the four sources.
"""
import argparse
import csv
import json
import multiprocessing
import os
import shutil
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np
import torch

from mbda import config as C
from mbda.data import TrackSet, safe_name, split_tracks
from mbda.journal import Journal, open_sheet
from mbda.liquid import MultiBandDualAxis
from mbda.metrics import BSS, track_scores
from mbda.model import MBDALiquidUNet, count_params
from mbda.stft import Frontend, separate
from mbda.tracking import Tracker
from mbda.train import pick_device, use_amp

METRICS = BSS + ("uSDR", "L1")


def pool(rows, sources):
    """Rows of test_tracks.csv -> {metric: {source: median over tracks, avg: mean over sources}}."""
    out = {}
    for m in METRICS:
        s = {src: float(np.nanmedian([float(r[m]) for r in rows if r["source"] == src])) for src in sources}
        out[m] = {**s, "avg": float(np.mean(list(s.values())))}
    return out


@torch.no_grad()
def tau_trace(net, front, mix, frames, patches=12):
    """log(tau / tau0) of the first dual-axis layer, (K, time), from the middle half of `patches` half-overlapping
    excerpts (the state starts at 0 at both ends of an excerpt). None if the model has no liquid time constants."""
    if not isinstance(net.bottleneck, MultiBandDualAxis):
        return None
    layer = net.bottleneck.layers[0]
    if layer.tau_mode != "liquid" or layer.time is None:
        return None
    feats = front.features(front.stft(mix[None]))[0]
    half = frames // 2
    start, out = max(0, (feats.shape[-1] - (patches + 1) * half) // 2), []
    for i in range(patches):
        p = feats[..., start + i * half:start + i * half + frames]
        if p.shape[-1] < frames:
            break
        net(p[None])
        t = layer.tau_trace[0].float().cpu()
        out.append(t[:, t.shape[1] // 4:t.shape[1] // 4 + t.shape[1] // 2])
    if not out:
        return None
    log_tau0 = layer.log_tau.cpu()
    return {"log_ratio": (torch.cat(out, 1) - log_tau0[:, None]).numpy(), "log_tau0": log_tau0.numpy(),
            "centres_hz": np.array(net.bottleneck.centres), "samples": len(out) * half * front.hop}


def evaluate(name, sets=(), log=print):
    run = os.path.join(C.project_path(C.load_base()["run"]["out"]), name)
    ck = torch.load(os.path.join(run, "best.pt"), map_location="cpu", weights_only=False)
    cfg = C.apply(ck["config"], C.parse_sets(sets))
    te, sources, sr = cfg["test"], cfg["data"]["sources"], cfg["audio"]["sample_rate"]
    dev = pick_device(cfg["run"]["device"])
    amp = use_amp(cfg, dev)
    net = MBDALiquidUNet(cfg).to(dev).eval()
    net.load_state_dict(ck["model"])
    front = Frontend(cfg).to(dev)
    data = TrackSet(cfg, split_tracks(cfg)["test"][:te["limit"]])
    if not len(data):
        raise FileNotFoundError("no test tracks found")
    frames, args = cfg["data"]["frames"], (float(te["overlap"]), int(te["batch"]), amp)

    out = os.path.join(C.PROJECT, "results", "runs", name)
    os.makedirs(out, exist_ok=True)
    for f in ("config.yaml", "train.csv", "valid.csv"):
        if os.path.exists(os.path.join(run, f)):
            shutil.copy(os.path.join(run, f), out)
    for f in ("tau.npz", "summary.json"):                      # never mix files of an older test with this one
        if os.path.exists(os.path.join(out, f)):
            os.remove(os.path.join(out, f))

    journal = Journal(name, C.group_of(name), run, open_sheet(log))
    journal.status(state="đang test")

    # warm-up (cuDNN picks its kernels), kept out of the timing
    separate(net, front, torch.zeros(cfg["audio"]["channels"], 2 * frames * front.hop, device=dev), frames, *args)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    rows, busy, audio_s, jobs, tau = [], 0.0, 0.0, {}, None

    def collect(block):
        ready = wait(jobs, return_when=FIRST_COMPLETED)[0] if block else [j for j in jobs if j.done()]
        for j in ready:
            track, scores = jobs.pop(j), j.result()
            rows.extend({"track": track, "source": s, **r} for s, r in zip(sources, scores))
            log(f"  {len(rows) // len(sources)}/{len(data)} {track}: SDR "
                + " ".join(f"{s} {r['SDR']:.2f}" for s, r in zip(sources, scores)))
            journal.add("test_track", track, step=ck["step"], **{f"SDR_{s}": r["SDR"] for s, r in zip(sources, scores)})

    workers = int(te["workers"])
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"                                    # for the workers: several BLAS pools slow each other down
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        for i in range(len(data)):
            ref, track = data[i]
            mix = ref.sum(0).to(dev)
            t0 = time.perf_counter()
            est = separate(net, front, mix, frames, *args)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            busy += time.perf_counter() - t0
            audio_s += mix.shape[-1] / sr
            if safe_name(track) == safe_name(te["trace_track"]):
                tau = tau_trace(net, front, mix, frames)
            while len(jobs) > workers:                         # bounded: one track is ~300 MB
                collect(True)
            jobs[ex.submit(track_scores, est.cpu().numpy(), ref.numpy(), int(te["window_seconds"] * sr))] = track
            collect(False)
        while jobs:
            collect(True)
    if tau:
        np.savez_compressed(os.path.join(out, "tau.npz"), seconds=tau.pop("samples") / sr, **tau)

    rows.sort(key=lambda r: (r["track"], sources.index(r["source"])))
    with open(os.path.join(out, "test_tracks.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows({k: round(v, 6) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    scores = pool(rows, sources)
    summary = {"run": name, "label": cfg["exp"]["label"], "seed": cfg["run"]["seed"], "best_step": ck["step"],
               "tracks": len(data), "params": count_params(net), "rtf": busy / audio_s,
               "peak_mem_mb": torch.cuda.max_memory_allocated() / 2 ** 20 if dev.type == "cuda" else None,
               "device": torch.cuda.get_device_name() if dev.type == "cuda" else "cpu", "scores": scores,
               "conditions": C.conditions(cfg)}
    tmp = os.path.join(out, "summary.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    os.replace(tmp, os.path.join(out, "summary.json"))         # its presence marks the run as finished
    log(f"{name}: test SDR " + " ".join(f"{k} {v:.2f}" for k, v in scores["SDR"].items())
        + f" | RTF {summary['rtf']:.4f}")

    journal.add("test", f"RTF {summary['rtf']:.5f}, {len(data)} tracks", step=ck["step"], gpu_mem_mb=summary["peak_mem_mb"],
                **{f"SDR_{s}": v for s, v in scores["SDR"].items()}, **{f"{m}_avg": d["avg"] for m, d in scores.items() if m != "SDR"})
    journal.status(state="xong", **{f"test_SDR_{s}": v for s, v in scores["SDR"].items()})
    shutil.copy(journal.path, out)

    t = Tracker(cfg, log)
    t.start(name, {}, resume=True)
    t.metrics({f"test/{m}_{s}": v for m, d in scores.items() for s, v in d.items() if np.isfinite(v)}, ck["step"])
    t.metrics({"test/rtf": summary["rtf"]}, ck["step"])
    t.files([os.path.join(out, f) for f in ("test_tracks.csv", "tau.npz", "summary.json")], "test")   # summary last = complete
    t.files([journal.path])
    t.end()
    journal.close()
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    a = ap.parse_args()
    evaluate(a.name, a.set)
