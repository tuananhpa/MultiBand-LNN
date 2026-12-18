"""Separation metrics: BSSEval v4 SDR / SIR / SAR / ISR (museval), global SDR (uSDR) and L1."""
import importlib.util
import os

import numpy as np

BSS = ("SDR", "SIR", "SAR", "ISR")
_mod = None


def _museval():
    """museval.metrics alone: the package __init__ imports musdb -> stempeg, which needs ffmpeg."""
    global _mod
    if _mod is None:
        spec = importlib.util.find_spec("museval")
        if spec is None:
            raise ImportError("pip install museval")
        s = importlib.util.spec_from_file_location("museval_metrics",
                                                   os.path.join(os.path.dirname(spec.origin), "metrics.py"))
        _mod = importlib.util.module_from_spec(s)
        s.loader.exec_module(_mod)
    return _mod


SILENT = 1e-8                                                  # mean power (-80 dBFS): no SDR against silence


def usdr(est, ref, eps=1e-9):
    """Global SDR in dB over the whole signal (torch tensors); nan if the reference is silent."""
    est, ref = est.double(), ref.double()
    if (ref ** 2).mean() < SILENT:
        return float("nan")
    return float(10 * ((ref ** 2).sum() / (((ref - est) ** 2).sum() + eps) + eps).log10())


def track_scores(est, ref, window):
    """est, ref (S, C, T) numpy -> list of S dicts. BSSEval values are medians over `window`-sample frames
    (frames where a reference is silent are NaN and ignored)."""
    e, r = est.transpose(0, 2, 1).astype(np.float64), ref.transpose(0, 2, 1).astype(np.float64)
    sdr, isr, sir, sar, _ = _museval().bss_eval(r, e, window=window, hop=window)
    vals = dict(SDR=sdr, SIR=sir, SAR=sar, ISR=isr)
    out = []
    for i in range(len(est)):
        row = {}
        for k in BSS:
            v = vals[k][i][np.isfinite(vals[k][i])]
            row[k] = float(np.median(v)) if len(v) else float("nan")
        err = r[i] - e[i]
        row["uSDR"] = float("nan") if (r[i] ** 2).mean() < SILENT else \
            float(10 * np.log10((r[i] ** 2).sum() / ((err ** 2).sum() + 1e-9) + 1e-9))
        row["L1"] = float(np.abs(err).mean())
        out.append(row)
    return out
