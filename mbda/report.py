r"""Paper files from the finished runs.

    python -m mbda.report            # results/runs/* -> results/paper/, README.md, log.csv

results/paper/ is what Overleaf gets:
    table_main.tex      the core runs: SDR per source, SIR / SAR / ISR / L1, params, speed, memory
    table_ablation.tex  ablation and lrf runs against their reference: SDR, difference, Holm-corrected Wilcoxon p
    table_extra.tex     the same for the extra runs
    macros.tex          \mbda{experiment}{SDR.avg} prints one number, so the text follows the results as well
    fig_ablation.pdf    difference to the reference with 95 % bootstrap intervals over tracks
    fig_tau.pdf         learned time constants of the proposed model on one track
Runs <experiment>_s0, _s1, ... are averaged into one row. Runs that are not finished print "--".
Nothing is filled in by hand, and the files carry no date, so an unchanged result gives an unchanged file (no empty commits).
"""
import csv
import json
import os

import numpy as np

from mbda import config as C
from mbda import journal

RESULTS = os.path.join(C.PROJECT, "results")
INK, MUTED, GRID, BLUE, RED = "#191919", "#666666", "#e3e3e3", "#257de0", "#ec4647"


def _listdir(d):
    return sorted(os.listdir(d)) if os.path.isdir(d) else []


def load(runs_dir):
    """{run: {summary, tracks: {track: SDR averaged over the sources}}} of every finished run."""
    out = {}
    for name in _listdir(runs_dir):
        d = os.path.join(runs_dir, name)
        if not os.path.exists(os.path.join(d, "summary.json")):
            continue
        with open(os.path.join(d, "summary.json"), encoding="utf-8") as f:
            summary = json.load(f)
        per = {}
        with open(os.path.join(d, "test_tracks.csv"), encoding="utf-8") as f:
            for r in csv.DictReader(f):
                per.setdefault(r["track"], []).append(float(r["SDR"]))
        # a silent stem has no SDR; it is silent for every run, so the mean over the others stays paired
        out[name] = {"summary": summary,
                     "tracks": {t: float(np.nanmean(v)) for t, v in per.items() if not np.all(np.isnan(v))}}
    return out


def by_exp(runs, exps):
    """{experiment: one merged run}: scores and track SDRs are averaged over the seeds <exp>_s0, <exp>_s1, ..."""
    out = {}
    for e in exps:
        rs = [r for n, r in runs.items() if C.exp_of(n) == e]
        if not rs:
            continue
        ss = [r["summary"] for r in rs]
        mean = lambda m, s: float(np.mean([x["scores"][m][s] for x in ss]))  # noqa: E731
        tracks = set.intersection(*(set(r["tracks"]) for r in rs))
        same = all(x["conditions"] == ss[0]["conditions"] for x in ss)
        out[e] = {"summary": {**ss[0], "rtf": float(np.mean([x["rtf"] for x in ss])), "seeds": len(ss),
                              "scores": {m: {s: mean(m, s) for s in d} for m, d in ss[0]["scores"].items()},
                              "conditions": ss[0]["conditions"] if same else None},
                  "tracks": {t: float(np.mean([r["tracks"][t] for r in rs])) for t in tracks}}
    return out


def row_label(exps, runs, n):
    k = runs[n]["summary"]["seeds"] if n in runs else 1
    return exps[n]["exp"]["label"] + (f" ({k} seeds)" if k > 1 else "")


def holm(p):
    order, adj, run = np.argsort(p), np.empty(len(p)), 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(p) - i) * p[k]))
        adj[k] = run
    return adj


def compare(runs, exps):
    """{run: {delta, lo, hi, p, n, same}} for the runs whose reference is finished too. delta = mean over tracks of
    the paired difference (run - reference) of the track SDR; p is corrected over all comparisons made."""
    from scipy.stats import wilcoxon
    out = {}
    for name, cfg in exps.items():
        ref = cfg["exp"]["ref"]
        if not ref or name not in runs or ref not in runs:
            continue
        a, b = runs[name]["tracks"], runs[ref]["tracks"]
        d = np.array([a[t] - b[t] for t in sorted(set(a) & set(b))])
        if not len(d):
            continue
        boot = d[np.random.default_rng(0).integers(len(d), size=(10000, len(d)))].mean(1)
        out[name] = {"delta": float(d.mean()), "lo": float(np.quantile(boot, 0.025)),
                     "hi": float(np.quantile(boot, 0.975)), "n": len(d),
                     "p": float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0,
                     "same": runs[name]["summary"]["conditions"] == runs[ref]["summary"]["conditions"] is not None}
    if out:
        for r, p in zip(out.values(), holm(np.array([r["p"] for r in out.values()]))):
            r["p"] = float(p)
    return out


def num(v, d=2, plus=False):
    return "--" if v is None or not np.isfinite(v) else f"{v:{'+' if plus else ''}.{d}f}"


def pval(p):
    return r"$<$0.001" if p < 1e-3 else num(p, 3)


def table_main(runs, exps, sources):
    names = [n for n, c in exps.items() if c["exp"]["group"] == "core"]
    cols = [("SDR", s) for s in sources + ["avg"]] + [(m, "avg") for m in ("SIR", "SAR", "ISR", "L1")]
    best = {}
    for m, s in cols:
        v = [runs[n]["summary"]["scores"][m][s] for n in names if n in runs]
        best[m, s] = (min if m == "L1" else max)(v) if len(v) > 1 else None
    L = [r"\begin{tabular}{l rrrrr rrrr rrr}", r"\toprule",
         r" & \multicolumn{5}{c}{SDR (dB)} & \multicolumn{4}{c}{average over sources} & Params & RTF & Memory \\",
         r"\cmidrule(lr){2-6} \cmidrule(lr){7-10}",
         "Model & " + " & ".join(s.capitalize() for s in sources) + r" & Avg & SIR & SAR & ISR & "
         r"L1 ($\times 10^{-3}$) & (M) & ($\times 10^{-3}$) & (MB) \\", r"\midrule"]
    for n in names:
        s = runs[n]["summary"] if n in runs else None
        cells = []
        for m, k in cols:
            v = s["scores"][m][k] if s else None
            t = num(v * 1000 if m == "L1" and v is not None else v)
            cells.append(rf"\textbf{{{t}}}" if v is not None and v == best[m, k] else t)
        cost = [num(s["params"] / 1e6, 1), num(s["rtf"] * 1000, 1), num(s["peak_mem_mb"], 0)] if s else ["--"] * 3
        L.append(" & ".join([row_label(exps, runs, n), *cells, *cost]) + r" \\")
    return "\n".join(L + [r"\bottomrule", r"\end{tabular}", ""])


def table_delta(runs, exps, cmp, groups, sources):
    rows = {n: c for n, c in exps.items() if c["exp"]["group"] in groups}
    L = [r"\begin{tabular}{l rrrrr rrr}", r"\toprule",
         r" & \multicolumn{5}{c}{SDR (dB)} & \multicolumn{3}{c}{vs.\ reference} \\",
         r"\cmidrule(lr){2-6} \cmidrule(lr){7-9}",
         "Variant & " + " & ".join(s.capitalize() for s in sources) + r" & Avg & $\Delta$ (dB) & 95\% CI & $p$ \\"]
    flagged = False
    for ref in dict.fromkeys(c["exp"]["ref"] for c in rows.values()):
        L.append(r"\midrule")
        for n in [ref] + [n for n, c in rows.items() if c["exp"]["ref"] == ref]:
            s = runs[n]["summary"]["scores"]["SDR"] if n in runs else {}
            r, label = cmp.get(n) if n != ref else None, row_label(exps, runs, n)
            if r and not r["same"]:
                label, flagged = label + r"$^{\dagger}$", True
            if n == ref:
                tail = ["", "reference", ""]
            elif r is None:
                tail = ["--"] * 3
            else:                                              # {} keeps a [ after \\ or & from being an option
                tail = [num(r["delta"], plus=True), f"{{}}[{num(r['lo'], plus=True)}, {num(r['hi'], plus=True)}]",
                        pval(r["p"])]
            L.append(" & ".join([label, *(num(s.get(k)) for k in sources + ["avg"]), *tail]) + r" \\")
    L.append(r"\bottomrule")
    if flagged:
        L.append(r"\multicolumn{9}{l}{\footnotesize $^{\dagger}$ trained or tested under different conditions} \\")
    return "\n".join(L + [r"\end{tabular}", ""])


def macros(runs, cmp):
    L = [r"% \mbda{run}{key} prints one number, e.g. \mbda{mbda_4dec}{SDR.avg} or \mbda{ab_lstm}{delta}",
         r"\newcommand{\mbda}[2]{\ifcsname mbda.#1.#2\endcsname\csname mbda.#1.#2\endcsname\else\textbf{??}\fi}"]

    def put(run, k, v):
        L.append(rf"\expandafter\def\csname mbda.{run}.{k}\endcsname{{{v}}}")

    for n, r in runs.items():
        s = r["summary"]
        for m, d in s["scores"].items():
            for src, v in d.items():
                put(n, f"{m}.{src}", num(v, 5 if m == "L1" else 2))
        put(n, "params", num(s["params"] / 1e6, 1))
        put(n, "rtf", num(s["rtf"], 4))
        if n in cmp:
            put(n, "delta", num(cmp[n]["delta"], plus=True))
            put(n, "p", pval(cmp[n]["p"]))
    return "\n".join(L) + "\n"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "axes.edgecolor": GRID, "text.color": INK,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK, "pdf.fonttype": 42})
    return plt


def _save(fig, plt, out, name):
    fig.savefig(os.path.join(out, name + ".pdf"), bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(os.path.join(out, name + ".png"), bbox_inches="tight", dpi=160)
    plt.close(fig)


def fig_ablation(exps, cmp, out):
    names = [n for n, c in exps.items() if n in cmp and c["exp"]["group"] in ("ablation", "lrf")]
    if not names:
        return
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.6, 0.7 + 0.29 * len(names)))
    for y, n in enumerate(names):
        r = cmp[n]
        ax.plot([r["lo"], r["hi"]], [y, y], color=BLUE, lw=2, solid_capstyle="round", zorder=2)
        ax.plot(r["delta"], y, "o", ms=8, mfc=BLUE, mec="white", mew=1.5, zorder=3)
        ax.annotate(num(r["delta"], plus=True), (1.01, y), xycoords=("axes fraction", "data"), va="center", color=INK)
    ax.axvline(0, color=MUTED, lw=1, zorder=1)
    main = next(c["exp"]["ref"] for c in exps.values() if c["exp"]["group"] == "ablation")
    ax.set_yticks(range(len(names)), [exps[n]["exp"]["label"] + ("" if exps[n]["exp"]["ref"] == main else "*")
                                      for n in names])
    ax.set_ylim(len(names) - 0.5, -0.5)
    star = any(exps[n]["exp"]["ref"] != main for n in names)
    ax.set_xlabel("SDR difference to the 4-decoder model, dB (mean over test tracks, 95% CI)"
                  + ("\n* compared with the conditioned model" if star else ""))
    ax.grid(axis="x", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    _save(fig, plt, out, "fig_ablation")


def fig_tau(runs_dir, out, exp="mbda_4dec"):
    found = [p for p in (os.path.join(runs_dir, n, "tau.npz") for n in _listdir(runs_dir) if C.exp_of(n) == exp)
             if os.path.exists(p)]
    if not found:
        return
    path = found[0]
    from matplotlib.colors import LinearSegmentedColormap
    plt = _plt()
    with np.load(path) as f:
        z = dict(f)
    a = z["log_ratio"] / np.log(2)
    lim = max(float(np.abs(a).max()), 1e-3)
    fig, ax = plt.subplots(figsize=(5.6, 2.6))
    im = ax.imshow(a, aspect="auto", origin="lower", vmin=-lim, vmax=lim, interpolation="nearest",
                   cmap=LinearSegmentedColormap.from_list("div", [BLUE, "#f0f0f0", RED]),
                   extent=(0, float(z["seconds"]), -0.5, len(a) - 0.5))
    k = np.unique(np.linspace(0, len(a) - 1, 6).round().astype(int))
    ax.set_yticks(k, [f"{z['centres_hz'][i] / 1000:.1f}" for i in k])
    ax.set_xlabel("time (s)")
    ax.set_ylabel("band centre (kHz)")
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label(r"$\log_2(\tau / \tau_0)$")
    cb.outline.set_visible(False)
    _save(fig, plt, out, "fig_tau")


TITLES = {"core": "mô hình đề xuất và các đối chứng", "ablation": "ablation các thành phần của đề cương",
          "lrf": "ablation các block lấy từ LRF", "extra": "lựa chọn thiết kế, chạy nếu còn quota",
          "own": "thử nghiệm riêng (--name khác), không vào bảng paper"}


FAILED = "LỖI, xem log.csv"


def states(runs_dir, runs, exps, online=None):
    """One row per run in table order: key (done | failed | tested next | training | new), state as text, progress, scores.
    online: Tracker.overview(), for runs that are further on the MLflow server than in runs_dir."""
    online = online or {}
    have, names, out = sorted({*_listdir(runs_dir), *online}), [], []
    for e in exps:
        names += [n for n in have if C.exp_of(n) == e] or [C.run_name(e, 0)]
    for n in names + [n for n in have if C.exp_of(n) is None]:
        d, step, steps, best, scores = os.path.join(runs_dir, n), 0, None, None, {}
        if os.path.exists(os.path.join(d, "valid.csv")):
            with open(os.path.join(d, "valid.csv"), encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            if rows:
                step, steps = int(rows[-1]["step"]), int(C._read(os.path.join(d, "config.yaml"))["train"]["steps"])
                best = max(float(r["avg"]) for r in rows)
        if n in runs:
            scores = runs[n]["summary"]["scores"]["SDR"]
        elif n in online and (online[n]["step"] > step or online[n]["scores"]):
            step, steps, best, scores = (online[n][k] for k in ("step", "steps", "valid", "scores"))
        if scores:
            key, state = "done", "xong"
        elif journal.last_kind(d) == "error":
            key, state = "failed", FAILED
        elif not step:
            key, state = "new", "chưa train"
        elif step >= steps:
            key, state = "tested next", "train xong, chờ test"
        else:
            key, state = "training", f"đang dở {100 * step // steps}%"
        e = exps[C.exp_of(n)]["exp"] if C.exp_of(n) else {"group": "own", "desc": "see its config.yaml"}
        out.append({"run": n, "group": e["group"], "key": key, "state": state, "step": step, "steps": steps,
                    "valid": best, "scores": scores, "test": scores.get("avg"), "desc": e["desc"]})
    return out


def progress(runs_dir, runs, exps):
    icon = {"done": "✅", "failed": "❌", "tested next": "⏳", "training": "⏳", "new": "⬜"}
    rows = states(runs_dir, runs, exps)
    groups = [(g, t, [r for r in rows if r["group"] == g]) for g, t in TITLES.items()]
    groups = [x for x in groups if x[2]]
    L = ["# Config nào đã train, config nào chưa", "",
         "File này tự sinh (`python -m mbda.report`), đừng sửa tay. SDR tính bằng dB, test theo BSSEval v4.", "",
         "| nhóm | xong | gồm |", "|---|---|---|"]
    L += [f"| `{g}` | {sum(r['key'] == 'done' for r in p)}/{len(p)} | {t} |" for g, t, p in groups]
    for g, t, part in groups:
        L += ["", f"## {g}: {t}", "", "| run | trạng thái | valid SDR tốt nhất | test SDR | chứng minh điều gì |",
              "|---|---|---|---|---|"]
        L += [f"| {r['run']} | {icon[r['key']]} {r['state']} | {num(r['valid'])} | {num(r['test'])} | {r['desc']} |"
              for r in part]
    return "\n".join(L) + "\n"


def build(results=RESULTS):
    runs_dir, out = os.path.join(results, "runs"), os.path.join(results, "paper")
    os.makedirs(out, exist_ok=True)
    exps, runs = C.list_exps(), load(runs_dir)
    sources = list(C.load_base()["data"]["sources"])
    rows = by_exp(runs, exps)
    cmp = compare(rows, exps)
    files = {"table_main.tex": table_main(rows, exps, sources),
             "table_ablation.tex": table_delta(rows, exps, cmp, ("ablation", "lrf"), sources),
             "table_extra.tex": table_delta(rows, exps, cmp, ("extra",), sources), "macros.tex": macros(rows, cmp)}
    for f, text in files.items():
        with open(os.path.join(out, f), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
    with open(os.path.join(results, "README.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(progress(runs_dir, runs, exps))
    journal.merge(runs_dir, os.path.join(results, "log.csv"))
    fig_ablation(exps, cmp, out)
    fig_tau(runs_dir, out)
    return runs, cmp


if __name__ == "__main__":
    done, _ = build()
    print(f"{len(done)} finished runs -> {os.path.join(RESULTS, 'paper')}")
