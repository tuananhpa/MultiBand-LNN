"""Config rules, STFT, loss, data determinism, report and the git part of sync (against local repositories)."""
import json
import os
import subprocess
import zlib

import numpy as np
import pytest
import soundfile as sf
import torch

from mbda import config as C
from mbda import report, sync
from mbda.data import RemixDataset, safe_name, split_tracks
from mbda.losses import SeparationLoss
from mbda.metrics import track_scores, usdr
from mbda.resume import compatible, trim
from mbda.stft import Frontend, separate

SRC = ["vocals", "drums", "bass", "other"]


def test_config_refuses_unknown_keys():
    with pytest.raises(KeyError):
        C.load_exp("mbda_4dec", ["model.bottelneck.hidden=3"])


def test_ablations_change_only_what_they_claim():
    """Every run of the paper tables shares data, recipe and test with its reference, and differs from it."""
    exps = C.list_exps()
    for n, c in exps.items():
        ref = c["exp"]["ref"]
        if ref:
            assert C.conditions(c) == C.conditions(exps[ref]), n
            assert (c["model"], c["loss"]) != (exps[ref]["model"], exps[ref]["loss"]), n


def test_separate_is_identity_for_unit_masks():
    cfg = C.load_exp("mbda_4dec")
    front, x = Frontend(cfg), torch.randn(1, 44100 * 14)
    for overlap in (0.0, 0.5):
        y = separate(lambda f: torch.ones(f.shape[0], 4, 1, *f.shape[2:]), front, x, 512, overlap, 2, False)
        assert y.shape == (4, *x.shape) and torch.allclose(y[2], x, atol=1e-4)


def test_ifeat_measures_frequency_offset():
    cfg = C.load_exp("ab_ifeat")
    front, n = Frontend(cfg), torch.arange(44100, dtype=torch.float64)
    f = lambda hz: front.features(front.stft(torch.sin(2 * np.pi * hz / 44100 * n).float()[None, None]))[0, 1]  # noqa: E731
    k, hz = 100, 100 * 44100 / 2048
    assert f(hz)[k, 5:-5].abs().max() < 1e-2                   # on the bin centre: no deviation
    expect = np.sin(2 * np.pi * 5 * 512 / 44100)               # 5 Hz above it: the phase runs ahead
    assert torch.allclose(f(hz + 5)[k, 5:-5], torch.tensor(expect).float(), atol=1e-2)


def test_loss_terms():
    cfg = C.load_exp("mbda_4dec")
    loss = SeparationLoss(cfg)
    src = torch.rand(2, 4, 1, 8, 8)
    mix = src.sum(1)
    total, parts = loss(src / mix[:, None], mix, src)          # perfect masks
    assert total < 1e-5 and parts["mixcons"] < 1e-5
    assert loss(torch.ones(2, 4, 1, 8, 8), mix, src)[1]["mixcons"] > 0.1


def test_metrics():
    x = torch.randn(4, 1, 16000 * 4, generator=torch.Generator().manual_seed(0)) * 0.1
    x[3] = 0                                                   # a silent stem has no SDR
    y = x + 0.01 * torch.randn_like(x)
    assert abs(usdr(y[0], x[0]) - 20) < 0.3 and np.isnan(usdr(y[3], x[3]))
    r = track_scores(y[:3].numpy(), x[:3].numpy(), 16000)
    assert all(abs(s["SDR"] - 20) < 0.5 and s["SIR"] > 30 for s in r)


def test_non_finite_masks_are_an_error():
    cfg = C.load_exp("mbda_4dec")
    with pytest.raises(FloatingPointError):
        separate(lambda f: torch.full((1, 4, 1, 1024, 512), np.nan), Frontend(cfg), torch.randn(1, 99999), 512, 0.5, 1,
                 False)


def test_dwa_raises_the_weight_of_the_slow_source():
    loss = SeparationLoss(C.load_exp("mbda_4dec"))
    for per in ([1, 1, 1, 1], [0.5, 0.5, 0.5, 1.0]):
        loss.acc[:], loss.n[...] = torch.tensor(per, dtype=torch.float32), 1
        w = loss.end_epoch()
    assert w["w_other"] > 1 > w["w_vocals"] and abs(sum(w.values()) - 4) < 1e-5


@pytest.fixture
def musdb(tmp_path):
    """A tiny MUSDB18-HQ with the real validation names, half of them in renamed folders under valid/."""
    import yaml
    with open(os.path.join(C.PROJECT, "configs", "splits.yaml"), encoding="utf-8") as f:
        valid = yaml.safe_load(f)["valid"]
    rng = np.random.default_rng(0)
    tracks = [("valid", n.replace(" - ", "-").replace(" ", "_").replace("&", "and")) for n in valid[:10]]
    tracks += [("train", n) for n in valid[10:] + ["A - one", "B - two"]] + [("test", "T - 1")]
    for d, n in tracks:
        p = tmp_path / "db" / d / n
        p.mkdir(parents=True)
        for s in SRC:
            sf.write(p / f"{s}.wav", rng.normal(0, 0.1, (30000, 2)), 44100, subtype="PCM_16")
    return str(tmp_path / "db")


def test_split_and_items(musdb):
    cfg = C.load_exp("mbda_4dec", ["data.frames=32"])
    cfg["data"]["root"] = musdb
    t = split_tracks(cfg)
    assert [len(t[k]) for k in ("train", "valid", "test")] == [2, 20, 1]
    a, b = RemixDataset(cfg, t["train"], 8), RemixDataset(cfg, t["train"], 8)
    assert a[3].shape == (4, 1, 31 * 512) and torch.equal(a[3], b[3]) and not torch.equal(a[3], a[4])
    assert Frontend(cfg).stft(a[3]).shape[-1] == 32
    b.epoch[0] = 1
    assert not torch.equal(a[3], b[3])


def test_safe_name():
    assert safe_name("Johnny Lokke - Promises & Lies") == safe_name("Johnny_Lokke-Promises_and_Lies")


def test_resume_refuses_another_recipe_and_trims_csv(tmp_path):
    a = C.load_exp("mbda_4dec")
    compatible(a, C.load_exp("mbda_4dec", ["data.workers=0", "data.root=/x"]))
    with pytest.raises(RuntimeError, match="train.lr"):
        compatible(a, C.load_exp("mbda_4dec", ["train.lr=1"]))
    (tmp_path / "valid.csv").write_text("step,avg\n600,1\n1200,2\n1800,3\n")
    trim(str(tmp_path), 1200)
    assert (tmp_path / "valid.csv").read_text().split() == ["step,avg", "600,1", "1200,2"]


def fake_run(results, exp, shift, seed=0, n=50):
    d = os.path.join(results, "runs", C.run_name(exp, seed))
    os.makedirs(d, exist_ok=True)
    own = np.random.default_rng(zlib.crc32(f"{exp}{seed}".encode()))
    base = np.random.default_rng(1).normal(5, 2, (n, 4)) + shift + own.normal(0, 0.3, (n, 4))
    with open(os.path.join(d, "test_tracks.csv"), "w") as f:
        f.write("track,source,SDR\n")
        f.writelines(f"t{i},{s},{base[i, j]}\n" for i in range(n) for j, s in enumerate(SRC))
    sc = {m: {s: 1.0 + shift for s in SRC + ["avg"]} for m in ("SDR", "SIR", "SAR", "ISR", "uSDR", "L1")}
    with open(os.path.join(d, "summary.json"), "w") as f:
        json.dump({"params": 1e6, "rtf": 0.01, "peak_mem_mb": None, "scores": sc,
                   "conditions": C.conditions(C.load_exp(exp))}, f)


def test_report(tmp_path):
    r = str(tmp_path)
    report.build(r)                                            # nothing finished yet: tables full of --
    assert "--" in (tmp_path / "paper" / "table_main.tex").read_text()
    for n, s in (("mbda_4dec", 0.0), ("unet", -1.0), ("ab_time_only", -0.5), ("ab_lstm", 0.0)):
        fake_run(r, n, s)
    _, cmp = report.build(r)
    assert abs(cmp["ab_time_only"]["delta"] + 0.5) < 0.2 and cmp["ab_time_only"]["p"] < 0.001
    assert set(cmp) == {"unet", "ab_time_only", "ab_lstm"}
    tex = (tmp_path / "paper" / "table_ablation.tex").read_text()
    cols = {line.count("&") for line in tex.splitlines() if line.endswith(r"\\") and "multicolumn" not in line}
    assert cols == {8} and "$<$0.001" in tex
    before = {f: (tmp_path / "paper" / f).read_bytes() for f in os.listdir(tmp_path / "paper")}
    report.build(r)
    assert before == {f: (tmp_path / "paper" / f).read_bytes() for f in before}    # rebuilt = byte-identical


def test_seeds_are_averaged_into_one_row(tmp_path):
    for exp, shift, seed in (("mbda_4dec", 0.0, 0), ("unet", -1.0, 0), ("unet", -2.0, 1)):
        fake_run(str(tmp_path), exp, shift, seed)
    _, cmp = report.build(str(tmp_path))
    assert abs(cmp["unet"]["delta"] + 1.5) < 0.2
    assert "U-Net (2 seeds) & -0.50" in (tmp_path / "paper" / "table_main.tex").read_text()


def test_paper_names_cannot_hide_another_model():
    C.check_name("mbda_4dec_s0", "mbda_4dec", ["train.steps=8000"])
    C.check_name("mbda_1layer_s0", "mbda_4dec", ["model.bottleneck.layers=1"])
    with pytest.raises(ValueError):
        C.check_name("mbda_4dec_s0", "mbda_4dec", ["model.bottleneck.layers=1"])
    with pytest.raises(ValueError):
        C.check_name("ab_lstm_s0", "mbda_4dec", [])


def sh(*a, cwd=None):
    return subprocess.run(["git", "-c", "safe.directory=*", *a], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout


def test_sync_two_sessions_and_overleaf(tmp_path):
    gh, ol = str(tmp_path / "gh.git"), str(tmp_path / "ol.git")
    sh("init", "-q", "--bare", gh)
    sh("init", "-q", "--bare", ol)
    remote = lambda url, branch: lambda log: sync.Remote(url, "u", "t0k3n", branch)  # noqa: E731
    args = dict(gh=remote(gh, "results"), ol=remote(ol, None), log=lambda m: None)
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    fake_run(a, "mbda_4dec", 0.0)
    sync.push(["mbda_4dec_s0"], results=a, **args)
    fake_run(b, "unet", -1.0)
    sync.push(["unet_s0"], results=b, **args)                     # a second machine that never saw the first run
    files = sh("ls-tree", "-r", "--name-only", "results", cwd=gh).split()
    assert {"runs/mbda_4dec_s0/summary.json", "runs/unet_s0/summary.json", "paper/table_main.tex", "README.md"} <= set(files)
    assert os.path.exists(os.path.join(b, "runs", "mbda_4dec_s0", "summary.json"))
    branch = sh("for-each-ref", "--format=%(refname:short)", cwd=ol).strip()
    assert "1000.0" in sh("show", f"{branch}:generated/table_main.tex", cwd=ol)
    n = sh("rev-list", "--count", "results", cwd=gh)
    sync.push(["unet_s0"], results=b, **args)
    assert n == sh("rev-list", "--count", "results", cwd=gh)   # nothing new: no commit
    assert "t0k3n" not in sh("log", "-p", "results", cwd=gh)


def test_runner_publishes_a_failed_sync_before_the_session_ends(monkeypatch):
    from mbda.runner import Runner
    r, seen = Runner([], [], 1e12, 1e12, [], True, 30), []

    def push(names, log):
        seen.append(names)
        if len(seen) == 1:
            raise RuntimeError("network")
    monkeypatch.setattr(sync, "push", push)
    r.sync(["mbda_4dec"])
    assert r.run() == 0 and seen == [["mbda_4dec"]] * 2 and not r.unsent


def test_shards_cover_every_job_once():
    from mbda.runner import shard
    jobs = list("abcde")
    assert shard(jobs, "1/1") == jobs and shard(jobs, "1/2") == list("ace") and shard(jobs, "2/2") == list("bd")
    for bad in ("0/2", "3/2", "x"):
        with pytest.raises(ValueError):
            shard(jobs, bad)


def test_compare_lists_the_baselines_next_to_the_model(tmp_path):
    from mbda import compare
    assert "chưa có" in compare.table(str(tmp_path / "empty"))[0]
    for n, s in (("unet", -1.0), ("mbda_4dec", 0.0), ("liquid_unet", -0.5)):
        fake_run(str(tmp_path), n, s)
    rows = compare.table(str(tmp_path))[1:]
    assert [r.split()[0] for r in rows] == ["mbda_4dec", "liquid_unet", "unet"]
    assert "so với" not in rows[0] and "so với mbda_4dec" in rows[2] and " -0.9" in rows[2]


@pytest.fixture
def mlflow_server(tmp_path, monkeypatch):
    """An experiment whose tags live in memory: what two sessions share."""
    from types import SimpleNamespace

    from mbda import claims
    tags = {}
    client = SimpleNamespace(get_experiment_by_name=lambda n: SimpleNamespace(experiment_id="1", tags=dict(tags)),
                             set_experiment_tag=lambda i, k, v: tags.__setitem__(k, v))
    tracker = SimpleNamespace(on=True, remote=True, mf=SimpleNamespace(MlflowClient=lambda: client))
    monkeypatch.setattr(claims, "Tracker", lambda cfg, log: tracker)
    return lambda session: claims.Claims(C.load_base(), lambda m: None, session, settle=0), tags


def test_two_sessions_never_take_the_same_run(mlflow_server):
    session, tags = mlflow_server
    kaggle, colab = session("kaggle"), session("colab")
    assert kaggle.take("unet_s0") and not colab.take("unet_s0") and colab.take("lstm_unet_s0")
    assert session("kaggle").take("unet_s0")                   # the same machine again, after a stopped cell
    colab.release("unet_s0")                                   # not its claim: nothing happens
    assert not colab.take("unet_s0")
    kaggle.release("unet_s0")
    assert colab.take("unet_s0")
    tags["claim/unet_s0"] = "colab 1000"                       # killed long ago
    assert kaggle.take("unet_s0")


def test_claims_survive_a_dead_server(mlflow_server, monkeypatch):
    c = mlflow_server[0]("kaggle")
    monkeypatch.setattr(c, "_exp", lambda: 1 / 0)
    assert c.take("unet_s0")
    c.release("unet_s0")


def test_runner_skips_a_run_of_another_session(mlflow_server, monkeypatch):
    from mbda import runner
    session, tags = mlflow_server
    session("colab").take("unet_s0")
    done = []
    monkeypatch.setattr(runner, "fetch_results", lambda name, cfg: name == "lstm_unet_s0")
    monkeypatch.setattr(runner.Runner, "train_and_test", lambda self, e, s, name, g: done.append(name) or "done")
    jobs = [(e, 0, f"{e}_s0") for e in ("unet", "lstm_unet", "liquid_unet")]
    monkeypatch.setattr(runner, "finished", lambda name: False)
    r = runner.Runner(jobs, [None], 1e12, 1e12, [], False, 30, claims=session("kaggle"))
    assert r.run() == 0 and done == ["liquid_unet_s0"]
    assert r.state["unet_s0"].startswith("skipped") and r.state["lstm_unet_s0"] == "done, by another session"
    assert tags["claim/unet_s0"].startswith("colab") and tags["claim/liquid_unet_s0"] == ""


def test_sync_retries_when_another_session_pushed_first(tmp_path):
    gh = str(tmp_path / "gh.git")
    sh("init", "-q", "--bare", gh)
    r, other, calls = (sync.Remote(gh, "u", "t", "results") for _ in range(2)), None, []
    r, other = r

    def update(tree):
        if not calls:                                          # someone pushes between our fetch and our push
            other.publish(lambda t: open(os.path.join(t, "x"), "w").write("x"), "other")
        calls.append(1)
        open(os.path.join(tree, "y"), "w").write("y")
    assert r.publish(update, "mine")
    assert len(calls) == 2 and sh("ls-tree", "--name-only", "results", cwd=gh).split() == ["x", "y"]
    r.close(), other.close()
