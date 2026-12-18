"""Checkpoints on GitHub (against tests/fake_github.py), status table, local MLflow view, log.csv and Google Sheet."""
import csv
import json
import os
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
import torch
import yaml
from fake_github import TOKEN, serve
from test_pipeline import fake_run

from mbda import config as C
from mbda import report
from mbda.journal import COLUMNS, Journal, Sheet, merge
from mbda.resume import prepare
from mbda.store import Store


@pytest.fixture
def github(monkeypatch):
    srv = serve()
    monkeypatch.setenv("GITHUB_API_URL", f"http://127.0.0.1:{srv.server_port}")
    monkeypatch.setenv("GITHUB_REPO", "u/r")
    monkeypatch.setenv("GITHUB_TOKEN", TOKEN)
    yield srv.state
    srv.shutdown()


def store(token=TOKEN):
    return Store("u/r", token, "checkpoints", lambda m: None, wait=0)


def checkpoint(folder, step):
    os.makedirs(folder, exist_ok=True)
    torch.save({"step": step, "w": torch.full((1000,), float(step))}, os.path.join(folder, "last.pt"))
    torch.save({"step": step}, os.path.join(folder, "best.pt"))
    with open(os.path.join(folder, "valid.csv"), "w") as f:
        f.write(f"step,avg\n{step},1\n")


def test_new_session_continues_from_the_newest_checkpoint(github, tmp_path):
    a = str(tmp_path / "a")
    for step in (600, 1200):
        checkpoint(a, step)
        assert store().save("unet_s0", step, a)
    checkpoint(a, 1800)
    store().save("unet_s0_x", 1800, a)                         # a name that only starts the same
    assert [x["name"] for x in github["assets"]] == ["unet_s0--step0001200.tar", "unet_s0_x--step0001800.tar"]
    assert "upload.tar" not in os.listdir(a)

    cfg = C.load_exp("unet", ["mlflow.enabled=false"])
    cfg["run"]["out"] = str(tmp_path / "b")
    assert prepare("unet_s0", cfg, lambda m: None) == 1200
    b = tmp_path / "b" / "unet_s0"
    assert sorted(os.listdir(b)) == ["best.pt", "last.pt", "valid.csv"]
    assert torch.load(b / "last.pt")["w"][0] == 1200
    n = len(github["calls"])
    assert prepare("unet_s0", cfg, lambda m: None) == 1200     # already here: nothing is downloaded again
    assert not any("storage" in c for c in github["calls"][n:])
    assert prepare("mbda_4dec_s0", cfg, lambda m: None) == -1


def test_store_errors(github, tmp_path, monkeypatch):
    a = str(tmp_path)
    checkpoint(a, 600)
    github["fail"] = 2
    assert store().save("unet_s0", 600, a)                     # two errors, then it works
    github["assets"][0]["state"] = "starter"                   # an upload that broke off: not used, and replaced
    assert store().newest("unet_s0") is None
    assert store().save("unet_s0", 600, a) and store().newest("unet_s0")[0] == 600
    assert not store("wrong").check() and not store("wrong").save("unet_s0", 1200, a)
    with pytest.raises(RuntimeError):                          # unknown is not the same as "no checkpoint"
        store("wrong").newest("unet_s0")
    assert store().check()


def half_run(results, exp, step):
    d = os.path.join(results, "runs", f"{exp}_s0")
    os.makedirs(d, exist_ok=True)
    C.save(C.load_exp(exp), os.path.join(d, "config.yaml"))
    for f in ("train.csv", "valid.csv"):
        with open(os.path.join(d, f), "w") as fh:
            fh.write("step,epoch,avg\n" + "".join(f"{s},{s // 600},{s / 1000}\n" for s in range(600, step + 1, 600)))


def test_status(tmp_path, capsys):
    from mbda import status
    r = str(tmp_path)
    fake_run(r, "mbda_4dec", 0.0)
    half_run(r, "mbda_cond", 12000)
    half_run(r, "ab_lstm", 3000)
    Journal("ab_ifeat_s0", "lrf", os.path.join(r, "runs", "ab_ifeat_s0")).add("error", "boom")
    report.build(r)
    text = (tmp_path / "README.md").read_text(encoding="utf-8")
    line = {x.split("|")[1].strip(): x for x in text.splitlines() if x.startswith("| ")}
    assert "✅ xong" in line["mbda_4dec_s0"] and "chờ test" in line["mbda_cond_s0"]
    assert "❌" in line["ab_ifeat_s0"] and "đang dở 25%" in line["ab_lstm_s0"] and "⬜ chưa train" in line["unet_s0"]
    assert "| `core` | 1/5 |" in text and len([k for k in line if k.endswith("_s0")]) == len(C.list_exps())
    status.show(status.rows(r, online=False))
    out = capsys.readouterr().out
    assert "[x] mbda_4dec_s0" in out and "[~] ab_lstm_s0" in out and "[ ] unet_s0" in out


def test_group_is_the_folder():
    for g in C.GROUPS:
        for f in os.listdir(os.path.join(C.EXP, g)):
            with open(os.path.join(C.EXP, g, f), encoding="utf-8") as fh:
                assert "group" not in yaml.safe_load(fh)["exp"]
            assert C.load_exp(f[:-5])["exp"]["group"] == g
    assert [len(C.list_exps(g)) for g in C.GROUPS] == [5, 6, 6, 5]
    assert not [f for f in os.listdir(C.EXP) if f.endswith(".yaml")]
    with pytest.raises(ValueError):
        C.check_name("a b", "unet", [])


def test_mlflow_view_follows_the_results(tmp_path):
    pytest.importorskip("mlflow.tracking._tracking_service.utils")
    from mlflow.tracking import MlflowClient

    from mbda.mlflow_ui import fill
    r, view, seen = str(tmp_path / "r"), str(tmp_path / "view"), []
    half_run(r, "ab_lstm", 1200)
    c = MlflowClient(tracking_uri=fill(r, view, seen.append))
    runs = lambda: c.search_runs([c.get_experiment_by_name(C.load_base()["mlflow"]["experiment"]).experiment_id])  # noqa: E731
    run = runs()[0]
    assert run.data.metrics["valid/avg"] == 1.2 and run.data.tags["state"] == "step 1200/12000"
    fill(r, view, seen.append)
    assert len(seen) == 1                                      # nothing new, nothing written
    half_run(r, "ab_lstm", 12000)
    fake_run(r, "ab_lstm", 0.0)
    p = tmp_path / "r" / "runs" / "ab_lstm_s0" / "summary.json"
    p.write_text(p.read_text().replace('"params"', '"best_step": 9000, "params"'))
    fill(r, view, seen.append)
    assert len(runs()) == 1 and runs()[0].info.run_id == run.info.run_id
    assert [m.step for m in c.get_metric_history(run.info.run_id, "valid/avg")] == list(range(600, 12001, 600))
    assert runs()[0].data.metrics["test/SDR_avg"] == 1.0 and runs()[0].info.status == "FINISHED"


def test_online_runs_count_in_the_status(tmp_path):
    half_run(str(tmp_path), "unet", 600)
    on = lambda step, scores={}: {"step": step, "steps": 12000, "valid": 1.0, "scores": scores}  # noqa: E731
    rows = report.states(str(tmp_path / "runs"), {}, C.list_exps(),
                         {"unet_s0": on(6000), "mbda_4dec_s1": on(12000, {"avg": 5.0}), "mine": on(600)})
    got = {r["run"]: (r["key"], r["state"], r["group"]) for r in rows}
    assert got["unet_s0"] == ("training", "đang dở 50%", "core") and got["mbda_4dec_s1"][0] == "done"
    assert got["mine"][2] == "own" and "mbda_4dec_s0" not in got


@pytest.fixture
def sheet():
    """A web app that answers like google_sheet.gs; `fail` requests get Google's HTML error page first."""
    got = {"messages": [], "fail": 0}

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            ok = not got["fail"]
            if ok:
                got["messages"].append(json.loads(body))
            else:
                got["fail"] -= 1
            out = b'{"ok": true}' if ok else b"<html>error</html>"
            self.send_response(200)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    got["url"] = f"http://127.0.0.1:{srv.server_port}/secret"
    yield got
    srv.shutdown()


def test_journal_csv_and_sheet(tmp_path, sheet, monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_secret")
    said = []
    s = Sheet(sheet["url"], said.append, every=1000)
    j = Journal("unet_s0", "core", str(tmp_path / "runs" / "unet_s0"), s)
    j.add("step", step=50, loss=1.23456789, grad=float("nan"), unknown=1)
    j.add("error", "Traceback ghp_secret\nboom, \"x\"", step=50)
    j.status(state="x")
    sheet["fail"] = 1
    assert "google_sheet.gs" in s.flush() and not sheet["messages"]
    j.add("step", step=100, loss=1.0)
    j.close()
    tabs = [t for m in sheet["messages"] for t in m["tabs"]]
    assert [r["step"] for t in tabs if t["name"] == "log" for r in t["rows"]] == [50, 50, 100]      # nothing lost or twice
    assert [t["key"] for t in tabs if t["name"] == "status"] == ["run"]
    err = [r for t in tabs if t["name"] == "errors" for r in t["rows"]]
    assert len(err) == 1 and err[0]["message"] == 'Traceback ***\nboom, "x"'

    merge(str(tmp_path / "runs"), str(tmp_path / "log.csv"))
    with open(tmp_path / "log.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == COLUMNS and [r["kind"] for r in rows] == ["step", "error", "step"]
    assert rows[0]["loss"] == "1.23457" and rows[0]["grad"] == "" and rows[1]["message"].endswith('"x"')


def test_dead_sheet_does_not_stop_anything(tmp_path):
    said = []
    s = Sheet("http://127.0.0.1:9/very-secret", said.append, every=1000, timeout=2)
    s.send("log", [{"a": 1}])
    s.close(tries=1)
    assert len(said) == 1 and "very-secret" not in said[0]


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_apps_script():
    """script/google_sheet.gs in node, with a small model of a spreadsheet that has Google's fixed grid size."""
    js = """
const fs = require('fs'), assert = require('assert'), books = {};
class Sheet {
  constructor() { this.cells = []; this.rows = 3; this.cols = 2; }
  getLastRow() { return this.cells.length; }
  getLastColumn() { return Math.max(0, ...this.cells.map(r => r.length)); }
  getMaxRows() { return this.rows; } getMaxColumns() { return this.cols; }
  insertRowsAfter(at, n) { this.rows += n; } insertColumnsAfter(at, n) { this.cols += n; }
  setFrozenRows() {}
  getRange(r, c, h, w) {
    if (r + h - 1 > this.rows || c + w - 1 > this.cols || h < 1 || w < 1) throw new Error('outside the sheet');
    const s = this, o = {
      getValues: () => Array.from({length: h}, (_, i) => Array.from({length: w}, (_, j) => (s.cells[r-1+i] || [])[c-1+j] ?? '')),
      setValues: v => { assert(v.length === h && v.every(x => x.length === w));
        v.forEach((x, i) => { s.cells[r-1+i] = s.cells[r-1+i] || []; x.forEach((y, j) => s.cells[r-1+i][c-1+j] = y); }); return o; },
      setFontWeight: () => o };
    return o;
  }
}
const cache = {};
global.LockService = {getScriptLock: () => ({waitLock() {}, releaseLock() {}})};
global.CacheService = {getScriptCache: () => ({get: k => cache[k] || null, put: (k, v) => cache[k] = v})};
global.SpreadsheetApp = {flush() {}, getActiveSpreadsheet: () => ({getSheetByName: n => books[n] || null, insertSheet: n => books[n] = new Sheet()})};
global.ContentService = {MimeType: {JSON: 1}, createTextOutput: t => ({setMimeType: () => JSON.parse(t)})};
(0, eval)(fs.readFileSync(process.argv[1], 'utf8'));
const post = (id, tabs) => doPost({postData: {contents: JSON.stringify({id, tabs})}});
const log = n => [{name: 'log', key: null, rows: Array.from({length: n}, (_, i) => ({run: 'a', step: i, message: '=1+1'}))}];
assert.deepStrictEqual(post('1', log(5)), {ok: true});
post('1', log(5));
assert.equal(books.log.cells.length, 6);
assert.deepStrictEqual(books.log.cells[1], ['a', 0, "'=1+1"]);
post('2', [{name: 'log', key: null, rows: [{run: 'b', extra: 7, step: null}]}]);
assert.deepStrictEqual(books.log.cells[0], ['run', 'step', 'message', 'extra']);
assert.deepStrictEqual(books.log.cells[6], ['b', '', '', 7]);
post('3', [{name: 'status', key: 'run', rows: [{run: 'a', state: 'new', step: 0}, {run: 'b', state: 'new', step: 0}]}]);
post('4', [{name: 'status', key: 'run', rows: [{run: 'b', state: 'x'}, {run: 'c', state: 'y'}, {run: 'c', step: 3}, {run: 'b', best: 1}]}]);
assert.deepStrictEqual(books.status.cells.slice(1), [['a', 'new', 0], ['b', 'x', 0, 1], ['c', 'y', 3, '']]);
assert.equal(post('5', [{}]).ok, false);
"""
    gs = os.path.join(C.PROJECT, "script", "google_sheet.gs")
    r = subprocess.run(["node", "-e", js, gs], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-1500:]


def test_local_database_is_not_a_server(monkeypatch):
    from mbda.tracking import Tracker
    cfg = C.load_base()
    for k in ("DAGSHUB_USER", "DAGSHUB_TOKEN", "MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD"):
        monkeypatch.setenv(k, "")                              # restored afterwards, whatever Tracker writes there
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///x.db")    # what a child process inherits
    assert not Tracker(cfg).remote
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:9")
    assert Tracker(cfg).remote
    monkeypatch.setenv("DAGSHUB_USER", "u")
    monkeypatch.setenv("DAGSHUB_TOKEN", "t")
    t = Tracker(cfg)
    assert t.remote and t.uri == cfg["mlflow"]["dagshub_uri"]
