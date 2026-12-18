# Shared helpers for script/setup_kaggle.sh and script/run.sh (sourced, not run). After lrf-research-mss.

say()  { printf '\033[1m── %s\033[0m\n' "$*"; }
warn() { printf '\033[33m! %s\033[0m\n' "$*"; }
die()  { printf '\033[31m✗ %s\033[0m\n' "$*" >&2; exit 1; }

SESSION_START="${TMPDIR:-/tmp}/mbda_session_start"      # written once per session; /tmp is new in every session

gpu_check() {
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L 2>/dev/null; then :; else
    warn "NO GPU: Kaggle > Settings > Accelerator > GPU T4 x2"
  fi
}

data_check() {
  python - <<'PY' || die "MUSDB18-HQ not found: Add Input -> anhkhoacs/musicdb18-hq (or set MUSDB_ROOT)"
from mbda.config import load_base
from mbda.data import find_root, split_tracks
c = load_base()
r = find_root(c)
print("  data:", r, {k: len(v) for k, v in split_tracks(c, r).items()})
PY
}

# The checkpoint release on GitHub: tested once here, because a wrong token would otherwise show only hours later
github_check() {
  if [ -z "${GITHUB_TOKEN:-}" ]; then
    warn "GITHUB_TOKEN not set: no results branch, no paper files; checkpoints go to the MLflow server if there is one"
    return
  fi
  python - <<'PY' || die "GITHUB_TOKEN cannot write to your repository: fine-grained token, only this repository, Contents: Read and write"
import sys
from mbda.store import open_store
s = open_store(lambda m: print(" ", m))
if s is None or not s.check():
    sys.exit(1)
print("  github:", s.repo, "· checkpoints in release", s.tag)
PY
}

# Creates the experiment (and the local database) before two trainings try to at the same time
mlflow_check() {
  python - <<'PY' || warn "MLflow check failed: training still runs, the curves are still in log.csv"
import sys
from mbda.config import load_base
from mbda.tracking import Tracker
t = Tracker(load_base(), lambda m: print(" ", m))
sys.exit(not t.check())
PY
}

# One message to the Google Sheet (script/google_sheet.gs)
sheet_check() {
  if [ -z "${SHEET_URL:-}" ]; then warn "SHEET_URL not set: the log stays in log.csv, not in a Google Sheet"; return; fi
  python -m mbda.journal || warn "Google Sheet check failed: training still runs, see script/google_sheet.gs"
}
