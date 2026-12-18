#!/usr/bin/env bash
# One command for a whole run (notebook cell 2): start or resume, train, test, publish.
# Run the same command again in the next session: it continues from the newest checkpoint, or stops if finished.
#
#   bash script/run.sh --platform kaggle --model mbda_4dec --seed 0 --name mbda_4dec_s0
#   bash script/run.sh --model mbda_4dec,mbda_cond --seed 0                 # T4 x2: one run per GPU
#   bash script/run.sh --group core,ablation --seed 0                       # whole groups, one run per GPU
#   bash script/run.sh --model mbda_4dec --seed 0 --name mbda_1layer_s0 -- --set model.bottleneck.layers=1
#   bash script/run.sh --list                                               # every config and its group
#   bash script/run.sh --status                                             # which are trained, which are not
#
# Options: --model M[,M2...] (configs/exp/*/M.yaml), --group G[,G2...] (core ablation lrf extra), --seed S[,S2...],
#          --name NAME (one model and one seed; default <model>_s<seed>), --data PATH (MUSDB18-HQ),
#          --hours H (time left; default: 11.5 minus what this session has used), --platform kaggle|local,
#          -- then any --set key=value (keys: configs/base.yaml).

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
. script/_lib.sh

ARGS=() SEEDS="" PLATFORM="" HOURS="" EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --model)    ARGS+=(${2//,/ }); shift 2 ;;
    --group)    ARGS+=(--group ${2//,/ }); shift 2 ;;
    --seed)     SEEDS="${2//,/ }"; shift 2 ;;
    --name)     ARGS+=(--name "$2"); shift 2 ;;
    --data)     export MUSDB_ROOT="$2"; shift 2 ;;
    --hours)    HOURS="$2"; shift 2 ;;
    --platform) PLATFORM="$2"; shift 2 ;;
    --list)     exec python -m mbda.runner --list ;;
    --status)   exec python -m mbda.status ;;
    --)         shift; EXTRA=("$@"); break ;;
    -h|--help)  sed -n '2,17p' "$0"; exit 0 ;;
    *)          die "unknown option: $1 (see --help)" ;;
  esac
done
[ ${#ARGS[@]} -gt 0 ] || die "--model or --group is required (bash script/run.sh --list)"
[ -n "$SEEDS" ] || die "--seed is required"
[ -n "$PLATFORM" ] || { [ -d /kaggle/input ] && PLATFORM=kaggle || PLATFORM=local; }
if [ -z "$HOURS" ]; then
  HOURS=11.5
  if [ "$PLATFORM" = kaggle ] && [ -f "$SESSION_START" ]; then
    HOURS="$(python -c "import sys, time; print(round(11.5 - (time.time() - float(open(sys.argv[1]).read())) / 3600, 2))" "$SESSION_START")"
  fi
fi
say "run.sh · $PLATFORM · ${ARGS[*]} · seed $SEEDS · $HOURS h"
exec python -m mbda.runner "${ARGS[@]}" --seeds $SEEDS --hours "$HOURS" ${EXTRA[@]+"${EXTRA[@]}"}
