"""The only place that loads parameters (same rules as lrf-research-mss/docs/02_config-rules.md).

    cfg = load_exp("ab_no_multiband", ["train.steps=2000"])

configs/base.yaml holds every key. configs/exp/<group>/<name>.yaml lists only what differs from its
`inherit`; the folder is the group (core | ablation | lrf | extra).
A missing key is an error: code never supplies its own default, so everything a run used is in its config.yaml.
"""
import copy
import os
import re

import yaml

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(PROJECT, "configs", "exp")
GROUPS = ("core", "ablation", "lrf", "extra")


def merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def check_keys(base, over, path=""):
    """Every key of an experiment / --set must already exist in base.yaml: catches typos in ablations."""
    for k, v in over.items():
        if k not in base:
            raise KeyError(f"unknown config key {path + k!r} (not in configs/base.yaml)")
        if isinstance(v, dict) and isinstance(base[k], dict):
            check_keys(base[k], v, f"{path}{k}.")


def _read(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def find_exp(name):
    """configs/exp/<group>/<name>.yaml -> (path, group), or (None, None)."""
    hits = [(p, g) for g in GROUPS for p in [os.path.join(EXP, g, name + ".yaml")] if os.path.exists(p)]
    if len(hits) > 1:
        raise ValueError(f"experiment {name!r} is in several groups: {', '.join(g for _, g in hits)}")
    return hits[0] if hits else (None, None)


def _chain(name):
    path, group = find_exp(name)
    if not path:
        raise FileNotFoundError(f"no experiment {name!r} in configs/exp/*/")
    cfg = _read(path)
    cfg.setdefault("exp", {})["group"] = group
    parent = cfg.pop("inherit", None)
    return merge(_chain(parent), cfg) if parent else cfg


def parse_sets(sets):
    out = {}
    for s in sets or []:
        key, eq, val = s.partition("=")
        if not eq:
            raise ValueError(f"--set expects key=value, got {s!r}")
        node, parts = out, key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(val)
    return out


def load_base():
    return _read(os.path.join(PROJECT, "configs", "base.yaml"))


def apply(cfg, over):
    check_keys(cfg, over)
    return merge(cfg, over)


def load_exp(name, sets=()):
    return apply(apply(load_base(), _chain(name)), parse_sets(sets))


def list_exps(group=None):
    """{name: config} in table order (exp.order), optionally one group."""
    out = {}
    for g in GROUPS if group is None else (group,):
        for f in os.listdir(os.path.join(EXP, g)):
            if f.endswith(".yaml"):
                out[f[:-5]] = load_exp(f[:-5])
    return dict(sorted(out.items(), key=lambda kv: kv[1]["exp"]["order"]))


def flatten(cfg, prefix=""):
    out = {}
    for k, v in cfg.items():
        out.update(flatten(v, f"{prefix}{k}.") if isinstance(v, dict) else {prefix + k: v})
    return out


def save(cfg, path):
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)


def project_path(p):
    return p if os.path.isabs(p) else os.path.join(PROJECT, p)


def run_name(exp, seed):
    return f"{exp}_s{seed}"


def exp_of(name):
    """'ab_lstm_s1' -> 'ab_lstm' if that experiment exists, else None (a run with a name of its own)."""
    m = re.fullmatch(r"(.+)_s\d+", name)
    return m.group(1) if m and find_exp(m.group(1))[0] else None


def group_of(name):
    """Group of a run; 'own' for a run with a name of its own."""
    return find_exp(exp_of(name))[1] if exp_of(name) else "own"


def check_name(name, exp, sets):
    """<exp>_s<seed> fills a row of the paper tables, so such a run must be exactly that experiment."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):  # a folder, a file on GitHub and an MLflow tag
        raise ValueError(f"run name {name!r}: use only letters, digits, . _ -")
    own = exp_of(name)
    if own is None:
        return
    if own != exp:
        raise ValueError(f"run name {name!r} belongs to experiment {own!r}, not to {exp!r}: pick another --name")
    changed = [k for k in flatten(parse_sets(sets)) if k.startswith(("model.", "loss."))
               and k not in ("model.base_ch", "model.norm")]
    if changed:
        raise ValueError(f"--set {', '.join(changed)} makes this another model than {exp!r}: give the run its own "
                         f"--name, e.g. {exp}_test_s0")


def conditions(cfg):
    """What has to be equal for two runs to be comparable: the data, the recipe and the evaluation."""
    d = {k: v for k, v in cfg["data"].items() if k not in ("root", "workers")}
    t = {k: v for k, v in cfg["test"].items() if k in ("overlap", "limit", "window_seconds")}
    return {"audio": cfg["audio"], "data": d, "train": cfg["train"], "valid": cfg["valid"], "test": t,
            "base_ch": cfg["model"]["base_ch"], "norm": cfg["model"]["norm"]}
