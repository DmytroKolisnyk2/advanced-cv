import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def merge(base, extra):
    out = copy.deepcopy(base)
    for key, value in (extra or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def parse_value(text):
    try:
        value = yaml.safe_load(text)
    except yaml.YAMLError:
        return text
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    return value


def set_path(cfg, dotted, value):
    node = cfg
    *parents, leaf = dotted.split(".")
    for part in parents:
        node = node.setdefault(part, {})
    node[leaf] = value


def load_config(run=None, overrides=None, base=ROOT / "config.yaml"):
    cfg = yaml.safe_load(Path(base).read_text())
    if run is not None:
        path = Path(run)
        if not path.exists():
            path = ROOT / "configs" / f"{run}.yaml"
        cfg = merge(cfg, yaml.safe_load(path.read_text()))
        cfg.setdefault("name", path.stem)
    for pair in overrides or []:
        key, _, value = pair.partition("=")
        set_path(cfg, key, parse_value(value))
    return cfg


def data_root(cfg):
    root = Path(cfg["data"]["root"])
    return root if root.is_absolute() else ROOT / root
