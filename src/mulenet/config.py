import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CFG = ROOT / "config.yaml"


class Cfg(dict):
    """
    dict with attribute access so cfg.model.lr works instead of cfg['model']['lr'].
    Nested dicts are converted once at construction -- wrapping them lazily in
    __getattr__ returns a copy, which quietly swallows any override you write
    back (cost me an afternoon).
    """

    def __init__(self, d=None):
        super().__init__()
        for k, v in (d or {}).items():
            self[k] = Cfg(v) if isinstance(v, dict) else v

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k)

    def __setattr__(self, k, v):
        self[k] = v


def load(path=None):
    path = Path(path or os.environ.get("MULENET_CONFIG", DEFAULT_CFG))
    with open(path) as f:
        return Cfg(yaml.safe_load(f))


def resolve(cfg, key):
    """paths in config.yaml are relative to the repo root"""
    p = ROOT / cfg.paths[key]
    p.mkdir(parents=True, exist_ok=True)
    return p
