"""YAML config loader with nested attribute access."""

import yaml
from pathlib import Path


class Config(dict):
    """Dict subclass with attribute access for nested configs."""

    def __getattr__(self, key):
        try:
            val = self[key]
        except KeyError:
            raise AttributeError(f"Config has no attribute '{key}'")
        if isinstance(val, dict) and not isinstance(val, Config):
            val = Config(val)
            self[key] = val
        return val

    def __setattr__(self, key, val):
        self[key] = val

    def __delattr__(self, key):
        del self[key]


def load_config(path: str = "configs/default.yaml", overrides: dict = None) -> Config:
    """Load YAML config and apply optional overrides.

    Args:
        path: Path to YAML config file.
        overrides: Flat dict of dot-separated keys to override,
                   e.g. {"training.lr": 0.001, "kd.enabled": True}
    """
    with open(path, "r") as f:
        raw = yaml.safe_load(f)

    cfg = Config(raw)

    if overrides:
        for key, val in overrides.items():
            parts = key.split(".")
            d = cfg
            for p in parts[:-1]:
                d = d[p]
            d[parts[-1]] = val

    return cfg
