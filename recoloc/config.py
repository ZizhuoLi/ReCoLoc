"""Configuration files and command line arguments shared by all entry points."""
import argparse
import random
from pathlib import Path

import numpy as np
import torch
import yaml


class Config(dict):
    """Dictionary with attribute access."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    @classmethod
    def wrap(cls, value):
        if isinstance(value, dict):
            return cls({k: cls.wrap(v) for k, v in value.items()})
        return value


def _merge(base, update):
    merged = dict(base)
    for key, value in update.items():
        both = isinstance(value, dict) and isinstance(merged.get(key), dict)
        merged[key] = _merge(merged[key], value) if both else value
    return merged


def load_config(path):
    """Read a dataset file on top of ``default.yaml`` in the same directory."""
    path = Path(path)
    default = yaml.safe_load(path.with_name("default.yaml").read_text())
    config = _merge(default, yaml.safe_load(path.read_text()))
    # YAML 1.1 reads exponents without a sign or a dot as strings.
    for section in ("reconstruction", "mapping", "localization", "refinement"):
        for key, value in config[section].items():
            if isinstance(value, str):
                config[section][key] = float(value)
    return Config.wrap(config)


def argument_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", required=True, help="dataset configuration, e.g. configs/7scenes.yaml")
    parser.add_argument("--scenes", nargs="+", help="scenes to process (default: all scenes of the dataset)")
    return parser


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
