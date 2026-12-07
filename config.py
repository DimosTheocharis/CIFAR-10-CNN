"""
Experiment settings.

Every setting has ONE default, in the Config dataclass below. Values are resolved in this order
(later wins):

    1. defaults in Config
    2. the yaml file given with --config
    3. arguments typed on the command line

Example:
    python train.py --config configs/bn_aug.yaml --epochs 40 --no-augment
"""
import argparse
from dataclasses import dataclass, fields, asdict

import yaml

@dataclass
class Config:
    # What the experiment is
    experiment: str = "experiment"      # name of the experiment folder
    architecture: str = "cnn"           # cnn | cnn_bn
    augment: bool = False               # random flip + crop on training batches
    epochs: int = 1
    batch_size: int = 128
    lr: float = 1e-3
    n_train: int = 50000                # number of training images to use (max 50000)
    n_test: int = 10000                 # number of test images to use (max 10000)
    weight_decay: float = 0.0
    scheduler: str = "none"             # none | onecycle

    # Where things are on this machine (better given on the command line than in the yaml)
    data_dir: str = "./data"            # must contain cifar-10-batches-py/
    output_dir: str = "./experiments"   # experiment folders are created in here
    prepend_timestamp: bool = True      # experiment folder = "<timestamp> <experiment>"
    log: bool = True                    # also write the printed messages to logs.txt in the experiment folder


def _convert(name, value, typ):
    """Convert a yaml value to the type of the Config field, with a clear error if it is wrong."""
    if typ is bool:
        if not isinstance(value, bool):
            raise ValueError(f"'{name}' must be true or false, got {value!r}")
        return value
    try:
        # e.g. yaml reads "3e-3" as a string, float("3e-3") fixes it
        return typ(value)
    except (TypeError, ValueError):
        raise ValueError(f"'{name}' must be of type {typ.__name__}, got {value!r}") from None


def _read_yaml(path):
    with open(path) as f:
        values = yaml.safe_load(f) or {}       # an empty file gives None

    known = {f.name: f.type for f in fields(Config)}
    unknown = set(values) - set(known)
    if unknown:
        # Catches typos like "epoch:" instead of "epochs:", which would otherwise be silently ignored
        raise ValueError(f"Unknown setting(s) in {path}: {sorted(unknown)}. "
                         f"Valid settings: {sorted(known)}")

    return {name: _convert(name, value, known[name]) for name, value in values.items()}


def _build_parser():
    parser = argparse.ArgumentParser(description="Train a CNN on CIFAR-10")
    parser.add_argument("--config", type=str, help="yaml file with the experiment settings")

    # One command-line argument per Config field. default=None means "not typed",
    # so we know which values should override the yaml.
    for f in fields(Config):
        if f.type is bool:
            # Creates both --augment and --no-augment
            parser.add_argument(f"--{f.name}", action=argparse.BooleanOptionalAction, default=None)
        else:
            parser.add_argument(f"--{f.name}", type=f.type, default=None)
    return parser


def load_config(argv=None) -> Config:
    """
    Build the Config of this run: defaults -> yaml file (--config) -> command-line arguments.

    Args:
        argv: list of command-line arguments. None means the real ones (sys.argv), which is what
            train.py wants. Pass a list to use it from a notebook, e.g. load_config(["--config", "x.yaml"]).

    Returns:
        The resolved Config.
    """
    args = _build_parser().parse_args(argv)

    values = {}
    if args.config is not None:
        values.update(_read_yaml(args.config))

    for f in fields(Config):
        typed = getattr(args, f.name)
        if typed is not None:
            values[f.name] = typed

    return Config(**values)


if __name__ == "__main__":
    # Quick check: python config.py --config base_config.yaml --epochs 3
    print(yaml.safe_dump(asdict(load_config()), sort_keys=False))
