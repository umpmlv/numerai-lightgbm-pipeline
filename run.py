#!/usr/bin/env python3
"""Command-line entry point: download -> train -> submit.

Examples
--------
    python run.py download          # pull features + train/validation/live
    python run.py train             # fit LightGBM, validate, pickle predict()
    python run.py submit            # Model Upload (auto-submit every round)
    python run.py all               # do all three in sequence
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from numerapi import NumerAPI

from numerai_pipeline.config import Config, load_config
from numerai_pipeline.data import download_datasets
from numerai_pipeline.submit import upload_model
from numerai_pipeline.train import train_and_package


def _napi(config: Config) -> NumerAPI:
    config.require_credentials()
    return NumerAPI(config.public_id, config.secret_key)


def cmd_download(config: Config, args: argparse.Namespace) -> None:
    download_datasets(_napi(config), config.data_version, config.data_dir)


def cmd_train(config: Config, args: argparse.Namespace) -> None:
    train_and_package(config, era_step=args.era_step, holdout_eras=args.holdout_eras)


def cmd_submit(config: Config, args: argparse.Namespace) -> None:
    config.require_model_id()
    pickle_path = args.pickle or (config.data_dir / "predict.pkl")
    upload_model(_napi(config), pickle_path, config.model_id, config.data_version)


def cmd_all(config: Config, args: argparse.Namespace) -> None:
    cmd_download(config, args)
    cmd_train(config, args)
    cmd_submit(config, args)


_COMMANDS = {
    "download": cmd_download,
    "train": cmd_train,
    "submit": cmd_submit,
    "all": cmd_all,
}


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    parser = argparse.ArgumentParser(description="Numerai LightGBM pipeline")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func in _COMMANDS.items():
        p = sub.add_parser(name, help=func.__doc__)
        p.add_argument(
            "--era-step",
            type=int,
            default=4,
            help="Keep every Nth era when training (memory saver)",
        )
        p.add_argument(
            "--holdout-eras",
            type=int,
            default=15,
            help="Number of most-recent eras used for validation",
        )
        p.add_argument(
            "--pickle",
            type=Path,
            default=None,
            help="Path to the pickled predict() (submit only)",
        )
        p.set_defaults(func=func)

    args = parser.parse_args()
    args.func(load_config(), args)


if __name__ == "__main__":
    main()
