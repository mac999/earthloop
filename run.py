#!/usr/bin/env python3
"""EarthLoop simulator launcher.

    python run.py                 # web view (default)
    python run.py --play          # start virtual playback on launch
    python run.py pipeline        # full CLI pipeline
    python run.py --help          # all commands

With no subcommand this is the same as ``serve``.
"""
import sys

from earthloop.cli import main

if __name__ == "__main__":
    argv = sys.argv[1:]
    known = {"info", "acquire", "compress", "transfer", "dataset", "train",
             "validate", "deploy", "rollback", "autorun", "pipeline", "clean", "serve"}
    if not argv or not ({a for a in argv} & known):
        argv = ["serve"] + argv
    raise SystemExit(main(argv))
