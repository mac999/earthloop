#!/usr/bin/env python3
"""EarthLoop simulator launcher.

    python run.py                      # web view (default)
    python run.py --play               # start virtual playback on launch
    python run.py --machine dozer      # another machine kind (machines/<kind>.json)
    python run.py pipeline             # full CLI pipeline
    python run.py --help               # all commands

With no subcommand this is the same as ``serve``. The global options
``--machine``, ``--config`` and ``--set`` may be given after the subcommand too.
"""
import sys

from earthloop.cli import main

GLOBAL_OPTS = {"--machine": 1, "--config": 1, "--set": 1, "--json": 0}


def _hoist_globals(argv: list[str]) -> list[str]:
    """Move global options in front of the subcommand (argparse needs them there)."""
    head, rest, i = [], [], 0
    while i < len(argv):
        a = argv[i]
        key = a.split("=", 1)[0]
        if key in GLOBAL_OPTS:
            n = GLOBAL_OPTS[key]
            if "=" in a or n == 0:
                head.append(a); i += 1
            else:
                head.extend(argv[i:i + 1 + n]); i += 1 + n
        else:
            rest.append(a); i += 1
    return head + rest


if __name__ == "__main__":
    argv = _hoist_globals(sys.argv[1:])
    known = {"info", "machines", "acquire", "compress", "transfer", "dataset", "train",
             "dagger", "validate", "deploy", "rollback", "autorun", "pipeline", "report",
             "clean", "serve"}
    if not argv or not ({a for a in argv} & known):
        # no subcommand: serve, keeping the global options in front
        g = [a for a in argv if a.split("=", 1)[0] in GLOBAL_OPTS or
             (argv.index(a) > 0 and argv[argv.index(a) - 1] in ("--machine", "--config", "--set"))]
        r = [a for a in argv if a not in g]
        argv = g + ["serve"] + r
    raise SystemExit(main(argv))
