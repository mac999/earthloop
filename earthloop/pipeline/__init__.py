"""E2E pipeline stages.

    acquire  → compress → transfer → dataset → train → validate → deploy → autorun
    (site)      (Orin)     (Wi-Fi)    (control center)                (site)

Each stage is a standalone module mapped 1:1 to a CLI subcommand.
"""

from . import acquire, autorun, compress, dagger, dataset, deploy, train, transfer, validate  # noqa: F401

STAGES = ["acquire", "compress", "transfer", "dataset", "train",
          "dagger", "validate", "deploy", "autorun"]
