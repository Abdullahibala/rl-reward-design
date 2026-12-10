"""Single entry point: `rlrd <command> [args]`.

    rlrd train    --config configs/settle.yaml --seeds 0 1 2
    rlrd eval     [--n-episodes 100] [--workers 6]
    rlrd plot
    rlrd media
    rlrd diagnose

`rlrd <command> --help` shows each command's options.
"""

from __future__ import annotations

import importlib
import sys

COMMANDS = {
    "train": ("rlrd.train", "train PPO for one config and one or more seeds"),
    "eval": ("rlrd.evaluate", "held-out evaluation of every trained policy -> results/"),
    "plot": ("rlrd.plots", "figures from runs/ and results/ -> figures/"),
    "media": ("rlrd.media", "record GIFs of selected agents -> figures/"),
    "diagnose": ("rlrd.diagnose", "on-pad engine-firing diagnostic -> results/pad_firing.csv"),
}


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in COMMANDS:
        print("usage: rlrd <command> [args]\n\ncommands:")
        for name, (_, help_text) in COMMANDS.items():
            print(f"  {name:<9} {help_text}")
        raise SystemExit(0 if argv and argv[0] in ("-h", "--help") else 2)
    module_name, _ = COMMANDS[argv[0]]
    # Import lazily: `rlrd plot` shouldn't pay for importing torch-heavy modules it doesn't use.
    importlib.import_module(module_name).main(argv[1:])


if __name__ == "__main__":
    main()
