"""Train the PPO self-play agent (arm 1; arm 2 with --belief aux, arm 3 with --belief input).

    export CABT_LIB=$PWD/build/libcg.dylib     # seeded games (recommended)
    uv run python scripts/train.py --run runs/arm1-s0 --seed 0
    uv run python scripts/train.py --run runs/arm2-s0 --seed 0 --belief aux --belief-coef 0.3
    uv run python scripts/train.py --run runs/arm1-s0 --resume --iterations 1000

Progress goes to the console and to <run>/metrics.jsonl; pool snapshots to
<run>/pool/. Evaluate a checkpoint with the arena, e.g.
    uv run python scripts/arena.py ppo:runs/arm1-s0/latest.pt heuristic_v5 random
"""

from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path

from hand_scope.rl.model import ModelConfig
from hand_scope.rl.ppo import PPOConfig
from hand_scope.rl.train import TrainConfig, Trainer


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--resume", action="store_true", help="continue <run>/latest.pt with its saved config")
    groups = [("training", TrainConfig, None), ("model", ModelConfig, "model"), ("ppo", PPOConfig, "ppo")]
    defaults = TrainConfig()
    for title, cls, attr in groups:
        g = p.add_argument_group(title)
        base = getattr(defaults, attr) if attr else defaults
        for f in fields(cls):
            if f.name in ("model", "ppo"):
                continue
            v = getattr(base, f.name)
            flag = "--" + f.name.replace("_", "-")
            if isinstance(v, list):
                g.add_argument(flag, nargs="+", default=None, help=f"default: {' '.join(v)}")
            elif isinstance(v, bool):
                g.add_argument(flag, action=argparse.BooleanOptionalAction, default=None, help=f"default: {v}")
            else:
                g.add_argument(flag, type=type(v), default=None, help=f"default: {v}")
    args = vars(p.parse_args())
    resume = args.pop("resume")

    run = Path(args["run"] or defaults.run)
    saved = run / "config.json"
    if resume and saved.exists():
        cfg = TrainConfig.from_dict(json.loads(saved.read_text()))
    else:
        cfg = defaults
    # Explicit flags override (on resume: e.g. --iterations, --workers, --eval-every).
    for title, cls, attr in groups:
        target = getattr(cfg, attr) if attr else cfg
        for f in fields(cls):
            if f.name in ("model", "ppo"):
                continue
            if args.get(f.name) is not None:
                setattr(target, f.name, args[f.name])
    Trainer(cfg, resume=resume).run()


if __name__ == "__main__":
    main()
