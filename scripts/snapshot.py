"""Freeze the current heuristic in src/hand_scope/agents.py as the next heuristic_vN."""

import argparse
from pathlib import Path

from hand_scope.baselines import _version, registry

p = argparse.ArgumentParser()
p.add_argument("note", help="one line describing what changed since the last snapshot")
args = p.parse_args()

pkg = Path(__file__).resolve().parents[1] / "src" / "hand_scope"
n = max([0] + [_version(name) for name in registry()]) + 1
dest = pkg / "baselines" / f"heuristic_v{n}.py"
header = f"# Frozen snapshot of hand_scope/agents.py — do not edit.\n# heuristic_v{n}: {args.note}\n\n"
dest.write_text(header + (pkg / "agents.py").read_text())
print(f"wrote {dest.relative_to(pkg.parents[1])}")
