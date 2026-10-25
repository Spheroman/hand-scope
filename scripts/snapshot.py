"""Freeze the current heuristic in src/hand_scope/agents.py as the next heuristic_vN.

The snapshot gets the deck from decks.py written in as a literal, so later
deck edits can't change how an old snapshot plays.
"""

import argparse
from pathlib import Path

from hand_scope.baselines import _version, registry
from hand_scope.decks import DRAGAPULT_DECK

DECK_IMPORT = "from hand_scope.decks import DRAGAPULT_DECK\n"


def freeze_deck(source: str, deck: list[int]) -> str:
    if source.count(DECK_IMPORT) != 1:
        raise SystemExit("expected exactly one `from hand_scope.decks import DRAGAPULT_DECK` line")
    return source.replace(DECK_IMPORT, f"DRAGAPULT_DECK: list[int] = {deck!r}  # frozen with this snapshot\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("note", help="one line describing what changed since the last snapshot")
    args = p.parse_args()

    pkg = Path(__file__).resolve().parents[1] / "src" / "hand_scope"
    n = max([0] + [_version(name) for name in registry()]) + 1
    dest = pkg / "baselines" / f"heuristic_v{n}.py"
    header = f"# Frozen snapshot of hand_scope/agents.py — do not edit.\n# heuristic_v{n}: {args.note}\n\n"
    dest.write_text(header + freeze_deck((pkg / "agents.py").read_text(), DRAGAPULT_DECK))
    print(f"wrote {dest.relative_to(pkg.parents[1])}")
