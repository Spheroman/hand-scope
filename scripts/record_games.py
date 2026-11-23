"""Record games for the replay viewer.

    # a varied set: scan 300 games, keep one per outcome category
    uv run python scripts/record_games.py ppo:results/arm1-ptr-s0/final.pt heuristic_v5 --variety 300
    # specific games (same numbering as scripts/arena.py --replay and scripts/competency.py)
    uv run python scripts/record_games.py ppo:results/arm1-ptr-s0/final.pt random --games 169 1534

Writes <out>/games/*.json and <out>/index.html, a copy of viewer/viewer.html with
the games built in: open it directly in a browser, no server needed. The bare
viewer/viewer.html also opens any game JSON files you drop on it.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "viewer" / "viewer.html"
PLACEHOLDER = '<script id="embedded-games" type="application/json">null</script>'


def _record(a: str, b: str, indices: list[int], base_seed: int | None, value_model: str | None) -> list[dict]:
    from hand_scope.replay import play

    return [play(a, b, i, base_seed, value_model) for i in indices]


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def main() -> None:
    from hand_scope.baselines import PPO_PREFIX, registry
    from hand_scope.engine import supports_seed
    from hand_scope.replay import agent_label, pick_variety, summarize

    known = registry()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("a", help="the agent under study (shown at the bottom of the board)")
    p.add_argument("b", help="its opponent")
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--games", type=int, nargs="+", metavar="I", help="record these game numbers")
    which.add_argument("--variety", type=int, metavar="N", help="scan games 0..N-1 and keep a mix of outcomes")
    p.add_argument("--per-category", type=int, default=1, help="games kept per outcome category with --variety")
    p.add_argument("--out", type=Path, help="output directory (default: replays/<a>-vs-<b>)")
    p.add_argument("--seed", type=int, default=0, help="base seed, as in scripts/arena.py")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--value-model", default="auto", metavar="PPO_AGENT",
                   help="trained model whose value and policy heads judge each step: 'auto' (the first ppo: agent), "
                        "'none', or any ppo:<checkpoint>")
    args = p.parse_args()
    for name in (args.a, args.b):
        if name not in known and not (name.startswith(PPO_PREFIX) and os.path.exists(name.removeprefix(PPO_PREFIX))):
            p.error(f"unknown agent {name!r}")
    value_model = None if args.value_model == "none" else args.value_model
    if value_model not in (None, "auto") and not (value_model.startswith(PPO_PREFIX) and os.path.exists(value_model.removeprefix(PPO_PREFIX))):
        p.error(f"--value-model must be auto, none or ppo:<checkpoint>, not {args.value_model!r}")
    if not supports_seed():
        p.error("recording needs the source-built engine so games are reproducible: set CABT_LIB")

    indices = args.games if args.games else list(range(args.variety))
    chunks = [indices[k::args.workers] for k in range(args.workers)]
    with ProcessPoolExecutor(args.workers) as pool:
        games = [g for f in [pool.submit(_record, args.a, args.b, c, args.seed, value_model) for c in chunks if c] for g in f.result()]
    games.sort(key=lambda g: g["game_index"])

    if args.variety:
        counts = summarize(games)
        print(f"scanned {len(games)} games: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1])))
        picked = pick_variety(games, args.per_category)
    else:
        picked = [(None, g) for g in games]

    out = args.out or ROOT / "replays" / f"{_slug(agent_label(args.a))}-vs-{_slug(agent_label(args.b))}"
    (out / "games").mkdir(parents=True, exist_ok=True)
    bundle = []
    for title, g in picked:
        g["title"] = title or f"Game {g['game_index']}"
        path = out / "games" / f"{g['game_index']:05d}-{_slug(g['title'])}.json"
        path.write_text(json.dumps(g, separators=(",", ":")))
        bundle.append(g)
        a_t, b_t = g["prizes_taken"]["a"], g["prizes_taken"]["b"]
        print(f"  {g['title']:<30} game {g['game_index']:>5}  {'won' if g['winner'] == 'a' else 'lost' if g['winner'] == 'b' else 'draw'} "
              f"{a_t}-{b_t} prizes, {g['turns']} turns  ({', '.join(g['tags'])})")

    html = TEMPLATE.read_text()
    assert PLACEHOLDER in html, "viewer template is missing the embedded-games placeholder"
    data = json.dumps(bundle, separators=(",", ":")).replace("</", "<\\/")
    (out / "index.html").write_text(html.replace(PLACEHOLDER, PLACEHOLDER.replace(">null<", f">{data}<")))
    print(f"\n{len(bundle)} games -> {out / 'index.html'}")


if __name__ == "__main__":
    main()
