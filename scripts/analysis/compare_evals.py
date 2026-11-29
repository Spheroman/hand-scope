"""Eval win rates of several runs at matched iterations, from their metrics.jsonl.

    uv run python scripts/analysis/compare_evals.py heuristic_absol runs/a runs/b [--every 50]
"""
import argparse
import json
from pathlib import Path


def evals(run: Path, opp: str) -> dict[int, float]:
    out = {}
    for line in (run / "metrics.jsonl").read_text().splitlines():
        m = json.loads(line)
        if f"eval/{opp}" in m:
            out[m["iteration"]] = m[f"eval/{opp}"]
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("opp")
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--every", type=int, default=50, help="window: mean of the evals in each block of iterations")
    a = p.parse_args()
    curves = [evals(r, a.opp) for r in a.runs]
    last = min(max(c) for c in curves)
    print("iters      " + "  ".join(f"{r.name:>22}" for r in a.runs))
    for lo in range(0, last, a.every):
        cells = []
        for c in curves:
            v = [w for it, w in c.items() if lo < it <= lo + a.every]
            cells.append(f"{sum(v) / len(v):22.1%}" if v else " " * 22)
        print(f"{lo + 1:4}-{lo + a.every:<5} " + "  ".join(cells))
    for r, c in zip(a.runs, curves):
        tail = [w for it, w in c.items() if it > last - 100 and it <= last]
        print(f"{r.name}: mean over its {last - 99}-{last}: {sum(tail) / len(tail):.1%} ({len(tail)} evals of 200 games)")
