"""Combine the slices of scripts/explorer/search_eval_array.sh (search_eval.py SEARCH_OUT files) and
report each variant's win rate and the paired true - uniform difference over the games both played.

    python3 scripts/analysis/search_eval_paired.py [OUT_DIR]   # default ~/hand-scope-jobs/p1-out
"""
import sys
import json, glob, os, math, collections
per = collections.defaultdict(dict)
for f in glob.glob(os.path.join(os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/hand-scope-jobs/p1-out"), "*.json")):
    name = os.path.basename(f).rsplit("-", 1)[0]
    for i, v in json.load(open(f))["per_game"].items():
        per[name][int(i)] = v
for name in ("true-1ply", "uniform-1ply", "true-2ply", "uniform-2ply"):
    d = per.get(name, {})
    if d:
        p = sum(d.values()) / len(d); print(f"{name:13} {p:.1%} +-{1.96 * math.sqrt(p * (1 - p) / len(d)):.1%}  n={len(d)}")
for ply in ("1ply", "2ply"):
    a, b = per.get("true-" + ply, {}), per.get("uniform-" + ply, {})
    common = sorted(set(a) & set(b))
    if len(common) > 1:
        diff = [a[i] - b[i] for i in common]; m = sum(diff) / len(diff)
        sd = math.sqrt(sum((x - m) ** 2 for x in diff) / (len(diff) - 1))
        print(f"paired true - uniform ({ply}): {m:+.1%} +-{1.96 * sd / math.sqrt(len(diff)):.1%} over {len(common)} games")
