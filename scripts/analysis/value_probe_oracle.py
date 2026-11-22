"""Does an oracle-input model's value head (arm 5, `--belief oracle`) use its input?

Positions come from seeded games (sampled moves, seat-alternated) in two sets: arm 5 against itself and
arm 5 against arm 1. At every recorded decision (more than one choice) of either seat, the value head of
arm 5 is evaluated three ways:
  true      - the acting player's true facts about its opponent (`belief.labels`; what arm 5 plays with)
  constant  - the facts' mean over warm-up games outside the probe seeds
  shuffled  - the true facts of a random position from those warm-up games
and arm 1's value head on the same positions (it has no belief input). Each prediction (in (-1, 1)) is
scored against the final result from the acting player's perspective (+1 win, -1 loss, 0 draw): MSE, and
the Brier score on the probability scale (= MSE / 4). CIs bootstrap over games; paired differences use the
same resamples. Split by game phase (turn) and by which model is to move.

    uv run python scripts/analysis/value_probe_oracle.py ARM5.pt ARM1.pt GAMES WORKERS OUT.json
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

WARMUP_SEED, PROBE_SEED = 700_000, 300_000
BATCH = 16


def _models(p5, p1):
    import torch
    torch.set_num_threads(1)
    from hand_scope.rl import model as M
    return M.load(p5), M.load(p1)


def _games(m5, m1, seeds, pairing, gen_seed):
    """Play seeded games; return per-position (game seed, seat, mover, turn, reward, enc, truth)."""
    import torch
    from hand_scope.decks import DECK as D
    from hand_scope.rl.play import GameSpec, Neural, play_games
    rows = []
    gen = torch.Generator().manual_seed(gen_seed)
    for st in range(0, len(seeds), BATCH):
        specs, meta = [], []
        for s in seeds[st:st + BATCH]:
            if pairing == "self":
                seats, movers = (Neural(5, True), Neural(5, True)), (5, 5)
            else:  # seat-alternated: arm 5 on seat s % 2
                seats = (Neural(5, True), Neural(1, True)) if s % 2 == 0 else (Neural(1, True), Neural(5, True))
                movers = (5, 1) if s % 2 == 0 else (1, 5)
            specs.append(GameSpec(seats, seed=s, decks=(D, D)))
            meta.append((s, movers))
        for res, (s, movers) in zip(play_games(specs, {5: m5, 1: m1}, generator=gen, labels=True), meta):
            for seat, tr in res.trajs.items():
                for k, enc in enumerate(tr.encs):
                    if enc.belief_input is not None:  # an oracle seat played with exactly these facts
                        assert np.array_equal(enc.belief_input, tr.belief[k].astype(np.float32))
                    rows.append((s, seat, movers[seat], float(enc.glob_num[0] * 20), tr.reward, enc, tr.belief[k]))
    return rows


def warmup(p5, p1, n):
    m5, m1 = _models(p5, p1)
    rows = _games(m5, m1, [WARMUP_SEED + i for i in range(n)], "self", 1)
    return np.stack([r[6] for r in rows]).astype(np.float32)


def work(p5, p1, pairing, seeds, k, pool, mean):
    import torch
    from hand_scope.rl.features import Flat
    from hand_scope.rl.model import to_torch
    m5, m1 = _models(p5, p1)
    rows = _games(m5, m1, seeds, pairing, 10_000 + k)
    rng = np.random.default_rng(k)
    out = {c: [] for c in ("game", "seat", "mover", "turn", "y", "true", "constant", "shuffled", "arm1")}
    with torch.no_grad():
        for st in range(0, len(rows), 512):
            chunk = rows[st:st + 512]
            encs = [r[5] for r in chunk]
            b = Flat.stack(encs).padded()
            truth = np.stack([r[6] for r in chunk]).astype(np.float32)
            fakes = {"true": truth, "constant": np.broadcast_to(mean, truth.shape).copy(),
                     "shuffled": pool[rng.integers(len(pool), size=len(chunk))]}
            for name, x in fakes.items():
                b["belief_input"] = x
                out[name].append(m5(to_torch(b))[1].numpy())
            b.pop("belief_input")
            out["arm1"].append(m1(to_torch(b))[1].numpy())
            for c, i in (("game", 0), ("seat", 1), ("mover", 2), ("turn", 3), ("y", 4)):
                out[c].append(np.array([r[i] for r in chunk]))
    return {c: np.concatenate(v) for c, v in out.items()}


def boot(d, keys, mask, n_boot=2000, seed=0):
    """Game-clustered bootstrap of the MSE of each prediction and of paired differences vs `true`."""
    g = d["game"][mask]
    se = {k: (d[k][mask] - d["y"][mask]) ** 2 for k in keys}
    games, inv = np.unique(g, return_inverse=True)
    n_g = len(games)
    cnt = np.bincount(inv, minlength=n_g).astype(np.float64)
    sums = {k: np.bincount(inv, weights=v, minlength=n_g) for k, v in se.items()}
    rng = np.random.default_rng(seed)
    w = rng.multinomial(n_g, np.full(n_g, 1 / n_g), size=n_boot).astype(np.float64)  # [B, n_g] game weights
    tot = w @ cnt
    res = {"positions": int(mask.sum()), "games": int(n_g)}
    bs = {k: (w @ s) / tot for k, s in sums.items()}
    for k in keys:
        m = float(se[k].mean())
        res[k] = {"mse": m, "ci": [float(np.percentile(bs[k], 2.5)), float(np.percentile(bs[k], 97.5))], "brier": m / 4}
    for k in keys:
        if k == "true":
            continue
        diff = bs[k] - bs["true"]
        res[f"{k}-true"] = {"diff": float(se[k].mean() - se["true"].mean()),
                            "ci": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]}
    return res


def fmt(name, r, keys):
    s = f"{name:28} n={r['positions']:6d} ({r['games']} games) "
    s += "  ".join(f"{k} {r[k]['mse']:.3f} [{r[k]['ci'][0]:.3f},{r[k]['ci'][1]:.3f}]" for k in keys)
    s += "  |  " + "  ".join(f"{k}-true {r[f'{k}-true']['diff']:+.4f} [{r[f'{k}-true']['ci'][0]:+.4f},{r[f'{k}-true']['ci'][1]:+.4f}]"
                             for k in keys if k != "true")
    return s


if __name__ == "__main__":
    p5, p1, n, w, dst = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    pool = warmup(p5, p1, 40)
    mean = pool.mean(0)
    keys = ("true", "constant", "shuffled", "arm1")
    report = {"warmup_positions": int(len(pool))}
    for pairing, base in (("self", PROBE_SEED), ("vs_arm1", PROBE_SEED + 100_000)):
        seeds = [base + i for i in range(n)]
        with ProcessPoolExecutor(w) as ex:
            parts = list(ex.map(work, [p5] * w, [p1] * w, [pairing] * w, [seeds[k::w] for k in range(w)], range(w),
                                [pool] * w, [mean] * w))
        d = {c: np.concatenate([p[c] for p in parts]) for c in parts[0]}
        np.savez_compressed(dst.replace(".json", f"_{pairing}.npz"), **d)
        all_ = np.ones(len(d["y"]), bool)
        # phase cut points: turn tertiles over the self-play positions (fixed across sets)
        if pairing == "self":
            cuts = np.percentile(d["turn"], [100 / 3, 200 / 3])
            report["phase_turn_cuts"] = cuts.tolist()
        phases = {"early": d["turn"] <= cuts[0], "mid": (d["turn"] > cuts[0]) & (d["turn"] <= cuts[1]), "late": d["turn"] > cuts[1]}
        rep = {"all": boot(d, keys, all_)}
        for ph, m in phases.items():
            rep[ph] = boot(d, keys, m)
        if pairing == "vs_arm1":
            for mv in (5, 1):
                rep[f"arm{mv}_to_move"] = boot(d, keys, d["mover"] == mv)
        report[pairing] = rep
        print(f"== {pairing}: {n} games", flush=True)
        for name, r in rep.items():
            print(fmt(name, r, keys), flush=True)
    report["phase_turn_cuts"] = [float(c) for c in cuts]
    json.dump(report, open(dst, "w"), indent=1)
