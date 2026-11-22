"""Does the opponent's true hand carry usable signal about what the opponent does next?

Games: seeded arm 1 vs arm 1 (sampled moves, the same checkpoint on both seats). At every main-phase
decision (select type 0) with at least two options, the acting player's chosen option is the label.
It is predicted from what the *other* player (the observer) can see:

  public view   the actor's encoding with its private parts zeroed: own hand counts, own unseen
                (deck + prizes) counts, cards being looked at, the selection's deck view. The option
                list itself is kept (it is what is being predicted over), so the playable hand cards it
                names leak into every variant alike.
  context c     (a) zeros, (b) the actor's true hand and prize facts (`belief.labels` from the actor's
                opponent's perspective, i.e. the observer's targets), (c) the observer's card counter
                with memory (`counter_prior` + `HandTracker`), (s) the true facts of a random other
                position (a same-capacity noise control).

Two scorer families, each a pointer-style MLP over options with a softmax across the legal options
(identical architecture for every context; only c differs):
  frozen   per option [h, option token] from the frozen arm 1 network run on the public view, + c
  raw      per option [public global features, one-hot option type / card / card 2 / area, option
           numbers], + c
Train / validation / test split by game (70 / 10 / 20). Reported on the test games: top-1 accuracy and
log-loss with game-clustered bootstrap CIs, and paired differences against (a). For reference: the
actor's own policy on its full view (the true sampling distribution, a ceiling) and arm 1's policy on
the public view, zero-shot.

    uv run python scripts/analysis/next_action.py ARM1.pt GAMES WORKERS OUT.json [SEEDS]
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SEED0 = 400_000
SEL_MAIN = 0


def _scrub(enc):
    """The actor's encoding minus what only the actor knows (count vectors 0, 3, 4, 5)."""
    import copy
    from hand_scope.rl import features as F
    e = copy.copy(enc)
    g = enc.glob_num.copy()
    v = g[F._N_SCALAR:].reshape(F.N_COUNT_VECS, F.N_CARDS)
    v[[0, 3, 4, 5]] = 0
    e.glob_num = g
    return e


def work(path, seeds, k):
    import torch
    torch.set_num_threads(1)
    from hand_scope.decks import DECK as D
    from hand_scope.engine import Game
    from hand_scope.rl import belief as B
    from hand_scope.rl import model as M
    from hand_scope.rl.features import Flat
    from hand_scope.rl.model import to_torch
    from hand_scope.rl.play import MAX_DECISIONS, SeatView
    m = M.load(path)
    grab = {}
    m.norm.register_forward_hook(lambda mod, i, o: grab.__setitem__("x", o))
    gen = torch.Generator().manual_seed(1000 + k)
    out = {c: [] for c in ("game", "turn", "label", "n", "h", "facts", "counter", "glob", "lp_full", "lp_pub")}
    opt_rows = {c: [] for c in ("tok", "cat", "num")}
    with torch.no_grad():
        for s in seeds:
            views = (SeatView(m, tracker=True), SeatView(m, tracker=True))
            with Game(D, D, seed=s, native=True) as g:
                dec = 0
                while not g.done and dec < MAX_DECISIONS:
                    a = g.to_move
                    views[a].observe_game(g)
                    main = g.info.select_type == SEL_MAIN
                    picks = []
                    while True:
                        kind, enc = views[a].pending_game(g, picks, D, D)
                        if kind == "submit":
                            g.select(list(enc))
                            break
                        if kind == "forced":
                            picks.append(enc)
                            continue
                        logits = m(to_torch(Flat.stack([enc]).padded()))[0][0]
                        act = int(torch.multinomial(torch.softmax(logits, -1), 1, generator=gen))
                        if main and not picks:
                            pub = _scrub(enc)
                            pb = to_torch(Flat.stack([pub]).padded())
                            lp, _, h = m(pb)
                            x = grab["x"][0]
                            nb, n = pb["board_mask"].shape[1], len(enc.choices)
                            out["game"].append(s)
                            out["turn"].append(int(round(enc.glob_num[0] * 20)))
                            out["label"].append(act)
                            out["n"].append(n)
                            out["h"].append(h[0].numpy().astype(np.float16))
                            out["facts"].append(B.labels_from_ids(g.zone(a, "hand"), g.zone(a, "prize")))
                            out["counter"].append(B.game_counter_prior(g, 1 - a, D, known=views[1 - a].tracker.vector()))
                            out["glob"].append(pub.glob_num.astype(np.float16))
                            out["lp_full"].append(float(torch.log_softmax(logits, -1)[act]))
                            out["lp_pub"].append(float(torch.log_softmax(lp[0, :n], -1)[act]))
                            opt_rows["tok"].append(x[1 + nb:1 + nb + n].numpy().astype(np.float16))
                            opt_rows["cat"].append(enc.opt_cat)
                            opt_rows["num"].append(enc.opt_num.astype(np.float16))
                        c = enc.choices[act]
                        if c < 0:
                            g.select(picks)
                            break
                        picks.append(c)
                    dec += 1
    res = {c: np.array(v) if c in ("game", "turn", "label", "n", "lp_full", "lp_pub") else np.stack(v) for c, v in out.items()}
    res.update({f"opt_{c}": np.concatenate(v) for c, v in opt_rows.items()})
    return res


def option_inputs(d, family):
    """[sum(n), F] per-option features (without the context) for a scorer family."""
    from hand_scope.rl import features as F
    rep = np.repeat(np.arange(len(d["n"])), d["n"])
    if family == "frozen":
        return np.concatenate([d["h"][rep].astype(np.float32), d["opt_tok"].astype(np.float32)], 1)
    cat = d["opt_cat"]
    oh = lambda col, k: np.eye(k, dtype=np.float32)[np.clip(cat[:, col], 0, k - 1)]
    return np.concatenate([d["glob"][rep].astype(np.float32), oh(0, F.N_OPTION_TYPES), oh(1, F.N_CARDS), oh(2, F.N_CARDS),
                           oh(5, F.N_AREAS), d["opt_num"].astype(np.float32)], 1)


def fit_eval(X, C, d, split, seed, hidden=128, max_epochs=200, patience=10):
    """Train the pointer scorer on split==0 decisions, early-stop on split==1; return per-decision
    log-prob of the label and top-1 hit on every decision (scored on split==2 by the caller)."""
    import torch
    torch.manual_seed(seed)
    n = d["n"]
    off = np.concatenate([[0], np.cumsum(n)[:-1]])
    rep = np.repeat(np.arange(len(n)), n)
    full = np.concatenate([X, C[rep]], 1)
    fit_rows = np.isin(rep, np.nonzero(split == 0)[0])
    mu, sd = full[fit_rows].mean(0), full[fit_rows].std(0) + 1e-4
    full -= mu
    full /= sd
    Z = torch.from_numpy(full.astype(np.float32, copy=False))
    del full
    net = torch.nn.Sequential(torch.nn.Linear(Z.shape[1], hidden), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                              torch.nn.Linear(hidden, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    seg = torch.tensor(rep)
    lab_row = torch.tensor(off + d["label"])

    def scores(idx):
        """log-softmax per option for decisions idx (sorted)."""
        rows = np.concatenate([np.arange(off[i], off[i] + n[i]) for i in idx])
        s = net(Z[rows]).squeeze(-1)
        sg = torch.tensor(np.repeat(np.arange(len(idx)), n[idx]))
        mx = torch.zeros(len(idx)).scatter_reduce(0, sg, s, "amax", include_self=False)
        lse = mx + torch.log(torch.zeros(len(idx)).index_add(0, sg, torch.exp(s - mx[sg])))
        return s, sg, lse, rows

    def evaluate(idx):
        net.eval()
        lps, hits = [], []
        with torch.no_grad():
            for st in range(0, len(idx), 4096):
                b = idx[st:st + 4096]
                s, sg, lse, rows = scores(b)
                lab = torch.tensor(np.searchsorted(rows, off[b] + d["label"][b]))
                lps.append((s[lab] - lse).numpy())
                best = torch.zeros(len(b)).scatter_reduce(0, sg, s, "amax", include_self=False)
                hits.append((s[lab] >= best).numpy())
        return np.concatenate(lps), np.concatenate(hits)

    tr, va = np.nonzero(split == 0)[0], np.nonzero(split == 1)[0]
    rng = np.random.default_rng(seed)
    best, bad, state = 9e9, 0, None
    for ep in range(max_epochs):
        net.train()
        perm = rng.permutation(tr)
        for st in range(0, len(perm), 512):
            b = np.sort(perm[st:st + 512])
            s, sg, lse, rows = scores(b)
            lab = torch.tensor(np.searchsorted(rows, off[b] + d["label"][b]))
            loss = -(s[lab] - lse).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        v = -evaluate(va)[0].mean()
        if v < best - 1e-4:
            best, bad = v, 0
            state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(state)
    lp, hit = evaluate(np.arange(len(n)))
    return lp, hit, ep + 1


def boot(games, cols, n_boot=2000, seed=0):
    """Game-clustered bootstrap means of per-decision columns: {name: (mean, lo, hi)}."""
    u, inv = np.unique(games, return_inverse=True)
    cnt = np.bincount(inv).astype(np.float64)
    w = np.random.default_rng(seed).multinomial(len(u), np.full(len(u), 1 / len(u)), size=n_boot).astype(np.float64)
    tot = w @ cnt
    out = {}
    for k, v in cols.items():
        b = (w @ np.bincount(inv, weights=v.astype(np.float64))) / tot
        out[k] = (float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))
    return out


if __name__ == "__main__":
    path, n_games, w, dst = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    n_seeds = int(sys.argv[5]) if len(sys.argv) > 5 else 3
    cache = dst.replace(".json", ".npz")
    try:
        d = dict(np.load(cache))
        print("loaded", cache, flush=True)
    except FileNotFoundError:
        seeds = [SEED0 + i for i in range(n_games)]
        with ProcessPoolExecutor(w) as ex:
            parts = list(ex.map(work, [path] * w, [seeds[k::w] for k in range(w)], range(w)))
        d = {c: np.concatenate([p[c] for p in parts]) for c in parts[0]}
        np.savez(cache, **d)
    g = d["game"]
    split = np.where(g % 10 < 7, 0, np.where(g % 10 == 7, 1, 2))
    test = split == 2
    rng = np.random.default_rng(123)
    shuf = d["facts"][rng.permutation(len(g))]  # mostly another game's position
    contexts = {"a_zeros": np.zeros_like(d["counter"]), "b_facts": d["facts"].astype(np.float32),
                "c_counter": d["counter"].astype(np.float32), "s_shuffled": shuf.astype(np.float32)}
    report = {"decisions": int(len(g)), "test_decisions": int(test.sum()), "games": int(len(np.unique(g))),
              "mean_options": float(d["n"].mean()), "uniform_logloss_test": float(np.log(d["n"][test]).mean())}
    ref = {"ceiling_full_policy_ll": -d["lp_full"][test], "arm1_public_zeroshot_ll": -d["lp_pub"][test]}
    report["reference"] = {k: v for k, v in boot(g[test], ref).items()}
    print(json.dumps(report), flush=True)
    for family in ("frozen", "raw"):
        X = option_inputs(d, family)
        per = {}
        for name, C in contexts.items():
            lps, hits = [], []
            for sd in range(n_seeds):
                lp, hit, ep = fit_eval(X, C, d, split, sd)
                lps.append(lp[test]); hits.append(hit[test].astype(np.float64))
                print(f"{family} {name} seed {sd}: ll {-lp[test].mean():.4f} acc {hit[test].mean():.4f} ({ep} epochs)", flush=True)
            per[name] = (-np.mean(lps, 0), np.mean(hits, 0), [float(-x.mean()) for x in lps], [float(x.mean()) for x in hits])
        cols = {}
        for name, (ll, acc, _, _) in per.items():
            cols[f"{name}:ll"], cols[f"{name}:acc"] = ll, acc
            if name != "a_zeros":
                cols[f"{name}-a:ll"] = ll - per["a_zeros"][0]
                cols[f"{name}-a:acc"] = acc - per["a_zeros"][1]
        b = boot(g[test], cols)
        report[family] = {"bootstrap": b, "per_seed": {k: {"ll": v[2], "acc": v[3]} for k, v in per.items()}}
        # by phase (turn tertiles over test decisions)
        cuts = np.percentile(d["turn"][test], [100 / 3, 200 / 3])
        t = d["turn"][test]
        for ph, msk in (("early", t <= cuts[0]), ("mid", (t > cuts[0]) & (t <= cuts[1])), ("late", t > cuts[1])):
            report[family][ph] = boot(g[test][msk], {k: v[msk] for k, v in cols.items() if k.endswith("-a:ll") or k.endswith("-a:acc")})
        for k, v in b.items():
            print(f"  {family} {k:22} {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]", flush=True)
        for ph in ("early", "mid", "late"):
            print(f"  {family} {ph}: " + "  ".join(f"{k} {v[0]:+.4f} [{v[1]:+.4f},{v[2]:+.4f}]" for k, v in report[family][ph].items()), flush=True)
    report["turn_cuts"] = cuts.tolist()
    json.dump(report, open(dst, "w"), indent=1)
