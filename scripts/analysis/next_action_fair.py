"""Next-action prediction without the actor's option list: does the opponent's true hand tell the
observer what the opponent will do?

`next_action.py` scored the actor's legal options, which names the playable part of its hand in
every variant. Here the predictor never sees anything only the actor sees. The public view is the
*observer's own* encoding at the actor's decision: the actor's observation with `yourIndex` flipped
to the observer, the observer's hand filled in from the engine, the actor's hand blanked, the
looking zone emptied and a dummy selection without options (checked to equal the encoding from the
full-information frame). Context variants, identical capacity:
  (a) zeros   (b) the actor's true hand and prize facts (`belief.labels_from_ids`)
  (c) the observer's card counter with HandTracker   (s) the facts of a random other position

Targets, at every main-phase decision of the actor (select type 0):
  card      which card type it plays from hand (option type 7), or "no card from hand" (27 classes)
  category  10 coarse classes: draw supporter (Petrel, Lillie's, Cyrano), gust (Boss's Orders,
            Lisia's Appeal), disruption (Special Red Card, Xerosic), other item / stadium, bench a
            Pokémon, energy attach, ability, attack, retreat, end turn
and at the first main-phase decision of each of the actor's turns:
  turn      the card types that leave its hand during that turn's main phase (played or attached),
            multi-label over the 26 types (BCE; average precision)
For `turn`, the share of those cards whose copy was already in hand at that first decision (after
the turn's draw) is a ceiling on what hand knowledge can explain.

Scorers: "frozen" (frozen arm 1 network's h on the observer view) and "raw" (the observer view's
global features, board numbers and board card one-hots), each an MLP 2x128 + the context. Split by
game 70/10/20, 3 init seeds averaged, game-clustered bootstrap CIs, early = engine turn <= 4.

    uv run python scripts/analysis/next_action_fair.py ARM1.pt {arm1|heuristic} GAMES WORKERS OUT.json [SEEDS]
"""
import copy
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SEED0 = 500_000
SEL_MAIN = 0
OPT_PLAY, OPT_ATTACH, OPT_ABILITY, OPT_RETREAT, OPT_ATTACK, OPT_END = 7, 8, 10, 12, 13, 14
DRAW_SUP, GUST, DISRUPT = {1219, 1227, 1205}, {1182, 1204}, {1413, 1197}
POKEMON = {112, 1006, 687, 858, 117, 141, 689, 184}
CATS = ("draw_supporter", "gust", "disruption", "item_stadium", "bench_pokemon", "energy_attach",
        "ability", "attack", "retreat", "end_turn", "other")
DUMMY = {"type": 0, "minCount": 0, "maxCount": 1, "option": []}


def observer_view(obs, g, observer, deck):
    from hand_scope.rl.features import encode
    cur = copy.deepcopy(obs["current"])
    actor = cur["yourIndex"]
    cur["yourIndex"] = observer
    cur["looking"], cur["lookingCount"] = [], 0
    cur["players"][observer]["hand"] = [{"id": c} for c in g.zone(observer, "hand")]
    cur["players"][actor]["hand"] = [None] * cur["players"][actor]["handCount"]
    return encode({"current": cur, "select": DUMMY}, [], deck)


def classify(obs, choice):
    """(card class: type index or N_TYPES, category index, card type index leaving the hand or -1)."""
    from hand_scope.rl.belief import N_TYPES, _POS
    o = obs["select"]["option"][choice]
    t = o["type"]
    hand = obs["current"]["players"][obs["current"]["yourIndex"]]["hand"]
    cid = None
    if t in (OPT_PLAY, OPT_ATTACH) and o.get("area", 2) == 2 and o.get("index", 99) < len(hand) and hand[o["index"]]:
        cid = hand[o["index"]]["id"]
    if t == OPT_PLAY and cid is not None:
        cat = (0 if cid in DRAW_SUP else 1 if cid in GUST else 2 if cid in DISRUPT else 4 if cid in POKEMON else 3)
        return _POS[cid], cat, _POS[cid]
    cat = {OPT_ATTACH: 5, OPT_ABILITY: 6, OPT_ATTACK: 7, OPT_RETREAT: 8, OPT_END: 9}.get(t, 10)
    return N_TYPES, cat, (_POS[cid] if cid is not None and cid in _POS else -1)


def work(path, policy, seeds, k):
    import torch
    torch.set_num_threads(1)
    from hand_scope.baselines import resolve
    from hand_scope.decks import DECK as D
    from hand_scope.engine import Game
    from hand_scope.rl import belief as B
    from hand_scope.rl import model as M
    from hand_scope.rl.features import Flat
    from hand_scope.rl.model import to_torch
    from hand_scope.rl.play import MAX_DECISIONS, SeatView
    m = M.load(path)
    gen = torch.Generator().manual_seed(2000 + k)
    cols = ("game", "actor", "turn", "card", "cat", "left", "h", "glob", "bnum", "bcat", "facts", "counter", "hand")
    out = {c: [] for c in cols}
    with torch.no_grad():
        for s in seeds:
            if policy == "heuristic":
                fac, deck = resolve("heuristic_absol")
                agents = (fac(deck, seed=2 * s), fac(deck, seed=2 * s + 1))
            views = (SeatView(m), SeatView(m))
            trackers = (B.HandTracker(), B.HandTracker())
            with Game(D, D, seed=s, native=True) as g:
                dec = 0
                while not g.done and dec < MAX_DECISIONS:
                    a = g.to_move
                    raw, _, _ = g.events()
                    trackers[a].observe_raw(g.info.turn, a, raw)
                    main = g.info.select_type == SEL_MAIN and g.info.n_options > 1
                    if main:
                        obs = g.obs
                        pub = observer_view(obs, g, 1 - a, D)
                        _, _, h = m(to_torch(Flat.stack([pub]).padded()))
                        out["game"].append(s); out["actor"].append(a); out["turn"].append(g.info.turn)
                        out["h"].append(h[0].numpy().astype(np.float16))
                        out["glob"].append(pub.glob_num.astype(np.float16))
                        out["bnum"].append(pub.board_num.astype(np.float16))
                        out["bcat"].append(pub.board_cat[:, 0].astype(np.int16))
                        hand = g.zone(a, "hand")
                        out["facts"].append(B.labels_from_ids(hand, g.zone(a, "prize")))
                        out["counter"].append(B.game_counter_prior(g, 1 - a, D, known=trackers[1 - a].vector()).astype(np.float32))
                        hv = np.zeros(B.N_TYPES, np.int8)
                        for c in hand:
                            if c in B._POS:
                                hv[B._POS[c]] += 1
                        out["hand"].append(hv)
                    if policy == "heuristic":
                        sel = agents[a](g.obs)
                    else:
                        picks = []
                        while True:
                            kind, enc = views[a].pending_game(g, picks, D, D)
                            if kind == "submit":
                                sel = list(enc); break
                            if kind == "forced":
                                picks.append(enc); continue
                            logits = m(to_torch(Flat.stack([enc]).padded()))[0][0]
                            c = enc.choices[int(torch.multinomial(torch.softmax(logits, -1), 1, generator=gen))]
                            if c < 0:
                                sel = picks; break
                            picks.append(c)
                    if main:
                        card, cat, left = classify(obs, sel[0])
                        out["card"].append(card); out["cat"].append(cat); out["left"].append(left)
                    g.select(sel)
                    dec += 1
    return {c: np.stack(v) if isinstance(v[0], np.ndarray) else np.array(v) for c, v in out.items()}


def turn_rows(d):
    """Per (game, turn): index of the first main decision, multi-hot of card types leaving the hand,
    and how many of those cards a copy in the first decision's hand covers."""
    from hand_scope.rl.belief import N_TYPES
    key = d["game"].astype(np.int64) * 1000 + d["turn"]
    first, y, played, covered = [], [], [], []
    starts = np.nonzero(np.r_[True, key[1:] != key[:-1]])[0]
    ends = np.r_[starts[1:], len(key)]
    for st, en in zip(starts, ends):
        left = d["left"][st:en]
        cnt = np.bincount(left[left >= 0], minlength=N_TYPES)
        first.append(st)
        y.append((cnt > 0).astype(np.float32))
        played.append(cnt.sum())
        covered.append(np.minimum(cnt, d["hand"][st]).sum())
    return np.array(first), np.stack(y), np.array(played), np.array(covered)


def features(d, family, idx):
    from hand_scope.rl import features as F
    if family == "frozen":
        return d["h"][idx].astype(np.float32)
    oh = np.eye(F.N_CARDS, dtype=np.float32)[d["bcat"][idx].astype(np.int64)].reshape(len(idx), -1)
    return np.concatenate([d["glob"][idx].astype(np.float32), d["bnum"][idx].reshape(len(idx), -1).astype(np.float32), oh], 1)


def fit(X, C, y, split, seed, multilabel, n_cls, hidden=128, max_epochs=200, patience=10):
    """MLP on [X, C]; early stopping on split==1. Returns per-row predictions (log-probs [N, K] or
    probabilities [N, 26])."""
    import torch
    torch.manual_seed(seed)
    Z = np.concatenate([X, C], 1)
    fit_ = split == 0
    mu, sd = Z[fit_].mean(0), Z[fit_].std(0) + 1e-4
    Z = torch.from_numpy(((Z - mu) / sd).astype(np.float32))
    Y = torch.from_numpy(y.astype(np.float32 if multilabel else np.int64))
    out_d = y.shape[1] if multilabel else n_cls
    net = torch.nn.Sequential(torch.nn.Linear(Z.shape[1], hidden), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                              torch.nn.Linear(hidden, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, out_d))
    lossf = torch.nn.BCEWithLogitsLoss() if multilabel else torch.nn.CrossEntropyLoss()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    tr, va = np.nonzero(split == 0)[0], np.nonzero(split == 1)[0]
    rng = np.random.default_rng(seed)
    best, bad, state = 9e9, 0, None
    for _ in range(max_epochs):
        net.train()
        perm = rng.permutation(tr)
        for st in range(0, len(perm), 512):
            b = torch.from_numpy(perm[st:st + 512])
            loss = lossf(net(Z[b]), Y[b])
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = lossf(net(Z[va]), Y[va]).item()
        if v < best - 1e-4:
            best, bad, state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(state)
    with torch.no_grad():
        o = net(Z)
        return (torch.sigmoid(o) if multilabel else torch.log_softmax(o, -1)).numpy().astype(np.float64)


def ap(p, y):
    """Micro average precision over all (row, label) pairs."""
    p, y = p.ravel(), y.ravel()
    o = np.argsort(-p, kind="stable")
    y = y[o]
    tp = np.cumsum(y)
    prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / max(y.sum(), 1))


def boot_means(games, cols, w):
    u, inv = np.unique(games, return_inverse=True)
    tot = w @ np.bincount(inv).astype(np.float64)
    res = {}
    for k, v in cols.items():
        b = (w @ np.bincount(inv, weights=v.astype(np.float64), minlength=len(u))) / tot
        res[k] = [float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
    return res


def weights(games, n_boot, seed=0):
    u = np.unique(games)
    return np.random.default_rng(seed).multinomial(len(u), np.full(len(u), 1 / len(u)), size=n_boot).astype(np.float64)


def ap_boot(games, preds, y, n_boot=200, seed=0):
    """AP per variant and paired AP differences vs a_zeros, game-clustered bootstrap."""
    u, inv = np.unique(games, return_inverse=True)
    rows_of = [np.nonzero(inv == i)[0] for i in range(len(u))]
    rng = np.random.default_rng(seed)
    samples = {k: [] for k in preds}
    for _ in range(n_boot):
        idx = np.concatenate([rows_of[i] for i in rng.integers(len(u), size=len(u))])
        for k, p in preds.items():
            samples[k].append(ap(p[idx], y[idx]))
    res = {}
    for k, p in preds.items():
        s = np.array(samples[k])
        res[f"{k}:ap"] = [ap(p, y), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]
        if k != "a_zeros":
            dlt = s - np.array(samples["a_zeros"])
            res[f"{k}-a:ap"] = [ap(p, y) - ap(preds["a_zeros"], y), float(np.percentile(dlt, 2.5)), float(np.percentile(dlt, 97.5))]
    return res


def run_target(d, rows, y, target, family, contexts, split_rows, n_seeds):
    multilabel = target == "turn"
    n_cls = None if multilabel else int(y.max()) + 1
    X = features(d, family, rows)
    test = split_rows == 2
    preds, per_seed = {}, {}
    for name, C in contexts.items():
        ps = [fit(X, C[rows], y, split_rows, sd, multilabel, n_cls) for sd in range(n_seeds)]
        if multilabel:
            preds[name] = np.mean([p[test] for p in ps], 0)  # ensemble of the seeds' probabilities
        else:
            preds[name] = np.log(np.mean([np.exp(p[test]) for p in ps], 0))
        per_seed[name] = [float(_loss(p[test], y[test], multilabel).mean()) for p in ps]
        print(f"  {target} {family} {name}: per-seed loss {per_seed[name]}", flush=True)
    yt = y[test]
    cols = {}
    for name, p in preds.items():
        cols[f"{name}:loss"] = _loss(p, yt, multilabel)
        if not multilabel:
            cols[f"{name}:acc"] = (p.argmax(1) == yt).astype(np.float64)
    for name in preds:
        if name != "a_zeros":
            for mtr in ("loss",) + (() if multilabel else ("acc",)):
                cols[f"{name}-a:{mtr}"] = cols[f"{name}:{mtr}"] - cols[f"a_zeros:{mtr}"]
    g, turn = d["game"][rows][test], d["turn"][rows][test]
    rep = {"per_seed_loss": per_seed}
    for ph, msk in (("all", np.ones(len(g), bool)), ("early", turn <= 4), ("late", turn > 4)):
        w = weights(g[msk], 2000)
        r = boot_means(g[msk], {k: v[msk] for k, v in cols.items()}, w)
        r["n"] = int(msk.sum())
        if multilabel:
            r.update(ap_boot(g[msk], {k: p[msk] for k, p in preds.items()}, yt[msk]))
        rep[ph] = r
    return rep


def _loss(p, y, multilabel):
    if multilabel:
        q = np.clip(p, 1e-6, 1 - 1e-6)
        return -(y * np.log(q) + (1 - y) * np.log(1 - q)).mean(1)
    return -p[np.arange(len(y)), y]


if __name__ == "__main__":
    path, policy, n_games, w, dst = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    n_seeds = int(sys.argv[6]) if len(sys.argv) > 6 else 3
    cache = dst.replace(".json", ".npz")
    try:
        d = dict(np.load(cache))
        print("loaded", cache, flush=True)
    except FileNotFoundError:
        seeds = [SEED0 + i for i in range(n_games)]
        with ProcessPoolExecutor(w) as ex:
            parts = list(ex.map(work, [path] * w, [policy] * w, [seeds[k::w] for k in range(w)], range(w)))
        d = {c: np.concatenate([p[c] for p in parts]) for c in parts[0]}
        np.savez(cache, **d)
    g = d["game"]
    split = np.where(g % 10 < 7, 0, np.where(g % 10 == 7, 1, 2))
    shuf = d["facts"][np.random.default_rng(123).permutation(len(g))].astype(np.float32)
    contexts = {"a_zeros": np.zeros((len(g), d["facts"].shape[1]), np.float32), "b_facts": d["facts"].astype(np.float32),
                "c_counter": d["counter"].astype(np.float32), "s_shuffled": shuf}
    first, y_turn, played, covered = turn_rows(d)
    report = {"policy": policy, "decisions": int(len(g)), "games": int(len(np.unique(g))), "turns": int(len(first)),
              "card_class_freq": np.bincount(d["card"]).tolist(), "cat_freq": dict(zip(CATS, np.bincount(d["cat"], minlength=len(CATS)).tolist())),
              "turn_cards_played": int(played.sum()), "turn_cards_in_hand_at_start": int(covered.sum()),
              "turn_in_hand_share": float(covered.sum() / max(played.sum(), 1)),
              "turn_mean_types_played": float(y_turn.sum(1).mean())}
    allr = np.arange(len(g))
    cat_y = d["cat"]
    if (cat_y == 10).sum() == 0:
        report["cat_freq"].pop("other")
    # base rates for reference (train-split class frequencies)
    for name, y, rows in (("card", d["card"], allr), ("category", cat_y, allr)):
        tr = split[rows] == 0
        f = np.bincount(y[tr], minlength=y.max() + 1) + 1.0
        f /= f.sum()
        report[f"{name}_base_rate_loss"] = float(-np.log(f[y[split[rows] == 2]]).mean())
    report["turn_base_rate_bce"] = float(_loss(np.broadcast_to(y_turn[split[first] == 0].mean(0), y_turn[split[first] == 2].shape),
                                               y_turn[split[first] == 2], True).mean())
    print(json.dumps(report), flush=True)
    for family in ("frozen", "raw"):
        for target, y, rows in (("card", d["card"], allr), ("category", cat_y, allr), ("turn", y_turn, first)):
            rep = run_target(d, rows, y, target, family, contexts, split[rows], n_seeds)
            report[f"{family}:{target}"] = rep
            for ph in ("all", "early", "late"):
                r = rep[ph]
                keys = [k for k in r if k != "n" and (k.endswith("-a:loss") or k.endswith("-a:acc") or k.endswith("-a:ap")
                                                      or k.startswith("a_zeros:"))]
                print(f"  {family} {target} {ph} n={r['n']}: " + "  ".join(f"{k} {r[k][0]:+.4f} [{r[k][1]:+.4f},{r[k][2]:+.4f}]" for k in keys), flush=True)
            json.dump(report, open(dst, "w"), indent=1)
