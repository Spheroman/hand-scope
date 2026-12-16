"""Where does the hand change arm 5's move, and does arm 3's belief (or the counter) recover the true-hand move there?

Arm 5 (true hand as input, Absol, it 8000) plays arm 1 (it 8000), greedy, seeded. At each of arm 5's decisions
its first pick is computed with four inputs: the true facts, the facts' mean (no information), the card
counter with memory, and arm 3's belief-net prediction (it 8000). "Hand matters" = true pick != mean pick.
"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np

A5, A1, A3 = "runs/absol/arm5-it8000.pt", "runs/absol/arm1-it8000.pt", "runs/absol/arm3-it8000.pt"  # pool snapshots copied from Explorer
A5, A1, A3 = (os.environ.get(k, v) for k, v in (("A5", A5), ("A1", A1), ("A3", A3)))  # override, e.g. the 10k checkpoints
# Usage: HAND_SCOPE_DECK=absol uv run python scripts/analysis/hand_matters.py GAMES WORKERS EXAMPLES.json
# Other checkpoints: A5=... A1=... A3=... (env vars). WORKERS=1 runs in-process.


def label(obs, o, names):
    """Plain words for one option, from its raw fields."""
    cur = obs["current"]; me = cur["yourIndex"]; P = cur["players"]
    def card(pi, area, i):
        zone = {2: "hand", 3: "discard", 4: "active", 5: "bench"}.get(area)
        z = (P[pi].get(zone) or []) if zone else []
        c = z[i] if i is not None and i < len(z) else None
        return names.get(c["id"], c["id"]) if c else "?"
    t = o.get("type")
    if t == 7: return "play " + card(me, 2, o.get("index"))
    if t == 8: return "attach %s to %s" % (card(me, 2, o.get("index")), card(me, o.get("inPlayArea"), o.get("inPlayIndex")))
    if t == 10: return "use ability of %s" % card(me, o.get("area"), o.get("index"))
    if t == 12: return "retreat " + card(me, 4, 0)
    if t == 13: return "attack (%s)" % o.get("attackId", "?")
    if t == 14: return "end turn"
    pi = o.get("playerIndex", me)
    if o.get("area") is not None:
        return ("opponent's " if pi != me else "") + card(pi, o.get("area"), o.get("index")) + {4: " (active)", 5: " (bench)", 2: " (hand)", 3: " (discard)"}.get(o.get("area"), "")
    return "option type %s" % t


def work(games):
    import torch
    torch.set_num_threads(1)
    from hand_scope.decks import DECK as D, ABSOL_CARD_IDS
    from hand_scope.engine import Game
    from hand_scope.replay import describe_option
    from hand_scope.rl import belief as B, model as M
    from hand_scope.rl.features import Flat
    from hand_scope.rl.model import to_torch
    from hand_scope.rl.play import SeatView, policy_agent
    names = {v: k for k, v in ABSOL_CARD_IDS.items()}
    m5, m1, m3 = M.load(A5), M.load(A1), M.load(A3)
    mean = None
    rows, examples = [], []

    def choose(view, obs, frame):
        """Arm 5's greedy selection with the true facts (all picks of a multi-pick prompt)."""
        picks = []
        while True:
            kind, enc = view.pending(obs, picks, D, D, frame)
            if kind == "submit":
                return list(enc)
            if kind == "forced":
                picks.append(enc); continue
            with torch.no_grad():
                c = enc.choices[int(m5(to_torch(Flat.stack([enc]).padded()))[0].argmax(-1))]
            if c < 0:
                return picks
            picks.append(c)
    for gi in games:
        seat5 = gi % 2
        v5, v3 = SeatView(m5, tracker=True), SeatView(m3)
        opp = policy_agent(m1)
        with Game(D, D, seed=610_000 + gi) as g:
            while not g.done:
                obs = g.obs
                if g.to_move != seat5:
                    g.select(opp(obs)); continue
                v5.observe(obs); v3.observe(obs)
                frame = g.current_frame()
                seat = obs["current"]["yourIndex"]
                true = B.labels(frame, seat).astype(np.float32)
                if mean is None:
                    mean = np.full_like(true, true.mean())
                kind, enc = v5.pending(obs, [], D, D, frame)
                if kind != "choose" or len(enc.choices) < 2:
                    g.select(choose(v5, obs, frame))
                    continue
                kb, eb = v3.pending(obs, [], D, D)
                with torch.no_grad():
                    _, _, h = m3(to_torch(Flat.stack([eb]).padded()))
                    b3 = torch.sigmoid(m3.belief_logits(h))[0].numpy()
                counter = B.counter_prior(obs, seat, D, known=v5.tracker.vector())
                b = Flat.stack([enc]).padded()
                picks, probs = {}, {}
                for name, vec in (("true", true), ("none", mean), ("counter", counter), ("arm3", b3)):
                    b["belief_input"] = vec[None].astype(np.float32)
                    with torch.no_grad():
                        lg = m5(to_torch(b))[0][0][: len(enc.choices)]
                    picks[name] = int(lg.argmax()); probs[name] = torch.softmax(lg, -1).numpy()
                matters = picks["true"] != picks["none"]
                rows.append({"matters": matters, "counter_ok": picks["counter"] == picks["true"], "arm3_ok": picks["arm3"] == picks["true"],
                             "turn": obs["current"]["turn"], "type": obs["select"]["type"]})
                if matters and len(examples) < 6:
                    opts = obs["select"]["option"]
                    lab = lambda i: "stop" if enc.choices[i] < 0 else label(obs, opts[enc.choices[i]], names)
                    hand = sorted(names.get(c["id"], c["id"]) for c in frame["current"]["players"][1 - seat]["hand"] if c)
                    top = lambda v, z: [(names.get(B.CARD_IDS[i], B.CARD_IDS[i]), round(float(v[z * B.N_TYPES + i]), 2))
                                        for i in np.argsort(-v[z * B.N_TYPES:(z + 1) * B.N_TYPES])[:6]]
                    examples.append({"game": gi, "turn": obs["current"]["turn"], "opp_hand": hand,
                                     "arm3_hand_top": top(b3, 0), "counter_hand_top": top(counter, 0),
                                     "moves": {k: lab(v) for k, v in picks.items()},
                                     "p_true_move": {k: round(float(probs[k][picks["true"]]), 2) for k in probs}})
                g.select(choose(v5, obs, frame))  # arm 5 plays its real (true-input) move
    return rows, examples


if __name__ == "__main__":
    n, w = int(sys.argv[1]), int(sys.argv[2])
    if w == 1:  # in-process, no process pool
        parts = [work(list(range(n)))]
    else:
        with ProcessPoolExecutor(w) as ex:
            parts = list(ex.map(work, [list(range(k, n, w)) for k in range(w)]))
    rows = [r for p in parts for r in p[0]]; examples = [e for p in parts for e in p[1]]
    m = [r for r in rows if r["matters"]]
    print(f"decisions {len(rows)}; hand changes arm 5's move at {len(m)} ({len(m) / len(rows):.1%})")
    for k in ("arm3_ok", "counter_ok"):
        print(f"  {k[:-3]:8} recovers the true-hand move: {np.mean([r[k] for r in m]):.1%} where the hand matters,"
              f" {np.mean([r[k] for r in rows]):.1%} overall")
    json.dump(examples, open(sys.argv[3], "w"), indent=1)
