"""Policy confidence by prompt type across arm1-ptr-s0's training checkpoints, on fixed positions."""
import collections, numpy as np, torch
torch.set_num_threads(2)
from hand_scope.decks import DRAGAPULT_DECK as D
from hand_scope.engine import Game
from hand_scope.rl import model as M
from hand_scope.rl.features import Flat
from hand_scope.rl.model import to_torch
from hand_scope.rl.play import _pending, policy_agent
NAMES = {(0, 0): "main phase", (1, 2): "setup bench", (1, 1): "setup active", (1, 4): "new Active", (1, 3): "switch in",
         (1, 14): "damage counters", (1, 13): "damage counters 2", (1, 21): "attach target", (1, 7): "search to hand"}
final = M.load("results/arm1-ptr-s0/final.pt"); agent = policy_agent(final)
pos = collections.defaultdict(list)
for i in range(150):
    with Game(D, D, seed=900_000 + i) as g:
        while not g.done:
            o = g.obs; s = o["select"]; key = (s["type"], s.get("context"))
            if key in NAMES and len(s["option"]) >= 2:
                kind, enc = _pending(o, [], D)
                if kind == "choose" and len(enc.choices) >= 2 and len(pos[key]) < 600:
                    pos[key].append(enc)
            g.select(agent(o))
print("positions:", {NAMES[k]: len(v) for k, v in pos.items()})
its = [0, 100, 200, 400, 600, 1000, 1500, 2000]
print(f"{'prompt':18}" + "".join(f"{'it' + str(i):>9}" for i in its) + "   (mean probability of the top option)")
rows = {}
for it in its:
    m = M.load(f"runs/arm1-ptr-s0/pool/it{it:05d}.pt")
    for key, encs in pos.items():
        ps = []
        with torch.no_grad():
            for st in range(0, len(encs), 128):
                lg = m(to_torch(Flat.stack(encs[st:st + 128]).padded()))[0]
                ps.append(torch.softmax(lg, -1).max(-1).values.numpy())
        rows.setdefault(key, []).append(float(np.concatenate(ps).mean()))
for key, v in rows.items():
    print(f"{NAMES[key]:18}" + "".join(f"{x:9.2f}" for x in v))
