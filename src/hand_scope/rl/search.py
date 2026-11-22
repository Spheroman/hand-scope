"""Determinized lookahead with a trained model (`engine.Search`).

At a main-phase decision with more than one option, `SearchAgent` deals K guessed worlds for
everything the acting player can't see, and for every legal option in every world:
  1. plays the option,
  2. plays out the rest of the turn and the opponent's whole next turn with the model's own greedy
     policy for both players (the opponent acting on its hand in that world),
  3. scores the first position of the agent's next turn with the model's value head (the result,
     if the game ended).
It plays the option with the best mean score. Every other decision is the model's greedy policy.

All K x options rollouts of a decision run in lockstep (`SearchAgent._scores`): every step
encodes each rollout waiting on a pick and runs them through the network together, and the
leaves get one batched value forward. `_ReferenceSearchAgent` is the original one-rollout-at-a-
time search, kept as the reference the lockstep search is tested against (tests/test_search_batch.py).
Greedy picks break ties (within TIE_EPS) towards the first option, so batching can't change them.

Guess modes, for the opponent's hidden cards (our own deck order and prizes are always a uniform
split of the cards we can't see):
  true     the real hand and prizes (the deck order still shuffled): an upper bound
  uniform  the unseen cards dealt uniformly over hand, prizes and deck
  counter  as uniform, but cards the public log shows going into the hand stay there (HandTracker)
  belief   dealt with weights from a belief net's probabilities (arm 3's `--belief net`)

Models that take a belief input get the root decision's belief for every call in the lookahead
(arm 3: its belief net's prediction; arm 4: the counter; arm 5b: the guessed world's true facts).
That's a fixed approximation over a one-turn horizon.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import torch

from hand_scope.decks import DECK
from hand_scope.engine import Game, Info, Search, supports_native
from hand_scope.rl import belief as B
from hand_scope.rl.features import Encoded, Flat, encode
from hand_scope.rl.model import PolicyNet, to_torch
from hand_scope.rl.play import SeatView, _pending, search_pending

SEL_MAIN = 0
SEL_YES_NO, CTX_COIN = 9, 46  # a coin flip, when the search runs with manual coins (option 0: heads)
# Option areas whose cards differ between guessed worlds (our deck order and prizes are dealt
# afresh, and the looking zone shows deck cards): a prompt over them is never searched.
_WORLD_AREAS = (1, 6, 12)  # deck, prize, looking
MAX_ROLLOUT = 400  # selections per rollout before it is scored as it stands
# Greedy picks take the first option within this of the best logit. Copies of one card give
# exactly equal logits; batching and padding move them by ~1e-6, and plain argmax would then
# pick a different copy (a different search line) depending on the batch.
TIE_EPS = 1e-4


def _greedy(logits: torch.Tensor) -> list[int]:
    """[B, n] logits -> the first index within TIE_EPS of each row's max."""
    top = logits.max(-1, keepdim=True).values
    return (logits >= top - TIE_EPS).float().argmax(-1).cpu().tolist()


def _is_coin(obs: dict) -> bool:
    s = obs.get("select") or {}
    return s.get("type") == SEL_YES_NO and s.get("context") == CTX_COIN


def _ids(cards) -> list[int]:
    return [c["id"] for c in cards or () if c]


def _own_unseen(obs: dict, deck: list[int]) -> list[int]:
    """Our cards out of sight (deck and prizes): the deck list minus hand, discard, play, stadium."""
    me = obs["current"]["yourIndex"]
    seen = Counter(_ids(obs["current"]["players"][me].get("hand")))
    return list((B.public_unseen(obs, 1 - me, deck) - seen).elements())


def _fit(pool: list[int], n: int, rng: random.Random) -> list[int] | None:
    """Trim a card pool to the zone sizes (a card mid-play can leave one extra); None if short."""
    if len(pool) < n:
        return None
    rng.shuffle(pool)
    return pool[:n]


class Guesser:
    def __init__(self, mode: str, rng: random.Random, belief_model: PolicyNet | None = None,
                 own_rng: random.Random | None = None):
        """`own_rng` deals our own deck and prizes (default: `rng`). Give two guessers the same
        `own_rng` seed and they deal the same own-deck worlds whatever their mode, so a comparison
        between modes is paired on our side of every world."""
        assert mode in ("true", "uniform", "counter", "belief")
        self.mode, self.rng, self.belief_model = mode, rng, belief_model
        self.own_rng = own_rng or rng

    def worlds(self, obs: dict, k: int, deck: list[int], frame: dict | None = None,
               known: np.ndarray | None = None, belief: np.ndarray | None = None) -> list[dict] | None:
        cur = obs["current"]
        me = cur["yourIndex"]
        mine, opp = cur["players"][me], cur["players"][1 - me]
        n_deck, n_prize = mine["deckCount"], len(mine.get("prize") or [])
        o_hand, o_prize, o_deck = opp["handCount"], len(opp.get("prize") or []), opp["deckCount"]
        if (opp.get("active") or [1])[0] is None:
            return None  # a face-down Active (setup): not searched
        out = []
        for _ in range(k):
            own = _fit(_own_unseen(obs, deck), n_deck + n_prize, self.own_rng)
            pool = list(B.public_unseen(obs, me, deck).elements())
            if own is None:
                return None
            w = dict(my_prize=own[:n_prize], my_deck=own[n_prize:])
            if self.mode == "true":
                t = frame["current"]["players"][1 - me]
                d = _ids(t["deck"])
                self.rng.shuffle(d)
                w.update(opp_hand=_ids(t["hand"]), opp_prize=_ids(t["prize"]), opp_deck=d)
            else:
                pool = _fit(pool, o_hand + o_prize + o_deck, self.rng)
                if pool is None:
                    return None
                hand: list[int] = []
                if self.mode == "counter" and known is not None:
                    for i, n in enumerate(known):
                        for _ in range(int(n)):
                            cid = B.CARD_IDS[i]
                            if cid in pool and len(hand) < o_hand:
                                pool.remove(cid)
                                hand.append(cid)
                if self.mode == "belief" and belief is not None:
                    hand += self._weighted(pool, o_hand - len(hand), belief[:B.N_TYPES])
                    prize = self._weighted(pool, o_prize, belief[B.N_TYPES:])
                else:
                    hand += [pool.pop() for _ in range(o_hand - len(hand))]
                    prize = [pool.pop() for _ in range(o_prize)]
                w.update(opp_hand=hand, opp_prize=prize, opp_deck=pool)
            out.append(w)
        return out

    def _weighted(self, pool: list[int], n: int, p: np.ndarray) -> list[int]:
        """Draw n cards from the pool without replacement, each copy weighted by its type's
        probability of being in the zone (floored so every card can still be drawn)."""
        pos = {cid: i for i, cid in enumerate(B.CARD_IDS)}
        out = []
        for _ in range(n):
            weights = [max(float(p[pos[c]]) if c in pos else 0.05, 0.02) for c in pool]
            i = self.rng.choices(range(len(pool)), weights=weights)[0]
            out.append(pool.pop(i))
        return out


class _Net:
    """One model's greedy policy and value on raw observations, with a fixed belief input.

    `pending` and `leaf` are the only places an observation turns into network input; a
    different observation format (e.g. engine-side exports of `Encoded`) swaps in there."""

    def __init__(self, model: PolicyNet, deck: list[int], device: torch.device | str = "cpu",
                 bucket: bool | None = None):
        self.m, self.deck, self.device = model, deck, torch.device(device)
        # Batched picks: one forward per padded option width (CPU: padding is real compute) or
        # one forward for the whole batch (GPU: launches are what cost).
        self.bucket = self.device.type == "cpu" if bucket is None else bucket
        self.vec: np.ndarray | None = None  # the fixed belief input for this lookahead
        self.forwards = 0  # batched forwards (picks and leaf values)

    def pending(self, obs: dict, picks: list[int]) -> tuple[str, object]:
        """("submit", picks) / ("forced", option) / ("choose", Encoded) for a rollout seat
        (no event history: the lookahead's seats remember nothing)."""
        return _pending(obs, picks, self.deck)

    def leaf(self, obs: dict) -> Encoded:
        """The input for the value head at a leaf."""
        return encode(obs, (), self.deck)

    def _batch(self, encs, vecs: np.ndarray | None = None) -> dict:
        """`vecs`: one belief vector per row, else `self.vec` for every row."""
        b = Flat.stack(encs).padded()
        mode = self.m.cfg.belief
        if mode in ("counter", "oracle", "oracle_value"):
            if vecs is not None:
                b["belief_input"] = np.asarray(vecs, np.float32)
            elif self.vec is not None:
                b["belief_input"] = np.repeat(self.vec[None].astype(np.float32), len(encs), 0)
        return b

    def _forward(self, encs, vecs: np.ndarray | None = None):
        b = to_torch(self._batch(encs, vecs), self.device)
        if self.m.cfg.belief == "net" and (vecs is not None or self.vec is not None):
            real = self.m.belief_net
            v = np.asarray(vecs) if vecs is not None else self.vec[None]
            q = torch.from_numpy(np.clip(v, 1e-4, 1 - 1e-4).astype(np.float32)).to(self.device)
            fixed = (torch.log(q) - torch.log1p(-q)).expand(len(encs), -1)
            self.m.belief_net = _Const(fixed)
            try:
                return self.m(b)
            finally:
                self.m.belief_net = real
        return self.m(b)

    @torch.no_grad()
    def choose(self, obs: dict) -> list[int]:
        picks: list[int] = []
        while True:
            kind, what = self.pending(obs, picks)
            if kind == "submit":
                return list(what)
            if kind == "forced":
                picks.append(what)
                continue
            logits, _, _ = self._forward([what])
            c = what.choices[_greedy(logits)[0]]
            if c < 0:
                return picks
            picks.append(c)

    @torch.no_grad()
    def value(self, obs: dict) -> float:
        """The value head's estimate for the player to act at `obs`."""
        return float(self._forward([self.leaf(obs)])[1][0])

    @torch.no_grad()
    def picks(self, encs: list[Encoded], vecs: np.ndarray | None = None) -> list[int]:
        """The greedy choice (an option index, or -1 for STOP) for each decision: one forward,
        or with `bucket` one per padded option width."""
        groups: dict[int, list[int]] = {}
        for i, e in enumerate(encs):
            groups.setdefault(-(-len(e.choices) // 8) if self.bucket else 0, []).append(i)
        out = [0] * len(encs)
        for idx in groups.values():
            sub = [encs[i] for i in idx]
            for i, e, a in zip(idx, sub, _greedy(self._forward(sub, None if vecs is None else vecs[idx])[0])):
                out[i] = e.choices[a]
        self.forwards += len(groups)
        return out

    @torch.no_grad()
    def ranked(self, encs: list[Encoded], m: int, vecs: np.ndarray | None = None) -> list[list[int]]:
        """The `m` best options (no STOP) for each decision, best first (ties: option order)."""
        out = []
        for i, e in enumerate(encs):
            logits = self._forward([e], None if vecs is None else vecs[i:i + 1])[0][0].cpu().numpy()
            order = sorted(range(len(e.choices)), key=lambda j: -float(logits[j]))
            out.append([e.choices[j] for j in order if e.choices[j] >= 0][:m])
        self.forwards += len(encs)
        return out

    @torch.no_grad()
    def values(self, encs: list[Encoded], vecs: np.ndarray | None = None) -> list[float]:
        """The value head's estimates for a batch of leaves, in one forward."""
        self.forwards += 1
        return self._forward(encs, vecs)[1].cpu().tolist()


class _Const(torch.nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.logits = logits

    def forward(self, b):
        return self.logits


@dataclass
class _Rollout:
    """One (world, option) line of a lockstep lookahead."""

    world: int
    option: int
    sid: int = 0
    obs: dict = field(default_factory=dict)  # the state's observation (JSON search)
    info: Info | None = None                 # its scalars (native search: no JSON)
    picks: list[int] = field(default_factory=list)
    col: int = 0                   # the option's column in the score matrix
    coin: int = 0                  # coin flips answered so far (common coins)
    stream: int = 0                # its random stream's state (common random numbers)
    parent: int = -1               # two-ply: the rollout this one branched from (-1: a root line)
    branched: bool = False         # two-ply: has (or comes from) a branch at the opponent's move
    steps: int = 0                 # selections played after the option
    state: str = "pick"            # pick (needs decisions) / leaf (needs the value head) / done
    enc: Encoded | None = None     # the pending network pick
    score: float = 0.0             # for the searching player


class SearchAgent:
    """Plays like the model, except main-phase decisions, which it decides by lookahead.
    Call `act(game)` with the live Game (it reads `search_input`, and the true frame in mode "true").

    All K x options rollouts of a decision advance in lockstep: each step runs one network
    forward for every rollout waiting on a pick, and the leaves are scored by one value forward.
    `device` is where those forwards run (the model is moved there); `bucket` splits each step's
    picks into one forward per padded option width (the default on CPU, see `_Net`).

    Against the luck of picking the best of several noisy means:
      coins  common random numbers: every option's rollout in a world sees the same random draws,
             in order. On a native build each rollout takes all its draws (shuffles, coins,
             random picks) from its own copy of the world's stream; otherwise the coins only:
             the search flips none of its own and each world's sequence answers the flips
      top    search only the policy's `top` best options
      gate   keep the policy's move unless the best searched option beats it by more than `gate`
             standard errors of the paired (same-world) difference
    `prompts`: which decisions are searched. "main" (the default): main-phase choices only.
    "single": also every single-pick prompt with two or more options whose cards are the same in
    every world (choose a new Active, switch-ins, gust and damage targets, ...), in either
    player's turn; its lines run to the start of the agent's next own turn.
    And `reply`: two-ply. At the opponent's first main-phase decision of each line, branch over
    the policy's `reply` best options for them, and score the line by the worst branch for us
    (the opponent is assumed to find its best of those replies in that world).
    The defaults (off) give the plain argmax-of-the-mean search."""

    def __init__(self, model: PolicyNet, mode: str = "uniform", k: int = 4, seed: int = 0,
                 belief_model: PolicyNet | None = None, deck: list[int] = DECK,
                 device: torch.device | str = "cpu", bucket: bool | None = None,
                 coins: bool = False, top: int | None = None, gate: float | None = None,
                 native: bool | None = None, reply: int | None = None, prompts: str = "main"):
        assert prompts in ("main", "single")
        self.coins, self.top, self.gate, self.reply, self.prompts = coins, top, gate, reply, prompts
        self.coin_rng = random.Random(seed + 7_919)  # separate, so the worlds dealt don't change
        self._seqs: list[list[bool]] = []
        self.coin_flips = self.kept = 0  # coin prompts answered; searches the gate kept the policy's move
        self.device = torch.device(device)
        model.to(self.device)
        if belief_model is not None:
            belief_model.to(self.device)
        self.net, self.deck, self.k = _Net(model, deck, self.device, bucket), deck, k
        self.rng = random.Random(seed)
        # Own-deck deals from their own stream: agents with one seed deal the same own-deck worlds
        # whatever their guess mode (paired comparisons between modes).
        self.guesser = Guesser(mode, self.rng, own_rng=random.Random(seed * 1_000_003 + 17))
        self.view = SeatView(model, tracker=True)  # history / tracker / counter for the real decisions
        self.belief_model = belief_model
        self.belief_view = SeatView(belief_model) if belief_model is not None else None
        self.search = Search()
        # Rollouts on engine-side encodings (no observation JSON) when the build has them.
        self.native = supports_native(self.search.engine) if native is None else native
        self.streams = coins and self.native and hasattr(self.search.engine, "HsStreamSet")
        self.searched = self.decisions = self.failed = 0
        self.rollout_steps = 0
        # What the latest `act` did, for analysis (scripts/play.py saves it); never read here.
        # {"outcome": "policy" | "single_candidate" | "failed" | "no_worlds" | "searched"} and,
        # when searched: "opts" (the candidate options, the policy's move first when ranked),
        # "scores" ([worlds, options] rollout scores), "picked" (the column played) and "kept"
        # (the gate kept the policy's move over a better-scoring option).
        self.last_decision: dict | None = None

    def _root_belief(self, obs, frame):
        """The belief input at this decision (for the guesser in mode "belief" and for models that take one)."""
        seat = obs["current"]["yourIndex"]
        mode = self.net.m.cfg.belief
        belief = None
        if self.belief_view is not None:
            kind, enc = self.belief_view.pending(obs, [], self.deck, self.deck)
            if kind == "choose":
                with torch.no_grad():
                    _, _, h = self.belief_model(to_torch(Flat.stack([enc]).padded(), self.device))
                    belief = torch.sigmoid(self.belief_model.belief_logits(h))[0].cpu().numpy()
        if mode == "net":
            kind, enc = self.view.pending(obs, [], self.deck, self.deck)
            if kind == "choose":
                with torch.no_grad():
                    _, _, h = self.net.m(to_torch(Flat.stack([enc]).padded(), self.device))
                    self.net.vec = torch.sigmoid(self.net.m.belief_logits(h))[0].cpu().numpy()
        elif mode == "counter":
            self.net.vec = B.counter_prior(obs, seat, self.deck, known=self.view.tracker.vector())
        return belief

    def observe(self, obs: dict) -> None:
        """Feed one observation of this seat to its memory (`act` does this itself)."""
        self.view.observe(obs)
        if self.belief_view is not None:
            self.belief_view.observe(obs)

    def searchable(self, obs: dict) -> bool:
        s = obs["select"]
        if len(s["option"]) < 2 or obs["current"]["turn"] == 0:
            return False
        if s["type"] == SEL_MAIN:
            return True
        return (self.prompts == "single" and s["maxCount"] == 1 and s["minCount"] >= 1
                and not _is_coin(obs) and not any(o.get("area") in _WORLD_AREAS for o in s["option"]))

    @staticmethod
    def _horizon(obs: dict) -> int:
        """The `turn` argument of the stop rule (lines stop at the agent's first decision at turn
        >= turn + 2): two before the agent's next own turn. A main-phase decision is in the
        agent's own turn T, so that's T; a prompt in the opponent's turn T, T - 1."""
        cur = obs["current"]
        t, me = cur["turn"], cur["yourIndex"]
        owner = cur["firstPlayer"] if t % 2 == 1 else 1 - cur["firstPlayer"]
        return t if owner == me else t - 1

    def option_scores(self, g: Game, opts: list[int] | None = None, k: int | None = None):
        """(options, [worlds, options] scores) at the live decision (already observed), from `k`
        worlds dealt by this agent's guesser; None if no worlds can be dealt. `opts` defaults
        to the options `act` would search."""
        obs = g.obs
        frame = g.current_frame() if (self.guesser.mode == "true" or self.net.m.cfg.belief in ("oracle", "oracle_value")) else None
        belief = self._root_belief(obs, frame)
        if self.net.m.cfg.belief == "oracle" and frame is not None:
            self.net.vec = B.labels(frame, obs["current"]["yourIndex"]).astype(np.float32)
        worlds = self.guesser.worlds(obs, k or self.k, self.deck, frame, self.view.tracker.vector(), belief)
        if worlds is None:
            return None
        if opts is None:
            opts = self.candidates(obs)
        me, turn = obs["current"]["yourIndex"], self._horizon(obs)
        return opts, self._scores(g, worlds, opts, me, turn)

    def candidates(self, obs: dict) -> list[int]:
        """The options `act` searches: all, or the policy's `top` best (ranked when gated)."""
        opts = list(range(len(obs["select"]["option"])))
        if self.top is not None or self.gate is not None:
            opts = self._ranked(obs, opts)
            if self.top is not None:
                opts = opts[:self.top]
        return opts

    def act(self, g: Game) -> list[int]:
        obs = g.obs
        self.observe(obs)
        self.decisions += 1
        self.last_decision = {"outcome": "policy"}
        if not self.searchable(obs):
            if self.net.m.cfg.belief == "oracle":  # its input is the true facts, also unsearched
                self.net.vec = B.labels(g.current_frame(), obs["current"]["yourIndex"]).astype(np.float32)
            elif self.net.m.cfg.belief in ("net", "counter"):
                self._root_belief(obs, None)
            return self.net.choose(obs)
        if self.top is not None and len(self.candidates(obs)) < 2:
            self.last_decision = {"outcome": "single_candidate"}
            return [self.candidates(obs)[0]]
        try:
            out = self.option_scores(g)
        except Exception:  # a guessed world the engine rejects: fall back to the policy
            self.search.clear()
            self.failed += 1
            self.last_decision = {"outcome": "failed"}
            return self.net.choose(obs)
        if out is None:
            self.last_decision = {"outcome": "no_worlds"}
            return self.net.choose(obs)
        opts, scores = out
        self.searched += 1
        kept = self.kept
        col = self._pick(scores)
        self.last_decision = {"outcome": "searched", "opts": list(opts), "scores": np.asarray(scores).tolist(),
                              "picked": col, "kept": self.kept > kept}
        return [opts[col]]

    def _ranked(self, obs: dict, opts: list[int]) -> list[int]:
        """The options, best first by the policy's logits at the real decision."""
        kind, enc = self.view.pending(obs, [], self.deck, self.deck)
        if kind != "choose":
            return opts
        with torch.no_grad():
            logits = self.net.m(to_torch(Flat.stack([enc]).padded(), self.device))[0][0].cpu().numpy()
        n = len(enc.choices)
        order = sorted(range(n), key=lambda i: -float(logits[i]))  # stable: ties keep option order
        ranked = [enc.choices[i] for i in order if enc.choices[i] >= 0]
        return ranked + [o for o in opts if o not in ranked]

    def _pick(self, scores: np.ndarray) -> int:
        """The column to play from a [worlds, options] score matrix. Without the gate, the best
        mean (ties: the first); with it, column 0 (the policy's move) unless the best beats it
        by more than `gate` standard errors of the paired difference."""
        total = scores.sum(0)
        best = int(np.flatnonzero(total >= total.max() - TIE_EPS)[0])
        if self.gate is None or best == 0:
            return best
        d = scores[:, best] - scores[:, 0]
        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.inf
        if d.mean() > self.gate * se + 1e-9:
            return best
        self.kept += 1
        return 0

    def _scores(self, g: Game, worlds: list[dict], n, me: int, turn: int) -> np.ndarray:
        """[worlds, options] rollout scores, every rollout in lockstep. `n`: the options to
        search (a list of option indices, or a count for all of them)."""
        opts = list(range(n)) if isinstance(n, int) else list(n)
        manual = self.coins and not self.streams
        if manual:
            self._seqs = [[self.coin_rng.random() < 0.5 for _ in range(256)] for _ in worlds]
        seeds = [self.coin_rng.getrandbits(64) for _ in worlds] if self.streams else None
        facts = self.net.m.cfg.belief == "oracle_value"
        vecs = None
        if facts:
            vecs = [self._world_facts(w, None) for w in worlds]
        rolls: list[_Rollout] = []
        for wi, w in enumerate(worlds):
            if facts:
                self.net.vec = vecs[wi]  # as the sequential search leaves it
            if self.native:
                sid0 = self.search.begin_id(g.search_input, **w, manual_coin=manual)
            else:
                sid0, _ = self.search.begin(g.search_input, **w, manual_coin=manual)
            for col, c in enumerate(opts):
                r = _Rollout(wi, c, col=col, stream=seeds[wi] if seeds else 0)
                self._step_into(r, sid0, [c])
                self._check(r, me, turn)
                rolls.append(r)
        for r in rolls:
            self._advance(r, me, turn)
        while True:
            forks = [i for i, r in enumerate(rolls) if r.state == "fork"]
            if forks:
                encs = [rolls[i].enc for i in forks]
                for i, top in zip(forks, self.net.ranked(encs, self.reply, self._rows(vecs, [rolls[i] for i in forks]))):
                    r = rolls[i]
                    r.state, r.enc = "split", None
                    for c in top:
                        kid = _Rollout(r.world, r.option, col=r.col, stream=r.stream, steps=r.steps,
                                       parent=i, branched=True)
                        self._submit_from(kid, r.sid, [c], me, turn)
                        rolls.append(kid)
                        self._advance(kid, me, turn)
                continue
            wait = [r for r in rolls if r.enc is not None]
            if not wait:
                break
            choices = self.net.picks([r.enc for r in wait], self._rows(vecs, wait))
            for r, c in zip(wait, choices):
                r.enc = None
                if c < 0:
                    self._submit(r, list(r.picks), me, turn)
                else:
                    r.picks.append(c)
                self._advance(r, me, turn)
        leaves = [r for r in rolls if r.state == "leaf"]
        if leaves:
            encs = [self.search.encode(r.sid, (), self.deck) if self.native else self.net.leaf(r.obs) for r in leaves]
            vals = self.net.values(encs, self._rows(vecs, leaves))
            for r, v in zip(leaves, vals):
                r.score = v if self._state(r)[2] == me else -v
        self.search.clear()
        for i in range(len(rolls) - 1, -1, -1):  # kids come after their parent: fold back to front
            r = rolls[i]
            if r.state == "split":
                r.score = min(k.score for k in rolls[i + 1:] if k.parent == i)
        scores = np.zeros((len(worlds), len(opts)))
        for r in rolls:
            if r.parent < 0:
                scores[r.world, r.col] = r.score
        return scores

    @staticmethod
    def _rows(vecs, rolls):
        return None if vecs is None else np.stack([vecs[r.world] for r in rolls])

    def _step_into(self, r: _Rollout, sid: int, choice: list[int]) -> None:
        """Play `choice` from search state `sid` and make the result the rollout's state."""
        if self.streams:
            r.sid, r.stream = self.search.step_stream(sid, choice, r.stream)
            r.info = Info.from_buffer_copy(self.search.last)
        elif self.native:
            r.sid = self.search.step_id(sid, choice)
            r.info = Info.from_buffer_copy(self.search.last)
        else:
            r.sid, r.obs = self.search.step(sid, choice)
        r.picks = []

    def _state(self, r: _Rollout) -> tuple[int, int, int]:
        """(result, turn, player to act) of a rollout's state."""
        if self.native:
            return r.info.result, r.info.turn, r.info.your_index
        cur = r.obs["current"]
        return cur["result"], cur["turn"], cur["yourIndex"]

    def _coin(self, r: _Rollout) -> bool:
        if self.native:
            return r.info.select_type == SEL_YES_NO and r.info.select_context == CTX_COIN
        return _is_coin(r.obs)

    def _check(self, r: _Rollout, me: int, turn: int) -> None:
        """Stop a rollout that has reached its end (the rule of `_ReferenceSearchAgent._rollout`):
        the selection cap (scored as it stands), a finished game, or the agent's next turn."""
        result, t, you = self._state(r)
        if r.steps >= MAX_ROLLOUT:
            r.state = "leaf"
        elif result >= 0:
            r.state = "done"
            r.score = 0.0 if result == 2 else (1.0 if result == me else -1.0)
        elif t >= turn + 2 and you == me:
            r.state = "leaf"

    def _submit_from(self, r: _Rollout, sid: int, choice: list[int], me: int, turn: int) -> None:
        self._step_into(r, sid, choice)
        r.steps += 1
        self.rollout_steps += 1
        self._check(r, me, turn)

    def _opp_main(self, r: _Rollout, me: int) -> bool:
        if self.native:
            return r.info.select_type == SEL_MAIN and r.info.your_index != me
        return r.obs["select"]["type"] == SEL_MAIN and r.obs["current"]["yourIndex"] != me

    def _submit(self, r: _Rollout, choice: list[int], me: int, turn: int) -> None:
        self._step_into(r, r.sid, choice)
        r.steps += 1
        self.rollout_steps += 1
        self._check(r, me, turn)

    def _advance(self, r: _Rollout, me: int, turn: int) -> None:
        """Play a rollout's selections until it needs the network or stops."""
        while r.state == "pick" and r.enc is None:
            if self.coins and not self.streams and not r.picks and self._coin(r):
                seq = self._seqs[r.world]
                heads = seq[r.coin % len(seq)]
                r.coin += 1
                self.coin_flips += 1
                self._submit(r, [0 if heads else 1], me, turn)
                continue
            if self.native:
                kind, what = search_pending(self.search, r.sid, r.picks, self.deck, info=r.info)
            else:
                kind, what = self.net.pending(r.obs, r.picks)
            if kind == "choose" and self.reply and not r.branched and not r.picks and self._opp_main(r, me):
                r.state, r.enc = "fork", what  # two-ply: branch over the opponent's best replies
                return
            if kind == "submit":
                self._submit(r, list(what), me, turn)
            elif kind == "forced":
                r.picks.append(what)
            else:
                r.enc = what

    def _world_facts(self, w, obs) -> np.ndarray:
        """The 50 belief facts of a guessed world (for a value head that reads the true facts)."""
        out = np.zeros(B.N_BELIEF, np.float32)
        pos = {cid: i for i, cid in enumerate(B.CARD_IDS)}
        for z, key in enumerate(("opp_hand", "opp_prize")):
            for cid in w[key]:
                if cid in pos:
                    out[z * B.N_TYPES + pos[cid]] = 1
        return out

    def close(self) -> None:
        self.search.close()


class _ReferenceSearchAgent(SearchAgent):
    """The original sequential lookahead (one rollout at a time, one forward per pick at
    batch size 1). Kept as the reference the lockstep search is tested against."""

    def _scores(self, g: Game, worlds: list[dict], n, me: int, turn: int) -> np.ndarray:
        assert not self.coins, "the reference flips the engine's own coins"
        opts = list(range(n)) if isinstance(n, int) else list(n)
        scores = np.zeros((len(worlds), len(opts)))
        for wi, w in enumerate(worlds):
            if self.net.m.cfg.belief == "oracle_value":
                self.net.vec = self._world_facts(w, None)
            sid0, _ = self.search.begin(g.search_input, **w)
            for col, c in enumerate(opts):
                scores[wi, col] = self._rollout(sid0, [c], me, turn)
            self.search.clear()
        return scores

    def _rollout(self, sid: int, choice: list[int], me: int, turn: int) -> float:
        sid, o = self.search.step(sid, choice)
        for _ in range(MAX_ROLLOUT):
            cur = o["current"]
            if cur["result"] >= 0:
                return 0.0 if cur["result"] == 2 else (1.0 if cur["result"] == me else -1.0)
            if cur["turn"] >= turn + 2 and cur["yourIndex"] == me:
                break
            sid, o = self.search.step(sid, self.net.choose(o))
            self.rollout_steps += 1
        v = self.net.value(o)
        return v if o["current"]["yourIndex"] == me else -v
