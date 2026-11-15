"""Determinized lookahead with a trained model (`engine.Search`).

At a main-phase decision with more than one option, `SearchAgent` deals K guessed worlds for
everything the acting player can't see, and for every legal option in every world:
  1. plays the option,
  2. plays out the rest of the turn and the opponent's whole next turn with the model's own greedy
     policy for both players (the opponent acting on its hand in that world),
  3. scores the first position of the agent's next turn with the model's value head (the result,
     if the game ended).
It plays the option with the best mean score. Every other decision is the model's greedy policy.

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

import numpy as np
import torch

from hand_scope.decks import DRAGAPULT_DECK
from hand_scope.engine import Game, Search
from hand_scope.rl import belief as B
from hand_scope.rl.features import Flat, encode
from hand_scope.rl.model import PolicyNet, to_torch
from hand_scope.rl.play import SeatView, _pending

SEL_MAIN = 0
MAX_ROLLOUT = 400  # selections per rollout before it is scored as it stands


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
    def __init__(self, mode: str, rng: random.Random, belief_model: PolicyNet | None = None):
        assert mode in ("true", "uniform", "counter", "belief")
        self.mode, self.rng, self.belief_model = mode, rng, belief_model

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
            own = _fit(_own_unseen(obs, deck), n_deck + n_prize, self.rng)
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
    """One model's greedy policy and value on raw observations, with a fixed belief input."""

    def __init__(self, model: PolicyNet, deck: list[int]):
        self.m, self.deck = model, deck
        self.vec: np.ndarray | None = None  # the fixed belief input for this lookahead

    def _batch(self, encs) -> dict:
        b = Flat.stack(encs).padded()
        mode = self.m.cfg.belief
        if mode in ("counter", "oracle", "oracle_value") and self.vec is not None:
            b["belief_input"] = np.repeat(self.vec[None].astype(np.float32), len(encs), 0)
        return b

    def _forward(self, encs):
        b = to_torch(self._batch(encs))
        if self.m.cfg.belief == "net" and self.vec is not None:
            real = self.m.belief_net
            q = torch.from_numpy(np.clip(self.vec, 1e-4, 1 - 1e-4).astype(np.float32))[None]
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
            kind, what = _pending(obs, picks, self.deck)
            if kind == "submit":
                return list(what)
            if kind == "forced":
                picks.append(what)
                continue
            logits, _, _ = self._forward([what])
            c = what.choices[int(logits.argmax(-1))]
            if c < 0:
                return picks
            picks.append(c)

    @torch.no_grad()
    def value(self, obs: dict) -> float:
        """The value head's estimate for the player to act at `obs`."""
        return float(self._forward([encode(obs, (), self.deck)])[1][0])


class _Const(torch.nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.logits = logits

    def forward(self, b):
        return self.logits


class SearchAgent:
    """Plays like the model, except main-phase decisions, which it decides by lookahead.
    Call `act(game)` with the live Game (it reads `search_input`, and the true frame in mode "true")."""

    def __init__(self, model: PolicyNet, mode: str = "uniform", k: int = 4, seed: int = 0,
                 belief_model: PolicyNet | None = None, deck: list[int] = DRAGAPULT_DECK):
        self.net, self.deck, self.k = _Net(model, deck), deck, k
        self.rng = random.Random(seed)
        self.guesser = Guesser(mode, self.rng)
        self.view = SeatView(model, tracker=True)  # history / tracker / counter for the real decisions
        self.belief_model = belief_model
        self.belief_view = SeatView(belief_model) if belief_model is not None else None
        self.search = Search()
        self.searched = self.decisions = self.failed = 0
        self.rollout_steps = 0

    def _root_belief(self, obs, frame):
        """The belief input at this decision (for the guesser in mode "belief" and for models that take one)."""
        seat = obs["current"]["yourIndex"]
        mode = self.net.m.cfg.belief
        belief = None
        if self.belief_view is not None:
            kind, enc = self.belief_view.pending(obs, [], self.deck, self.deck)
            if kind == "choose":
                with torch.no_grad():
                    _, _, h = self.belief_model(to_torch(Flat.stack([enc]).padded()))
                    belief = torch.sigmoid(self.belief_model.belief_logits(h))[0].numpy()
        if mode == "net":
            kind, enc = self.view.pending(obs, [], self.deck, self.deck)
            if kind == "choose":
                with torch.no_grad():
                    _, _, h = self.net.m(to_torch(Flat.stack([enc]).padded()))
                    self.net.vec = torch.sigmoid(self.net.m.belief_logits(h))[0].numpy()
        elif mode == "counter":
            self.net.vec = B.counter_prior(obs, seat, self.deck, known=self.view.tracker.vector())
        return belief

    def act(self, g: Game) -> list[int]:
        obs = g.obs
        self.view.observe(obs)
        if self.belief_view is not None:
            self.belief_view.observe(obs)
        s = obs["select"]
        self.decisions += 1
        frame = g.current_frame() if (self.guesser.mode == "true" or self.net.m.cfg.belief in ("oracle", "oracle_value")) else None
        belief = self._root_belief(obs, frame)
        if self.net.m.cfg.belief == "oracle" and frame is not None:
            self.net.vec = B.labels(frame, obs["current"]["yourIndex"]).astype(np.float32)
        if s["type"] != SEL_MAIN or len(s["option"]) < 2 or obs["current"]["turn"] == 0:
            return self.net.choose(obs)
        worlds = self.guesser.worlds(obs, self.k, self.deck, frame, self.view.tracker.vector(), belief)
        if worlds is None:
            return self.net.choose(obs)
        me, turn = obs["current"]["yourIndex"], obs["current"]["turn"]
        scores = np.zeros(len(s["option"]))
        try:
            for w in worlds:
                if self.net.m.cfg.belief == "oracle_value":
                    self.net.vec = self._world_facts(w, obs)
                sid0, _ = self.search.begin(g.search_input, **w)
                for c in range(len(s["option"])):
                    scores[c] += self._rollout(sid0, [c], me, turn)
                self.search.clear()
        except Exception:  # a guessed world the engine rejects: fall back to the policy
            self.search.clear()
            self.failed += 1
            return self.net.choose(obs)
        self.searched += 1
        return [int(scores.argmax())]

    def _world_facts(self, w, obs) -> np.ndarray:
        """The 50 belief facts of a guessed world (for a value head that reads the true facts)."""
        out = np.zeros(B.N_BELIEF, np.float32)
        pos = {cid: i for i, cid in enumerate(B.CARD_IDS)}
        for z, key in enumerate(("opp_hand", "opp_prize")):
            for cid in w[key]:
                if cid in pos:
                    out[z * B.N_TYPES + pos[cid]] = 1
        return out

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

    def close(self) -> None:
        self.search.close()
