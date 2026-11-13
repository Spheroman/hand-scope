"""Belief targets: what the opponent is hiding, per decision.

The belief head (arms 2 and 3) predicts, for every card type in the deck, whether
at least one copy is in the opponent's hand and whether at least one is among
its prize cards: `N_BELIEF` = 2 x 25 binary facts, laid out as
[hand: CARD_IDS..., prizes: CARD_IDS...]. Given those, the opponent's deck is
fixed by elimination, so it is not predicted.

Labels come from the engine's full-information replay frames (`Game.replay()`),
which line up one to one with decisions: frame k is the state in which the k-th
`Game.select` was made. The labels are training targets only; the policy's
observation stays public information.

`counter_prior` is the hand-coded card counter: deck list minus every
opponent card in public view, with unseen copies spread uniformly over hand,
prizes and deck. It has no memory. `HandTracker` adds the memory from the
public event log: cards the opponent revealed on their way into its hand
(searches, discard retrievals) and has not visibly played or discarded since.
With it, `counter_prior(..., known=...)` puts those cards in the hand for
certain and spreads the rest uniformly (arm 4's estimate). The losses of both
on the same labels are the bars the learned head has to clear.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from hand_scope.decks import DRAGAPULT_DECK
from hand_scope.rl.features import CARD_IDS

N_TYPES = len(CARD_IDS)
N_BELIEF = 2 * N_TYPES
_POS = {cid: i for i, cid in enumerate(CARD_IDS)}
ZONES = ("hand", "prizes")


def _ids(cards) -> list[int]:
    return [c["id"] for c in cards or () if c]


def labels(frame: dict, seat: int) -> np.ndarray:
    """[N_BELIEF] uint8: the opponent's hidden hand and prizes in `frame`, as seen by `seat`."""
    opp = frame["current"]["players"][1 - seat]
    out = np.zeros(N_BELIEF, np.uint8)
    for k, zone in enumerate(("hand", "prize")):
        for cid in _ids(opp.get(zone)):
            if cid in _POS:
                out[k * N_TYPES + _POS[cid]] = 1
    return out


def public_unseen(frame: dict, seat: int, deck: list[int] = DRAGAPULT_DECK) -> Counter:
    """Copies of each card the opponent of `seat` holds out of sight (hand, prizes or deck), by
    public bookkeeping: its deck list minus its discard pile, its cards in play (Pokémon,
    pre-evolutions, attached Energy and Tools) and its Stadium."""
    cur = frame["current"]
    oi = 1 - seat
    opp = cur["players"][oi]
    public = _ids(opp.get("discard"))
    for mon in (opp.get("active") or []) + (opp.get("bench") or []):
        if mon:
            public += [mon["id"], *_ids(mon.get("preEvolution")), *_ids(mon.get("energyCards")), *_ids(mon.get("tools"))]
    public += [c["id"] for c in cur.get("stadium") or () if c and c.get("playerIndex") == oi]
    return Counter(deck) - Counter(public)


def _p_any(unseen: int, copies: int, drawn: int) -> float:
    """P(at least one of `copies` among `drawn` cards dealt uniformly from `unseen`)."""
    copies, drawn = min(copies, unseen), min(drawn, unseen)
    if copies <= 0 or drawn <= 0:
        return 0.0
    p_none = 1.0
    for i in range(drawn):
        p_none *= max(unseen - copies - i, 0) / (unseen - i)
        if p_none == 0.0:
            break
    return 1.0 - p_none


AREA_HAND = 2


class HandTracker:
    """Cards known to be in the opponent's hand, from one seat's public event log.

    Fed like `features.History`: once per observation the seat receives. A card
    enters the known set when it is moved into the opponent's hand face up
    (a search, a discard retrieval), and leaves it when that card is seen
    leaving the hand (played, attached, evolved onto a Pokémon, discarded or
    shuffled away face up). A face-down move out of the hand (a hand shuffled
    into the deck, a face-down setup placement) could have taken any card, so
    it clears the set. The set never claims a card the hand does not hold
    (checked against the replay in tests)."""

    def __init__(self) -> None:
        self.known: Counter = Counter()
        self._clock: tuple[int, int] | None = None

    def observe(self, obs: dict) -> None:
        cur = obs["current"]
        clock = (cur.get("round", 1), cur["turn"])
        if self._clock is not None and (clock[0] != self._clock[0] or clock[1] < self._clock[1]):
            self.known.clear()
        self._clock = clock
        me = cur["yourIndex"]
        for e in obs.get("logs") or ():
            if e.get("playerIndex") == me:
                continue
            t, c = e["type"], e.get("cardId")
            if t == 6 and c is not None and e.get("toArea") == AREA_HAND and e.get("fromArea") != AREA_HAND:
                self.known[c] += 1
            elif c is not None and (t in (10, 11, 12) or (t == 6 and e.get("fromArea") == AREA_HAND)):
                if self.known[c] > 0:
                    self.known[c] -= 1
            elif t == 7 and e.get("fromArea") == AREA_HAND:
                self.known.clear()
        self.known += Counter()  # drop zero entries

    def vector(self) -> np.ndarray:
        """[N_TYPES] uint8 copies known to be in the opponent's hand."""
        out = np.zeros(N_TYPES, np.uint8)
        for cid, n in self.known.items():
            if cid in _POS:
                out[_POS[cid]] = n
        return out


def counter_prior(frame: dict, seat: int, deck: list[int] = DRAGAPULT_DECK,
                  known: np.ndarray | None = None) -> np.ndarray:
    """[N_BELIEF] float32: the card counter's probabilities for the same facts as `labels`.
    With `known` (a `HandTracker.vector()`), those copies are in the hand for certain and
    the remaining hand slots, prizes and deck share the other unseen copies uniformly.

    A card that is mid-play (a Trainer still resolving, cards being looked at) is in none of
    the counted zones, so the unseen total can exceed hand + prizes + deck by a card or two;
    the opponent's own transient cards rarely exist at our decisions, and the counter treats
    the extra as unseen."""
    opp = frame["current"]["players"][1 - seat]
    unseen = public_unseen(frame, seat, deck)
    total = opp["handCount"] + len(opp.get("prize") or []) + opp["deckCount"]
    total = max(total, sum(unseen.values()))
    hand = opp["handCount"]
    out = np.zeros(N_BELIEF, np.float32)
    if known is not None:
        for cid in list(unseen):
            k = min(int(known[_POS[cid]]), unseen[cid]) if cid in _POS else 0
            if k:
                out[_POS[cid]] = 1.0
                unseen[cid] -= k
                total -= k
                hand -= k
        hand = max(hand, 0)
    for z, n in enumerate((hand, len(opp.get("prize") or []))):
        for cid, c in unseen.items():
            if cid in _POS and not (z == 0 and out[_POS[cid]] == 1.0):
                out[z * N_TYPES + _POS[cid]] = _p_any(total, c, n)
    return out


def bce(p: np.ndarray, y: np.ndarray, eps: float = 1e-4) -> float:
    """Mean binary cross-entropy of probabilities `p` against labels `y` (nats)."""
    p = np.clip(p.astype(np.float64), eps, 1 - eps)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())
