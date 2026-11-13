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

`counter_prior` is the hand-coded card counter (arm 4's estimate): deck list
minus every opponent card in public view, with unseen copies spread uniformly
over hand, prizes and deck. Its loss on the same labels is the bar the learned
head has to clear.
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


def counter_prior(frame: dict, seat: int, deck: list[int] = DRAGAPULT_DECK) -> np.ndarray:
    """[N_BELIEF] float32: the card counter's probabilities for the same facts as `labels`.

    A card that is mid-play (a Trainer still resolving, cards being looked at) is in none of
    the counted zones, so the unseen total can exceed hand + prizes + deck by a card or two;
    the opponent's own transient cards rarely exist at our decisions, and the counter treats
    the extra as unseen."""
    opp = frame["current"]["players"][1 - seat]
    unseen = public_unseen(frame, seat, deck)
    total = opp["handCount"] + len(opp.get("prize") or []) + opp["deckCount"]
    total = max(total, sum(unseen.values()))
    out = np.zeros(N_BELIEF, np.float32)
    for k, n in enumerate((opp["handCount"], len(opp.get("prize") or []))):
        for cid, c in unseen.items():
            if cid in _POS:
                out[k * N_TYPES + _POS[cid]] = _p_any(total, c, n)
    return out


def bce(p: np.ndarray, y: np.ndarray, eps: float = 1e-4) -> float:
    """Mean binary cross-entropy of probabilities `p` against labels `y` (nats)."""
    p = np.clip(p.astype(np.float64), eps, 1 - eps)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())
