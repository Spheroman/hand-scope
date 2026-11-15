"""Observation encoding: the engine's JSON -> fixed-layout numpy arrays.

One decision is encoded as
  - a global vector (turn state, both players' public counters, the selection
    prompt, and card-count vectors over the deck's card vocabulary),
  - 18 board slots (active + 8 bench per side, the acting player's first),
  - one row per option the policy may pick, plus a STOP row when a multi-pick
    selection already has enough picks.

Public information only: the opponent's hand, prizes and deck never enter.

With a `History`, the decision also carries the seat's most recent public
events (`History.n`, 32 for new models): the engine's log entries as that seat
received them, one row each (event type, whose, card, second card, from- and
to-zone, attack, and age). The engine already hides what the seat may not see:
the opponent's draws and other face-down moves arrive without a card id.

Multi-pick selections (`maxCount > 1`) are decided one pick at a time; `picks`
holds the option indices already taken, which are removed from the choices and
flagged in the global vector.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass

import numpy as np

from hand_scope.decks import DRAGAPULT_DECK

# Card vocabulary: 0 = none/padding, 1 = unknown or hidden, 2.. = deck cards.
CARD_IDS: tuple[int, ...] = tuple(sorted(set(DRAGAPULT_DECK)))
_VOCAB = {cid: i + 2 for i, cid in enumerate(CARD_IDS)}
N_CARDS = len(CARD_IDS) + 2
UNKNOWN = 1

# Board slots per side: active + up to 8 bench.
SIDE_SLOTS = 9
N_SLOTS = 2 * SIDE_SLOTS

# Embedding table sizes for categorical features.
N_SELECT_TYPES = 16
N_CONTEXTS = 64
N_OPTION_TYPES = 32
STOP = N_OPTION_TYPES - 1  # pseudo option type: end a multi-pick selection
N_AREAS = 16
N_ATTACK_BUCKETS = 512

# Areas (cabt AreaType).
AREA_DECK, AREA_HAND, AREA_DISCARD, AREA_ACTIVE, AREA_BENCH, AREA_PRIZE, AREA_LOOKING = 1, 2, 3, 4, 5, 6, 12

N_ENERGY_TYPES = 12
STATUS = ("poisoned", "burned", "asleep", "paralyzed", "confused")

# Global numeric layout.
_N_SCALAR = 10 + 2 * (6 + len(STATUS)) + 6
N_COUNT_VECS = 6
GLOBAL_DIM = _N_SCALAR + N_COUNT_VECS * N_CARDS
# glob_cat: select type, context, effect card, context card, stadium card, stadium owner
GLOBAL_CAT = 6
BOARD_DIM = 5 + N_ENERGY_TYPES + 3
BOARD_CAT = 2  # card, first tool
OPTION_DIM = 8
# Option features that are only positions: the card's index in its zone (hand, deck, bench),
# the energy's index on its Pokémon, and the option's index in the engine's list. Cards in a
# zone have no meaningful order, so the pointer model ignores these.
OPTION_POSITION_COLS = (0, 1, 6)
# opt_cat: type, source card, target card, source slot, target slot, area, attack bucket
OPTION_CAT = 7


# Event rows (History). Log entry types run 0..22 in this engine.
N_EVENT_TYPES = 32
N_EVENTS = 32  # events per decision for new models
EVENT_DIM = 3  # value (HP change / 100), coin (+1 heads / -1 tails), puts damage counters
# ev_cat: type, side (1 own / 2 opponent), card, second card (target / benched), from area, to area,
# attack bucket, age (0 = most recent)
EVENT_CAT = 8


def card_index(cid: int | None) -> int:
    if cid is None:
        return 0
    return _VOCAB.get(cid, UNKNOWN)


@dataclass
class Encoded:
    """One decision. Option rows line up with `choices` (indices into
    `select.option`, or -1 for STOP)."""

    glob_num: np.ndarray   # [GLOBAL_DIM] float32
    glob_cat: np.ndarray   # [GLOBAL_CAT] int64
    board_num: np.ndarray  # [N_SLOTS, BOARD_DIM] float32
    board_cat: np.ndarray  # [N_SLOTS, BOARD_CAT] int64
    board_mask: np.ndarray # [N_SLOTS] bool, True where a Pokemon is present
    opt_num: np.ndarray    # [n, OPTION_DIM] float32
    opt_cat: np.ndarray    # [n, OPTION_CAT] int64
    choices: list[int]
    ev_num: np.ndarray | None = None   # [N, EVENT_DIM] float32, oldest first (with a History)
    ev_cat: np.ndarray | None = None   # [N, EVENT_CAT] int16
    ev_mask: np.ndarray | None = None  # [N] bool, valid rows first
    belief_input: np.ndarray | None = None  # [N_BELIEF] float32 fed to the policy net: card counter (arm 4) or oracle (arm 5)


class History:
    """One seat's view of the public event log, for `encode`.

    Call `observe` once for every new observation the seat receives (not again
    for later picks of the same selection): the engine hands each player the
    log entries since its previous observation. A new game (the round number
    changes or the turn counter goes back) clears the history, so one agent
    can play a best-of-three.

    `observe_rows` is the same from rows the engine encoded itself
    (`Game.events`, `native_events`)."""

    def __init__(self, n: int = N_EVENTS):
        self.n = n
        self._num = np.zeros((n, EVENT_DIM), np.float32)
        self._cat = np.zeros((n, EVENT_CAT - 1), np.int16)
        self.k = 0
        self._clock: tuple[int, int] | None = None

    def _tick(self, clock: tuple[int, int]) -> None:
        if self._clock is not None and (clock[0] != self._clock[0] or clock[1] < self._clock[1]):
            self.k = 0
        self._clock = clock

    def _push(self, num: np.ndarray, cat: np.ndarray) -> None:
        m, n = len(num), self.n
        if m == 0 or n == 0:
            return
        if m >= n:
            self._num[:] = num[m - n:]
            self._cat[:] = cat[m - n:]
            self.k = n
            return
        keep = min(self.k, n - m)
        if keep < self.k:
            self._num[:keep] = self._num[self.k - keep:self.k].copy()
            self._cat[:keep] = self._cat[self.k - keep:self.k].copy()
        self._num[keep:keep + m] = num
        self._cat[keep:keep + m] = cat
        self.k = keep + m

    def observe(self, obs: dict) -> None:
        cur = obs["current"]
        self._tick((cur.get("round", 1), cur["turn"]))
        me = cur["yourIndex"]
        rows = [_event_row(e, me) for e in obs.get("logs") or ()]
        if rows:
            self._push(np.array([r[0] for r in rows], np.float32), np.array([r[1] for r in rows], np.int16))

    def observe_rows(self, turn: int, num: np.ndarray, cat: np.ndarray, round: int = 1) -> None:
        """`observe` for an observation whose log rows are already encoded (`native_events`)."""
        self._tick((round, turn))
        self._push(num, cat)

    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        num = np.zeros((self.n, EVENT_DIM), np.float32)
        cat = np.zeros((self.n, EVENT_CAT), np.int16)
        k = self.k
        if k:
            num[:k] = self._num[:k]
            cat[:k, :-1] = self._cat[:k]
            cat[:k, -1] = np.arange(k - 1, -1, -1)
        return num, cat, np.arange(self.n) < k


def _event_row(e: dict, me: int) -> tuple[tuple, tuple]:
    pi = e.get("playerIndex")
    side = 0 if pi is None else (1 if pi == me else 2)
    card = e.get("cardId", e.get("cardIdActive"))
    card2 = e.get("cardIdTarget", e.get("cardIdBench"))
    head = e.get("head")
    num = (e.get("value", 0) / 100, 0.0 if head is None else (1.0 if head else -1.0), float(bool(e.get("putDamageCounter"))))
    cat = (min(e["type"], N_EVENT_TYPES - 1), side, card_index(card), card_index(card2),
           min(e.get("fromArea", 0), N_AREAS - 1), min(e.get("toArea", 0), N_AREAS - 1),
           e.get("attackId", 0) % N_ATTACK_BUCKETS)
    return num, cat


def _counts(cards, out: np.ndarray, sign: float = 1.0) -> None:
    for c in cards or ():
        if c is not None:
            out[card_index(c["id"])] += sign


def _in_play_cards(mon: dict) -> list[dict]:
    return [mon, *mon.get("preEvolution", []), *mon.get("energyCards", []), *mon.get("tools", [])]


def _slot(side: int, area: int, index: int) -> int:
    """Board slot (0..17) of a Pokemon; side 0 = acting player."""
    return side * SIDE_SLOTS + (0 if area == AREA_ACTIVE else 1 + min(index, SIDE_SLOTS - 2))


def _pokemon(player: dict, area: int, index: int) -> dict | None:
    zone = player.get("active" if area == AREA_ACTIVE else "bench") or []
    return zone[index] if index < len(zone) else None


def encode(obs: dict, picks: list[int] = (), deck: list[int] = DRAGAPULT_DECK,
           history: History | None = None) -> Encoded:
    cur, sel = obs["current"], obs["select"]
    me_i = cur["yourIndex"]
    players = cur["players"]
    me, opp = players[me_i], players[1 - me_i]
    side_of = {me_i: 0, 1 - me_i: 1}

    # ---- global -----------------------------------------------------------
    g = np.zeros(GLOBAL_DIM, np.float32)
    options = sel["option"]
    g[0] = cur["turn"] / 20
    g[1] = cur["turnActionCount"] / 20
    g[2] = cur["firstPlayer"] == me_i
    g[3] = cur["firstPlayer"] == -1
    g[4] = cur["supporterPlayed"]
    g[5] = cur["stadiumPlayed"]
    g[6] = cur["energyAttached"]
    g[7] = cur["retreated"]
    g[8] = cur.get("round", 1) / 3
    g[9] = len(cur.get("looking") or []) / 5
    k = 10
    for p in (me, opp):
        g[k + 0] = p["deckCount"] / 60
        g[k + 1] = p["handCount"] / 10
        g[k + 2] = len(p.get("prize") or []) / 6
        g[k + 3] = len(p.get("bench") or []) / 5
        g[k + 4] = p.get("benchMax", 5) / 8
        g[k + 5] = len(p.get("discard") or []) / 30
        for j, s in enumerate(STATUS):
            g[k + 6 + j] = p.get(s, False)
        k += 6 + len(STATUS)
    g[k + 0] = sel["minCount"] / 4
    g[k + 1] = sel["maxCount"] / 4
    g[k + 2] = sel.get("remainDamageCounter", 0) / 10
    g[k + 3] = sel.get("remainEnergyCost", 0) / 4
    g[k + 4] = len(picks) / 4
    g[k + 5] = len(options) / 40
    k += 6
    assert k == _N_SCALAR

    vecs = g[_N_SCALAR:].reshape(N_COUNT_VECS, N_CARDS)
    _counts(me.get("hand"), vecs[0])
    _counts(me.get("discard"), vecs[1])
    _counts(opp.get("discard"), vecs[2])
    # Own cards not visible anywhere: in the deck or prizes. Deck list minus
    # hand, discard and in play. (Only for our side: the opponent's version is
    # the arm-4 card counter, not part of the base observation.)
    unseen = vecs[3]
    for cid in deck:
        unseen[card_index(cid)] += 1
    _counts(me.get("hand"), unseen, -1)
    _counts(me.get("discard"), unseen, -1)
    for mon in (me.get("active") or []) + (me.get("bench") or []):
        if mon is not None:
            _counts(_in_play_cards(mon), unseen, -1)
    stadium = [c for c in (cur.get("stadium") or []) if c is not None]
    _counts([c for c in stadium if c.get("playerIndex") == me_i], unseen, -1)
    _counts(cur.get("looking"), vecs[4])
    _counts(sel.get("deck"), vecs[5])
    vecs /= 4

    effect, ctx_card = sel.get("effect"), sel.get("contextCard")
    st = stadium[0] if stadium else None
    glob_cat = np.array([
        min(sel["type"], N_SELECT_TYPES - 1),
        min(sel.get("context", 0), N_CONTEXTS - 1),
        card_index(effect["id"]) if effect else 0,
        card_index(ctx_card["id"]) if ctx_card else 0,
        card_index(st["id"]) if st else 0,
        0 if st is None else 1 + (st.get("playerIndex") != me_i),
    ], np.int64)

    # ---- board ------------------------------------------------------------
    board_num = np.zeros((N_SLOTS, BOARD_DIM), np.float32)
    board_cat = np.zeros((N_SLOTS, BOARD_CAT), np.int64)
    board_mask = np.zeros(N_SLOTS, bool)
    for side, p in enumerate((me, opp)):
        mons = [(AREA_ACTIVE, 0, m) for m in (p.get("active") or [])[:1]]
        mons += [(AREA_BENCH, i, m) for i, m in enumerate((p.get("bench") or [])[: SIDE_SLOTS - 1])]
        for area, i, mon in mons:
            s = _slot(side, area, i)
            board_mask[s] = True
            if mon is None:  # face-down during setup
                board_cat[s, 0] = UNKNOWN
                board_num[s, -1] = 1
                continue
            hp, max_hp = mon.get("hp", 0), mon.get("maxHp", 0)
            row = board_num[s]
            row[0] = hp / 300
            row[1] = max_hp / 300
            row[2] = (max_hp - hp) / 300
            row[3] = mon.get("appearThisTurn", False)
            row[4] = area == AREA_ACTIVE
            for e in mon.get("energies") or ():
                row[5 + min(e, N_ENERGY_TYPES - 1)] += 0.5
            row[5 + N_ENERGY_TYPES] = len(mon.get("preEvolution") or []) / 2
            row[6 + N_ENERGY_TYPES] = len(mon.get("tools") or [])
            board_cat[s, 0] = card_index(mon["id"])
            tools = mon.get("tools") or []
            board_cat[s, 1] = card_index(tools[0]["id"]) if tools else 0

    # ---- options ----------------------------------------------------------
    def card_at(area: int, index: int, pi: int) -> tuple[int, int]:
        """(card vocab index, 1 + board slot or 0) for a card reference."""
        p = players[pi]
        if area in (AREA_ACTIVE, AREA_BENCH):
            mon = _pokemon(p, area, index)
            return card_index(mon["id"]) if mon else UNKNOWN, 1 + _slot(side_of[pi], area, index)
        zone = {
            AREA_DECK: sel.get("deck"),
            AREA_HAND: p.get("hand"),
            AREA_DISCARD: p.get("discard"),
            AREA_PRIZE: p.get("prize"),
            AREA_LOOKING: cur.get("looking"),
        }.get(area)
        if zone is None or index >= len(zone) or zone[index] is None:
            return UNKNOWN, 0
        return card_index(zone[index]["id"]), 0

    picked = set(picks)
    choices = [i for i in range(len(options)) if i not in picked]
    if len(picks) >= sel["minCount"]:
        choices.append(-1)
    opt_num = np.zeros((len(choices), OPTION_DIM), np.float32)
    opt_cat = np.zeros((len(choices), OPTION_CAT), np.int64)
    for row, ci in enumerate(choices):
        if ci < 0:
            opt_cat[row, 0] = STOP
            continue
        o = options[ci]
        t = o["type"]
        pi = o.get("playerIndex", me_i)
        area = o.get("area", 0)
        src = tgt = src_slot = tgt_slot = 0
        if t == 7:  # play from hand
            src, _ = card_at(AREA_HAND, o.get("index", 0), me_i)
            area = AREA_HAND
        elif "inPlayArea" in o:  # attach / evolve: hand card onto a Pokemon
            src, _ = card_at(area, o.get("index", 0), me_i)
            tgt, tgt_slot = card_at(o["inPlayArea"], o.get("inPlayIndex", 0), me_i)
        elif t == 6:  # an energy on a Pokemon
            src, src_slot = card_at(area, o.get("index", 0), pi)
            mon = _pokemon(players[pi], area, o.get("index", 0))
            energies = (mon or {}).get("energies") or []
            ei = o.get("energyIndex", 0)
            tgt = card_index(energies[ei]) if ei < len(energies) else UNKNOWN
        elif "area" in o:
            src, src_slot = card_at(area, o.get("index", 0), pi)
        elif "cardId" in o:
            src = card_index(o["cardId"])
        elif t in (12, 13):  # retreat / attack: the active Pokemon
            src, src_slot = card_at(AREA_ACTIVE, 0, me_i)
        opt_cat[row] = (
            min(t, N_OPTION_TYPES - 2), src, tgt, src_slot, tgt_slot,
            min(area, N_AREAS - 1), o.get("attackId", 0) % N_ATTACK_BUCKETS,
        )
        r = opt_num[row]
        r[0] = o.get("index", 0) / 60
        r[1] = o.get("energyIndex", 0) / 4
        r[2] = o.get("count", 0) / 4
        r[3] = o.get("number", 0) / 10
        r[4] = "playerIndex" in o and pi == me_i
        r[5] = "playerIndex" in o and pi != me_i
        r[6] = ci / 40
        r[7] = 1.0

    ev = history.arrays() if history is not None else (None, None, None)
    return Encoded(g, glob_cat, board_num, board_cat, board_mask, opt_num, opt_cat, choices, *ev)


# ---------------------------------------------------------------------------
# Native encoding (scripts/engine_native.h)
# ---------------------------------------------------------------------------

# Raw fields of one log entry from the engine (`native_events`); -1 = key absent for
# playerIndex / card / card2 / head.
EV_TYPE, EV_PLAYER, EV_CARD, EV_CARD2, EV_FROM, EV_TO, EV_ATTACK, EV_VALUE, EV_HEAD, EV_PDC = range(10)
EVENT_RAW = 10


class _EncodeOut(ctypes.Structure):
    _fields_ = [("glob_num", ctypes.c_void_p), ("glob_cat", ctypes.c_void_p), ("board_num", ctypes.c_void_p),
                ("board_cat", ctypes.c_void_p), ("board_mask", ctypes.c_void_p), ("opt_num", ctypes.c_void_p),
                ("opt_cat", ctypes.c_void_p), ("choices", ctypes.c_void_p), ("cap", ctypes.c_int)]


class NativeEncoder:
    """`encode` done by the engine (`HsEncode`), for one engine and one own deck list.
    Output is bit-identical to `encode` on the same observation (tests/test_native.py)."""

    def __init__(self, engine, deck: list[int] = DRAGAPULT_DECK, cap: int = 128):
        layout = (ctypes.c_int * 16)()
        n = engine.HsLayout(layout, 16)
        want = [SIDE_SLOTS, N_SLOTS, BOARD_DIM, BOARD_CAT, OPTION_DIM, OPTION_CAT, GLOBAL_CAT, _N_SCALAR,
                N_COUNT_VECS, EVENT_DIM, EVENT_CAT - 1, EVENT_RAW, 19]
        if list(layout[:n]) != want:
            raise RuntimeError(f"engine feature layout {list(layout[:n])} != features.py {want}")
        self.engine = engine
        vocab = (ctypes.c_int * len(CARD_IDS))(*CARD_IDS)
        d = (ctypes.c_int * max(len(deck), 1))(*deck)
        self._h = ctypes.c_void_p(engine.HsEncoderNew(vocab, len(CARD_IDS), d, len(deck)))
        self._gn = np.zeros(GLOBAL_DIM, np.float32)
        self._gc = np.zeros(GLOBAL_CAT, np.int64)
        self._bn = np.zeros((N_SLOTS, BOARD_DIM), np.float32)
        self._bc = np.zeros((N_SLOTS, BOARD_CAT), np.int64)
        self._bm = np.zeros(N_SLOTS, bool)
        self._out = _EncodeOut(self._gn.ctypes.data, self._gc.ctypes.data, self._bn.ctypes.data, self._bc.ctypes.data,
                               self._bm.ctypes.data)
        self._grow(cap)
        self._out_ref = ctypes.byref(self._out)
        self._ev_cap = 0
        self._grow_events(256)

    def _grow(self, cap: int) -> None:
        self._on = np.zeros((cap, OPTION_DIM), np.float32)
        self._oc = np.zeros((cap, OPTION_CAT), np.int64)
        self._ch = np.zeros(cap, np.int32)
        self._out.opt_num, self._out.opt_cat, self._out.choices = self._on.ctypes.data, self._oc.ctypes.data, self._ch.ctypes.data
        self._out.cap = cap

    def _grow_events(self, cap: int) -> None:
        self._ev_cap = cap
        self._raw = np.zeros((cap, EVENT_RAW), np.int32)
        self._evn = np.zeros((cap, EVENT_DIM), np.float32)
        self._evc = np.zeros((cap, EVENT_CAT - 1), np.int16)

    def encode(self, ptr, sid: int, picks=(), history: History | None = None) -> Encoded:
        k = len(picks)
        arr = (ctypes.c_int * max(k, 1))(*picks)
        n = self.engine.HsEncode(self._h, ptr, sid, arr, k, self._out_ref)
        if n < 0:
            if n <= -1000000:
                raise RuntimeError(f"HsEncode: no state {sid}")
            self._grow(-n * 2)
            n = self.engine.HsEncode(self._h, ptr, sid, arr, k, self._out_ref)
        ev = history.arrays() if history is not None else (None, None, None)
        return Encoded(self._gn.copy(), self._gc.copy(), self._bn.copy(), self._bc.copy(), self._bm.copy(),
                       self._on[:n].copy(), self._oc[:n].copy(), self._ch[:n].tolist(), *ev)

    def events(self, ptr, sid: int, start: int, end: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Log entries [start, end) of a state as the player to act received them:
        (raw [k, EVENT_RAW] int32, num [k, EVENT_DIM] float32, cat [k, EVENT_CAT - 1] int16),
        num / cat being `History` rows without the age column."""
        while True:
            k = self.engine.HsEvents(self._h, ptr, sid, start, end, self._raw.ctypes.data, self._evn.ctypes.data,
                                     self._evc.ctypes.data, self._ev_cap)
            if k < 0:
                raise RuntimeError(f"HsEvents: no state {sid}")
            if k < self._ev_cap:
                return self._raw[:k].copy(), self._evn[:k].copy(), self._evc[:k].copy()
            self._grow_events(self._ev_cap * 4)

    def __del__(self) -> None:
        h = getattr(self, "_h", None)
        if h is not None and h.value:
            self.engine.HsEncoderFree(h)
            self._h = None


_encoders: dict[tuple[int, tuple[int, ...]], NativeEncoder] = {}


def native_encoder(engine, deck: list[int] | None = None) -> NativeEncoder:
    """The (cached) NativeEncoder of an engine library for an own deck list."""
    key = (id(engine), tuple(DRAGAPULT_DECK if deck is None else deck))
    enc = _encoders.get(key)
    if enc is None:
        enc = _encoders[key] = NativeEncoder(engine, list(key[1]))
    return enc


# ---------------------------------------------------------------------------
# Batching
# ---------------------------------------------------------------------------

@dataclass
class Flat:
    """Many decisions with ragged option rows stored back to back."""

    glob_num: np.ndarray
    glob_cat: np.ndarray
    board_num: np.ndarray
    board_cat: np.ndarray
    board_mask: np.ndarray
    opt_len: np.ndarray    # [T] options per decision
    opt_off: np.ndarray    # [T] first row in the flat option arrays
    opt_num: np.ndarray    # [sum(opt_len), OPTION_DIM]
    opt_cat: np.ndarray    # [sum(opt_len), OPTION_CAT]
    ev_num: np.ndarray | None = None   # [T, N, EVENT_DIM] (decisions encoded with a History)
    ev_cat: np.ndarray | None = None   # [T, N, EVENT_CAT] int16
    ev_mask: np.ndarray | None = None  # [T, N]
    belief_input: np.ndarray | None = None  # [T, N_BELIEF]

    def __len__(self) -> int:
        return len(self.opt_len)

    @staticmethod
    def stack(encs: list[Encoded]) -> Flat:
        lens = np.array([len(e.choices) for e in encs], np.int64)
        return Flat(
            np.stack([e.glob_num for e in encs]),
            np.stack([e.glob_cat for e in encs]),
            np.stack([e.board_num for e in encs]),
            np.stack([e.board_cat for e in encs]),
            np.stack([e.board_mask for e in encs]),
            lens,
            np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64),
            np.concatenate([e.opt_num for e in encs]),
            np.concatenate([e.opt_cat for e in encs]),
            *_stack_events([(e.ev_num, e.ev_cat, e.ev_mask) for e in encs], np.stack),
            None if any(e.belief_input is None for e in encs) else np.stack([e.belief_input for e in encs]),
        )

    @staticmethod
    def concat(parts: list[Flat]) -> Flat:
        parts = [p for p in parts if len(p)]
        lens = np.concatenate([p.opt_len for p in parts])
        return Flat(
            *(np.concatenate([getattr(p, f) for p in parts]) for f in ("glob_num", "glob_cat", "board_num", "board_cat", "board_mask")),
            lens,
            np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64),
            np.concatenate([p.opt_num for p in parts]),
            np.concatenate([p.opt_cat for p in parts]),
            *_stack_events([(p.ev_num, p.ev_cat, p.ev_mask) for p in parts], np.concatenate),
            None if any(p.belief_input is None for p in parts) else np.concatenate([p.belief_input for p in parts]),
        )

    def padded(self, idx: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Select decisions `idx` as padded arrays: options padded to the most
        among them, board slots to the fullest board (with `board_slot` ids), and
        for each option the board position of its source / target Pokemon."""
        if idx is None:
            idx = np.arange(len(self))
        lens, starts = self.opt_len[idx], self.opt_off[idx]
        width = -(-int(lens.max()) // 8) * 8  # fewer distinct shapes for the GPU allocator
        mask = np.arange(width)[None, :] < lens[:, None]
        rows = (starts[:, None] + np.arange(width)[None, :])[mask]
        opt_num = np.zeros((len(idx), width, OPTION_DIM), np.float32)
        opt_cat = np.zeros((len(idx), width, OPTION_CAT), np.int64)
        opt_num[mask] = self.opt_num[rows]
        opt_cat[mask] = self.opt_cat[rows]
        # Occupied board slots first, trimmed to the fullest board in the batch.
        board_mask = self.board_mask[idx]
        slots = np.argsort(~board_mask, axis=1, kind="stable")[:, : max(int(board_mask.sum(1).max()), 1)]
        kept_mask = np.take_along_axis(board_mask, slots, 1)
        # Where each option's source / target Pokemon sits among the trimmed board tokens
        # (-1: the option doesn't refer to a Pokemon in play).
        pos_of = np.full((len(idx), N_SLOTS + 1), -1, np.int64)  # column 0: "no slot"
        rows_b, cols_b = np.nonzero(kept_mask)
        pos_of[rows_b, slots[rows_b, cols_b] + 1] = cols_b
        opt_src_pos = np.take_along_axis(pos_of, opt_cat[..., 3], 1)
        opt_tgt_pos = np.take_along_axis(pos_of, opt_cat[..., 4], 1)
        events = {}
        if self.ev_mask is not None:
            # Valid events come first; trim to the longest history in the batch.
            width = max(int(self.ev_mask[idx].sum(1).max()), 1)
            events = {"ev_num": self.ev_num[idx, :width], "ev_cat": self.ev_cat[idx, :width].astype(np.int64),
                      "ev_mask": self.ev_mask[idx, :width]}
        if self.belief_input is not None:
            events["belief_input"] = self.belief_input[idx]
        return {
            **events,
            "glob_num": self.glob_num[idx],
            "glob_cat": self.glob_cat[idx],
            "board_num": np.take_along_axis(self.board_num[idx], slots[..., None], 1),
            "board_cat": np.take_along_axis(self.board_cat[idx], slots[..., None], 1),
            "board_slot": slots,
            "board_mask": kept_mask,
            "opt_num": opt_num,
            "opt_cat": opt_cat,
            "opt_mask": mask,
            "opt_src_pos": opt_src_pos,
            "opt_tgt_pos": opt_tgt_pos,
        }


def _stack_events(rows: list[tuple], join) -> tuple:
    """Join per-decision (or per-part) event arrays; None unless every one has them."""
    if not rows or any(r[2] is None for r in rows):
        return None, None, None
    return tuple(join([r[k] for r in rows]) for k in range(3))
