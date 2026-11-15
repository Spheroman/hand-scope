"""How much of the opponent's hidden cards a memory-based card counter cannot name.

Seeded heuristic-vs-heuristic mirror games (game k: engine seed k, agent seeds k and k + 1):
the Mega Absol Box mirror with `heuristic_absol` and, for comparison, the Dragapult mirror
with `heuristic_v5`. At every decision (every `Game.select`), for the acting player:

  hand hidden    share of the opponent's hand cards the counter cannot name
  prize hidden   the same for the opponent's Prize cards

"Named" is what `mirror_candidates.py`'s `known` column counts: `belief.HandTracker`, the
memory of the public event log. A card is known while it sits in the opponent's hand after
going there face up (a search with a reveal, a discard retrieval, the cards put back after a
hand reveal such as Claw of Darkness) and has not been seen leaving since; a face-down move
out of the hand (a hand shuffled away) forgets everything. The tracker works on card ids, as
a player does: two copies of a card are not told apart. It is deck-general as it stands (its
`known` is a Counter of card ids; only `HandTracker.vector` is laid out for the Dragapult
list), so it is used unchanged. `+elim` adds what the deck list forces: with `u` copies of a
card out of public view (`belief.public_unseen` for the deck in play) and only `s` hidden
slots outside a zone, at least `u - s` copies are in that zone. That is the only way a Prize
card is ever named.

The truth is the engine's full-information replay (`Game.replay()`: frame k is the state of
the k-th decision). Every claim of the counter is checked against it (`unsound` must be 0).

Tables:
  * hidden share overall and by phase: early = turns 1-4; after that, late = either player
    has 3 or fewer Prizes left, mid = the rest. `decision` rows average over every decision,
    `turn start` rows over the acting player's first decision of each of its own turns.
  * reveals per game, by how the cards became known.
  * staleness: of the cards that became known in turn T, the share still in that hand at the
    first decision of turn T + N (turns of both players count; a hand reveal happens in the
    counter's own turn, so N = 2 is its next turn; a search happens in the opponent's turn,
    so N = 1 is the counter's next turn).

    CABT_LIB=build/libcg.dylib uv run python scripts/analysis/hidden_share.py [GAMES] [WORKERS]
"""
from __future__ import annotations

import collections
import sys
from concurrent.futures import ProcessPoolExecutor

MATCHUPS = {"absol": "heuristic_absol", "dragapult": "heuristic_v5"}
PHASES = ("all", "early", "mid", "late")
MAX_N = 6
AREA_DECK, AREA_HAND, AREA_DISCARD, AREA_LOOKING = 1, 2, 3, 12
LOG_TURN_START, LOG_MOVE = 2, 6


def phase(turn: int, prizes: tuple[int, int]) -> str:
    if turn <= 4:
        return "early"
    return "late" if min(prizes) <= 3 else "mid"


def _ids(cards) -> list[int]:
    return [c["id"] for c in cards or () if c]


def play(args):
    name, seeds = args
    from hand_scope.baselines import resolve
    from hand_scope.engine import Game
    from hand_scope.rl.belief import HandTracker, public_unseen

    factory, deck = resolve(MATCHUPS[name])
    acc = collections.Counter()
    for sd in seeds:
        agents = (factory(deck, seed=sd), factory(deck, seed=sd + 1))
        trackers = (HandTracker(), HandTracker())
        revealing = [False, False]     # seat -> it is looking at the opponent's revealed hand
        log_turn = [0, 0]              # seat -> the turn its log has reached (TurnStart entries read)
        last_own_turn = [None, None]   # seat -> the turn of its last "turn start" decision
        decisions = []                 # (seat, turn, known Counter, is the seat's turn start)
        events = []                    # (hand owner, serial, turn, kind)
        with Game(deck, deck, seed=sd) as g:
            steps = 0
            while not g.done and steps < 20000:
                obs = g.obs
                cur = obs["current"]
                me, turn = cur["yourIndex"], cur["turn"]
                trackers[me].observe(obs)
                for e in obs.get("logs") or ():
                    t, p = e["type"], e.get("playerIndex")
                    if t == LOG_TURN_START:  # each seat reads its own copy of the log, in order
                        revealing[me] = False
                        log_turn[me] += 1
                    if p == me or t != LOG_MOVE or e.get("cardId") is None:
                        continue
                    src, dst = e.get("fromArea"), e.get("toArea")
                    if src == AREA_HAND and dst == AREA_LOOKING:  # the opponent's hand shown to us
                        if not revealing[me]:
                            acc["reveal:hand reveals"] += 1
                        revealing[me] = True
                        acc["reveal:hand reveal cards seen"] += 1
                    elif dst == AREA_HAND and src != AREA_HAND:  # what HandTracker starts to know
                        if src == AREA_LOOKING and revealing[me]:
                            kind = "hand reveal"
                        else:
                            kind = {AREA_DECK: "search", AREA_LOOKING: "search", AREA_DISCARD: "retrieval"}.get(src, "other")
                        acc[f"reveal:{kind} cards known"] += 1
                        # the turn it happened in: the entry can reach us a turn or two later
                        events.append((p, e.get("serial"), log_turn[me], kind))
                # main-phase selections belong to the turn's player: the first one opens its turn
                start = obs["select"]["type"] == 0 and last_own_turn[me] != turn
                if start:
                    last_own_turn[me] = turn
                    acc["turn_mismatch"] += log_turn[me] != turn
                decisions.append((me, turn, +trackers[me].known, start))
                g.select(agents[me](obs))
                steps += 1
            frames = g.replay()
            acc["games"] += 1
            acc["turns"] += g.obs["current"]["turn"]
            if not g.done:
                acc["timeouts"] += 1
        # Frame k is the state of decision k; the last frame is the finished game.
        assert len(frames) in (len(decisions), len(decisions) + 1), (len(frames), len(decisions))
        first = {}   # turn -> (serials in hand of seat 0, of seat 1) at its first decision
        for (me, turn, known, start), frame in zip(decisions, frames):
            cur = frame["current"]
            players = cur["players"]
            assert cur["yourIndex"] == me and cur["turn"] == turn
            if turn not in first:
                first[turn] = tuple({c["serial"] for c in pl.get("hand") or () if c} for pl in players)
            opp = players[1 - me]
            hand, prize = collections.Counter(_ids(opp.get("hand"))), collections.Counter(_ids(opp.get("prize")))
            H, P, D = sum(hand.values()), sum(prize.values()), opp["deckCount"]
            if any(known[c] > hand[c] for c in known):
                acc["unsound"] += 1
            K = sum(min(n, hand[c]) for c, n in known.items())
            # What the deck list forces, when every unseen card is in one of the three zones.
            unseen = public_unseen(frame, me, deck)
            Ke, Kp = K, 0
            if sum(unseen.values()) == H + P + D:
                Ke = Kp = 0
                for c, u in unseen.items():
                    k = min(known[c], u)
                    in_hand = max(k, u - P - D)
                    in_prize = max(0, u - k - ((H - K) + D))
                    if in_hand > hand[c] or in_prize > prize[c]:
                        acc["unsound"] += 1
                    Ke += min(in_hand, hand[c])
                    Kp += min(in_prize, prize[c])
            prizes = (len(players[0].get("prize") or ()), len(players[1].get("prize") or ()))
            for ph in ("all", phase(turn, prizes)):
                for scope in ("decision",) + (("turn start",) if start else ()):
                    key = f"{scope}:{ph}:"
                    acc[key + "n"] += 1
                    if H:
                        acc[key + "hand_n"] += 1
                        acc[key + "hand_cards"] += H
                        acc[key + "hand_known"] += K
                        acc[key + "hand_hidden"] += 1 - K / H
                        acc[key + "hand_hidden_elim"] += 1 - Ke / H
                        acc[key + "any_known"] += K > 0
                        acc[key + "all_known"] += K == H
                    if P:
                        acc[key + "prize_n"] += 1
                        acc[key + "prize_cards"] += P
                        acc[key + "prize_known"] += Kp
                        acc[key + "prize_hidden"] += 1 - Kp / P
        for owner, serial, turn, kind in events:
            for n in range(1, MAX_N + 1):
                if turn + n in first:
                    acc[f"stale:{kind}:{n}:n"] += 1
                    acc[f"stale:{kind}:{n}:in"] += serial in first[turn + n][owner]
    return name, acc


def report(name: str, a: collections.Counter) -> None:
    g = a["games"]
    print(f"\n=== {name} mirror, {MATCHUPS[name]} vs itself: {g} games, {a['turns'] / g:.1f} turns and "
          f"{a['decision:all:n'] / g:.0f} decisions a game ({a['timeouts']} timeouts, unsound claims: {a['unsound']})")
    assert a["turn_mismatch"] == 0, a["turn_mismatch"]
    head = (f"{'scope':10} {'phase':6} {'n':>8} {'opp hand':>8} {'hand hidden':>11} {'pooled':>7} {'+elim':>7} "
            f"{'any known':>9} {'all known':>9} {'prizes':>6} {'prize hidden':>12}")
    print(head)
    for scope in ("decision", "turn start"):
        for ph in PHASES:
            k = f"{scope}:{ph}:"
            n, hn, pn = a[k + "n"], max(a[k + "hand_n"], 1), max(a[k + "prize_n"], 1)
            print(f"{scope:10} {ph:6} {n:8d} {a[k + 'hand_cards'] / hn:8.2f} {a[k + 'hand_hidden'] / hn:11.3f} "
                  f"{1 - a[k + 'hand_known'] / max(a[k + 'hand_cards'], 1):7.3f} {a[k + 'hand_hidden_elim'] / hn:7.3f} "
                  f"{a[k + 'any_known'] / hn:9.3f} {a[k + 'all_known'] / hn:9.3f} {a[k + 'prize_cards'] / pn:6.2f} "
                  f"{a[k + 'prize_hidden'] / pn:12.4f}")
    print("reveals a game (both players): " + ", ".join(
        f"{k.split(':')[1]} {v / g:.2f}" for k, v in sorted(a.items()) if k.startswith("reveal:")))
    kinds = sorted({k.split(":")[1] for k in a if k.startswith("stale:")})
    if kinds:
        print(f"{'still in hand after N turns':28} " + " ".join(f"{'N=' + str(n):>7}" for n in range(1, MAX_N + 1)) + "   (cards at N=1)")
        for kind in kinds:
            cells = [f"{a[f'stale:{kind}:{n}:in'] / a[f'stale:{kind}:{n}:n']:7.3f}" if a[f"stale:{kind}:{n}:n"] else f"{'-':>7}"
                     for n in range(1, MAX_N + 1)]
            print(f"{kind:28} " + " ".join(cells) + f"   ({a[f'stale:{kind}:1:n']})")


def main():
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    workers = min(int(sys.argv[2]) if len(sys.argv) > 2 else 6, 6)
    chunk = max(1, games // (workers * 4))
    jobs = [(name, list(range(k, min(games, k + chunk)))) for name in MATCHUPS for k in range(0, games, chunk)]
    total = collections.defaultdict(collections.Counter)
    with ProcessPoolExecutor(workers) as ex:
        for name, acc in ex.map(play, jobs):
            total[name] += acc
    for name in MATCHUPS:
        report(name, total[name])


if __name__ == "__main__":
    main()
