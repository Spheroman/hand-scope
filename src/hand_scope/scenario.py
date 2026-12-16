from __future__ import annotations

import base64
import json

from copy import deepcopy
from contextlib import contextmanager
from pathlib import Path

from hand_scope.engine import Game, Search
from hand_scope.rl.play import SeatView

# ==================================================
# 1. State utilities
# ==================================================


def card_ids(cards):
    return [c["id"] for c in cards or () if c]


def extract_world(frame, seat):
    players = frame["current"]["players"]

    me = players[seat]
    opp = players[1 - seat]

    return {
        "my_deck": card_ids(me["deck"]),
        "my_prize": card_ids(me["prize"]),
        "opp_deck": card_ids(opp["deck"]),
        "opp_prize": card_ids(opp["prize"]),
        "opp_hand": card_ids(opp["hand"]),
        "opp_active": [],
    }


def strip_serial(x):
    if isinstance(x, dict):
        return {k: strip_serial(v) for k, v in x.items() if k != "serial"}

    if isinstance(x, list):
        return [strip_serial(v) for v in x]

    return x


def public_state(obs):
    cur = obs["current"]
    seat = cur["yourIndex"]

    players = [
        {k: p.get(k) for k in ("handCount", "deckCount", "active", "bench", "discard")}
        for p in cur["players"]
    ]

    players[seat]["hand"] = cur["players"][seat].get("hand")

    return strip_serial(
        {
            "turn": cur["turn"],
            "yourIndex": seat,
            "result": cur["result"],
            "players": players,
            "select": obs["select"],
        }
    )


# ==================================================
# 2. Data storage
# ==================================================


def save_data(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f)


def load_data(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ==================================================
# 3. Game recording
# ==================================================


def record_game(agents, decks, max_decisions=10000):
    record = {"decks": [list(d) for d in decks], "decisions": []}

    with Game(*decks, native=False, record=True) as g:

        while not g.done:

            if len(record["decisions"]) >= max_decisions:
                raise RuntimeError("Decision limit exceeded")

            seat = g.to_move
            obs = deepcopy(g.obs)
            frame = g.current_frame()

            search_input = base64.b64encode(g.search_input).decode("ascii")

            action = [int(a) for a in agents[seat](g.obs)]

            record["decisions"].append(
                {
                    "turn": obs["current"]["turn"],
                    "seat": seat,
                    "observation": obs,
                    "frame": frame,
                    "search_input": search_input,
                    "action": action,
                }
            )

            g.select(action)

        record["result"] = g.result

    return record


# ==================================================
# 4. Scenario extraction
# ==================================================


def available_turns(record):
    return sorted(
        {
            d["turn"]
            for d in record["decisions"]
            if d["turn"] > 0 and d["observation"]["select"]["type"] == 0
        }
    )


def extract_scenario(record, turn):
    decisions = record["decisions"]

    if turn <= 0:
        raise ValueError("Setup turns are not supported")

    for i, d in enumerate(decisions):

        if d["turn"] != turn:
            continue

        if d["observation"]["select"]["type"] != 0:
            continue

        history = [[], []]

        for previous in decisions[:i]:
            seat = previous["seat"]

            history[seat].append(deepcopy(previous["observation"]))

        return {
            "version": 1,
            "turn": turn,
            "decision_index": i,
            "decks": deepcopy(record["decks"]),
            "history": history,
            "current": {
                "seat": d["seat"],
                "observation": deepcopy(d["observation"]),
                "frame": deepcopy(d["frame"]),
                "search_input": d["search_input"],
                "world": extract_world(d["frame"], d["seat"]),
            },
        }

    raise ValueError(f"Turn {turn} not found")


# ==================================================
# 5. Playable scenario environment
# ==================================================


class ScenarioGame:

    def __init__(self, scenario):

        self.native = False
        self.search = Search()
        self.supports_hidden_state = self.search.native
        current = scenario["current"]

        try:
            self.sid, restored_obs = self.search.begin(
                base64.b64decode(current["search_input"]), **current["world"]
            )

            self.restored_obs = restored_obs

            original = current["observation"]

            if public_state(restored_obs) != public_state(original):
                raise RuntimeError("Restored public state does not match")

            # Use restored card serials and legal options,
            # but retain the original observation's logs.
            self.obs = deepcopy(restored_obs)
            self.obs["logs"] = deepcopy(original.get("logs", []))

        except Exception:
            self.close()
            raise

    @property
    def to_move(self):
        return self.obs["current"]["yourIndex"]

    @property
    def result(self):
        return self.obs["current"]["result"]

    @property
    def done(self):
        return self.result >= 0

    def select(self, action):

        if self.done:
            raise RuntimeError("Game already ended")

        self.sid, self.obs = self.search.step(self.sid, [int(a) for a in action])

        return self.obs

    def close(self):
        if self.search is not None:
            self.search.close()
            self.search = None

    def zone(self, player, zone):
        if not self.supports_hidden_state:
            raise RuntimeError(
                "Hidden state access requires native engine support"
            )

        return self.search.zone(self.sid, player, zone)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ==================================================
# 6. Agent history restoration
# ==================================================


def restore_views(scenario, models):

    if len(models) != 2:
        raise ValueError("Expected two models")

    views = [SeatView(model) for model in models]

    for seat in range(2):
        for obs in scenario["history"][seat]:
            views[seat].observe(deepcopy(obs))

    return views


@contextmanager
def restore_scenario(scenario, models=None):

    views = restore_views(scenario, models) if models is not None else None

    with ScenarioGame(scenario) as g:
        yield g, views


# ==================================================
# 7. Generate win reason
# ==================================================

def get_win_reason(obs):
    current = obs["current"]
    result = current["result"]

    if result == 2:
        return "draw"

    if result not in (0, 1):
        return "unfinished"

    winner = current["players"][result]
    loser = current["players"][1 - result]

    conditions = []

    # Prize win
    if winner["prize"] == []:
        conditions.append("prize_win")

    # Possible deck-out
    if loser["deckCount"] == 0:
        conditions.append("deck_out")

    # Board-out
    board = (
        (loser.get("active") or [])
        + (loser.get("bench") or [])
    )

    if not any(board):
        conditions.append("board_out")

    if len(conditions) == 1:
        return conditions[0]

    if len(conditions) > 1:
        return "ambiguous"

    return "other"


# ==================================================
# 8. Generic scenario execution
# ==================================================


def play_scenario(scenario, agents, max_decisions=10000):
    with restore_scenario(scenario) as (g, _):
        steps = 0

        while not g.done:
            if steps >= max_decisions:
                raise RuntimeError("Decision limit exceeded")

            seat = g.to_move
            action = agents[seat](g.obs)
            g.select(action)
            steps += 1

        return {
            "result": g.result,
            "decisions": steps,
            "start_turn": scenario["turn"],
            "end_turn": g.obs["current"]["turn"],
            "win_reason": get_win_reason(g.obs),
        }
