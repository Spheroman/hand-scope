"""Record games for the replay viewer (viewer/viewer.html).

A recorded game is plain JSON: the engine's full-information replay frames
(both hands, prizes and deck order) cut down to what the viewer shows, with
each decision's choice and each step's engine events written out as text.

Games are seeded and seated like scripts/arena.py and scripts/competency.py:
game i of `a` vs `b` is the same game in all three.
"""

from __future__ import annotations

import re
from collections import Counter

from hand_scope import cardtext

ENERGY = cardtext.ENERGY
AREA = {1: "deck", 2: "hand", 3: "discard pile", 4: "active spot", 5: "bench", 6: "prizes", 12: "revealed cards"}
PROMPTS = {
    "Main": "Main phase",
    "IsFirst": "Go first?",
    "SetupActivePokemon": "Choose a starting Active Pokémon",
    "SetupBenchPokemon": "Choose starting Bench Pokémon",
    "ToHand": "Choose cards to put into hand",
    "ToBench": "Choose Pokémon to put on the Bench",
    "ToActive": "Choose a new Active Pokémon",
    "Switch": "Choose a Pokémon to switch in",
    "Discard": "Choose cards to discard",
    "ToDeck": "Choose cards to put into the deck",
    "AttachTo": "Choose an Energy to attach",
    "AttachFrom": "Choose a Pokémon to attach to",
    "SwitchEnergyCard": "Choose an Energy to move",
    "DiscardEnergy": "Choose an Energy to discard",
    "RemoveDamageCounter": "Choose a Pokémon to move damage counters from",
    "RemoveDamageCounterCount": "How many damage counters to move?",
    "DamageCounter": "Place damage counters",
    "DamageCounterAny": "Place damage counters",
}


def agent_label(name: str) -> str:
    """Short display name: ppo:results/arm1-ptr-s0/final.pt -> arm1-ptr-s0/final."""
    if name.startswith("search:"):
        return agent_label("ppo:" + name.removeprefix("search:")) + " + lookahead"
    if name.startswith("counter-oracle:"):
        return agent_label("ppo:" + name.removeprefix("counter-oracle:")) + " (oracle policy, card counter)"
    if name.startswith("ppo:"):
        path = name.removeprefix("ppo:").rstrip("/")
        parts = path.split("/")
        stem = parts[-1].removesuffix(".pt")
        if len(parts) > 2 and parts[-2] == "pool":  # runs/arm1-s1/pool/it00500.pt -> arm1-s1/it00500
            return f"{parts[-3]}/{stem}"
        return f"{parts[-2]}/{stem}" if len(parts) > 1 else stem
    return name


def _prompt(context: str) -> str:
    return PROMPTS.get(context) or re.sub(r"(?<!^)(?=[A-Z])", " ", context).capitalize()


def _mon(m: dict | None) -> dict | None:
    if not m:
        return None
    return {
        "name": m["name"],
        "hp": m["hp"],
        "max": m["maxHp"],
        "energy": [ENERGY.get(e, "C") for e in m.get("energies") or []],
        "tools": [t["name"] for t in m.get("tools") or []],
        "stage": len(m.get("preEvolution") or []),
        "new": bool(m.get("appearThisTurn")),
    }


def _names(cards) -> list:
    return [c["name"] if c else None for c in cards or []]


def _board(cur: dict) -> dict:
    players = []
    for p in cur["players"]:
        players.append({
            "active": [_mon(m) for m in p.get("active") or []],
            "bench": [_mon(m) for m in p.get("bench") or []],
            "hand": _names(p.get("hand")),
            "prizes": _names(p.get("prize")),
            "deck": p.get("deckCount", 0),
            "discard": _names(p.get("discard")),
            "status": [s for s in ("poisoned", "burned", "asleep", "paralyzed", "confused") if p.get(s)],
        })
    stadium = [c for c in cur.get("stadium") or [] if c]
    return {
        "players": players,
        "stadium": {"name": stadium[0]["name"], "owner": stadium[0].get("playerIndex")} if stadium else None,
        "looking": _names(cur.get("looking")),
    }


class _Names:
    """card id -> name, learned from every card seen in the frames (logs carry ids only)."""

    def __init__(self, frames: list[dict]):
        self.names: dict[int, str] = {}

        def walk(x):
            if isinstance(x, dict):
                if "id" in x and "name" in x:
                    self.names.setdefault(x["id"], x["name"])
                for v in x.values():
                    walk(v)
            elif isinstance(x, list):
                for v in x:
                    walk(v)

        walk(frames)

    def __call__(self, cid) -> str:
        return self.names.get(cid, f"card #{cid}")


def _card_at(frame: dict, area: int, index: int, pi: int, name=None) -> str:
    cur, sel = frame["current"], frame["select"]
    p = cur["players"][pi]
    if area in (4, 5):
        zone = p.get("active" if area == 4 else "bench") or []
    else:
        zone = {1: sel.get("deck") or p.get("deck"), 2: p.get("hand"), 3: p.get("discard"),
                6: p.get("prize"), 12: cur.get("looking")}.get(area) or []
    card = zone[index] if index < len(zone) else None
    if not card:
        return "?"
    return card.get("name") or (name(card["id"]) if name else f"card #{card.get('id')}")


def describe_option(frame: dict, opt: dict, name=None) -> str:
    """Plain-language label for one option of a frame's prompt. `name` maps card
    ids to names for cards the frame lists without one."""
    cur = frame["current"]
    me = cur["yourIndex"]
    t = opt["type"]
    pi = opt.get("playerIndex", me)
    if t == "Play":
        return f"Play {_card_at(frame, 2, opt['index'], me, name=name)}"
    if t == "Attach":
        return f"Attach {_card_at(frame, 2, opt['index'], me, name=name)} to {_card_at(frame, opt['inPlayArea'], opt['inPlayIndex'], me, name=name)}"
    if t == "Evolve":
        return f"Evolve {_card_at(frame, opt['inPlayArea'], opt['inPlayIndex'], me, name=name)} into {_card_at(frame, 2, opt['index'], me, name=name)}"
    if t == "Ability":
        mon = _mon_at(cur["players"][me], opt["area"], opt["index"])
        ability = cardtext.ABILITIES.get(mon["id"]) if mon else None
        who = _card_at(frame, opt['area'], opt['index'], me, name=name)
        return f"Use {ability}: {who}" if ability else f"Use {who}'s ability"
    if t == "Attack":
        players = cur["players"]
        attacker = _mon_at(players[me], 4, 0)
        defender = _mon_at(players[1 - me], 4, 0)
        if defender is not None and "name" not in defender and name:
            defender = dict(defender, name=name(defender["id"]))
        return f"Attack: {cardtext.attack_label(opt['attackId'], attacker, defender, players[1 - me])}"
    if t == "Retreat":
        return "Retreat"
    if t == "End":
        return "End turn"
    if t in ("Yes", "No"):
        return t
    if t == "Card":
        owner = "" if pi == me else "opponent's "
        area = opt.get("area", 0)
        if area == 6:  # prize cards are picked face down
            return f"{owner}Prize card {opt.get('index', 0) + 1} (face down)"
        where = AREA.get(area, "")
        return f"{owner}{_card_at(frame, area, opt.get('index', 0), pi, name=name)}" + (f" ({where})" if where else "")
    if t in ("Energy", "EnergyCard"):  # an Energy attached to a Pokémon in play (EnergyCard: Energy Switch)
        mon = _mon_at(cur["players"][pi], opt.get("area"), opt.get("index", 0))
        owner = "" if pi == me else "opponent's "
        return f"{energy_on(mon, opt.get('energyIndex', 0), name)} on {owner}{mon['name'] if mon and 'name' in mon else '?'}"
    if t == "Number":
        return str(opt.get("number"))
    return t


def _mon_at(player: dict, area: int | None, index: int) -> dict | None:
    zone = player.get("active" if area == 4 else "bench" if area == 5 else "") or []
    return zone[index] if index < len(zone) else None


def energy_on(mon: dict | None, ei: int, name=None) -> str:
    """The `ei`-th Energy attached to `mon`: its card's name ("Basic {D} Energy") when the frame
    has it, else its type ("{D} Energy")."""
    cards = (mon or {}).get("energyCards") or []
    if ei < len(cards) and cards[ei]:
        c = cards[ei]
        return c.get("name") or (name(c["id"]) if name else f"{{{ENERGY.get(c['id'], '?')}}} Energy")
    energies = (mon or {}).get("energies") or []
    return f"{{{ENERGY.get(energies[ei], '?')}}} Energy" if ei < len(energies) else "Energy"


def _events(logs: list[dict], name: _Names, who: list[str]) -> list[str]:
    out: list[str] = []
    draws: list[str] = []
    drawer = None

    def flush():
        nonlocal draws, drawer
        if draws:
            known = [d for d in draws if d is not None]
            hidden = len(draws) - len(known)  # draws an observation keeps face down
            if hidden:
                known.append(f"{hidden} card{'s' if hidden > 1 else ''}" if not known else f"{hidden} hidden")
            out.append(f"{who[drawer]} draws {', '.join(known)}")
        draws, drawer = [], None

    for e in logs or []:
        t, pi = e["type"], e.get("playerIndex")
        if t == "Draw":
            if drawer is not None and drawer != pi:
                flush()
            drawer = pi
            draws.append(name(e["cardId"]) if e.get("cardId") is not None else None)
            continue
        flush()
        p = who[pi] if pi is not None else ""
        if t == "TurnStart":
            out.append(f"{p}'s turn begins")
        elif t == "TurnEnd":
            continue
        elif t == "Play":
            out.append(f"{p} plays {name(e['cardId'])}")
        elif t == "Attach":
            out.append(f"{p} attaches {name(e['cardId'])} to {name(e['cardIdTarget'])}")
        elif t == "Evolve":
            out.append(f"{p} evolves {name(e['cardIdTarget'])} into {name(e['cardId'])}")
        elif t == "Switch":
            out.append(f"{p} switches {name(e['cardIdActive'])} for {name(e['cardIdBench'])}")
        elif t == "Attack":
            atk = cardtext.attack_name(e.get("attackId"))
            out.append(f"{p}'s {name(e['cardId'])} uses {atk}")
        elif t == "HpChange":
            v = e.get("value", 0)
            if v < 0:
                how = " (damage counters)" if e.get("putDamageCounter") else ""
                out.append(f"{p}'s {name(e['cardId'])} takes {-v} damage{how}")
            elif v > 0:
                out.append(f"{p}'s {name(e['cardId'])} heals {v}")
        elif t == "MoveCard":
            src, dst, card = e.get("fromArea"), e.get("toArea"), name(e.get("cardId"))
            if src in (4, 5) and dst == 3:
                out.append(f"{p}'s {card} goes to the discard pile")
            elif src == 6 and dst == 2:
                out.append(f"{p} takes a prize: {card}")
            elif dst == 3:
                out.append(f"{p} discards {card}")
            elif src in AREA and dst in AREA:
                out.append(f"{p} moves {card} from {AREA[src]} to {AREA[dst]}")
            # other areas are engine bookkeeping
        elif t == "Shuffle":
            out.append(f"{p} shuffles their deck")
        elif t == "HasBasicPokemon":
            if not e.get("hasBasicPokemon"):
                out.append(f"{p} has no Basic Pokémon and reveals their hand (mulligan)")
        elif t == "Coin":
            out.append(f"{p} flips a coin: {'heads' if e.get('head') else 'tails'}")
        elif t == "Result":
            continue
        else:
            fields = ", ".join(f"{k}={v}" for k, v in e.items() if k not in ("type", "playerIndex"))
            out.append(f"{p} {t}{f' ({fields})' if fields else ''}".strip())
    flush()
    return out


def _prizes_left(cur: dict) -> list[int]:
    return [len(p.get("prize") or []) for p in cur["players"]]


def _evaluate(model_name: str, observations: list[dict], decks: tuple[list[int], list[int]],
              frames: list[dict] | None = None) -> list[tuple]:
    """Run a trained model over each decision: (actor's value in [-1, 1], option probabilities, choices)."""
    import torch

    from hand_scope.rl.agent import _model
    from hand_scope.rl import belief as B
    from hand_scope.rl.features import Flat, encode
    from hand_scope.rl.model import to_torch
    from hand_scope.rl.play import SeatView

    model = _model(model_name.removeprefix("ppo:"))
    # Each seat's memory is rebuilt from the observations it received, in order.
    views = [SeatView(model), SeatView(model)]
    encs = []
    if model.cfg.belief == "oracle" and frames is None:
        raise ValueError("an oracle model needs the replay frames")
    for k, o in enumerate(observations):
        seat = o["current"]["yourIndex"]
        view = views[seat]
        view.observe(o)
        enc = encode(o, (), decks[seat], view.history)
        if view.counter:
            enc.belief_input = B.counter_prior(o, seat, decks[1 - seat], known=view.tracker.vector())
        if view.oracle and frames is not None:
            enc.belief_input = B.labels(frames[k], seat).astype("float32")
        encs.append(enc)
    out = []
    with torch.no_grad():
        for start in range(0, len(encs), 256):
            chunk = encs[start:start + 256]
            logits, value, _ = model(to_torch(Flat.stack(chunk).padded()))
            probs = torch.softmax(logits, -1)
            out += [(float(v), p[:len(e.choices)].tolist(), e.choices) for e, v, p in zip(chunk, value, probs)]
    return out


def value_model_for(a: str, b: str, value_model: str | None = "auto") -> str | None:
    """Which model judges the game: by default the first trained agent of the two, if any."""
    if value_model == "auto":
        return next((x for x in (a, b) if x.startswith("ppo:")), None)
    return value_model or None


def play(a: str, b: str, i: int, base_seed: int | None = 0, value_model: str | None = "auto") -> dict:
    """Play game i of `a` vs `b` and return it in viewer format.

    With a value model (`ppo:<checkpoint>`; by default the first trained agent of the two),
    each decision also gets that model's estimate of a's chance to win, the probability its
    policy gave the move that was played, and its own preferred move. Positions where b is to
    act are judged from b's side and flipped, so the estimate covers the whole game.
    """
    from hand_scope.baselines import resolve
    from hand_scope.engine import Game

    (fa, da), (fb, db) = resolve(a), resolve(b)
    pa, pb = fa(da, seed=2 * i), fb(db, seed=2 * i + 1)
    seat_a = i % 2
    seats, decks = ((pa, pb), (da, db)) if seat_a == 0 else ((pb, pa), (db, da))
    seed = None if base_seed is None else base_seed + i // 2
    observations = []  # the acting player's view at each decision; frame k is decision k
    with Game(*decks, seed=seed) as g:
        while not g.done:
            observations.append(g.obs)
            g.select(seats[g.to_move](g.obs))
        raw = g.replay()
        result = g.result
    judge = value_model_for(a, b, value_model)
    judged = _evaluate(judge, observations, decks, raw) if judge else None

    who = [agent_label(a), agent_label(b)] if seat_a == 0 else [agent_label(b), agent_label(a)]
    name = _Names(raw)
    frames = []
    for k, f in enumerate(raw):
        cur, sel = f["current"], f["select"]
        nxt = raw[k + 1] if k + 1 < len(raw) else None
        action = None
        if nxt is not None and sel and sel.get("option"):
            chosen = nxt.get("selected") or []
            labels = [describe_option(f, sel["option"][c], name) for c in chosen if c < len(sel["option"])]
            action = "; ".join(labels) if labels else "Choose nothing"
        frame = {
            "turn": cur["turn"],
            "actor": cur["yourIndex"] if nxt is not None else None,
            "prompt": _prompt(sel["context"]) if sel and nxt is not None else None,
            "options": len(sel["option"]) if sel else 0,
            "action": action,
            "events": _events(f.get("logs"), name, who),
            "prizes_left": _prizes_left(cur),
            "board": _board(cur),
        }
        if judged and nxt is not None:
            v, probs, choices = judged[k]
            win_actor = (v + 1) / 2  # value head: expected result in [-1, 1] for the player to act
            frame["value"] = round(win_actor if cur["yourIndex"] == seat_a else 1 - win_actor, 4)
            chosen = (nxt.get("selected") or [-1])[0]  # first pick of a multi-pick; -1 = chose nothing
            top = max(range(len(probs)), key=probs.__getitem__)
            label = lambda c: describe_option(f, sel["option"][c], name) if c >= 0 else "Choose nothing"
            frame["policy"] = {
                "p_chosen": round(probs[choices.index(chosen)], 4) if chosen in choices else None,
                "top": label(choices[top]),
                "p_top": round(probs[top], 4),
            }
        frames.append(frame)

    final = raw[-1]["current"]
    left = _prizes_left(final)
    a_taken, b_taken = 6 - left[seat_a], 6 - left[1 - seat_a]
    winner = "draw" if result == 2 else ("a" if result == seat_a else "b")
    reason = "draw"
    if winner != "draw":
        w, l = (seat_a, 1 - seat_a) if winner == "a" else (1 - seat_a, seat_a)
        lp = final["players"][l]
        if left[w] == 0:
            reason = "took all prizes"
        elif lp.get("deckCount", 1) == 0:
            reason = "deck-out"
        elif not [m for m in (lp.get("active") or []) + (lp.get("bench") or []) if m]:
            reason = "no Pokémon left"
        else:
            reason = "other"
    # Prize race from a's side (positive = a ahead), from turn 1 on: during setup the prize cards
    # aren't all set out yet.
    race = [(6 - fr["prizes_left"][seat_a]) - (6 - fr["prizes_left"][1 - seat_a]) for fr in frames if fr["turn"] >= 1]
    if judged:
        frames[-1]["value"] = 1.0 if result == seat_a else 0.0 if result in (0, 1) else 0.5
    game = {
        "version": 1,
        "value_model": agent_label(judge) if judge else None,
        "agents": {"a": a, "b": b, "a_label": agent_label(a), "b_label": agent_label(b)},
        "seat_a": seat_a,
        "players": who,
        "game_index": i,
        "seed": seed,
        "first_player": final["firstPlayer"],
        "winner": winner,
        "reason": reason,
        "prizes_taken": {"a": a_taken, "b": b_taken},
        "turns": final["turn"],
        "decisions": len(frames) - 1,
        "worst_deficit_a": -min(race + [0]),
        "frames": frames,
    }
    game["tags"] = tags(game)
    return game


def tags(game: dict) -> list[str]:
    """Outcome tags from agent a's point of view."""
    w, a, b = game["winner"], game["prizes_taken"]["a"], game["prizes_taken"]["b"]
    if w == "draw":
        return ["draw"]
    out = ["win" if w == "a" else "loss"]
    margin = abs(a - b)
    if margin >= 5:
        out.append("blowout")
    elif margin <= 2 and max(a, b) >= 4:  # an early bench-out at 1-0 isn't a close game
        out.append("close")
    if w == "a" and game["worst_deficit_a"] >= 2:
        out.append("comeback")
    if game["reason"] != "took all prizes":
        out.append(game["reason"])
    return out


# Category order for --variety: (name, predicate on a game).
CATEGORIES = [
    ("Blowout win", lambda g: g["winner"] == "a" and "blowout" in g["tags"]),
    ("Close win", lambda g: g["winner"] == "a" and "close" in g["tags"] and "comeback" not in g["tags"]),
    ("Comeback win", lambda g: "comeback" in g["tags"]),
    ("Close loss", lambda g: g["winner"] == "b" and "close" in g["tags"]),
    ("Blowout loss", lambda g: g["winner"] == "b" and "blowout" in g["tags"]),
    ("Lost by deck-out", lambda g: g["winner"] == "b" and g["reason"] == "deck-out"),
    ("Opponent decked out", lambda g: g["winner"] == "a" and g["reason"] == "deck-out"),
    ("Opponent ran out of Pokémon", lambda g: g["winner"] == "a" and g["reason"] == "no Pokémon left"),
    ("Ran out of Pokémon", lambda g: g["winner"] == "b" and g["reason"] == "no Pokémon left"),
]


def pick_variety(games: list[dict], per_category: int = 1) -> list[tuple[str, dict]]:
    """A mix of games: up to `per_category` per category, plus the longest and shortest game."""
    chosen: list[tuple[str, dict]] = []
    used: set[int] = set()
    for title, pred in CATEGORIES:
        hits = [g for g in games if g["game_index"] not in used and pred(g)]
        for g in hits[:per_category]:
            chosen.append((title, g))
            used.add(g["game_index"])
    rest = [g for g in games if g["game_index"] not in used]
    if rest:
        longest = max(rest, key=lambda g: g["decisions"])
        chosen.append(("Longest game", longest))
        used.add(longest["game_index"])
        rest = [g for g in rest if g["game_index"] not in used]
    if rest:
        chosen.append(("Shortest game", min(rest, key=lambda g: g["decisions"])))
    return chosen


def summarize(games: list[dict]) -> Counter:
    return Counter(t for g in games for t in g["tags"])
