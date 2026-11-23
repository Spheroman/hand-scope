"""Play a game against a bot by hand (scripts/play.py serves it in the browser).

`HumanGame` holds one engine game with the human in one seat and a bot in the other:
an arena agent (`heuristic_v5`, `ppo:<checkpoint>`, ...) or the lookahead bot
(`search:<checkpoint>`). The bot's moves are played as soon as it is its turn, so between
calls it is always the human's decision or the game is over.

What the human sees:
- `state()`: the board from their own observation (the engine hides the bot's hand, both
  prize piles and the decks), the prompt with each option described in words, and the
  public event log. When the game ends, the bot's hand and the prizes are revealed.
- `steps`: a snapshot after every move since the human's previous decision (theirs, then
  each of the bot's), with that move's events, so the page can play the bot's turn back one
  move at a time. The snapshots are cut down to what the human may see, and their events
  come from the human's own observation log, so the bot's draws stay hidden.
- `save(directory)`: the game as one gzipped JSON file, for training (`record()` has the
  format; `load(path)` reads one back).
- `undo()`: back to the human's previous decision. Seeded games replay exactly, so this
  starts the game over from its seed and replays every move before that decision (the bot's
  recorded moves are fed back to it rather than searched again).
"""

from __future__ import annotations

import datetime
import gzip
import json
import random
import re
import uuid
from pathlib import Path

from hand_scope import cardtext
from hand_scope.replay import ENERGY, energy_on, _board, _events, _Names, _prompt, agent_label, describe_option

# Observation log types (numbers) -> the replay frames' names. 5 and 6 are the
# opponent's draws and face-down moves, whose cards the observation leaves out.
LOG_TYPES = {
    0: "Shuffle", 1: "HasBasicPokemon", 2: "TurnStart", 3: "TurnEnd", 4: "Draw", 5: "Draw",
    6: "MoveCard", 7: "MoveCard", 8: "Switch", 10: "Play", 11: "Attach", 12: "Evolve",
    15: "Attack", 16: "HpChange", 22: "Coin",
}

SEARCH_PREFIX = "search:"


class _Bot:
    """`act(game)` picks a move; `replay(game)` feeds the bot the observation of a move it
    already made (on undo), so its memory matches without deciding again. `reasoning()`, read
    right after `act`, is what the bot thought of that decision (None for scripted bots), and
    `config` how the bot was built."""

    def __init__(self, act, replay, config: dict, reasoning=None):
        self.act, self.replay, self.config = act, replay, config
        self.reasoning = reasoning or (lambda g: None)


def _policy_view(model, view, deck):
    """`reasoning(g)` for a network bot: the policy's options ranked with their probabilities
    and the value head's estimate, from `view` (a SeatView that has seen this observation),
    computed as SearchAgent._ranked ranks the options (one forward, first pick of a
    selection; option -1 is STOP)."""
    import torch

    from hand_scope.rl.features import Flat
    from hand_scope.rl.model import to_torch

    def reasoning(g):
        kind, enc = view.pending(g.obs, [], deck, deck)
        if kind != "choose":  # one legal choice, or nothing to pick: no network call
            return {"policy": None, "value": None, "forced": True}
        with torch.no_grad():
            logits, value, _ = model(to_torch(Flat.stack([enc]).padded(), next(model.parameters()).device))
        probs = torch.softmax(logits[0, :len(enc.choices)].float(), -1).tolist()
        ranked = sorted(zip(enc.choices, probs), key=lambda x: -x[1])
        return {"policy": [{"option": int(c), "p": round(p, 5)} for c, p in ranked],
                "value": round(float(value[0]), 5), "forced": False}

    return reasoning


def search_bot(path: str, seed: int = 0, mode: str = "uniform", k: int = 4, coins: bool = True,
               top: int | None = 3, gate: float | None = 2.0, reply: int | None = None) -> tuple[_Bot, list[int]]:
    """The lookahead bot: `SearchAgent` on a checkpoint. The defaults are the best round in
    results/lookahead (4 worlds dealt uniformly from the unseen cards, so it doesn't peek at your
    hand; common random numbers, the policy's top 3 options, a 2-standard-error gate)."""
    from hand_scope.rl import model as M
    from hand_scope.rl.agent import checkpoint_deck
    from hand_scope.rl.search import SearchAgent

    deck = checkpoint_deck(path)
    model = M.load(path)
    agent = SearchAgent(model, mode=mode, k=k, seed=seed, deck=deck, coins=coins, top=top, gate=gate, reply=reply)

    def replay(g):
        agent.observe(g.obs)
        agent.decisions += 1

    policy = _policy_view(model, agent.view, deck)

    def reasoning(g):
        out = policy(g)
        d = agent.last_decision or {}
        out["search"] = dict(d) if d.get("outcome") == "searched" else {"outcome": d.get("outcome", "policy")}
        if d.get("outcome") == "searched":
            out["search"]["picked_option"] = d["opts"][d["picked"]]
        return out

    config = {"kind": "search", "checkpoint": path, "mode": agent.guesser.mode, "k": agent.k, "top": agent.top,
              "gate": agent.gate, "coins": agent.coins, "reply": agent.reply, "seed": seed,
              "native": agent.native, "streams": agent.streams, "belief": model.cfg.belief}
    bot = _Bot(agent.act, replay, config, reasoning)
    bot.agent = agent
    return bot, deck


COUNTER_ORACLE_PREFIX = "counter-oracle:"


def counter_oracle_bot(path: str, seed: int = 0) -> tuple[_Bot, list[int]]:
    """An oracle-input checkpoint (`--belief oracle`, arm 5) that plays without the oracle: its
    hand-and-prizes input is the card counter with memory (public information only), so it never
    sees the human's hand. Greedy. The deck is the process's (HAND_SCOPE_DECK)."""
    import numpy as np
    import torch

    from hand_scope.decks import DECK
    from hand_scope.rl import belief as B
    from hand_scope.rl import model as M
    from hand_scope.rl.features import Flat
    from hand_scope.rl.model import to_torch
    from hand_scope.rl.play import SeatView

    model, deck = M.load(path), DECK
    if model.cfg.belief != "oracle":
        raise ValueError(f"{path} is not an oracle-input model (belief={model.cfg.belief})")
    view = SeatView(model, tracker=True)

    def encode(obs, picks):
        kind, enc = view.pending(obs, picks, deck, deck)
        if kind == "choose":
            enc.belief_input = B.counter_prior(obs, obs["current"]["yourIndex"], deck,
                                               known=view.tracker.vector()).astype(np.float32)
        return kind, enc

    @torch.no_grad()
    def act(g):
        obs = g.obs
        view.observe(obs)
        picks = []
        while True:
            kind, enc = encode(obs, picks)
            if kind == "submit":
                return list(enc)
            if kind == "forced":
                picks.append(enc)
                continue
            c = enc.choices[int(model(to_torch(Flat.stack([enc]).padded()))[0].argmax(-1))]
            if c < 0:
                return picks
            picks.append(c)

    @torch.no_grad()
    def reasoning(g):
        kind, enc = encode(g.obs, [])
        if kind != "choose":
            return {"policy": None, "value": None, "forced": True}
        logits, value, _ = model(to_torch(Flat.stack([enc]).padded()))
        probs = torch.softmax(logits[0, :len(enc.choices)].float(), -1).tolist()
        ranked = sorted(zip(enc.choices, probs), key=lambda x: -x[1])
        return {"policy": [{"option": int(c), "p": round(p, 5)} for c, p in ranked],
                "value": round(float(value[0]), 5), "forced": False}

    config = {"kind": "counter-oracle", "checkpoint": path, "seed": seed, "belief": "oracle (fed the card counter)"}
    return _Bot(act, lambda g: view.observe(g.obs), config, reasoning), deck


def make_bot(name: str, seed: int) -> tuple[_Bot, list[int]]:
    if name.startswith(SEARCH_PREFIX):
        return search_bot(name.removeprefix(SEARCH_PREFIX), seed=seed)
    if name.startswith(COUNTER_ORACLE_PREFIX):
        return counter_oracle_bot(name.removeprefix(COUNTER_ORACLE_PREFIX), seed=seed)
    from hand_scope.baselines import PPO_PREFIX, resolve

    factory, deck = resolve(name)
    agent = factory(deck, seed=seed)
    if not name.startswith(PPO_PREFIX):
        return _Bot(lambda g: agent(g.obs), lambda g: agent(g.obs), {"kind": "agent", "name": name, "seed": seed}), deck
    # A checkpoint plays through policy_agent, whose memory is private: a second view, fed the
    # same observations, gives its reasoning.
    from hand_scope.rl.agent import _model
    from hand_scope.rl.play import SeatView

    path = name.removeprefix(PPO_PREFIX)
    model = _model(path)
    view = SeatView(model)

    def act(g):
        view.observe(g.obs)
        return agent(g.obs)

    def replay(g):
        view.observe(g.obs)
        agent(g.obs)

    config = {"kind": "ppo", "checkpoint": path, "greedy": True, "seed": seed, "belief": model.cfg.belief}
    return _Bot(act, replay, config, _policy_view(model, view, deck)), deck


class _HiddenNames(_Names):
    """Card names, with a placeholder for the cards the observation keeps hidden."""

    def __call__(self, cid) -> str:
        return "a card" if cid is None else super().__call__(cid)

    def learn(self, frame: dict) -> None:
        self.names.update(_Names([frame]).names)


_VERBS = {"draws": "draw", "plays": "play", "attaches": "attach", "evolves": "evolve", "switches": "switch",
          "moves": "move", "discards": "discard", "takes": "take", "shuffles": "shuffle", "has": "have", "flips": "flip"}


def _second_person(text: str) -> str:
    """`_events` text about the "You" seat, in the second person."""
    if text.startswith("You's "):
        return "Your " + text.removeprefix("You's ")
    head, _, rest = text.removeprefix("You ").partition(" ")
    text = f"You {_VERBS.get(head, head)} {rest}"
    return text.replace("their deck", "your deck").replace("reveals their hand", "reveal your hand")


def _with_names(x, name):
    """A copy of an observation with `name` filled in wherever a card id is."""
    if isinstance(x, dict):
        out = {k: _with_names(v, name) for k, v in x.items()}
        if "id" in out and "name" not in out:
            out["name"] = name(out["id"])
        return out
    if isinstance(x, list):
        return [_with_names(v, name) for v in x]
    return x


def _spot(area: int, index: int) -> str | None:
    return "Active" if area == 4 else f"Bench {index + 1}" if area == 5 else None


class HumanGame:
    """One game: the human in `human_seat` (random if None) against `bot`."""

    def __init__(self, bot: str = "heuristic_v5", human_seat: int | None = None, seed: int | None = None):
        from hand_scope.engine import supports_seed

        rng = random.Random(seed)
        self.bot_name = bot
        self.bot_seed = rng.randrange(2**31)
        self.human = rng.randrange(2) if human_seat is None else human_seat
        self.seeded = supports_seed()
        self.seed = rng.randrange(2**63) if self.seeded else None
        self.who = ["", ""]
        self.who[self.human], self.who[1 - self.human] = "You", "Bot"
        self.id = uuid.uuid4().hex[:12]
        self.started = datetime.datetime.now().astimezone()
        self.undos = 0
        self.flags: dict[int, dict] = {}  # decision index -> the human's flag on that move
        self.saved_to: Path | None = None
        self.g = None
        self._kept_reasoning: dict[int, dict | None] = {}  # reasoning of the bot's moves an undo replays
        self._start()
        self._run()

    # -- engine -----------------------------------------------------------

    def _start(self) -> None:
        from hand_scope.engine import Game

        if self.g is not None:
            self.g.close()
        self.bot, deck = make_bot(self.bot_name, self.bot_seed)
        self.deck = list(deck)
        self.g = Game(deck, deck, seed=self.seed)
        self.names = _HiddenNames([])
        self.names.learn(self.g.current_frame())  # both deck lists: every card's name
        self.log: list[dict] = []  # {"turn", "text", "mine"[, "count"]}
        self.history: list[tuple[int, list[int]]] = []  # (seat, picks) of every decision so far
        self.observations: list[dict] = []  # the acting seat's observation at each decision
        self._last_pick: dict[int, tuple[str, dict]] = {}  # seat -> (context, option) of its latest decision
        self.info: list[dict] = []  # per decision: turn, option labels, the move in words, the bot's reasoning
        self.steps: list[dict] = []  # snapshots since the human's previous decision
        self.pending: list[dict] = []  # the same, with the raw logs, until the human's next observation

    def _run(self, script: list[tuple[int, list[int]]] = ()) -> None:
        """Let the bot play until it is the human's turn or the game ends. `script` replays
        recorded decisions first (undo): the bot's are fed to it, the human's played."""
        g, script = self.g, list(script)
        while True:
            while not g.done and g.to_move != self.human:
                if script:
                    seat, picks = script.pop(0)
                    assert seat == g.to_move, "replay went out of step"
                    self.bot.replay(g)
                    reasoning = self._kept_reasoning.get(len(self.history))
                else:
                    picks = self.bot.act(g)
                    reasoning = self.bot.reasoning(g)
                self._select(picks, "bot", reasoning)
            if g.done:
                self._finish()
                return
            self.obs, self.frame = g.obs, g.current_frame()
            self._flush()
            if not script:
                return
            seat, picks = script.pop(0)
            assert seat == self.human, "replay went out of step"
            self.steps = []
            self._select(picks, "you")

    def _select(self, picks: list[int], actor: str, reasoning: dict | None = None) -> None:
        g = self.g
        k = len(self.history)
        frame = self.frame if actor == "you" else g.current_frame()
        self.names.learn(frame)
        view = {"current": frame["current"], "select": frame["select"]}
        other = "Bot's " if actor == "you" else "Opponent's "
        labels = [self._option(view, o, other)["label"] for o in frame["select"]["option"]]
        if picks:  # the step before (Adrena-Brain's count, for the counters' target)
            self._last_pick[g.to_move] = (frame["select"]["context"], frame["select"]["option"][picks[0]])
        self.history.append((g.to_move, list(picks)))
        self.observations.append(g.obs)
        self.info.append({"turn": frame["current"]["turn"], "prompt": _prompt(frame["select"]["context"]),
                          "labels": labels, "move": "; ".join(labels[p] for p in picks) or "Choose nothing",
                          "reasoning": reasoning})
        g.select(list(picks))
        frame = g.current_frame()
        self.names.learn(frame)
        cur = frame["current"]
        self.pending.append({"actor": actor, "turn": cur["turn"], "logs": frame.get("logs") or [], "decision": k,
                             "board": None if g.done else self._board(cur, public=True)})

    def _flush(self, logs: list[dict] | None = None) -> None:
        """Turn the pending snapshots into steps, with their events from `logs` (the human's
        observation log by default, which covers exactly the moves since their previous one)."""
        if logs is None:
            logs = [dict(e, type=LOG_TYPES.get(e["type"], f"Event {e['type']}")) for e in self.obs["logs"]]
            sizes = [len(p["logs"]) for p in self.pending]
            # The setup before the human's first decision has no snapshot; the frame's own logs do.
            first = len(logs) - sum(sizes)
            if first < 0:  # shouldn't happen; keep the events, lose the per-step split
                sizes, first = [0] * len(sizes), len(logs)
        else:
            sizes, first = [len(p["logs"]) for p in self.pending], 0
        self._append(logs[:first], self.obs["current"]["turn"] if self.obs else 0, None)
        at = first
        for p, n in zip(self.pending, sizes):
            self._append(logs[at:at + n], p["turn"], p["decision"])
            at += n
            if p["board"] is not None:
                self.steps.append({"actor": p["actor"], "turn": p["turn"], "board": p["board"], "log_end": len(self.log)})
        self.pending = []

    def _append(self, logs: list[dict], turn: int, decision: int | None) -> None:
        """Log `logs` as text; `decision`: the move that caused them (for flagging from the log)."""
        for text in _events(logs, self.names, self.who):
            mine = text.startswith("You")
            if mine:
                text = _second_person(text)
            last = self.log[-1] if self.log else None
            if last and last["text"] == text and last["turn"] == turn and last["decision"] == decision:
                last["count"] = last.get("count", 1) + 1
            else:
                self.log.append({"turn": turn, "text": text, "mine": mine, "decision": decision})

    def _finish(self) -> None:
        self.final = self.g.current_frame()
        # The moves after the human's last decision, with nothing hidden any more.
        self.obs = None
        self._flush([e for p in self.pending for e in p["logs"]])

    def choose(self, picks: list[int]) -> None:
        """Play the human's selection: indices into the current prompt's options."""
        if self.g.done:
            raise ValueError("the game is over")
        sel = self.frame["select"]
        n = len(sel["option"])
        if len(set(picks)) != len(picks) or any(not 0 <= p < n for p in picks):
            raise ValueError(f"picks must be distinct option indices below {n}")
        if not sel["minCount"] <= len(picks) <= sel["maxCount"]:
            raise ValueError(f"pick between {sel['minCount']} and {sel['maxCount']} options")
        self.steps, self.pending = [], []
        self._select(picks, "you")
        self._run()

    def flag(self, decision: int, note: str = "") -> None:
        """Mark decision `decision` (an index into `history`) as a bad move, with a note."""
        if not 0 <= decision < len(self.history):
            raise ValueError(f"no decision {decision}")
        seat = self.history[decision][0]
        self.flags[decision] = {
            "decision": decision,
            "actor": "human" if seat == self.human else "bot",
            "turn": self.info[decision]["turn"],
            "move": self.info[decision]["move"],
            "note": note.strip(),
            "flagged_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        }

    def unflag(self, decision: int) -> None:
        self.flags.pop(decision, None)

    def last_bot_decision(self) -> int | None:
        return next((i for i in range(len(self.history) - 1, -1, -1) if self.history[i][0] != self.human), None)

    def can_undo(self) -> bool:
        return self.seeded and any(seat == self.human for seat, _ in self.history)

    def undo(self) -> None:
        """Go back to the human's previous decision."""
        if not self.can_undo():
            raise ValueError("nothing to undo" if self.seeded else "undo needs seeded games (the source-built engine)")
        last = max(i for i, (seat, _) in enumerate(self.history) if seat == self.human)
        script = self.history[:last]
        self._kept_reasoning = {i: d["reasoning"] for i, d in enumerate(self.info[:last])}
        self.flags = {k: f for k, f in self.flags.items() if k < last}
        self._start()
        self._run(script)
        self._kept_reasoning = {}
        self.steps = []
        self.undos += 1

    def close(self) -> None:
        self.g.close()

    # -- saving -------------------------------------------------------------

    @property
    def human_moves(self) -> int:
        return sum(seat == self.human for seat, _ in self.history)

    def record(self) -> dict:
        """The game for training. `decisions[k]` is decision k: the acting seat, who that was
        ("human" or "bot"), the seat's own observation (the engine's JSON, as an agent receives
        it: `agent(obs) -> picks`) and the picks made. `frames` is the engine's full-information
        replay (`Game.replay()`): frame k is the state at decision k, with both hands, the prizes
        and the deck order, which is what the belief labels are made from (`rl.belief.labels`).
        With a seed (source-built engine), `Game(deck, deck, seed=seed)` and the picks replay
        the game exactly. Undone moves are not kept: this is the line that was played."""
        g = self.g
        result = g.result if g.done else None
        return {
            "version": 1,
            "id": self.id,
            "started": self.started.isoformat(timespec="seconds"),
            "saved": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            "bot": self.bot_name,
            "bot_seed": self.bot_seed,
            "human_seat": self.human,
            "seed": self.seed,
            "deck": self.deck,
            "finished": g.done,
            "result": result,  # winning seat, 2 for a draw, None if unfinished
            "human_result": None if result is None else "draw" if result == 2 else "win" if result == self.human else "loss",
            "turns": (self.final if g.done else self.obs)["current"]["turn"],
            "undos": self.undos,
            "bot_config": self.bot.config,
            "decisions": [{"seat": seat, "actor": "human" if seat == self.human else "bot", "picks": picks, "obs": obs,
                           "turn": info["turn"], "prompt": info["prompt"], "labels": info["labels"], "move": info["move"],
                           **({"bot": info["reasoning"]} if seat != self.human else {})}
                          for (seat, picks), obs, info in zip(self.history, self.observations, self.info)],
            "flags": [self.flags[k] for k in sorted(self.flags)],
            "frames": g.replay(),
        }

    def save(self, directory: str | Path) -> Path:
        """Write `record()` to `directory`. The same game keeps its file (saving again after an
        undo, or once it finishes, replaces it)."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        if self.saved_to is None:
            slug = re.sub(r"[^a-z0-9]+", "-", agent_label(self.bot_name).lower()).strip("-")
            self.saved_to = directory / f"{self.started:%Y%m%d-%H%M%S}-{slug}-{self.id}.json.gz"
        tmp = self.saved_to.with_suffix(".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            json.dump(self.record(), f, separators=(",", ":"))
        tmp.replace(self.saved_to)
        return self.saved_to

    # -- what the human sees -------------------------------------------------

    def state(self) -> dict:
        g = self.g
        out = {
            "bot": self.bot_name,
            "bot_label": agent_label(self.bot_name),
            "you": self.human,
            "seed": self.seed,
            "log": self.log,
            "steps": self.steps,
            "done": g.done,
            "can_undo": self.can_undo(),
            "saved_to": str(self.saved_to) if self.saved_to else None,
            "flags": [self.flags[k] for k in sorted(self.flags)],
            "moves": [{"decision": i, "actor": "you" if seat == self.human else "bot", "turn": info["turn"], "move": info["move"]}
                      for i, ((seat, _), info) in enumerate(zip(self.history, self.info))],
        }
        if g.done:
            cur = self.final["current"]
            out["board"] = self._board(cur, reveal=True)
            out["turn"] = cur["turn"]
            out["result"] = "draw" if g.result == 2 else ("win" if g.result == self.human else "loss")
            out["prompt"] = None
            return out
        cur = _with_names(self.obs["current"], self.names)
        sel = self.frame["select"]
        view = {"current": cur, "select": sel}
        effect = sel.get("effect") or sel.get("contextCard")
        out["turn"] = cur["turn"]
        out["board"] = self._board(cur)
        out["state"] = {k: cur.get(k) for k in ("supporterPlayed", "energyAttached", "retreated", "stadiumPlayed")}
        out["first"] = None if cur.get("firstPlayer", -1) < 0 else ("you" if cur["firstPlayer"] == self.human else "bot")
        out["prompt"] = {
            "text": self._prompt_text(sel),
            "context": sel["context"],
            "source": self._source(effect, cur["yourIndex"]),
            "min": sel["minCount"],
            "max": sel["maxCount"],
            "damage_counters": sel.get("remainDamageCounter") or 0,
            "options": [self._option(view, o) for o in sel["option"]],
        }
        return out

    def _source(self, card: dict | None, me: int) -> str | None:
        """The card whose effect asks this ("Bot's Xerosic’s Machinations" when it's the bot's)."""
        if not card:
            return None
        owner = "Bot's " if card.get("playerIndex", me) != me else ""
        return f"{owner}{card.get('name') or self.names(card['id'])}"

    def _prompt_text(self, sel: dict) -> str:
        ctx, moving = sel["context"], sel.get("contextCard")
        if ctx == "AttachFrom" and moving:
            return f"Choose a Pokémon for {moving.get('name') or self.names(moving['id'])}"
        last = self._last_pick.get(self.human)
        if ctx == "DamageCounter" and last and last[0] == "RemoveDamageCounterCount":
            return "Choose a Pokémon to put the damage counters on"
        return _prompt(ctx)

    def _option(self, view: dict, o: dict, other: str = "Bot's ") -> dict:
        """An option's label, naming the Pokémon it acts on and where it is, plus that
        Pokémon's place on the board ("target") for the page to highlight."""
        cur = view["current"]
        me = cur["yourIndex"]
        t = o["type"]
        label = describe_option(view, o, self.names)
        target = None

        sel = view.get("select") or {}
        ctx = sel.get("context")

        def mon(pi, area, index):
            zone = cur["players"][pi].get("active" if area == 4 else "bench") or []
            return zone[index] if index < len(zone) else None

        def by_serial(serial, energy=False):
            """(player, area, index) of the Pokémon in play that is `serial`, or holds it as Energy."""
            for pi, p in enumerate(cur["players"]):
                for area, zone in ((4, p.get("active") or []), (5, p.get("bench") or [])):
                    for i, m in enumerate(zone):
                        if m and (m.get("serial") == serial if not energy
                                  else any(c and c.get("serial") == serial for c in m.get("energyCards") or [])):
                            return pi, area, i
            return None

        def ref(pi, area, index, hp=False):
            nonlocal target
            m = mon(pi, area, index)
            if m is None or _spot(area, index) is None:
                return None
            target = {"side": "you" if pi == me else "bot", "zone": "active" if area == 4 else "bench", "index": index}
            owner = "" if pi == me else other
            extra = f", {m['hp']}/{m['maxHp']} HP" if hp else ""
            return f"{owner}{m['name']} ({_spot(area, index)}{extra})"

        hand = cur["players"][me].get("hand") or []
        card = lambda i: hand[i]["name"] if i < len(hand) and hand[i] else "?"
        if t == "Attach" and (r := ref(me, o["inPlayArea"], o["inPlayIndex"])):
            label = f"Attach {card(o['index'])} to {r}"
        elif t == "Evolve" and (r := ref(me, o["inPlayArea"], o["inPlayIndex"])):
            label = f"Evolve {r} into {card(o['index'])}"
        elif t == "Ability" and (r := ref(me, o["area"], o["index"])):
            ability = cardtext.ABILITIES.get(mon(me, o["area"], o["index"])["id"])
            label = f"Use {ability}: {r}" if ability else f"Use ability: {r}"
        elif t == "Card" and o.get("area") in (4, 5) and (r := ref(o.get("playerIndex", me), o["area"], o["index"], hp=True)):
            label = r
            moving = sel.get("contextCard")
            if ctx == "AttachFrom" and moving:  # the Energy card being attached is the context card
                what = moving.get("name") or self.names(moving["id"])
                at = by_serial(moving.get("serial"), energy=True)
                if at is not None and (src := mon(*at)):  # Energy Switch: it is still on its Pokémon
                    label = f"Move {what} from {src['name']} ({_spot(at[1], at[2])}) to {r}"
                else:
                    label = f"Attach {what} to {r}"
            elif ctx == "RemoveDamageCounter":
                label = f"Move damage counters from {r}"
            elif ctx in ("DamageCounter", "DamageCounterAny"):
                last = self._last_pick.get(me)
                n = last[1].get("number") if last and last[0] == "RemoveDamageCounterCount" else None
                label = (f"Put the {n} damage counter{'s' if n != 1 else ''} on {r}" if n
                         else f"Put a damage counter on {r}")
        elif t in ("Energy", "EnergyCard") and (r := ref(o.get("playerIndex", me), o.get("area", 4), o.get("index", 0))):
            m = mon(o.get("playerIndex", me), o.get("area", 4), o.get("index", 0))
            energy = energy_on(m, o.get('energyIndex', 0), self.names)
            label = f"Move {energy} from {r}" if ctx == "SwitchEnergyCard" else f"{energy} on {r}"
        elif t == "Number" and ctx == "RemoveDamageCounterCount":
            n = o.get("number", 0)
            src = sel.get("contextCard")
            at = by_serial(src.get("serial")) if src else None
            whence = f" from {mon(*at)['name']} ({_spot(at[1], at[2])})" if at else ""
            label = f"Move {n} damage counter{'s' if n != 1 else ''} ({10 * n} damage){whence}"
        elif t == "Card" and o.get("area") == 12 and o.get("playerIndex", me) != me and ctx == "Discard":
            # Claw of Darkness: a card from the opponent's revealed hand
            looking = cur.get("looking") or []
            c = looking[o["index"]] if o["index"] < len(looking) else None
            label = f"Discard {other}{(c.get('name') or self.names(c['id'])) if c else '?'} (from the revealed hand)"
        elif t == "Attack":
            ref(me, 4, 0)
        elif t == "Retreat" and (r := ref(me, 4, 0)):
            label = f"Retreat {r.removesuffix(' (Active)')}"
        elif t == "Skill" and o.get("cardId") is not None:
            label = f"Resolve {self.names(o['cardId'])} first"
        # The card from the human's hand the option uses, if any (for clicking it on the board).
        from_hand = None
        if t in ("Play", "Attach", "Evolve"):
            from_hand = o.get("index")
        elif t == "Card" and o.get("area") == 2 and o.get("playerIndex", me) == me:
            from_hand = o.get("index")
        return {"label": label, "type": t, "target": target, "hand": from_hand}

    def _board(self, cur: dict, reveal: bool = False, public: bool = False) -> dict:
        """The board for the page. `public`: a full-information frame, cut down to what the
        human sees (the bot's hand and all prizes face down, nothing being looked at)."""
        b = _board(cur)
        for p, raw in zip(b["players"], cur["players"]):
            p["hand_count"] = len(raw["hand"]) if isinstance(raw.get("hand"), list) else raw.get("handCount", 0)
        me, opp = b["players"][self.human], b["players"][1 - self.human]
        if public:
            for p in (me, opp):
                p["prizes"] = [None] * len(p["prizes"])
            b["looking"] = []
        if not reveal:
            opp["hand"] = None
        return {"you": me, "bot": opp, "stadium": b["stadium"], "looking": b["looking"],
                "stadium_mine": b["stadium"] is not None and b["stadium"].get("owner") == self.human}


def load(path: str | Path) -> dict:
    """A saved game (see `HumanGame.record`)."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)
