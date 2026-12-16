"""Rollout and evaluation worker processes.

Each worker is a spawned process with its own engine image (see engine.lib)
and a single-threaded torch, and plays all of its games for a job
concurrently so every network forward is batched across them. The learner
ships the current weights with every job; pool opponents are loaded from
their checkpoint files and cached.
"""

from __future__ import annotations

import io
import multiprocessing as mp
import traceback
from collections import OrderedDict
from dataclasses import dataclass

import torch

from hand_scope.competency import lost_by_deck_out
from hand_scope.rl import model as M
from hand_scope.rl.play import (
    GameSpec,
    Neural,
    Scripted,
    play_games,
    trajectories_to_arrays,
)

CURRENT = "current"
SELF = "self"  # opponent key: the current policy, both seats recorded


@dataclass
class RolloutGame:
    seed: int | None
    seat: int  # the learner's seat
    opponent: str  # SELF or a pool checkpoint path
    scenario_path: str | None = None  # play scenario


@dataclass
class EvalGame:
    seed: int | None
    seat: int  # the policy's seat
    agent_seed: int  # seed for the scripted opponent


def weights_bytes(model: torch.nn.Module) -> bytes:
    buf = io.BytesIO()
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, buf)
    return buf.getvalue()


class _Worker:
    def __init__(self, cfg: dict):
        torch.set_num_threads(1)
        self.model = M.PolicyNet(M.ModelConfig(**cfg)).eval()
        self.labels = (
            self.model.cfg.belief in M.BELIEF_LEARNED
        )  # record belief targets for the learner
        self.pool: OrderedDict[str, M.PolicyNet] = OrderedDict()

    def _load_current(self, weights: bytes) -> None:
        self.model.load_state_dict(torch.load(io.BytesIO(weights), weights_only=True))

    def _opponent(self, path: str) -> M.PolicyNet:
        if path not in self.pool:
            self.pool[path] = M.load(path)
            if len(self.pool) > 16:
                self.pool.popitem(last=False)
        self.pool.move_to_end(path)
        return self.pool[path]

    def rollout(self, weights: bytes, games: list[RolloutGame], gen_seed: int) -> dict:
        self._load_current(weights)
        models = {CURRENT: self.model}
        specs = []
        for gm in games:
            me = Neural(CURRENT, record=True)
            if gm.opponent == SELF:
                opp = Neural(CURRENT, record=True)
            else:
                models[gm.opponent] = self._opponent(gm.opponent)
                opp = Neural(gm.opponent)
            specs.append(
                GameSpec(
                    (me, opp) if gm.seat == 0 else (opp, me),
                    seed=gm.seed,
                    scenario_path=gm.scenario_path,
                )
            )
        results = play_games(
            specs,
            models,
            generator=torch.Generator().manual_seed(gen_seed),
            labels=self.labels,
        )
        outcomes = []
        for gm, r in zip(games, results):
            score = 0.5 if r.result == 2 else float(r.result == gm.seat)
            outcomes.append((gm.opponent, score, r.decisions))
        data = trajectories_to_arrays([t for r in results for t in r.trajs.values()])
        return {"data": data, "outcomes": outcomes}

    def evaluate(
        self, weights: bytes, opponent: str, games: list[EvalGame]
    ) -> list[tuple[float, bool]]:
        """(score, lost by deck-out) per game."""
        from hand_scope.baselines import decks, registry

        self._load_current(weights)
        factory, deck = registry()[opponent], decks()[opponent]
        specs = []
        for gm in games:
            me, opp = Neural(CURRENT), Scripted(factory(deck, seed=gm.agent_seed))
            specs.append(
                GameSpec(
                    (me, opp) if gm.seat == 0 else (opp, me),
                    seed=gm.seed
                )
            )
        results = play_games(specs, {CURRENT: self.model}, greedy=True)
        return [
            (
                0.5 if r.result == 2 else float(r.result == gm.seat),
                lost_by_deck_out(r.result, gm.seat, r.deck_counts[gm.seat]),
            )
            for gm, r in zip(games, results)
        ]


def _main(conn, cfg: dict) -> None:
    worker = _Worker(cfg)
    while True:
        msg = conn.recv()
        if msg is None:
            return
        method, args = msg
        try:
            conn.send(("ok", getattr(worker, method)(*args)))
        except Exception:
            conn.send(("err", traceback.format_exc()))


class WorkerPool:
    """A fixed set of worker processes; `map` sends one job to each worker."""

    def __init__(self, n: int, model_cfg: dict):
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        self._pending = 0
        for _ in range(n):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_main, args=(child, model_cfg), daemon=True)
            p.start()
            self.conns.append(parent)
            self.procs.append(p)

    def __len__(self) -> int:
        return len(self.conns)

    def submit(self, method: str, jobs: list[tuple]) -> None:
        """Send one job per worker without waiting; `collect` gets the results."""
        assert self._pending == 0, "collect the previous jobs first"
        assert len(jobs) <= len(self.conns)
        for conn, args in zip(self.conns, jobs):
            conn.send((method, args))
        self._pending = len(jobs)

    def collect(self) -> list:
        replies = [conn.recv() for conn in self.conns[: self._pending]]
        self._pending = 0
        for status, value in replies:
            if status != "ok":
                raise RuntimeError(f"worker failed:\n{value}")
        return [value for _, value in replies]

    @property
    def busy(self) -> bool:
        return self._pending > 0

    def map(self, method: str, jobs: list[tuple]) -> list:
        self.submit(method, jobs)
        return self.collect()

    def close(self) -> None:
        for conn in self.conns:
            try:
                conn.send(None)
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()

    def __enter__(self) -> WorkerPool:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
