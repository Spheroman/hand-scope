"""PPO self-play training loop (arms 1-3: `model.belief` none / aux / input).

Each iteration:
  1. Rollout: workers play `workers * games_per_worker` games of the current
     policy (sampling) against opponents drawn from the checkpoint pool with
     prioritized fictitious self-play weights, (1 - win rate)^p, so pool
     members that still beat us are played more. Seats alternate.
  2. GAE over complete games; reward +1 / -1 / 0 at the end only.
  3. PPO update on the learner device. With a belief head, rollouts carry
     belief targets (the opponent's hidden hand and prizes) and the update adds
     their cross-entropy; the card counters' losses on the same targets are
     logged beside it (`belief_loss` vs `belief_prior_loss`, no memory, and
     `belief_prior_hist_loss`, with the public log's known hand cards).
  4. Every `snapshot_every` iterations the policy joins the pool; every
     `eval_every` iterations it plays the frozen evaluation opponents (greedy,
     seeded like scripts/arena.py, so the numbers match an arena run).

With `overlap` (the default) the workers play the next iteration's games on
the CPU while the learner updates on the GPU, so the games for update k come
from the weights before update k-1. PPO's ratio is taken against the stored
behaviour log-probs, so this stays a correct (slightly off-policy) update.

Everything lives in the run directory: config.json, metrics.jsonl, pool/,
and latest.pt, which `resume` continues from.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from hand_scope.decks import DECK, DECK_NAME
from hand_scope.engine import supports_seed
from hand_scope.rl import belief as B
from hand_scope.rl import model as M
from hand_scope.rl.features import Flat
from hand_scope.rl.ppo import PPOConfig, gae, update
from hand_scope.rl.workers import SELF, EvalGame, RolloutGame, WorkerPool, weights_bytes
from hand_scope.stats import wilson


def default_eval_opponents() -> list[str]:
    """The scripted opponents that play this process's deck (HAND_SCOPE_DECK)."""
    from hand_scope.decks import BASELINES, DECK_NAME
    rand, heur = BASELINES[DECK_NAME]
    return [rand, heur or latest_heuristic()]


def latest_heuristic() -> str:
    from hand_scope.baselines import registry

    return [n for n in registry() if n.startswith("heuristic_v")][-1]


@dataclass
class TrainConfig:
    run: str = "runs/arm1-s0"
    seed: int = 0
    iterations: int = 500
    workers: int = max(1, (os.cpu_count() or 4) - 2)
    games_per_worker: int = 24
    snapshot_every: int = 10
    eval_every: int = 10
    eval_games: int = 200
    eval_opponents: list[str] = field(default_factory=lambda: default_eval_opponents())
    self_play: float = 0.0  # fraction of games against the current policy itself
    overlap: bool = True  # collect the next rollout during the update (policy lag of one update)
    pfsp_power: float = 2.0
    pool_ema: float = 0.02  # per-game step size of the pool win-rate estimates
    # Potential-based prize shaping: each step's reward gets c * (gamma * Phi(next) - Phi(now)), with
    # Phi = (opponent's prizes left - own prizes left) / 6 and Phi = 0 after the game. It rewards
    # taking prizes and penalizes giving them up as they happen, without changing the optimal policy.
    prize_shaping: float = 0.0
    # Students (rl/farm.py). `init_from`: start a fresh run from this checkpoint's architecture and
    # weights, with this config's belief mode and a zeroed belief projection (it starts out playing
    # exactly as the checkpoint). `init_belief_from`: a "net" student's belief net from this
    # checkpoint (arm 3). `aux_data`: harvest files; every PPO minibatch also trains the policy
    # towards the better move at the training split's clear positions, weighted `aux_coef`.
    init_from: str = ""
    init_belief_from: str = ""
    aux_data: list[str] = field(default_factory=list)
    aux_coef: float = 0.0
    aux_batch: int = 512
    device: str = "auto"
    model: M.ModelConfig = field(default_factory=M.ModelConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    scenario_dir: str = ""

    opponent_mode: str = "pfsp"
    opponent_dir: str = ""
    opponent_update_every: int = 10

    @staticmethod
    def from_dict(d: dict) -> TrainConfig:
        d = dict(d)
        d["model"] = M.ModelConfig.from_dict(d["model"])
        d["ppo"] = PPOConfig(**d["ppo"])
        return TrainConfig(**d)


def pick_device(name: str) -> torch.device:
    if name == "auto":
        name = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _chunks(items: list, n: int) -> list[list]:
    k = -(-len(items) // n)
    return [items[i:i + k] for i in range(0, len(items), k)]


class Trainer:
    def __init__(self, cfg: TrainConfig, resume: bool = False, log=print):
        self.cfg, self.log = cfg, log
        self.dir = Path(cfg.run)
        (self.dir / "pool").mkdir(parents=True, exist_ok=True)
        self.device = pick_device(cfg.device)
        self.seeded = supports_seed()
        torch.manual_seed(cfg.seed)
        self.rng = np.random.default_rng(cfg.seed)
        latest = self.dir / "latest.pt"
        fresh = not (resume and latest.exists())
        if fresh and cfg.init_from:
            from hand_scope.rl import farm
            student = farm.init_student(cfg.init_from, cfg.model, cfg.init_belief_from or None)
            cfg.model = student.cfg  # the source's architecture, this run's belief mode
            self.model = student.to(self.device).eval()
            self.log(f"student ({cfg.model.belief}) from {cfg.init_from}"
                     + (f", belief net from {cfg.init_belief_from}" if cfg.init_belief_from else ""))
        else:
            self.model = M.PolicyNet(cfg.model).to(self.device).eval()
        self.opt = torch.optim.Adam(self.model.parameters(), lr=cfg.ppo.lr, eps=1e-5)
        self.iteration = self.steps = self.games = 0
        self.pool: list[dict] = []  # {"path", "iteration", "score": learner win-rate EMA}
        self._ready = None  # a collected rollout waiting for its update
        self.aux = None  # (Flat, targets): harvested positions for the imitation loss
        self.rng = np.random.default_rng(cfg.seed)

        if not fresh:
            ck = torch.load(latest, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ck["model"])
            self.opt.load_state_dict(ck["optimizer"])
            self.iteration, self.steps, self.games = ck["iteration"], ck["steps"], ck["games"]
            self.pool = ck["pool"]
            self.rng.bit_generator.state = ck["rng"]
            torch.set_rng_state(ck["torch_rng"].cpu())
            self.log(f"resumed {self.dir} at iteration {self.iteration}")
        else:
            if resume:
                self.log(f"nothing to resume in {self.dir}; starting fresh")
            (self.dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
            self._snapshot()
        if not self.seeded:
            self.log("note: shipped engine, games are unseeded (build the engine and set CABT_LIB to seed them)")
        if cfg.aux_data and cfg.aux_coef > 0:
            from hand_scope.rl import farm
            games = farm.labelled(farm.read_harvest(cfg.aux_data), "train")
            encs, targets, _ = farm.replay_positions(self.model, games)
            if not encs:
                raise ValueError(f"no labelled training positions in {cfg.aux_data}")
            self.aux = (Flat.stack(encs), targets)
            self.log(f"imitation: {len(targets)} harvested positions from {len(games)} games, coef {cfg.aux_coef}")

        self.progressive_opponents = {}

        if cfg.opponent_mode not in ("pfsp", "progressive"):
            raise ValueError(
                f"Unknown opponent mode: {cfg.opponent_mode}"
            )

        if cfg.opponent_mode == "progressive":
            if not cfg.opponent_dir:
                raise ValueError("opponent_dir is required")

            if cfg.opponent_update_every <= 0:
                raise ValueError(
                    "opponent_update_every must be positive"
                )

            if cfg.self_play != 0:
                raise ValueError(
                    "Progressive mode requires self_play=0"
                )

            opponent_dir = Path(cfg.opponent_dir)

            for iteration in range(
                0, cfg.iterations, cfg.opponent_update_every
            ):
                path = (
                    opponent_dir / f"it{iteration:05d}.pt"
                ).resolve()

                if not path.is_file():
                    raise FileNotFoundError(
                        f"Missing opponent checkpoint: {path}"
                    )

                self.progressive_opponents[iteration] = str(path)

            self.log(
                f"Progressive opponents: "
                f"{len(self.progressive_opponents)} checkpoints, "
                f"update every {cfg.opponent_update_every} iterations"
            )

        self.scenario_paths = []

        if cfg.scenario_dir:
            self.scenario_paths = sorted(
                str(p.resolve())
                for p in Path(cfg.scenario_dir).glob("*.json*")
                if p.is_file()
            )

            if not self.scenario_paths:
                raise ValueError(
                    f"No scenarios found in {cfg.scenario_dir}"
                )

            self.log(
                f"Endgame training: "
                f"{len(self.scenario_paths)} scenarios"
            )
    # -- pool --------------------------------------------------------------

    def _snapshot(self) -> None:
        path = self.dir / "pool" / f"it{self.iteration:05d}.pt"
        M.save(path, self.model, iteration=self.iteration, deck=DECK)
        self.pool.append({"path": str(path), "iteration": self.iteration, "score": 0.5})

    def _sample_opponents(self, n: int) -> list[str]:
        if self.cfg.opponent_mode == "progressive":
            interval = self.cfg.opponent_update_every

            rollout_iteration = self._round

            opponent_iteration = (
                (rollout_iteration - 1) // interval
            ) * interval

            path = self.progressive_opponents[
                opponent_iteration
            ]

            return [path] * n

        scores = np.array(
            [p["score"] for p in self.pool]
        )

        w = (
            (1 - scores) ** self.cfg.pfsp_power
            + 1e-3
        )

        picks = self.rng.choice(
            len(self.pool),
            size=n,
            p=w / w.sum(),
        )

        selfplay = (
            self.rng.random(n) < self.cfg.self_play
        )

        return [
            SELF if s else self.pool[i]["path"]
            for i, s in zip(picks, selfplay)
        ]

    # -- one iteration -----------------------------------------------------

    def _submit_rollout(self) -> None:
        cfg = self.cfg
        n = cfg.workers * cfg.games_per_worker

        self._round = getattr(
            self, "_round", self.iteration
        ) + 1

        base = (
            (cfg.seed + 1) * 10**12
            + self._round * 10**5
        )

        games = []

        for i, opp in enumerate(
            self._sample_opponents(n)
        ):
            scenario_path = None

            if self.scenario_paths:
                idx = int(
                    self.rng.integers(
                        len(self.scenario_paths)
                    )
                )
                scenario_path = self.scenario_paths[idx]

            games.append(
                RolloutGame(
                    seed=base + i // 2 if self.seeded else None,
                    seat=i % 2,
                    opponent=opp,
                    scenario_path=scenario_path,
                )
            )

        gen_base = int(self.rng.integers(2**62))
        weights = weights_bytes(self.model)

        self.workers.submit(
            "rollout",
            [
                (weights, chunk, gen_base + k)
                for k, chunk in enumerate(
                    _chunks(games, cfg.workers)
                )
            ],
        )

    def _collect_rollout(self) -> tuple[dict, list[tuple[str, float, int]]]:
        results = self.workers.collect()
        parts = [r["data"] for r in results if r["data"]["obs"] is not None]
        data = {"obs": Flat.concat([p["obs"] for p in parts])}
        for k in ("actions", "logps", "values", "rewards", "dones"):
            data[k] = np.concatenate([p[k] for p in parts])
        for k in ("phi", "phi_next"):  # prize potentials (prize shaping)
            if all(k in p for p in parts):
                data[k] = np.concatenate([p[k] for p in parts])
        for k in ("belief", "belief_prior", "belief_prior_hist"):
            data[k] = np.concatenate([p[k] for p in parts]) if all(p.get(k) is not None for p in parts) else None
        return data, [o for r in results for o in r["outcomes"]]

    def _update_pool_scores(self, outcomes: list[tuple[str, float, int]]) -> dict:
        by_path = {p["path"]: p for p in self.pool}
        vs_pool = [s for opp, s, _ in outcomes if opp != SELF]
        for opp, score, _ in outcomes:
            if opp in by_path:
                p = by_path[opp]
                p["score"] += self.cfg.pool_ema * (score - p["score"])
        if self.cfg.opponent_mode == "progressive":
            newest = outcomes[0][0]
        else:
            newest = self.pool[-1]["path"]
        vs_newest = [s for opp, s, _ in outcomes if opp == newest]
        return {
            "train_winrate_pool": float(np.mean(vs_pool)) if vs_pool else None,
            "train_winrate_newest": float(np.mean(vs_newest)) if vs_newest else None,
            "game_decisions": float(np.mean([d for _, _, d in outcomes])),
            "progressive_opponent": (
                Path(newest).stem
                if self.cfg.opponent_mode == "progressive"
                else None
            ),
        }

    def evaluate(self) -> dict:
        """Greedy games against the frozen opponents, seeded as in scripts/arena.py."""
        weights = weights_bytes(self.model)
        out = {}
        for opp in self.cfg.eval_opponents:
            games = [EvalGame(i // 2 if self.seeded else None, i % 2, 2 * i + 1) for i in range(self.cfg.eval_games)]
            chunks = _chunks(games, len(self.workers))
            games = [g for r in self.workers.map("evaluate", [(weights, opp, c) for c in chunks]) for g in r]
            wr = float(np.mean([s for s, _ in games]))
            out[f"eval/{opp}"] = wr
            out[f"eval/{opp}_ci"] = list(wilson(wr, len(games)))
            out[f"deckout/{opp}"] = float(np.mean([d for _, d in games]))  # share of games lost to deck-out
        return out

    def _next_batch(self) -> tuple[dict, list[tuple[str, float, int]]]:
        if self._ready is not None:
            batch, self._ready = self._ready, None
            return batch
        if not self.workers.busy:
            self._submit_rollout()
        return self._collect_rollout()

    def step(self) -> dict:
        cfg = self.cfg
        t0 = time.perf_counter()
        data, outcomes = self._next_batch()
        t1 = time.perf_counter()
        if cfg.overlap and self.iteration + 1 < cfg.iterations:
            self._submit_rollout()  # played with the pre-update weights

        rewards = data["rewards"]
        if cfg.prize_shaping and "phi" in data:
            rewards = rewards + cfg.prize_shaping * (cfg.ppo.gamma * data["phi_next"] - data["phi"])
        adv, ret = gae(rewards, data["values"], data["dones"], cfg.ppo.gamma, cfg.ppo.lam)
        stats = update(self.model, self.opt, data["obs"], data["actions"], data["logps"], adv, ret,
                       cfg.ppo, self.device, self.rng, belief=data["belief"],
                       aux=self.aux, aux_coef=cfg.aux_coef, aux_batch=cfg.aux_batch)
        if data["belief"] is not None:
            stats["belief_prior_loss"] = B.bce(data["belief_prior"], data["belief"])
            stats["belief_prior_hist_loss"] = B.bce(data["belief_prior_hist"], data["belief"])
        t2 = time.perf_counter()

        self.iteration += 1
        n_steps = len(data["actions"])
        self.steps += n_steps
        self.games += len(outcomes)
        metrics = {
            "iteration": self.iteration,
            "steps": self.steps,
            "games": self.games,
            "iter_steps": n_steps,
            "wait_s": t1 - t0,  # waiting on rollouts
            "update_s": t2 - t1,
            "steps_per_s": n_steps / (t2 - t0),
            "pool_size": len(self.pool),
            **self._update_pool_scores(outcomes),
            **stats,
        }
        if self.iteration % cfg.snapshot_every == 0:
            self._snapshot()
        self._save()
        self._write(metrics)
        return metrics

    def eval_row(self) -> dict:
        """Evaluate the current weights and log a metrics row of its own."""
        if self.workers.busy:  # finish the overlapped rollout; the next step uses it
            self._ready = self._collect_rollout()
        t = time.perf_counter()
        row = {"iteration": self.iteration, "steps": self.steps, **self.evaluate(),
               "eval_s": time.perf_counter() - t}
        self._write(row)
        return row

    def _write(self, row: dict) -> None:
        with open(self.dir / "metrics.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")

    def _save(self) -> None:
        tmp = self.dir / "latest.pt.tmp"
        torch.save({
            "model": {k: v.cpu() for k, v in self.model.state_dict().items()},
            "config": asdict(self.cfg.model),
            "deck": DECK,
            "deck_name": DECK_NAME,
            "optimizer": self.opt.state_dict(),
            "iteration": self.iteration,
            "steps": self.steps,
            "games": self.games,
            "pool": self.pool,
            "rng": self.rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
        }, tmp)
        tmp.replace(self.dir / "latest.pt")

    def run(self) -> None:
        cfg = self.cfg
        self.log(f"training {self.dir} on {self.device}, {cfg.workers} workers x "
                 f"{cfg.games_per_worker} games per iteration, overlap {'on' if cfg.overlap else 'off'}")
        with WorkerPool(cfg.workers, asdict(cfg.model)) as self.workers:
            while self.iteration < cfg.iterations:
                self.log(format_step(self.step()))
                if cfg.eval_every and self.iteration % cfg.eval_every == 0:
                    self.log(format_eval(self.eval_row()))


def format_step(m: dict) -> str:
    def f(v):
        return "-" if v is None else f"{v:.3f}"

    return (f"it {m['iteration']:4d}  steps {m['steps']:>11,}  {m['steps_per_s']:6.0f} sps  "
            f"wait {m['wait_s']:4.1f}s upd {m['update_s']:4.1f}s  "
            f"wr pool {f(m['train_winrate_pool'])} newest {f(m['train_winrate_newest'])}  "
            f"ent {m['entropy']:.3f} kl {m['approx_kl']:.4f} clip {m['clip_frac']:.3f} "
            f"vloss {m['value_loss']:.3f} ev {m['explained_var']:.2f}  len {m['game_decisions']:.0f}"
            + (f"  belief {m['belief_loss']:.4f} (counter {m['belief_prior_loss']:.4f}, "
               f"with history {m['belief_prior_hist_loss']:.4f})"
               if m.get("belief_loss") is not None else "")
            + (f"  aux {m['aux_loss']:.3f} acc {m['aux_acc']:.2f}" if m.get("aux_loss") is not None else "")
            + (f"  gpu {m['gpu_mem_gib']:.1f}G" if m.get("gpu_mem_gib") is not None else "")
            + (
                f" opp {m['progressive_opponent']}"
                if m.get("progressive_opponent")
                else ""
            ))


def format_eval(m: dict) -> str:
    parts = []
    for k, v in m.items():
        if k.startswith("eval/") and not k.endswith("_ci"):
            opp = k.removeprefix("eval/")
            part = f"vs {opp} {v:.1%} [{m[k + '_ci'][0]:.1%}, {m[k + '_ci'][1]:.1%}]"
            if m.get(f"deckout/{opp}"):
                part += f" (deck-out losses {m[f'deckout/{opp}']:.1%})"
            parts.append(part)
    return f"      eval @ it {m['iteration']}: " + "  ".join(parts) + f"  ({m['eval_s']:.1f}s)"
