"""PPO: advantages and the clipped update."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from hand_scope.rl.features import Flat
from hand_scope.rl import model as M
from hand_scope.rl.model import PolicyNet, to_torch


@dataclass
class PPOConfig:
    gamma: float = 0.995
    lam: float = 0.95
    lr: float = 3e-4
    epochs: int = 2
    minibatch: int = 4096
    clip: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    target_kl: float = 0.03  # stop the epoch loop early past this
    belief_coef: float = 0.3  # weight of the belief head's BCE (models with a belief head only)
    amp: bool = True  # bf16 autocast on MPS / CUDA


def gae(rewards: np.ndarray, values: np.ndarray, dones: np.ndarray, gamma: float, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """GAE over concatenated complete episodes (`dones` marks each last step)."""
    adv = np.zeros_like(values)
    last = 0.0
    for t in range(len(values) - 1, -1, -1):
        if dones[t]:
            next_value, last = 0.0, 0.0
        else:
            next_value = values[t + 1]
        delta = rewards[t] + gamma * next_value - values[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv, adv + values


def update(model: PolicyNet, opt: torch.optim.Optimizer, obs: Flat, actions: np.ndarray, old_logps: np.ndarray,
           advantages: np.ndarray, returns: np.ndarray, cfg: PPOConfig, device: torch.device,
           rng: np.random.Generator, belief: np.ndarray | None = None,
           aux: tuple[Flat, np.ndarray] | None = None, aux_coef: float = 0.0, aux_batch: int = 512) -> dict[str, float]:
    """One PPO update. With `belief` ([n, N_BELIEF] labels) and a model with a belief head,
    the loss adds `belief_coef` times the head's binary cross-entropy. `belief_loss` is
    averaged over the first epoch only, where each minibatch is scored before the model
    has trained on it.

    With `aux` (positions, target choice indices) and `aux_coef` > 0, every minibatch also adds
    `aux_coef` times the cross-entropy of the policy towards the targets on `aux_batch` positions
    sampled from `aux` (imitation of harvested better moves, `rl/farm.py`)."""
    train_belief = belief is not None and model.cfg.belief in M.BELIEF_LEARNED
    model.train()
    n = len(actions)
    stats: dict[str, list[float]] = {k: [] for k in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac")}
    belief_first_epoch: list[float] = []
    use_aux = aux is not None and aux_coef > 0 and len(aux[1]) > 0
    aux_losses: list[float] = []
    aux_accs: list[float] = []
    epochs_run = skipped = 0
    amp = cfg.amp and device.type in ("mps", "cuda")
    for _ in range(cfg.epochs):
        epochs_run += 1
        kls = []
        perm = rng.permutation(n)
        for start in range(0, n, cfg.minibatch):
            idx = perm[start:start + cfg.minibatch]
            if len(idx) < 2:
                # A lone leftover sample (n % minibatch == 1): its advantage std is
                # NaN, which once turned every weight into NaN. Skip it.
                continue
            b = to_torch(obs.padded(idx), device)
            act = torch.from_numpy(actions[idx]).to(device)
            old = torch.from_numpy(old_logps[idx]).to(device)
            adv = torch.from_numpy(advantages[idx]).to(device)
            ret = torch.from_numpy(returns[idx]).to(device)
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                logits, value, h = model(b)
                belief_logits = model.belief_logits(h) if train_belief else None
            logp_all = torch.log_softmax(logits, -1)
            logp = logp_all.gather(1, act[:, None]).squeeze(-1)
            p = logp_all.exp()
            entropy = -(p * logp_all.masked_fill(~b["opt_mask"], 0.0)).sum(-1).mean()

            ratio = (logp - old).exp()
            pg = -torch.min(ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv).mean()
            vf = 0.5 * (value - ret).pow(2).mean()
            loss = pg + cfg.vf_coef * vf - cfg.ent_coef * entropy
            if train_belief:
                target = torch.from_numpy(belief[idx]).to(device).float()
                bl = torch.nn.functional.binary_cross_entropy_with_logits(belief_logits.float(), target)
                loss = loss + cfg.belief_coef * bl
            if use_aux:
                a_obs, a_t = aux
                ai = rng.choice(len(a_t), size=min(aux_batch, len(a_t)), replace=False)
                ab = to_torch(a_obs.padded(ai), device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    a_logits, _, _ = model(ab)
                a_target = torch.from_numpy(a_t[ai]).to(device)
                ce = torch.nn.functional.cross_entropy(a_logits.float(), a_target)
                loss = loss + aux_coef * ce
            if not torch.isfinite(loss):
                # Never let one bad minibatch poison the weights; count it instead.
                skipped += 1
                continue

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            opt.step()

            with torch.no_grad():
                kl = ((ratio - 1) - (logp - old)).mean().item()
            kls.append(kl)
            stats["policy_loss"].append(pg.item())
            stats["value_loss"].append(vf.item())
            stats["entropy"].append(entropy.item())
            stats["approx_kl"].append(kl)
            stats["clip_frac"].append(((ratio - 1).abs() > cfg.clip).float().mean().item())
            if train_belief and epochs_run == 1:
                belief_first_epoch.append(bl.item())
            if use_aux:
                aux_losses.append(ce.item())
                aux_accs.append((a_logits.argmax(-1) == a_target).float().mean().item())
        if cfg.target_kl and kls and np.mean(kls) > cfg.target_kl:
            break
    model.eval()
    if device.type == "mps":
        # Minibatch shapes vary, and the MPS allocator caches a buffer per size;
        # without this the cache grows until the process runs out of memory.
        out_mem = torch.mps.driver_allocated_memory() / 2**30
        torch.mps.empty_cache()
    else:
        out_mem = None
    out = {k: float(np.mean(v)) for k, v in stats.items()}
    out["gpu_mem_gib"] = out_mem
    out["epochs"] = epochs_run
    out["skipped_minibatches"] = skipped  # non-finite loss; should stay 0
    if train_belief:
        out["belief_loss"] = float(np.mean(belief_first_epoch)) if belief_first_epoch else None
    if use_aux:
        out["aux_loss"] = float(np.mean(aux_losses)) if aux_losses else None
        out["aux_acc"] = float(np.mean(aux_accs)) if aux_accs else None  # on the batch it trains on
    # Value targets minus the rollout's value predictions are the advantages.
    var = np.var(returns)
    out["explained_var"] = float(1 - np.var(advantages) / var) if var > 0 else 0.0
    return out
