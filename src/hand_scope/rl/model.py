"""Actor-critic network: a small transformer over [global, board, options].

The global token's output is the hidden vector `h` (value head, belief head).
Each option token's output is scored to a logit, so the policy is a softmax over
exactly the legal options the engine offered.

With `events` > 0 (32 for new runs), the seat's most recent public events
(`features.History`) join the sequence as tokens after the options, so the
encoder sees the game's history and not only the current state.

`belief` selects the arm (see plan.md):
  - "none" (arm 1): no belief head.
  - "aux" (arm 2): a belief head on `h` predicts the opponent's hidden hand and
    prizes (`rl/belief.py`). It is trained as an auxiliary loss only; the policy
    never sees its output, so any effect comes through what the loss teaches `h`.
  - "input" (arm 3): the same head, and its probabilities, detached, are also
    appended to every option token before the policy head scores it. Detaching
    keeps the head an honest predictor: the policy loss cannot bend it.

With `pointer` (the default for new runs), positions carry no meaning, as at a
real table: board tokens know only whose Pokémon it is and whether it is active,
option features that are only indices (hand, deck or bench position, place in
the engine's option list) are dropped, and an option that refers to a Pokémon in
play (attach to it, evolve it, use its ability, gust it, place damage on it)
gets that Pokémon's token added in. The model is then indifferent to bench
order, and "attach to this Munkidori" carries what that Munkidori already has.

Without it (`pointer=False`, every checkpoint from before the switch), each of
the 18 board slots has its own embedding and options name their target by slot.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from hand_scope.rl import features as F
from hand_scope.rl.belief import N_BELIEF

BELIEF_MODES = ("none", "aux", "input")


@dataclass
class ModelConfig:
    d: int = 128
    layers: int = 3
    heads: int = 4
    ff: int = 256
    pointer: bool = True
    belief: str = "none"  # none (arm 1), aux (arm 2), input (arm 3)
    events: int = F.N_EVENTS  # public events per decision as extra tokens (0 = state only)

    def __post_init__(self) -> None:
        if self.belief not in BELIEF_MODES:
            raise ValueError(f"belief must be one of {BELIEF_MODES}, not {self.belief!r}")
        if self.events < 0:
            raise ValueError("events must be >= 0")

    @staticmethod
    def from_dict(d: dict) -> ModelConfig:
        """Configs saved before `pointer` existed describe the slot-embedding model; before
        `belief`, a model without a belief head; before `events`, a model that sees only the
        current state."""
        return ModelConfig(**{"pointer": False, "belief": "none", "events": 0, **d})


class PolicyNet(nn.Module):
    def __init__(self, cfg: ModelConfig = ModelConfig()):
        super().__init__()
        self.cfg = cfg
        d = cfg.d
        self.card = nn.Embedding(F.N_CARDS, d, padding_idx=0)
        self.card2 = nn.Embedding(F.N_CARDS, d, padding_idx=0)  # second card role (tool, option target)

        self.glob_in = nn.Linear(F.GLOBAL_DIM, d)
        self.sel_type = nn.Embedding(F.N_SELECT_TYPES, d)
        self.sel_ctx = nn.Embedding(F.N_CONTEXTS, d)
        self.effect = nn.Embedding(F.N_CARDS, d, padding_idx=0)
        self.ctx_card = nn.Embedding(F.N_CARDS, d, padding_idx=0)
        self.stadium = nn.Embedding(F.N_CARDS, d, padding_idx=0)
        self.stadium_owner = nn.Embedding(3, d)

        self.board_in = nn.Linear(F.BOARD_DIM, d)
        self.opt_in = nn.Linear(F.OPTION_DIM, d)
        self.opt_type = nn.Embedding(F.N_OPTION_TYPES, d)
        if cfg.pointer:
            self.role = nn.Embedding(4, d)  # mine / opponent's x active / bench
            self.src_ptr = nn.Linear(d, d, bias=False)  # the Pokemon an option acts on or with
            self.tgt_ptr = nn.Linear(d, d, bias=False)  # the Pokemon an attach / evolve lands on
            keep = torch.ones(F.OPTION_DIM)
            keep[list(F.OPTION_POSITION_COLS)] = 0
            self.register_buffer("opt_keep", keep, persistent=False)
        else:
            self.slot = nn.Embedding(F.N_SLOTS, d)
            self.src_slot = nn.Embedding(F.N_SLOTS + 1, d, padding_idx=0)
            self.tgt_slot = nn.Embedding(F.N_SLOTS + 1, d, padding_idx=0)
        self.area = nn.Embedding(F.N_AREAS, d)
        self.attack = nn.Embedding(F.N_ATTACK_BUCKETS, d, padding_idx=0)

        self.kind = nn.Parameter(torch.randn(3, d) * 0.02)  # global / board / option token
        if cfg.events:
            self.ev_in = nn.Linear(F.EVENT_DIM, d)
            self.ev_type = nn.Embedding(F.N_EVENT_TYPES, d)
            self.ev_side = nn.Embedding(3, d)
            self.ev_from = nn.Embedding(F.N_AREAS, d)
            self.ev_to = nn.Embedding(F.N_AREAS, d)
            self.ev_age = nn.Embedding(cfg.events, d)
            self.kind_event = nn.Parameter(torch.randn(d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, cfg.heads, cfg.ff, dropout=0.0, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, cfg.layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

        policy_in = d + (N_BELIEF if cfg.belief == "input" else 0)
        self.policy = nn.Sequential(nn.Linear(policy_in, d), nn.ReLU(), nn.Linear(d, 1))
        if cfg.belief != "none":
            self.belief_head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, N_BELIEF))
        self.value = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
        nn.init.zeros_(self.policy[-1].weight)
        nn.init.zeros_(self.policy[-1].bias)

    def forward(self, b: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (logits [B, n] with -inf on padding, value [B] in (-1, 1), h [B, d]).
        The belief logits are `belief_head(h)`, computed by the caller that trains them."""
        gc = b["glob_cat"]
        glob = (self.glob_in(b["glob_num"]) + self.sel_type(gc[:, 0]) + self.sel_ctx(gc[:, 1])
                + self.effect(gc[:, 2]) + self.ctx_card(gc[:, 3]) + self.stadium(gc[:, 4])
                + self.stadium_owner(gc[:, 5]) + self.kind[0])

        bc, oc = b["board_cat"], b["opt_cat"]
        board = self.board_in(b["board_num"]) + self.card(bc[..., 0]) + self.card2(bc[..., 1]) + self.kind[1]
        opt_num = b["opt_num"] * self.opt_keep if self.cfg.pointer else b["opt_num"]
        opts = (self.opt_in(opt_num) + self.opt_type(oc[..., 0]) + self.card(oc[..., 1]) + self.card2(oc[..., 2])
                + self.area(oc[..., 5]) + self.attack(oc[..., 6]) + self.kind[2])
        if self.cfg.pointer:
            slot = b["board_slot"]
            board = board + self.role(2 * (slot // F.SIDE_SLOTS) + (slot % F.SIDE_SLOTS != 0).long())
            opts = opts + self.src_ptr(_gather(board, b["opt_src_pos"])) + self.tgt_ptr(_gather(board, b["opt_tgt_pos"]))
        else:
            board = board + self.slot(b["board_slot"])
            opts = opts + self.src_slot(oc[..., 3]) + self.tgt_slot(oc[..., 4])

        tokens = [glob[:, None], board, opts]
        valid = [torch.ones_like(b["board_mask"][:, :1]), b["board_mask"], b["opt_mask"]]
        if self.cfg.events:
            ec = b["ev_cat"]
            tokens.append(self.ev_in(b["ev_num"]) + self.ev_type(ec[..., 0]) + self.ev_side(ec[..., 1])
                          + self.card(ec[..., 2]) + self.card2(ec[..., 3]) + self.ev_from(ec[..., 4])
                          + self.ev_to(ec[..., 5]) + self.attack(ec[..., 6])
                          + self.ev_age(ec[..., 7].clamp(max=self.cfg.events - 1)) + self.kind_event)
            valid.append(b["ev_mask"])
        x, valid = torch.cat(tokens, dim=1), torch.cat(valid, dim=1)
        x = self.norm(self.encoder(x, src_key_padding_mask=~valid))

        h = x[:, 0]
        n_board = board.shape[1]
        opt_out = x[:, 1 + n_board:1 + n_board + opts.shape[1]]
        if self.cfg.belief == "input":
            belief = torch.sigmoid(self.belief_head(h)).detach().to(opt_out.dtype)
            opt_out = torch.cat([opt_out, belief[:, None].expand(-1, opt_out.shape[1], -1)], -1)
        logits = self.policy(opt_out).squeeze(-1).float()
        logits = logits.masked_fill(~b["opt_mask"], float("-inf"))
        value = torch.tanh(self.value(h).squeeze(-1).float())
        return logits, value, h


def _gather(board: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """board [B, nb, d], pos [B, n] (-1 = none) -> [B, n, d], zeros where pos is -1."""
    picked = torch.gather(board, 1, pos.clamp(min=0)[..., None].expand(-1, -1, board.shape[-1]))
    return picked * (pos >= 0)[..., None].to(picked.dtype)


def to_torch(batch: dict[str, np.ndarray], device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in batch.items()}


def save(path, model: PolicyNet, **extra) -> None:
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"model": state, "config": asdict(model.cfg), **extra}, path)


def load(path, device: str = "cpu") -> PolicyNet:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = PolicyNet(ModelConfig.from_dict(ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model
