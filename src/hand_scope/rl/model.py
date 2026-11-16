"""Actor-critic network: a small transformer over [global, board, options].

The global token's output is the hidden vector `h` (value head, belief head).
Each option token's output is scored to a logit, so the policy is a softmax over
exactly the legal options the engine offered.

With `events` > 0, the seat's most recent public events (`features.History`)
join the sequence as tokens after the options. Runs arm1-ev-s0 / arm2-ev-s0
used 32; it diluted the policy's attention more than it informed it, so new
runs default to 0 and give the history to the belief net instead.

`belief` selects the arm (see plan.md):
  - "none" (arm 1): no belief module.
  - "aux" (arm 2): a belief head on `h` predicts the opponent's hidden hand and
    prizes (`rl/belief.py`). It is trained as an auxiliary loss only; the policy
    never sees its output, so any effect comes through what the loss teaches `h`.
  - "input": the same shared head, with its probabilities, detached, appended
    to every option token (the first take on arm 3; superseded by "net").
  - "net" (arm 3): a separate, smaller belief net reads the state and the last
    `belief_events` public events and predicts the same facts, trained only on
    the belief loss. Its probabilities, detached, are projected into the policy
    net's global token, so both the policy and the value head can use them.
    Detaching keeps it an honest predictor: the policy loss cannot bend it.
  - "counter" (arm 4): the same input slot gets the hand-coded card counter
    with memory (`belief.counter_prior` with `HandTracker`) instead. No learning.
  - "oracle" (arm 5a): the same input slot gets the true facts (the opponent's
    actual hand and prizes, read from the engine). An upper bound on what a
    perfect belief is worth; it can only play inside this harness.
  - "oracle_value" (arm 5b): the true facts go to the value head only (added to
    `h` after the encoder), an asymmetric actor-critic: the policy never sees
    them, so the trained policy plays real matches. At play time, without an
    oracle, the value head gets zeros (its output is not used to choose moves).

With `belief_to_options` (net, counter and oracle only), the belief input is also projected,
by its own linear layer, and added to every option token before the encoder. Without it the
option tokens, whose outputs are the logits, see the belief only by attending to the global
token; with it the belief sits in each option's own residual stream, so every layer's
per-token feed-forward can combine it with what the option is (an option x belief interaction
with no attention step in between), while the global token keeps its copy for the value head.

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

BELIEF_MODES = ("none", "aux", "input", "net", "counter", "oracle", "oracle_value")
BELIEF_INPUT = ("net", "counter", "oracle")  # modes that feed probabilities into the global token
BELIEF_ORACLE = ("oracle", "oracle_value")  # modes that read the true facts from the engine
BELIEF_LEARNED = ("aux", "input", "net")  # modes trained on belief labels


@dataclass
class ModelConfig:
    d: int = 128
    layers: int = 3
    heads: int = 4
    ff: int = 256
    pointer: bool = True
    belief: str = "none"  # none (arm 1), aux (2), net (3), counter (4), oracle (5a), oracle_value (5b); input: old arm 3
    events: int = 0  # public events per decision as extra policy tokens (0 = state only)
    belief_d: int = 64  # belief net ("net") width
    belief_layers: int = 2
    belief_events: int = F.N_EVENTS  # public events the belief net reads
    belief_to_options: bool = False  # also add the belief input to every option token (net/counter/oracle)

    def __post_init__(self) -> None:
        if self.belief not in BELIEF_MODES:
            raise ValueError(f"belief must be one of {BELIEF_MODES}, not {self.belief!r}")
        if self.events < 0 or self.belief_events < 0:
            raise ValueError("events must be >= 0")
        if self.belief_to_options and self.belief not in BELIEF_INPUT:
            raise ValueError(f"belief_to_options needs a belief input mode {BELIEF_INPUT}, not {self.belief!r}")

    @staticmethod
    def from_dict(d: dict) -> ModelConfig:
        """Configs saved before `pointer` existed describe the slot-embedding model; before
        `belief`, a model without a belief head; before `events`, a model that sees only the
        current state."""
        return ModelConfig(**{"pointer": False, "belief": "none", "events": 0, **d})


class EventEmbed(nn.Module):
    """Event rows (`features.History`) as tokens of width d; card embeddings are passed in
    so a net can share them with its other tokens."""

    def __init__(self, d: int, n: int):
        super().__init__()
        self.n = n
        self.num = nn.Linear(F.EVENT_DIM, d)
        self.etype = nn.Embedding(F.N_EVENT_TYPES, d)
        self.side = nn.Embedding(3, d)
        self.src = nn.Embedding(F.N_AREAS, d)
        self.dst = nn.Embedding(F.N_AREAS, d)
        self.age = nn.Embedding(n, d)
        self.kind = nn.Parameter(torch.randn(d) * 0.02)

    def forward(self, b: dict, card: nn.Embedding, card2: nn.Embedding, attack: nn.Embedding) -> torch.Tensor:
        ec = b["ev_cat"]
        age = ec[..., 7]
        valid = b["ev_mask"] & (age < self.n)  # a net reading fewer events than the history holds
        tok = (self.num(b["ev_num"]) + self.etype(ec[..., 0]) + self.side(ec[..., 1]) + card(ec[..., 2])
               + card2(ec[..., 3]) + self.src(ec[..., 4]) + self.dst(ec[..., 5]) + attack(ec[..., 6])
               + self.age(age.clamp(max=self.n - 1)) + self.kind)
        return tok, valid


class BeliefNet(nn.Module):
    """Arm 3's belief module: its own small transformer over [global, board, events] that
    predicts the opponent's hidden hand and prizes (`N_BELIEF` logits)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.belief_d
        self.card = nn.Embedding(F.N_CARDS, d, padding_idx=0)
        self.card2 = nn.Embedding(F.N_CARDS, d, padding_idx=0)
        self.attack = nn.Embedding(F.N_ATTACK_BUCKETS, d, padding_idx=0)
        self.glob_in = nn.Linear(F.GLOBAL_DIM, d)
        self.stadium = nn.Embedding(F.N_CARDS, d, padding_idx=0)
        self.board_in = nn.Linear(F.BOARD_DIM, d)
        self.role = nn.Embedding(4, d)
        self.kind = nn.Parameter(torch.randn(2, d) * 0.02)
        self.events = EventEmbed(d, cfg.belief_events) if cfg.belief_events else None
        layer = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, cfg.belief_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, N_BELIEF))

    def forward(self, b: dict[str, torch.Tensor]) -> torch.Tensor:
        glob = self.glob_in(b["glob_num"]) + self.stadium(b["glob_cat"][:, 4]) + self.kind[0]
        bc, slot = b["board_cat"], b["board_slot"]
        board = (self.board_in(b["board_num"]) + self.card(bc[..., 0]) + self.card2(bc[..., 1])
                 + self.role(2 * (slot // F.SIDE_SLOTS) + (slot % F.SIDE_SLOTS != 0).long()) + self.kind[1])
        tokens = [glob[:, None], board]
        valid = [torch.ones_like(b["board_mask"][:, :1]), b["board_mask"]]
        if self.events is not None:
            ev, ev_valid = self.events(b, self.card, self.card2, self.attack)
            tokens.append(ev)
            valid.append(ev_valid)
        x = self.norm(self.encoder(torch.cat(tokens, 1), src_key_padding_mask=~torch.cat(valid, 1)))
        return self.out(x[:, 0]).float()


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
        self.value = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
        nn.init.zeros_(self.policy[-1].weight)
        nn.init.zeros_(self.policy[-1].bias)
        if cfg.belief in ("aux", "input"):
            self.belief_head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, N_BELIEF))
        if cfg.belief in BELIEF_INPUT or cfg.belief == "oracle_value":
            self.belief_in = nn.Linear(N_BELIEF, d)
        if cfg.belief_to_options:
            self.belief_opt = nn.Linear(N_BELIEF, d)  # its own projection, added to each option token
        if cfg.belief == "net":
            self.belief_net = BeliefNet(cfg)
        self._belief_logits: torch.Tensor | None = None

    @property
    def history_len(self) -> int:
        """Events per decision any part of the model reads (the `History` window to keep)."""
        return max(self.cfg.events, self.cfg.belief_events if self.cfg.belief == "net" else 0)

    def belief_logits(self, h: torch.Tensor) -> torch.Tensor:
        """The trainable belief logits of the last forward pass (`h` is that pass's hidden vector)."""
        if self.cfg.belief == "net":
            return self._belief_logits
        return self.belief_head(h)

    def forward(self, b: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (logits [B, n] with -inf on padding, value [B] in (-1, 1), h [B, d]).
        The trainable belief logits are `belief_logits(h)`, for the caller that trains them."""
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

        if self.cfg.belief in BELIEF_INPUT:
            if self.cfg.belief == "net":
                self._belief_logits = self.belief_net(b)
                p = torch.sigmoid(self._belief_logits).detach()
            else:
                p = b["belief_input"]
            glob = glob + self.belief_in(p.to(glob.dtype))
            if self.cfg.belief_to_options:
                opts = opts + self.belief_opt(p.to(opts.dtype))[:, None]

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
        if self.cfg.belief == "oracle_value":
            p = b.get("belief_input")
            p = torch.zeros(len(h), N_BELIEF, device=h.device) if p is None else p
            value = torch.tanh(self.value(h + self.belief_in(p.to(h.dtype))).squeeze(-1).float())
        else:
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
    deck = ckpt.get("deck")
    if deck is not None and tuple(sorted(set(deck))) != F.CARD_IDS:
        raise ValueError(f"{path} was trained on another deck (card types {len(set(deck))}); this process "
                         f"encodes {len(F.CARD_IDS)} types: set HAND_SCOPE_DECK to the checkpoint's deck")
    model = PolicyNet(ModelConfig.from_dict(ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model
