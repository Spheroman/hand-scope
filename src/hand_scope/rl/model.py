"""Actor-critic network: a small transformer over [global, board, options].

The global token's output is the hidden vector `h` (value head, and later the
belief head). Each option token's output is scored to a logit, so the policy is
a softmax over exactly the legal options the engine offered.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from hand_scope.rl import features as F


@dataclass
class ModelConfig:
    d: int = 128
    layers: int = 3
    heads: int = 4
    ff: int = 256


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
        self.slot = nn.Embedding(F.N_SLOTS, d)

        self.opt_in = nn.Linear(F.OPTION_DIM, d)
        self.opt_type = nn.Embedding(F.N_OPTION_TYPES, d)
        self.src_slot = nn.Embedding(F.N_SLOTS + 1, d, padding_idx=0)
        self.tgt_slot = nn.Embedding(F.N_SLOTS + 1, d, padding_idx=0)
        self.area = nn.Embedding(F.N_AREAS, d)
        self.attack = nn.Embedding(F.N_ATTACK_BUCKETS, d, padding_idx=0)

        self.kind = nn.Parameter(torch.randn(3, d) * 0.02)  # global / board / option token
        layer = nn.TransformerEncoderLayer(d, cfg.heads, cfg.ff, dropout=0.0, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, cfg.layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

        self.policy = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
        self.value = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
        nn.init.zeros_(self.policy[-1].weight)
        nn.init.zeros_(self.policy[-1].bias)

    def forward(self, b: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (logits [B, n] with -inf on padding, value [B] in (-1, 1), h [B, d])."""
        gc = b["glob_cat"]
        glob = (self.glob_in(b["glob_num"]) + self.sel_type(gc[:, 0]) + self.sel_ctx(gc[:, 1])
                + self.effect(gc[:, 2]) + self.ctx_card(gc[:, 3]) + self.stadium(gc[:, 4])
                + self.stadium_owner(gc[:, 5]) + self.kind[0])

        bc = b["board_cat"]
        board = self.board_in(b["board_num"]) + self.card(bc[..., 0]) + self.card2(bc[..., 1]) + self.slot(b["board_slot"]) + self.kind[1]

        oc = b["opt_cat"]
        opts = (self.opt_in(b["opt_num"]) + self.opt_type(oc[..., 0]) + self.card(oc[..., 1]) + self.card2(oc[..., 2])
                + self.src_slot(oc[..., 3]) + self.tgt_slot(oc[..., 4]) + self.area(oc[..., 5])
                + self.attack(oc[..., 6]) + self.kind[2])

        x = torch.cat([glob[:, None], board, opts], dim=1)
        valid = torch.cat([torch.ones_like(b["board_mask"][:, :1]), b["board_mask"], b["opt_mask"]], dim=1)
        x = self.norm(self.encoder(x, src_key_padding_mask=~valid))

        h = x[:, 0]
        n_board = board.shape[1]
        logits = self.policy(x[:, 1 + n_board:]).squeeze(-1).float()
        logits = logits.masked_fill(~b["opt_mask"], float("-inf"))
        value = torch.tanh(self.value(h).squeeze(-1).float())
        return logits, value, h


def to_torch(batch: dict[str, np.ndarray], device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in batch.items()}


def save(path, model: PolicyNet, **extra) -> None:
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"model": state, "config": asdict(model.cfg), **extra}, path)


def load(path, device: str = "cpu") -> PolicyNet:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = PolicyNet(ModelConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model
