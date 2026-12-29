"""Liquid / continuous-time temporal encoder for the Blue factorized actor.

CfC-style (closed-form continuous-time) cell: hidden state decays with a
learned per-unit time constant and is driven by the current input.  When
``dt`` varies (event/observation age) the model can learn evidence staleness
decay; with constant ``dt=1`` it behaves like a gated RNN with explicit time
constants.

Research ablation (Liquid/CfC track) — not a claim of improved defense.
Interface matches FactorizedRNNAgent: forward(inputs, hidden_state) -> (flat, h).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from blue.policies.factorized import N_CMD, N_SLOTS, SLOT_EMB


class CfCCell(nn.Module):
    """Closed-form continuous-time cell with learned decay.

    h_new = ff(x,h) * (1 - exp(-dt/tau(x,h))) + h * exp(-dt/tau(x,h))
    """

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.ff = nn.Linear(input_size + hidden_size, hidden_size)
        self.time = nn.Linear(input_size + hidden_size, hidden_size)

    def forward(self, x: torch.Tensor, h: torch.Tensor,
                dt: torch.Tensor | float = 1.0) -> torch.Tensor:
        cat = torch.cat([x, h], dim=-1)
        ff = torch.tanh(self.ff(cat))
        tau = F.softplus(self.time(cat)) + 1e-3
        dt_t = torch.as_tensor(dt, dtype=x.dtype, device=x.device)
        if dt_t.ndim == 1:
            # One elapsed-time value per batch row -> broadcast over hidden.
            dt_t = dt_t.unsqueeze(-1)
        decay = torch.exp(-dt_t / tau)
        return ff * (1.0 - decay) + h * decay


class LiquidFactorizedAgent(nn.Module):
    """Factorized host/command actor with a CfC (liquid) temporal encoder.

    Same heads/composition as ``FactorizedRNNAgent`` but replaces GRU with a
    CfC cell.  dt defaults to 1.0 per step.
    """

    def __init__(self, input_shape, args):
        super().__init__()
        self.args = args
        self.n_agents = args.n_agents
        self.rtg_dim = int(getattr(args, "rtg_dim", 0) or 0)
        slot_width = input_shape - self.n_agents - self.rtg_dim
        assert slot_width % N_SLOTS == 0, (
            f"input {input_shape} with {self.n_agents} id dims and "
            f"{self.rtg_dim} RTG dims is not {N_SLOTS} slots wide")
        self.slot_feats = slot_width // N_SLOTS
        hidden = args.hidden_dim
        ctx = hidden + self.n_agents
        slot_emb = int(getattr(args, "slot_emb", SLOT_EMB) or SLOT_EMB)
        attn_heads = int(getattr(args, "attn_heads", 4) or 4)
        attn_ff = int(getattr(args, "attn_ff", 128) or 128)
        self.slot_emb = slot_emb

        self.fc1 = nn.Linear(input_shape, hidden)
        self.rnn = CfCCell(hidden, hidden)
        self.slot_enc = nn.Linear(self.slot_feats, slot_emb)
        self.host_head = nn.Linear(slot_emb + ctx, 1)
        self.cmd_head = nn.Linear(slot_emb + ctx, N_CMD)
        self.global_head = nn.Linear(ctx, 2)

        self.bilinear_history = bool(int(getattr(args, "bilinear_history", 0) or 0))
        if self.bilinear_history:
            self.history_proj = nn.Linear(hidden, slot_emb)

        self.attn_layers = int(getattr(args, "attn_layers", 0) or 0)
        if self.attn_layers > 0:
            if slot_emb % attn_heads != 0:
                raise ValueError(
                    f"slot_emb {slot_emb} must be divisible by "
                    f"attn_heads {attn_heads}")
            layer = nn.TransformerEncoderLayer(
                d_model=slot_emb, nhead=attn_heads, dim_feedforward=attn_ff,
                batch_first=True)
            self.slot_attn = nn.TransformerEncoder(
                layer, num_layers=self.attn_layers)

    def init_hidden(self):
        return self.fc1.weight.new(1, self.args.hidden_dim).zero_()

    def decompose(self, inputs, hidden_state, dt: float = 1.0):
        x = F.relu(self.fc1(inputs))
        h_in = hidden_state.reshape(-1, self.args.hidden_dim)
        h = self.rnn(x, h_in, dt=dt)
        b = inputs.shape[0]
        flat_slots = N_SLOTS * self.slot_feats
        slots = inputs[:, :flat_slots].reshape(b, N_SLOTS, self.slot_feats)
        ids = inputs[:, flat_slots:flat_slots + self.n_agents]
        emb = F.relu(self.slot_enc(slots))
        ctx = torch.cat([h.unsqueeze(1).expand(-1, N_SLOTS, -1),
                         ids.unsqueeze(1).expand(-1, N_SLOTS, -1)], dim=-1)
        if self.attn_layers > 0:
            emb = self.slot_attn(emb)
        he = torch.cat([emb, ctx], dim=-1)
        host = self.host_head(he).squeeze(-1)
        if self.bilinear_history:
            bil = (emb * self.history_proj(h).unsqueeze(1)).sum(-1)
            host = host + bil
        cmd = self.cmd_head(he)
        glob = self.global_head(torch.cat([h, ids], dim=-1))
        flat = torch.empty(b, 2 + N_SLOTS * N_CMD, device=inputs.device,
                           dtype=inputs.dtype)
        flat[:, :2] = glob
        flat[:, 2:] = (host.unsqueeze(-1) + cmd).reshape(b, -1)
        return flat, h, host, cmd, glob

    def forward(self, inputs, hidden_state, dt: float = 1.0):
        flat, h, _, _, _ = self.decompose(inputs, hidden_state, dt=dt)
        return flat, h
