"""Core LEM definitions: vocabulary, feature layout, MLP, feature builder, simulator.

Adapted from LargeEventsModel (github.com/nvsclub/LargeEventsModel, lib/lem.py,
commit 7c09ef8), Mendes-Neves, Meireles & Mendes-Moreira. AGPL-3.0 per the
upstream README; see NOTICE.md. This folder must not import from, or be
imported by, the FULCRUM (megatron) code.

Changes from upstream, all marked "[changed]" below:
  * Indentation error at upstream lib/lem.py:37 removed.
  * Simulator records full per-game traces instead of only final scores.
  * Clock update uses (s + t) // 60, not ((s + t) >= 60), so a gap of 120 s or
    more advances the minute correctly.
  * No hard dependency on CUDA (upstream calls torch.cuda.synchronize()).
Model architecture, input layout, sampling rule and end-of-half heuristics
are unchanged.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

# ── Vocabulary and feature layout (identical to upstream) ─────────────────────

EVENT_TYPES = [
    "pass", "long_pass", "cross", "touch", "aerial_duel", "clearance", "interception",
    "loose_ball_duel", "defensive_duel", "offensive_duel", "dribble", "carry",
    "game_interruption", "own_goal", "throw_in", "free_kick", "goal_kick", "infraction",
    "corner", "acceleration", "offside", "right_foot_shot", "left_foot_shot", "head_shot",
    "goalkeeper_exit", "save", "shot_against", "fairplay", "yellow_card", "red_card",
    "first_half_end", "game_end",
]
EVENT_ID = {name: i for i, name in enumerate(EVENT_TYPES)}
SHOT_IDS = (EVENT_ID["right_foot_shot"], EVENT_ID["left_foot_shot"], EVENT_ID["head_shot"])
YELLOW_ID = EVENT_ID["yellow_card"]
RED_ID = EVENT_ID["red_card"]
FIRST_HALF_END_ID = EVENT_ID["first_half_end"]
GAME_END_ID = EVENT_ID["game_end"]

UNK = -1
EVENT_VARS = ["h", "e", "x", "y", "t", "a"]
CONTEXT_VARS = ["p", "m", "s", "hg", "ag", "hr", "ar", "hy", "ay"]
# Number of valid classes per event variable (upstream RESTRICTIONS).
N_CLASSES = [2, 32, 101, 101, 101, 2]
OUTPUT_SIZE = 101

# Column offsets in the flat input vector:
#   [h e x y t a | p m s hg ag hr ar hy ay | c1_h..c1_a | c2_... | ... ]
N_EVENT = len(EVENT_VARS)
CTX0 = N_EVENT
P, M, S, HG, AG, HR, AR, HY, AY = range(CTX0, CTX0 + len(CONTEXT_VARS))
PREV0 = CTX0 + len(CONTEXT_VARS)  # 15


def get_input_size(seq_len: int) -> int:
    return N_EVENT + len(CONTEXT_VARS) + N_EVENT * seq_len


# ── Model (upstream lib/lem.py MLP; this is the architecture whose parameter
#    counts match the paper's 104,961 ... 10,174,361) ─────────────────────────

class MLP(nn.Module):
    def __init__(self, seq_len: int, hidden_size: List[int], output_size: int = OUTPUT_SIZE,
                 dropout_rate: float = 0.25):
        super().__init__()
        self.seq_len = seq_len
        self.input_size = get_input_size(seq_len)
        layers = [nn.Linear(self.input_size, hidden_size[0]), nn.BatchNorm1d(hidden_size[0]),
                  nn.ReLU(), nn.Dropout(dropout_rate)]
        for i in range(len(hidden_size) - 1):
            layers += [nn.Linear(hidden_size[i], hidden_size[i + 1]), nn.BatchNorm1d(hidden_size[i + 1]),
                       nn.ReLU(), nn.Dropout(dropout_rate)]
        layers.append(nn.Linear(hidden_size[-1], output_size))
        self.model = nn.Sequential(*layers)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ── Feature builder ──────────────────────────────────────────────────────────

def build_match_features(events: np.ndarray, seq_len: int) -> Tuple[np.ndarray, np.ndarray]:
    """Per-event (context + previous-events) features and targets for one match.

    events: (n, 15) int array with columns EVENT_VARS + CONTEXT_VARS, in order.
    Returns (feats, targets): feats (n, 9 + 6 * seq_len) laid out exactly as
    input columns 6.. of the flat vector; targets (n, 6) = the event's own vars.
    c1 is the most recent previous event, matching upstream's shift(i).
    """
    n = events.shape[0]
    targets = events[:, :N_EVENT]
    ctx = events[:, N_EVENT:]
    prev = np.full((n, N_EVENT * seq_len), UNK, dtype=np.int16)
    for i in range(1, seq_len + 1):
        if n > i:
            prev[i:, (i - 1) * N_EVENT:i * N_EVENT] = targets[:-i]
    return np.concatenate([ctx, prev], axis=1).astype(np.int16), targets.astype(np.int16)


def assemble_inputs(feats: torch.Tensor, targets: torch.Tensor, var_idx: torch.Tensor) -> torch.Tensor:
    """Flat model input for predicting event variable `var_idx` of each row.

    Variables before var_idx are given (autoregressive within the event), the
    target and later variables are UNK. Equivalent to upstream
    arrange_data_for_tabular, but done per batch instead of materialising the
    6x-expanded table on disk.
    """
    cols = torch.arange(N_EVENT, device=targets.device).unsqueeze(0)
    event_part = torch.where(cols < var_idx.unsqueeze(1), targets, torch.full_like(targets, UNK))
    return torch.cat([event_part, feats], dim=1).float()


# ── Simulator ────────────────────────────────────────────────────────────────

@torch.no_grad()
def simulate(
    model: MLP,
    X0: torch.Tensor,
    max_steps: int = 6000,
    first_half_force_minute: int = 52,
    game_end_force_minute: int = 97,
    generator: Optional[torch.Generator] = None,
) -> Dict[str, np.ndarray]:
    """Roll out games from initial states X0 until game_end or max_steps.

    The sampling rule and end-of-half heuristics are upstream simulate_game
    (lib/lem.py:541-637): per-variable sigmoid outputs truncated to the valid
    classes and used as multinomial weights; first_half_end is boosted after
    `first_half_force_minute` in the first half and game_end after
    `game_end_force_minute`; first_half_end is suppressed before 45' and in
    the second half, game_end before 90'.

    Returns a flat trace with one row per generated event (game index, step,
    the six event vars, and the clock and score state after the event), plus
    per-game final scores and a finished flag.
    """
    X = X0.clone().float()
    seq_len = model.seq_len
    n_games = X.shape[0]
    device = X.device
    alive = torch.arange(n_games, device=device)
    final_home = torch.zeros(n_games, dtype=torch.long)
    final_away = torch.zeros(n_games, dtype=torch.long)
    finished = torch.zeros(n_games, dtype=torch.bool)
    trace: List[np.ndarray] = []
    shot_ids = torch.tensor(SHOT_IDS, device=device)

    for step in range(max_steps):
        for i in range(N_EVENT):
            proba = model.sigmoid(model(X)[:, :N_CLASSES[i]])
            if i == 1:  # event type
                m, p = X[:, M], X[:, P]
                proba[:, FIRST_HALF_END_ID] += ((m > first_half_force_minute) & (p == 0)).float()
                proba[:, GAME_END_ID] += (m > game_end_force_minute).float()
                proba[:, FIRST_HALF_END_ID] *= ((m >= 45) & (p == 0)).float()
                proba[:, GAME_END_ID] *= (m >= 90).float()
            X[:, i] = torch.multinomial(proba, 1, generator=generator).squeeze(1).float()

        h, e, t, a = X[:, 0], X[:, 1], X[:, 4], X[:, 5]
        is_shot_goal = torch.isin(e, shot_ids.float()) & (a == 1)

        # Shift previous-event slots and insert the new event as c1.
        if seq_len > 1:
            X[:, PREV0 + N_EVENT:PREV0 + N_EVENT * seq_len] = X[:, PREV0:PREV0 + N_EVENT * (seq_len - 1)].clone()
        X[:, PREV0:PREV0 + N_EVENT] = X[:, :N_EVENT]

        # Game state after the event.
        is_fhe = e == FIRST_HALF_END_ID
        X[:, P] += (is_fhe | (e == GAME_END_ID)).float()
        total = X[:, S] + t
        X[:, M] += torch.div(total, 60, rounding_mode="floor")  # [changed] upstream: (total >= 60)
        X[:, S] = torch.remainder(total, 60)
        X[:, M] = torch.where(is_fhe, torch.full_like(X[:, M], 45), X[:, M])
        X[:, S] = torch.where(is_fhe, torch.zeros_like(X[:, S]), X[:, S])
        X[:, HG] += (is_shot_goal & (h == 1)).float()
        X[:, AG] += (is_shot_goal & (h == 0)).float()
        X[:, HY] += ((e == YELLOW_ID) & (h == 1)).float()
        X[:, AY] += ((e == YELLOW_ID) & (h == 0)).float()
        X[:, HR] += ((e == RED_ID) & (h == 1)).float()
        X[:, AR] += ((e == RED_ID) & (h == 0)).float()

        trace.append(torch.stack([
            alive.float(), torch.full_like(h, step), X[:, 0], X[:, 1], X[:, 2], X[:, 3], X[:, 4], X[:, 5],
            X[:, P], X[:, M], X[:, S], X[:, HG], X[:, AG],
        ], dim=1).cpu().numpy().astype(np.int32))

        done = e == GAME_END_ID
        if done.any():
            idx = alive[done].cpu()
            final_home[idx] = X[done, HG].long().cpu()
            final_away[idx] = X[done, AG].long().cpu()
            finished[idx] = True
            alive, X = alive[~done], X[~done]
        if X.shape[0] == 0:
            break
        X[:, :N_EVENT] = UNK

    if X.shape[0] > 0:  # unfinished games keep their score at max_steps
        idx = alive.cpu()
        final_home[idx] = X[:, HG].long().cpu()
        final_away[idx] = X[:, AG].long().cpu()

    cols = ["game", "step", "h", "e", "x", "y", "t", "a", "p", "m", "s", "hg", "ag"]
    flat = np.concatenate(trace, axis=0) if trace else np.zeros((0, len(cols)), dtype=np.int32)
    return {
        "trace": flat, "trace_columns": cols,
        "home_goals": final_home.numpy(), "away_goals": final_away.numpy(),
        "finished": finished.numpy(),
    }
