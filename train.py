"""StatsBomb training script using chunked match sequences."""

from __future__ import annotations

import json
import math
import random
import sys
import time
import hashlib
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

from data.statsbomb_sequence import (
    StatsBombWindowedDataset,
    create_dataloaders,
    windowed_collate_fn,
)
# NOTE: this supplement omits data/fake_sequence_dataset.py — the
# adversarial "seq_id" training branch it enabled was an experimental
# feature that did not improve results and was retired. Every config in
# config/ sets loss_seq_id_weight = 0.0, so the branch is inert. The
# stub below preserves type annotations without pulling in the module.
FakeSequenceDataset = type("FakeSequenceDataset", (), {})
from model import GPT, GPTConfig

# Flush newline-terminated logs promptly in non-interactive jobs (e.g., SLURM).
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

# -----------------------------------------------------------------------------
# Default configuration (override via command line or config file if desired)
# -----------------------------------------------------------------------------
out_dir = "out/statsbomb"

# data / loader
batch_size = 8
max_events_per_window = 512
chunking = "fixed"
random_chunk_offset_per_epoch = True
chunk_offset_max = 128
include_segment_start_chunk = True
min_tail_chunk_events = 2
val_ratio = 0.1
split_seed = 42
num_workers = 0
pin_memory = False
persistent_workers = False
aux_input_mode = "none"
aux_discrete_input_heads: Optional[List[str]] = None
aux_discrete_output_heads: Optional[List[str]] = None
include_optional_features = False
use_active_lineup_context = False
use_spatial_context = False
use_team_season_context = False
team_season_alpha = 0.1
max_visible_spatial_players = 11

# Rare event fine-tuning — set rare_index_path to enable
rare_index_path: Optional[str] = None
rare_mix_ratio: float = 0.25
rare_short_len: int = 250
rare_long_len: int = 1000
rare_long_prob: float = 0.1
rare_mix_schedule_ratios = [0.5, 0.25, 0.1, 0.0]
rare_mix_schedule_progress = [0.2, 0.4, 0.6, 1.0]

# Long-time-gap mixing. Default usage is fine-tuning (flat long_mix_ratio).
# Set long_mix_schedule_ratios + long_mix_schedule_progress to opt into a
# ramp-down curriculum, mirroring the rare-event schedule. Empty lists ⇒
# fall back to the flat long_mix_ratio constant.
long_index_path: Optional[str] = None
long_mix_ratio: float = 0.25
long_short_len: int = 250
long_long_len: int = 1000
long_long_prob: float = 0.1
long_mix_schedule_ratios: List[float] = []
long_mix_schedule_progress: List[float] = []

# optimisation
epochs = 5
learning_rate = 3e-4
weight_decay = 0.01
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0
warmup_steps = 0
warmup_ratio = 0.0

# evaluation / checkpointing
eval_every_n_steps = 0  # 0 = only at epoch end
save_checkpoints = True
throughput_debug = False
early_stopping_patience = 1.5
max_steps_per_epoch = None # for debugging
max_val_steps = None # for debugging

# model
n_layer = 2
n_head = 2
n_embd = 128
dropout = 0.1
bias = False
wide_ffn_layers = []
use_relative_attention_bias = False
relative_attention_distance_buckets = [1, 2, 4, 8, 16, 32, 64, 128]
relative_attention_time_buckets = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]

# MoE configuration
num_moe_experts = 0
num_experts_per_token = None

# misc
seed = 1337
device = "cpu"
dtype = "float32"
compile = False
allow_tf32 = False
log_interval = 10
plot_filename = "loss_curve.png"
index_path = str(Path("data/processed_fused/statsbomb_index.json"))
data_path: Optional[str] = None
meta_path = str(Path("data/processed_fused/meta_statsbomb.pkl"))
log_record_multiplier = 5
resume_from_checkpoint: str = ""
init_from_checkpoint: str = ""
init_min_loaded_ratio = 0.0

# Foundation model loss weights
loss_event_weight = 1.0
loss_delta_t_weight = 0.0
loss_soft_condition_weight = 0.0
loss_delta_t_tiny_weight = 1.0
loss_team_weight = 1.0
loss_player_weight = 1.0
loss_position_weight = 1.0
loss_loc_weight = 0.0
loss_under_pressure_weight = 0.0
loss_possession_change_weight = 0.0
loss_seq_id_weight = 0.0
seq_id_tok_embd_dim: int = 32

# Half-end prediction auxiliary head (binary: is this event the last of the half?)
loss_half_end_weight: float = 0.0
loc_huber_delta = 1.0
delta_t_tiny_threshold = 1e-2

# Sequence identification task
seq_id_fake_path: Optional[str] = None   # path to pre-generated fake .pt file
seq_id_fake_ratio: float = 0.3           # fraction of each batch made fake
seq_id_b_prime_ratio: float = 0.2        # of fake rows: fraction using B' (adjacent fake)
seq_id_phase_threshold: float = 0.1      # seq_id BCE below this → phase 2 (harder fakes)
seq_id_phase1_max_epochs: int = 1        # force phase 1→2 after this many epochs even if threshold not met
seq_id_disc_warmup_threshold: float = 0.3  # BCE EMA below which generator update activates
seq_id_gen_floor_threshold: float = 0.6   # running acc below which discriminator re-warms
seq_id_disc_rewarm: bool = True            # enable cyclic discriminator re-warming
seq_id_onthefly_ratio: float = 0.5       # phase 2: fraction of fakes from live rollout
seq_id_corrupt_ratio: float = 0.3        # phase 2: fraction of fakes from Δt corruption
seq_id_prefix_ratio: float = 0.5         # on-the-fly: fraction of window used as context
seq_id_temperature: float = 1.0
seq_id_top_k: int = 40

# Seq-id NLL-onset gate: delay activating the seq_id task until the smoothed
# event-NLL slope is small enough that the discriminator isn't chasing a moving
# target. Hard floor at seq_id_onset_min_steps; hard cutoff at onset_max_steps.
# 0.0 disables the gate (seq_id active from step 1).
seq_id_nll_onset_threshold: float = 0.0
seq_id_onset_min_steps: int = 0
seq_id_onset_max_steps: int = 0
seq_id_nll_ema_alpha: float = 0.05

# One-shot wall-clock emergency checkpoint. After this many seconds of training,
# write ckpt_last.pt regardless of epoch boundary so SLURM walltimes don't lose
# all progress. 0.0 disables. Typically passed from the sbatch script as
# (walltime - buffer) so the checkpoint lands just before the job is killed.
emergency_save_seconds: float = 0.0

# fused-token rarity thresholds (train-frequency based)
rare_token_threshold_p005 = 0.005
rare_token_threshold_p001 = 0.001

# logit adjustment (Menon et al.) for event head
logit_adjustment_tau = 0.0

# collect config keys before overriding
config_keys = [
    k
    for k, v in globals().items()
    if not k.startswith("_")
    and isinstance(v, (int, float, bool, str, list, tuple, type(None)))
]
_default_config = "config/statsbomb_foundation.py"
if not any('=' not in arg for arg in sys.argv[1:]):
    sys.argv.insert(1, _default_config)
exec(open("configurator.py").read())
config: Dict[str, object] = {k: globals()[k] for k in config_keys}


def _extract_match_label_hist(match_meta: Dict[str, Any]) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Extract sparse per-match next-label histogram if preprocessing provided one."""
    token_ids = match_meta.get("target_hist_token_ids")
    counts = match_meta.get("target_hist_counts")
    if token_ids is not None and counts is not None:
        return torch.as_tensor(token_ids, dtype=torch.long), torch.as_tensor(counts, dtype=torch.long)

    hist_dict = match_meta.get("target_hist")
    if isinstance(hist_dict, dict):
        if not hist_dict:
            return torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long)
        ids = torch.as_tensor([int(k) for k in hist_dict.keys()], dtype=torch.long)
        vals = torch.as_tensor([int(v) for v in hist_dict.values()], dtype=torch.long)
        return ids, vals
    return None


def _compute_label_stats_cache_path(index_path: Optional[str], match_indices: List[int], vocab_size: int) -> Optional[Path]:
    if not index_path:
        return None
    idx_path = Path(index_path)
    if not idx_path.exists():
        return None
    stat = idx_path.stat()
    key_hasher = hashlib.sha1()
    key_hasher.update(str(idx_path.resolve()).encode("utf-8"))
    key_hasher.update(str(stat.st_size).encode("utf-8"))
    key_hasher.update(str(int(stat.st_mtime_ns)).encode("utf-8"))
    key_hasher.update(str(vocab_size).encode("utf-8"))
    # Preserve order to reflect exact train split composition.
    for i in match_indices:
        key_hasher.update(int(i).to_bytes(4, byteorder="little", signed=False))
    cache_root = idx_path.parent / ".stats_cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    return cache_root / f"train_label_stats_{key_hasher.hexdigest()[:16]}.pt"


def compute_train_label_stats(
    base_dataset,
    match_indices: List[int],
    vocab_size: int,
    index_path: Optional[str] = None,
) -> Tuple[torch.Tensor, int, str]:
    """
    Count fused-label targets seen during training.

    Counts are computed from full-match next-token labels (`tokens[1:]`) so
    rarity thresholds are independent of chunk boundary choices.
    """
    # 1) Prefer preprocessing-provided per-match histograms (no shard scan).
    if getattr(base_dataset, "_is_sharded", False) and getattr(base_dataset, "match_metadata", None) is not None:
        precomputed_counts = torch.zeros(vocab_size, dtype=torch.long)
        precomputed_total = 0
        can_use_precomputed = True
        for match_idx in match_indices:
            meta = base_dataset.match_metadata[int(match_idx)]
            parsed = _extract_match_label_hist(meta)
            if parsed is None:
                can_use_precomputed = False
                break
            ids, vals = parsed
            if ids.numel() == 0:
                continue
            valid = (ids >= 0) & (ids < vocab_size) & (vals > 0)
            ids = ids[valid]
            vals = vals[valid]
            if ids.numel() == 0:
                continue
            precomputed_counts.index_add_(0, ids, vals)
            precomputed_total += int(vals.sum().item())
        if can_use_precomputed:
            return precomputed_counts, precomputed_total, "preprocessed_histograms"

    # 2) Then prefer local cached aggregation.
    cache_path = _compute_label_stats_cache_path(index_path, match_indices, vocab_size)
    if cache_path is not None and cache_path.exists():
        try:
            payload = torch.load(cache_path, map_location="cpu")
            counts = payload.get("counts")
            total = payload.get("total")
            if isinstance(counts, torch.Tensor) and counts.numel() == vocab_size and isinstance(total, int):
                return counts.to(dtype=torch.long), int(total), "cached_aggregation"
        except Exception:
            pass

    # 3) Fallback: full token scan.
    counts = torch.zeros(vocab_size, dtype=torch.long)
    total = 0
    for match_idx in match_indices:
        tokens = base_dataset.get_tokens(int(match_idx)).to(dtype=torch.long)
        if tokens.numel() < 2:
            continue
        labels = tokens[1:]
        labels = labels[(labels >= 0) & (labels < vocab_size)]
        if labels.numel() == 0:
            continue
        counts += torch.bincount(labels.cpu(), minlength=vocab_size)
        total += int(labels.numel())
    if cache_path is not None:
        try:
            torch.save({"counts": counts.cpu(), "total": int(total)}, cache_path)
        except Exception:
            pass
    return counts, total, "full_scan"


def normalize_mix_schedule(
    ratios: Sequence[float],
    progress_points: Sequence[float],
    name: str = "mix_schedule",
) -> List[Tuple[float, float]]:
    if len(ratios) != len(progress_points):
        raise ValueError(f"{name}_ratios and {name}_progress must have the same length.")
    if not ratios:
        return []
    schedule: List[Tuple[float, float]] = []
    last_progress = 0.0
    for ratio, progress in zip(ratios, progress_points):
        ratio_value = max(0.0, min(1.0, float(ratio)))
        progress_value = max(last_progress, min(1.0, float(progress)))
        schedule.append((progress_value, ratio_value))
        last_progress = progress_value
    if schedule[-1][0] < 1.0:
        schedule[-1] = (1.0, schedule[-1][1])
    return schedule


# Back-compat alias: callers that already imported normalize_rare_mix_schedule
# (or that read older logs) keep working. New code should call
# normalize_mix_schedule directly with the desired name.
def normalize_rare_mix_schedule(
    ratios: Sequence[float],
    progress_points: Sequence[float],
) -> List[Tuple[float, float]]:
    return normalize_mix_schedule(ratios, progress_points, name="rare_mix_schedule")


def rare_mix_ratio_for_epoch(epoch_index: int, total_epochs: int, schedule: Sequence[Tuple[float, float]]) -> float:
    if not schedule:
        return 0.0
    if total_epochs <= 1:
        progress = 1.0
    else:
        progress = float(epoch_index) / float(max(total_epochs - 1, 1))
    prev_progress = 0.0
    prev_ratio = float(schedule[0][1])
    for point_progress, point_ratio in schedule:
        if progress <= point_progress:
            span = max(point_progress - prev_progress, 1e-8)
            alpha = max(0.0, min(1.0, (progress - prev_progress) / span))
            return float(prev_ratio + alpha * (point_ratio - prev_ratio))
        prev_progress = point_progress
        prev_ratio = point_ratio
    return float(schedule[-1][1])


def _corrupt_timestamps(batch: Dict[str, torch.Tensor], row_indices: List[int]) -> None:
    """Shuffle delta_t values within each selected row (in-place), keeping tokens unchanged."""
    delta_t = batch["delta_t"]  # (B, T)
    attn = batch["attention_mask"]  # (B, T)
    for i in row_indices:
        seq_len = int(attn[i].sum().item())
        if seq_len < 2:
            continue
        perm = torch.randperm(seq_len)
        delta_t[i, :seq_len] = delta_t[i, :seq_len][perm]


@torch.no_grad()
def _onthefly_fake_tokens(
    model: GPT,
    input_ids_row: torch.Tensor,   # (T,) on device
    seq_len: int,
    prefix_ratio: float,
    temperature: float,
    top_k: int,
    pad_id: int,
) -> torch.Tensor:
    """Generate a fake continuation for a single sequence row. Returns (T,) on CPU."""
    prefix_len = max(1, int(seq_len * prefix_ratio))
    n_new = seq_len - prefix_len
    if n_new <= 0:
        return input_ids_row[:seq_len].cpu()
    prefix = input_ids_row[:prefix_len].unsqueeze(0)  # (1, prefix_len)
    idx = prefix
    for _ in range(n_new):
        idx_cond = idx if idx.size(1) <= model.config.block_size else idx[:, -model.config.block_size:]
        logits, _, _ = model(idx_cond)
        logits = logits[:, -1, :] / temperature
        if top_k is not None and top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float("-inf")
        probs = torch.softmax(logits, dim=-1)
        next_tok = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, next_tok], dim=1)
    fake_seq = idx[0].cpu()  # (prefix_len + n_new,)
    # Return only the input portion (T tokens = input_ids length)
    result = torch.full((seq_len,), pad_id, dtype=torch.long)
    result[:fake_seq.size(0)] = fake_seq[:seq_len]
    return result


def inject_fake_sequences(
    batch: Dict[str, torch.Tensor],
    fake_dataset: Optional[FakeSequenceDataset],
    model: Optional[GPT],
    device: torch.device,
    pad_id: int,
    fake_ratio: float,
    b_prime_ratio: float,
    onthefly_ratio: float,
    corrupt_ratio: float,
    phase: int,
    prefix_ratio: float,
    temperature: float,
    top_k: int,
) -> None:
    """
    In-place: replace a random subset of batch rows with fake sequences and set
    seq_id_label=0 for those rows.  LM labels are zeroed out (-1) for all fake
    rows except timestamp-corrupted ones (whose tokens are real).

    Phase 1: uses pre-generated A'/B' only.
    Phase 2: adds on-the-fly rollouts and timestamp corruption.
    """
    B = batch["input_ids"].size(0)
    attn = batch["attention_mask"]   # (B, T)

    # Decide which rows become fake.
    rng = random.Random()  # unseeded → different each call
    fake_rows = [i for i in range(B) if rng.random() < fake_ratio]
    if not fake_rows:
        return

    input_ids = batch["input_ids"]    # (B, T), will be mutated
    labels = batch["labels"]          # (B, T), will be mutated
    seq_id_labels = batch["seq_id_label"]  # (B,)

    for i in fake_rows:
        seq_len = int(attn[i].sum().item())
        match_idx = int(batch["match_idx"][i].item())
        win_start = int(batch.get("win_start", torch.zeros(B, dtype=torch.long))[i].item())

        fake_tokens: Optional[torch.Tensor] = None
        is_corrupt = False

        # ── Determine fake type ──────────────────────────────────────────────
        if phase == 1:
            # Pre-generated only.  Prefer B' with b_prime_ratio probability.
            use_b_prime = (rng.random() < b_prime_ratio) and fake_dataset is not None
            if use_b_prime:
                fake_tokens = fake_dataset.get_b_prime(match_idx, win_start)
            if fake_tokens is None and fake_dataset is not None:
                fake_tokens = fake_dataset.get_a_prime(match_idx, win_start)
            # If no pre-generated entry exists for this window, skip (keep real).
            if fake_tokens is None:
                continue
        else:
            # Phase 2: mix of on-the-fly, corruption, and pre-generated.
            roll = rng.random()
            if roll < onthefly_ratio and model is not None:
                model.eval()
                fake_tokens = _onthefly_fake_tokens(
                    model,
                    input_ids[i].to(device),
                    seq_len,
                    prefix_ratio,
                    temperature,
                    top_k,
                    pad_id,
                )
                model.train()
            elif roll < onthefly_ratio + corrupt_ratio:
                is_corrupt = True
            else:
                # Fall back to pre-generated.
                use_b_prime = (rng.random() < b_prime_ratio) and fake_dataset is not None
                if use_b_prime:
                    fake_tokens = fake_dataset.get_b_prime(match_idx, win_start) if fake_dataset else None
                if fake_tokens is None and fake_dataset is not None:
                    fake_tokens = fake_dataset.get_a_prime(match_idx, win_start)
                if fake_tokens is None:
                    # Nothing available; fall back to timestamp corruption.
                    is_corrupt = True

        # ── Apply the chosen transformation ──────────────────────────────────
        if is_corrupt:
            _corrupt_timestamps(batch, [i])
            seq_id_labels[i] = 0
            # Tokens are real → keep LM labels intact.
        elif fake_tokens is not None:
            T = input_ids.size(1)
            # Align fake_tokens to seq_len, then pad to T.
            fake_len = min(fake_tokens.size(0), seq_len)
            new_row = torch.full((T,), pad_id, dtype=torch.long)
            new_row[:fake_len] = fake_tokens[:fake_len]
            input_ids[i] = new_row
            labels[i] = -1      # suppress LM loss for this fake row
            seq_id_labels[i] = 0


def _detect_goal_token_ids(tokenizer) -> Optional[List[int]]:
    """Token ids that correspond to actual scoring goals in the StatsBomb vocabulary.

    Matches tokens ending in '__goal' (shot__goal, shot_penalty__goal) plus the
    exact token 'own_goal'. Goalkeeper-related tokens (goal_keeper__*) are
    intentionally excluded — they are not goals.
    """
    id_to_token = getattr(tokenizer, "id_to_token", None)
    if not id_to_token:
        return None
    ids: List[int] = []
    for tok_id, tok in enumerate(id_to_token):
        if not isinstance(tok, str):
            continue
        if tok == "own_goal" or tok.endswith("__goal"):
            ids.append(tok_id)
    return ids or None


def normalize_discrete_heads(value: object, allowed: List[str], name: str) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"", "none"}:
            return []
        if normalized == "all":
            return list(allowed)
        items = [item.strip().lower() for item in normalized.split(",") if item.strip()]
    elif isinstance(value, (list, tuple, set)):
        items = [str(item).strip().lower() for item in value if str(item).strip()]
    else:
        raise TypeError(f"{name} must be a list/tuple/set or string, got {type(value)}")
    invalid = sorted(set(items) - set(allowed))
    if invalid:
        raise ValueError(f"Unknown {name} entries: {invalid}. Allowed: {allowed}.")
    seen = set()
    ordered: List[str] = []
    for item in items:
        if item not in seen:
            ordered.append(item)
            seen.add(item)
    return ordered


def prepare_model_inputs(
    batch: Dict[str, torch.Tensor],
    device: torch.device,
    use_delta_t_loss: bool,
    use_loc_loss: bool,
    use_under_pressure_loss: bool,
    use_possession_change_loss: bool,
    use_seq_id_loss: bool,
    cont_feature_order: Sequence[str],
    discrete_input_heads: Sequence[str],
    discrete_output_heads: Sequence[str],
    use_active_lineup_context: bool,
    use_spatial_context: bool,
    use_team_season_context: bool,
    non_blocking: bool = False,
    use_half_end_loss: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Optional[torch.Tensor]]]:
    """Build model kwargs for one batch with continuous + discrete features."""
    input_ids = batch["input_ids"].to(device=device, non_blocking=non_blocking)
    labels = batch["labels"].to(device=device, non_blocking=non_blocking)

    cont_features_input = None
    cont_parts: List[torch.Tensor] = []
    if cont_feature_order:
        for name in cont_feature_order:
            if name == "loc":
                cont_parts.append(batch["loc_xy"].to(device=device, non_blocking=non_blocking))
            elif name == "abs_time":
                cont_parts.append(
                    batch["abs_time"].to(device=device, non_blocking=non_blocking).float().unsqueeze(-1)
                )
            elif name == "delta_t":
                cont_parts.append(
                    batch["delta_t"].to(device=device, non_blocking=non_blocking).float().unsqueeze(-1)
                )
            elif name == "home_goals":
                cont_parts.append(
                    batch["home_goals"].to(device=device, non_blocking=non_blocking).float().unsqueeze(-1)
                )
            elif name == "away_goals":
                cont_parts.append(
                    batch["away_goals"].to(device=device, non_blocking=non_blocking).float().unsqueeze(-1)
                )
            elif name == "lead_trail":
                cont_parts.append(
                    batch["lead_trail"].to(device=device, non_blocking=non_blocking).float().unsqueeze(-1)
                )
            elif name == "under_pressure":
                cont_parts.append(
                    batch["under_pressure"].to(device=device, non_blocking=non_blocking).float().unsqueeze(-1)
                )
            elif name == "possession_change":
                cont_parts.append(
                    batch["possession_change"].to(device=device, non_blocking=non_blocking).float().unsqueeze(-1)
                )
        if cont_parts:
            cont_features_input = torch.cat(cont_parts, dim=-1)

    labels_delta_t = None
    if use_delta_t_loss:
        delta_t = batch["delta_t"].to(device=device, non_blocking=non_blocking).float()
        labels_delta_t = delta_t[:, 1:].contiguous()

    labels_loc = None
    if use_loc_loss:
        loc_xy = batch["loc_xy"].to(device=device, non_blocking=non_blocking).float()
        labels_loc = loc_xy[:, 1:, :].contiguous()

    labels_under_pressure = None
    if use_under_pressure_loss:
        labels_under_pressure = (
            batch["under_pressure"].to(device=device, non_blocking=non_blocking).long()[:, 1:].contiguous()
        )

    labels_possession_change = None
    if use_possession_change_loss:
        labels_possession_change = (
            batch["possession_change"].to(device=device, non_blocking=non_blocking).long()[:, 1:].contiguous()
        )

    pad_mask = labels == -1

    if labels_delta_t is not None:
        pad_mask = labels == -1
        padding = torch.full(
            (labels_delta_t.size(0), 1),
            -1.0,
            dtype=labels_delta_t.dtype,
            device=device,
        )
        labels_delta_t = torch.cat([labels_delta_t, padding], dim=1)
        labels_delta_t = torch.where(pad_mask, torch.full_like(labels_delta_t, -1.0), labels_delta_t)

    if labels_loc is not None:
        pad_mask = labels == -1
        loc_padding = torch.zeros(
            (labels_loc.size(0), 1, labels_loc.size(-1)),
            dtype=labels_loc.dtype,
            device=device,
        )
        labels_loc = torch.cat([labels_loc, loc_padding], dim=1)
        labels_loc = torch.where(
            pad_mask.unsqueeze(-1),
            torch.full_like(labels_loc, -1.0),
            labels_loc,
        )

    def shift_and_pad_long(values: torch.Tensor) -> torch.Tensor:
        shifted = values[:, 1:].contiguous()
        padding_vals = torch.full(
            (shifted.size(0), 1),
            -1,
            dtype=shifted.dtype,
            device=device,
        )
        shifted = torch.cat([shifted, padding_vals], dim=1)
        return torch.where(pad_mask, torch.full_like(shifted, -1), shifted)

    def pad_shifted(values: torch.Tensor, pad_value: float) -> torch.Tensor:
        shifted = values
        padding_vals = torch.full(
            (shifted.size(0), 1),
            pad_value,
            dtype=shifted.dtype,
            device=device,
        )
        shifted = torch.cat([shifted, padding_vals], dim=1)
        return torch.where(pad_mask, torch.full_like(shifted, pad_value), shifted)

    inputs_team = (
        batch["team_id"].to(device=device, non_blocking=non_blocking) if "team" in discrete_input_heads else None
    )
    inputs_home_away = (
        batch["home_away_id"].to(device=device, non_blocking=non_blocking)
        if ("team" in discrete_input_heads or use_active_lineup_context or use_spatial_context)
        else None
    )
    inputs_player = (
        batch["player_id"].to(device=device, non_blocking=non_blocking)
        if "player" in discrete_input_heads
        else None
    )
    inputs_position = (
        batch["position_id"].to(device=device, non_blocking=non_blocking)
        if "position" in discrete_input_heads
        else None
    )
    inputs_team_season = (
        batch["team_season_id"].to(device=device, non_blocking=non_blocking)
        if use_team_season_context and "team_season_id" in batch
        else None
    )

    labels_team = (
        shift_and_pad_long(batch["team_id"].to(device=device, non_blocking=non_blocking))
        if "team" in discrete_output_heads
        else None
    )
    labels_player = (
        shift_and_pad_long(batch["player_id"].to(device=device, non_blocking=non_blocking))
        if "player" in discrete_output_heads
        else None
    )
    labels_position = (
        shift_and_pad_long(batch["position_id"].to(device=device, non_blocking=non_blocking))
        if "position" in discrete_output_heads
        else None
    )
    active_team_ids = (
        batch["active_team_ids"].to(device=device, non_blocking=non_blocking)
        if "team" in discrete_output_heads
        else None
    )
    if labels_under_pressure is not None:
        labels_under_pressure = pad_shifted(labels_under_pressure, -1)
    if labels_possession_change is not None:
        labels_possession_change = pad_shifted(labels_possession_change, -1)

    lineup_home_player_ids = (
        batch["lineup_home_player_ids"].to(device=device, non_blocking=non_blocking)
        if use_active_lineup_context and "lineup_home_player_ids" in batch
        else None
    )
    lineup_away_player_ids = (
        batch["lineup_away_player_ids"].to(device=device, non_blocking=non_blocking)
        if use_active_lineup_context and "lineup_away_player_ids" in batch
        else None
    )
    lineup_home_mask = (
        batch["lineup_home_mask"].to(device=device, non_blocking=non_blocking)
        if use_active_lineup_context and "lineup_home_mask" in batch
        else None
    )
    lineup_away_mask = (
        batch["lineup_away_mask"].to(device=device, non_blocking=non_blocking)
        if use_active_lineup_context and "lineup_away_mask" in batch
        else None
    )
    spatial_home_xy = (
        batch["spatial_home_xy"].to(device=device, non_blocking=non_blocking).float()
        if use_spatial_context and "spatial_home_xy" in batch
        else None
    )
    spatial_away_xy = (
        batch["spatial_away_xy"].to(device=device, non_blocking=non_blocking).float()
        if use_spatial_context and "spatial_away_xy" in batch
        else None
    )
    spatial_home_mask = (
        batch["spatial_home_mask"].to(device=device, non_blocking=non_blocking)
        if use_spatial_context and "spatial_home_mask" in batch
        else None
    )
    spatial_away_mask = (
        batch["spatial_away_mask"].to(device=device, non_blocking=non_blocking)
        if use_spatial_context and "spatial_away_mask" in batch
        else None
    )

    labels_seq_id = (
        batch["seq_id_label"].to(device=device, non_blocking=non_blocking).long()
        if use_seq_id_loss and "seq_id_label" in batch
        else None
    )

    # Raw per-position delta_t. Unshifted (distinct from labels_delta_t which
    # is shifted by one for next-token regression). Used by both the seq_id
    # discriminator (timing features) and the half-end head (cumulative time).
    delta_t_raw = (
        batch["delta_t"].to(device=device, non_blocking=non_blocking).float()
        if "delta_t" in batch
        else None
    )

    # Half-end auxiliary task: binary label per position (1 = final event of
    # its half, 0 = otherwise, -1 = ignore/padding) plus the cumulative
    # elapsed time used as the head's only input.
    labels_half_end = None
    cumulative_delta_t = None
    if use_half_end_loss and "half_end" in batch:
        labels_half_end = batch["half_end"].to(device=device, non_blocking=non_blocking).long()
        if delta_t_raw is not None:
            cumulative_delta_t = delta_t_raw.cumsum(dim=1)

    model_kwargs = {
        "cont_features": cont_features_input,
        "time_values": batch["abs_time"].to(device=device, non_blocking=non_blocking).float(),
        "labels_delta_t": labels_delta_t,
        "inputs_team": inputs_team,
        "inputs_home_away": inputs_home_away,
        "inputs_player": inputs_player,
        "inputs_position": inputs_position,
        "inputs_team_season": inputs_team_season,
        "labels_team": labels_team,
        "active_team_ids": active_team_ids,
        "labels_player": labels_player,
        "labels_position": labels_position,
        "labels_loc": labels_loc,
        "labels_under_pressure": labels_under_pressure,
        "labels_possession_change": labels_possession_change,
        "labels_seq_id": labels_seq_id,
        "delta_t_raw": delta_t_raw,
        "labels_half_end": labels_half_end,
        "cumulative_delta_t": cumulative_delta_t,
        "attention_mask": batch["attention_mask"].to(device=device, non_blocking=non_blocking),
        "lineup_home_player_ids": lineup_home_player_ids,
        "lineup_away_player_ids": lineup_away_player_ids,
        "lineup_home_mask": lineup_home_mask,
        "lineup_away_mask": lineup_away_mask,
        "spatial_home_xy": spatial_home_xy,
        "spatial_away_xy": spatial_away_xy,
        "spatial_home_mask": spatial_home_mask,
        "spatial_away_mask": spatial_away_mask,
    }
    return input_ids, labels, model_kwargs


def evaluate(
    model: GPT,
    data_loader,
    device: torch.device,
    use_delta_t_loss: bool,
    use_loc_loss: bool,
    use_seq_id_loss: bool,
    cont_feature_order: Sequence[str],
    discrete_input_heads: Sequence[str],
    discrete_output_heads: Sequence[str],
    rare_token_mask_p005: Optional[torch.Tensor],
    rare_token_mask_p001: Optional[torch.Tensor],
    autocast_dtype: torch.dtype,
    use_amp: bool,
    logit_adjustment: Optional[torch.Tensor],
    event_id_to_name: Optional[Sequence[str]] = None,
    max_val_steps=None,
    non_blocking: bool = False,
    use_half_end_loss: bool = False,
) -> Dict[str, Any]:
    model.eval()
    total_objective_loss = 0.0
    total_event_nll = 0.0
    total_event_nll_adj = 0.0
    total_tokens = 0
    correct_top1 = 0
    correct_top5 = 0
    correct_top10 = 0
    correct_top1_adj = 0
    correct_top5_adj = 0
    correct_top10_adj = 0
    entropy_sum = 0.0
    entropy_sum_adj = 0.0
    rare_nll_sum_p005 = 0.0
    rare_nll_sum_p001 = 0.0
    rare_count_p005 = 0
    rare_count_p001 = 0
    individual_loss_sums = defaultdict(float)
    individual_loss_counts = defaultdict(int)
    delta_t_abs_error_sum = 0.0
    delta_t_squared_error_sum = 0.0
    delta_t_signed_error_sum = 0.0
    delta_t_pred_sum = 0.0
    delta_t_target_sum = 0.0
    delta_t_count = 0
    delta_t_abs_error_chunks: List[torch.Tensor] = []
    delta_t_abs_error_sum_per_class = None
    delta_t_squared_error_sum_per_class = None
    delta_t_signed_error_sum_per_class = None
    delta_t_count_per_class = None
    num_classes = model.config.vocab_size
    per_class_counts = torch.zeros(num_classes, dtype=torch.long)
    per_class_correct_top1 = torch.zeros(num_classes, dtype=torch.long)
    per_class_nll_sum = torch.zeros(num_classes, dtype=torch.float64)
    tp = torch.zeros(num_classes, dtype=torch.long)
    fp = torch.zeros(num_classes, dtype=torch.long)
    fn = torch.zeros(num_classes, dtype=torch.long)
    tp_adj = torch.zeros(num_classes, dtype=torch.long) if logit_adjustment is not None else None
    fp_adj = torch.zeros(num_classes, dtype=torch.long) if logit_adjustment is not None else None
    fn_adj = torch.zeros(num_classes, dtype=torch.long) if logit_adjustment is not None else None
    if use_delta_t_loss and model.delta_t_head is not None:
        delta_t_abs_error_sum_per_class = torch.zeros(num_classes, dtype=torch.float64)
        delta_t_squared_error_sum_per_class = torch.zeros(num_classes, dtype=torch.float64)
        delta_t_signed_error_sum_per_class = torch.zeros(num_classes, dtype=torch.float64)
        delta_t_count_per_class = torch.zeros(num_classes, dtype=torch.long)
    seq_id_loss_sum = 0.0
    seq_id_correct = 0
    seq_id_total = 0
    half_end_loss_sum = 0.0
    half_end_correct = 0
    half_end_total = 0
    half_end_batch_count = 0
    start_time = time.time()
    rare_token_mask_p005_device = None
    rare_token_mask_p001_device = None
    logit_adjustment_device = None
    if rare_token_mask_p005 is not None:
        rare_token_mask_p005_device = rare_token_mask_p005.to(device=device, dtype=torch.bool)
    if rare_token_mask_p001 is not None:
        rare_token_mask_p001_device = rare_token_mask_p001.to(device=device, dtype=torch.bool)
    if logit_adjustment is not None:
        logit_adjustment_device = logit_adjustment.to(device=device)

    with torch.no_grad():
        for step,batch in enumerate(data_loader):
            if max_val_steps is not None and step >= max_val_steps:
                break
            input_ids, labels, model_kwargs = prepare_model_inputs(
                batch=batch,
                device=device,
                use_delta_t_loss=use_delta_t_loss,
                use_loc_loss=use_loc_loss,
                use_under_pressure_loss=loss_under_pressure_weight > 0.0,
                use_possession_change_loss=loss_possession_change_weight > 0.0,
                use_seq_id_loss=use_seq_id_loss,
                cont_feature_order=cont_feature_order,
                discrete_input_heads=discrete_input_heads,
                discrete_output_heads=discrete_output_heads,
                use_active_lineup_context=use_active_lineup_context,
                use_spatial_context=use_spatial_context,
                use_team_season_context=use_team_season_context,
                non_blocking=non_blocking,
                use_half_end_loss=use_half_end_loss,
            )

            autocast_ctx = (
                torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=True)
                if use_amp
                else nullcontext()
            )
            with autocast_ctx:
                logits, loss, individual_losses, aux_predictions = model(
                    input_ids,
                    targets=labels,
                    return_aux_predictions=True,
                    **model_kwargs,
                )

            mask = labels != -1
            if not mask.any():
                continue

            num_tokens = mask.sum().item()
            total_tokens += num_tokens
            total_objective_loss += loss.item() * num_tokens

            logits_flat = logits[mask]
            labels_flat = labels[mask]
            N = labels_flat.size(0)

            pred_top1 = logits_flat.argmax(dim=-1)
            correct_top1 += (pred_top1 == labels_flat).sum().item()

            topk5 = logits_flat.topk(k=min(5, logits_flat.size(-1)), dim=-1).indices
            correct_top5 += (topk5 == labels_flat.unsqueeze(-1)).any(dim=-1).sum().item()
            topk10 = logits_flat.topk(k=min(10, logits_flat.size(-1)), dim=-1).indices
            correct_top10 += (topk10 == labels_flat.unsqueeze(-1)).any(dim=-1).sum().item()

            log_probs = F.log_softmax(logits_flat, dim=-1)
            nll_per_token = -log_probs[torch.arange(N, device=device), labels_flat]
            total_event_nll += nll_per_token.sum().item()
            probs = torch.exp(log_probs)
            entropy_sum += (-(probs * log_probs).sum(dim=-1)).sum().item()

            if logit_adjustment_device is not None:
                adj_logits_flat = logits_flat - logit_adjustment_device.to(dtype=logits_flat.dtype)
                adj_pred_top1 = adj_logits_flat.argmax(dim=-1)
                correct_top1_adj += (adj_pred_top1 == labels_flat).sum().item()
                adj_topk5 = adj_logits_flat.topk(k=min(5, adj_logits_flat.size(-1)), dim=-1).indices
                correct_top5_adj += (adj_topk5 == labels_flat.unsqueeze(-1)).any(dim=-1).sum().item()
                adj_topk10 = adj_logits_flat.topk(k=min(10, adj_logits_flat.size(-1)), dim=-1).indices
                correct_top10_adj += (adj_topk10 == labels_flat.unsqueeze(-1)).any(dim=-1).sum().item()

                adj_log_probs = F.log_softmax(adj_logits_flat, dim=-1)
                adj_nll_per_token = -adj_log_probs[torch.arange(N, device=device), labels_flat]
                total_event_nll_adj += adj_nll_per_token.sum().item()
                adj_probs = torch.exp(adj_log_probs)
                entropy_sum_adj += (-(adj_probs * adj_log_probs).sum(dim=-1)).sum().item()

            if rare_token_mask_p005_device is not None:
                rare_mask = rare_token_mask_p005_device[labels_flat]
                rare_count = int(rare_mask.sum().item())
                if rare_count > 0:
                    rare_nll_sum_p005 += nll_per_token[rare_mask].sum().item()
                    rare_count_p005 += rare_count
            if rare_token_mask_p001_device is not None:
                rare_mask = rare_token_mask_p001_device[labels_flat]
                rare_count = int(rare_mask.sum().item())
                if rare_count > 0:
                    rare_nll_sum_p001 += nll_per_token[rare_mask].sum().item()
                    rare_count_p001 += rare_count

            labels_cpu = labels_flat.detach().cpu()
            pred_top1_cpu = pred_top1.detach().cpu()
            nll_cpu = nll_per_token.detach().cpu().double()
            support_batch = torch.bincount(labels_cpu, minlength=num_classes)
            pred_batch = torch.bincount(pred_top1_cpu, minlength=num_classes)
            correct_mask_cpu = pred_top1_cpu == labels_cpu
            tp_batch = torch.bincount(labels_cpu[correct_mask_cpu], minlength=num_classes)

            per_class_counts += support_batch
            per_class_correct_top1 += tp_batch
            per_class_nll_sum += torch.bincount(labels_cpu, weights=nll_cpu, minlength=num_classes)
            tp += tp_batch
            fp += pred_batch - tp_batch
            fn += support_batch - tp_batch
            if logit_adjustment_device is not None:
                adj_pred_top1_cpu = adj_pred_top1.detach().cpu()
                adj_pred_batch = torch.bincount(adj_pred_top1_cpu, minlength=num_classes)
                adj_correct_mask_cpu = adj_pred_top1_cpu == labels_cpu
                adj_tp_batch = torch.bincount(labels_cpu[adj_correct_mask_cpu], minlength=num_classes)
                tp_adj += adj_tp_batch
                fp_adj += adj_pred_batch - adj_tp_batch
                fn_adj += support_batch - adj_tp_batch

            for loss_name, loss_value in individual_losses.items():
                individual_loss_sums[loss_name] += loss_value.item()
                individual_loss_counts[loss_name] += 1

            if use_seq_id_loss and aux_predictions is not None:
                seq_id_logit = aux_predictions.get("seq_id_logit")
                seq_id_lbl = model_kwargs.get("labels_seq_id")
                if seq_id_logit is not None and seq_id_lbl is not None:
                    seq_id_loss_sum += F.binary_cross_entropy_with_logits(
                        seq_id_logit, seq_id_lbl.float()
                    ).item()
                    preds = (seq_id_logit >= 0).long()
                    seq_id_correct += int((preds == seq_id_lbl).sum().item())
                    seq_id_total += seq_id_lbl.size(0)

            if use_half_end_loss and aux_predictions is not None:
                he_logit = aux_predictions.get("half_end_logit")
                he_lbl = model_kwargs.get("labels_half_end")
                if he_logit is not None and he_lbl is not None:
                    he_mask = he_lbl != -1
                    if he_mask.any():
                        half_end_loss_sum += F.binary_cross_entropy_with_logits(
                            he_logit[he_mask], he_lbl[he_mask].float()
                        ).item()
                        half_end_batch_count += 1
                        he_preds = (he_logit[he_mask] >= 0).long()
                        half_end_correct += int((he_preds == he_lbl[he_mask]).sum().item())
                        half_end_total += int(he_mask.sum().item())

            labels_delta_t = model_kwargs.get("labels_delta_t")
            pred_delta_t = aux_predictions.get("delta_t") if aux_predictions is not None else None
            if pred_delta_t is not None and labels_delta_t is not None:
                delta_t_mask = labels_delta_t != -1
                if delta_t_mask.any():
                    pred_delta_t_valid = pred_delta_t[delta_t_mask].float()
                    target_delta_t_valid = labels_delta_t[delta_t_mask].float()
                    delta_t_errors = pred_delta_t_valid - target_delta_t_valid
                    delta_t_abs_errors = delta_t_errors.abs()
                    delta_t_count += int(delta_t_mask.sum().item())
                    delta_t_abs_error_sum += float(delta_t_abs_errors.sum().item())
                    delta_t_squared_error_sum += float(delta_t_errors.square().sum().item())
                    delta_t_signed_error_sum += float(delta_t_errors.sum().item())
                    delta_t_pred_sum += float(pred_delta_t_valid.sum().item())
                    delta_t_target_sum += float(target_delta_t_valid.sum().item())
                    delta_t_abs_error_chunks.append(delta_t_abs_errors.detach().cpu())
                    delta_t_event_ids = labels[delta_t_mask].detach().cpu()
                    delta_t_abs_error_sum_per_class += torch.bincount(
                        delta_t_event_ids,
                        weights=delta_t_abs_errors.detach().cpu().double(),
                        minlength=num_classes,
                    )
                    delta_t_squared_error_sum_per_class += torch.bincount(
                        delta_t_event_ids,
                        weights=delta_t_errors.detach().cpu().double().square(),
                        minlength=num_classes,
                    )
                    delta_t_signed_error_sum_per_class += torch.bincount(
                        delta_t_event_ids,
                        weights=delta_t_errors.detach().cpu().double(),
                        minlength=num_classes,
                    )
                    delta_t_count_per_class += torch.bincount(delta_t_event_ids, minlength=num_classes)

    elapsed = time.time() - start_time
    if total_tokens == 0:
        return {
            "loss": float("nan"),
            "objective_loss": float("nan"),
            "perplexity": float("nan"),
            "top1": float("nan"),
            "top5": float("nan"),
            "top10": float("nan"),
            "macro_f1": float("nan"),
            "macro_specificity": float("nan"),
            "adj_loss": float("nan"),
            "adj_objective_loss": float("nan"),
            "adj_perplexity": float("nan"),
            "adj_top1": float("nan"),
            "adj_top5": float("nan"),
            "adj_top10": float("nan"),
            "adj_macro_f1": float("nan"),
            "adj_macro_specificity": float("nan"),
            "adj_prediction_entropy": float("nan"),
            "prediction_entropy": float("nan"),
            "rare_nll_p005": float("nan"),
            "rare_nll_p001": float("nan"),
            "rare_support_p005": 0,
            "rare_support_p001": 0,
            "throughput_tokens_per_sec": 0.0,
            "delta_t_mae": float("nan"),
            "delta_t_rmse": float("nan"),
            "delta_t_median_ae": float("nan"),
            "delta_t_p90_ae": float("nan"),
            "delta_t_bias": float("nan"),
            "delta_t_pred_mean": float("nan"),
            "delta_t_target_mean": float("nan"),
            "delta_t_count": 0,
            "delta_t_worst_types": [],
            "per_type": {},
            "half_end_bce": float("nan"),
            "half_end_acc": float("nan"),
        }

    mean_objective_loss = total_objective_loss / total_tokens
    mean_event_nll = total_event_nll / total_tokens
    perplexity = math.exp(mean_event_nll)
    top1_acc = correct_top1 / total_tokens
    top5_acc = correct_top5 / total_tokens
    top10_acc = correct_top10 / total_tokens
    prediction_entropy = entropy_sum / total_tokens
    throughput = total_tokens / max(elapsed, 1e-8)
    precision = tp.to(torch.float64) / (tp + fp).clamp(min=1).to(torch.float64)
    recall = tp.to(torch.float64) / (tp + fn).clamp(min=1).to(torch.float64)
    f1 = torch.where(
        (precision + recall) > 0,
        2.0 * precision * recall / (precision + recall),
        torch.zeros_like(precision),
    )
    tn = (total_tokens - (tp + fp + fn)).to(torch.float64)
    specificity = tn / (tn + fp).clamp(min=1).to(torch.float64)
    classes_with_support = per_class_counts > 0
    macro_f1 = float(f1[classes_with_support].mean().item()) if classes_with_support.any() else float("nan")
    macro_specificity = (
        float(specificity[classes_with_support].mean().item()) if classes_with_support.any() else float("nan")
    )
    if logit_adjustment_device is not None:
        precision_adj = tp_adj.to(torch.float64) / (tp_adj + fp_adj).clamp(min=1).to(torch.float64)
        recall_adj = tp_adj.to(torch.float64) / (tp_adj + fn_adj).clamp(min=1).to(torch.float64)
        f1_adj = torch.where(
            (precision_adj + recall_adj) > 0,
            2.0 * precision_adj * recall_adj / (precision_adj + recall_adj),
            torch.zeros_like(precision_adj),
        )
        tn_adj = (total_tokens - (tp_adj + fp_adj + fn_adj)).to(torch.float64)
        specificity_adj = tn_adj / (tn_adj + fp_adj).clamp(min=1).to(torch.float64)
        macro_f1_adj = float(f1_adj[classes_with_support].mean().item()) if classes_with_support.any() else float("nan")
        macro_specificity_adj = (
            float(specificity_adj[classes_with_support].mean().item()) if classes_with_support.any() else float("nan")
        )
        mean_event_nll_adj = total_event_nll_adj / total_tokens
        perplexity_adj = math.exp(mean_event_nll_adj)
        mean_objective_loss_adj = mean_objective_loss - mean_event_nll + mean_event_nll_adj
        prediction_entropy_adj = entropy_sum_adj / total_tokens
        top1_adj = correct_top1_adj / total_tokens
        top5_adj = correct_top5_adj / total_tokens
        top10_adj = correct_top10_adj / total_tokens
    else:
        mean_event_nll_adj = float("nan")
        perplexity_adj = float("nan")
        mean_objective_loss_adj = float("nan")
        prediction_entropy_adj = float("nan")
        top1_adj = float("nan")
        top5_adj = float("nan")
        top10_adj = float("nan")
        macro_f1_adj = float("nan")
        macro_specificity_adj = float("nan")
    rare_nll_p005 = rare_nll_sum_p005 / rare_count_p005 if rare_count_p005 > 0 else float("nan")
    rare_nll_p001 = rare_nll_sum_p001 / rare_count_p001 if rare_count_p001 > 0 else float("nan")
    if delta_t_count > 0:
        delta_t_mae = delta_t_abs_error_sum / delta_t_count
        delta_t_rmse = math.sqrt(delta_t_squared_error_sum / delta_t_count)
        delta_t_bias = delta_t_signed_error_sum / delta_t_count
        delta_t_pred_mean = delta_t_pred_sum / delta_t_count
        delta_t_target_mean = delta_t_target_sum / delta_t_count
        delta_t_abs_error_all = torch.cat(delta_t_abs_error_chunks)
        delta_t_median_ae = float(torch.quantile(delta_t_abs_error_all, 0.5).item())
        delta_t_p90_ae = float(torch.quantile(delta_t_abs_error_all, 0.9).item())
    else:
        delta_t_mae = float("nan")
        delta_t_rmse = float("nan")
        delta_t_bias = float("nan")
        delta_t_pred_mean = float("nan")
        delta_t_target_mean = float("nan")
        delta_t_median_ae = float("nan")
        delta_t_p90_ae = float("nan")

    per_type_metrics = {}
    observed_classes = torch.nonzero(per_class_counts, as_tuple=False).view(-1).tolist()
    for token_id in observed_classes:
        count = int(per_class_counts[token_id].item())
        nll_t = float(per_class_nll_sum[token_id].item() / max(count, 1))
        acc_t = float(per_class_correct_top1[token_id].item() / max(count, 1))
        per_type_metrics[token_id] = {"nll": nll_t, "top1": acc_t, "count": count}

    delta_t_worst_types: List[Dict[str, Any]] = []
    if delta_t_count_per_class is not None:
        observed_delta_t_classes = torch.nonzero(delta_t_count_per_class, as_tuple=False).view(-1).tolist()
        for token_id in observed_delta_t_classes:
            count = int(delta_t_count_per_class[token_id].item())
            delta_t_mae_t = float(delta_t_abs_error_sum_per_class[token_id].item() / max(count, 1))
            delta_t_rmse_t = math.sqrt(delta_t_squared_error_sum_per_class[token_id].item() / max(count, 1))
            delta_t_bias_t = float(delta_t_signed_error_sum_per_class[token_id].item() / max(count, 1))
            per_type_metrics.setdefault(token_id, {"count": count})
            per_type_metrics[token_id]["delta_t_mae"] = delta_t_mae_t
            per_type_metrics[token_id]["delta_t_rmse"] = delta_t_rmse_t
            per_type_metrics[token_id]["delta_t_bias"] = delta_t_bias_t
            per_type_metrics[token_id]["delta_t_count"] = count

        offender_candidates = [
            token_id for token_id in observed_delta_t_classes if int(delta_t_count_per_class[token_id].item()) >= 25
        ]
        if not offender_candidates:
            offender_candidates = observed_delta_t_classes
        offender_candidates = sorted(
            offender_candidates,
            key=lambda token_id: (
                per_type_metrics[token_id].get("delta_t_mae", float("-inf")),
                per_type_metrics[token_id].get("delta_t_count", 0),
            ),
            reverse=True,
        )[:5]
        for token_id in offender_candidates:
            type_name = (
                event_id_to_name[token_id]
                if event_id_to_name is not None and 0 <= token_id < len(event_id_to_name)
                else str(token_id)
            )
            delta_t_worst_types.append(
                {
                    "token_id": token_id,
                    "event": type_name,
                    "delta_t_mae": per_type_metrics[token_id]["delta_t_mae"],
                    "delta_t_bias": per_type_metrics[token_id]["delta_t_bias"],
                    "delta_t_count": per_type_metrics[token_id]["delta_t_count"],
                }
            )

    individual_loss_means = {}
    for loss_name in individual_loss_sums:
        if individual_loss_counts[loss_name] > 0:
            individual_loss_means[loss_name] = individual_loss_sums[loss_name] / individual_loss_counts[loss_name]

    seq_id_bce = seq_id_loss_sum / max(seq_id_total, 1) if seq_id_total > 0 else float("nan")
    seq_id_acc = seq_id_correct / max(seq_id_total, 1) if seq_id_total > 0 else float("nan")
    half_end_bce = (
        half_end_loss_sum / half_end_batch_count if half_end_batch_count > 0 else float("nan")
    )
    half_end_acc = half_end_correct / max(half_end_total, 1) if half_end_total > 0 else float("nan")

    return {
        "loss": mean_event_nll,
        "objective_loss": mean_objective_loss,
        "perplexity": perplexity,
        "top1": top1_acc,
        "top5": top5_acc,
        "top10": top10_acc,
        "macro_f1": macro_f1,
        "macro_specificity": macro_specificity,
        "adj_loss": mean_event_nll_adj,
        "adj_objective_loss": mean_objective_loss_adj,
        "adj_perplexity": perplexity_adj,
        "adj_top1": top1_adj,
        "adj_top5": top5_adj,
        "adj_top10": top10_adj,
        "adj_macro_f1": macro_f1_adj,
        "adj_macro_specificity": macro_specificity_adj,
        "adj_prediction_entropy": prediction_entropy_adj,
        "prediction_entropy": prediction_entropy,
        "rare_nll_p005": rare_nll_p005,
        "rare_nll_p001": rare_nll_p001,
        "rare_support_p005": rare_count_p005,
        "rare_support_p001": rare_count_p001,
        "throughput_tokens_per_sec": throughput,
        "delta_t_mae": delta_t_mae,
        "delta_t_rmse": delta_t_rmse,
        "delta_t_median_ae": delta_t_median_ae,
        "delta_t_p90_ae": delta_t_p90_ae,
        "delta_t_bias": delta_t_bias,
        "delta_t_pred_mean": delta_t_pred_mean,
        "delta_t_target_mean": delta_t_target_mean,
        "delta_t_count": delta_t_count,
        "seq_id_bce": seq_id_bce,
        "seq_id_acc": seq_id_acc,
        "half_end_bce": half_end_bce,
        "half_end_acc": half_end_acc,
        "delta_t_worst_types": delta_t_worst_types,
        "per_type": per_type_metrics,
        "num_classes_with_support": int(classes_with_support.sum().item()),
        "num_tokens": total_tokens,
        "individual_losses": individual_loss_means,
    }


def save_metrics(
    history: Dict[str, Any],
    metrics_path: Path,
    best_val_objective_loss: float,
    best_checkpoint_path: Optional[Path],
) -> None:
    def _best_finite_index(values: object) -> Optional[int]:
        if not isinstance(values, list) or not values:
            return None
        best_idx: Optional[int] = None
        best_val = float("inf")
        for idx, value in enumerate(values):
            try:
                val = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(val) and val < best_val:
                best_val = val
                best_idx = idx
        return best_idx

    def _value_at(values: object, idx: Optional[int]) -> float:
        if idx is None or not isinstance(values, list) or idx >= len(values):
            return float("nan")
        try:
            return float(values[idx])
        except (TypeError, ValueError):
            return float("nan")

    save_data = history.copy()
    objective_idx = _best_finite_index(history.get("val_objective_loss"))
    event_idx = _best_finite_index(history.get("val"))

    if objective_idx is not None:
        save_data["best_val_objective_loss"] = _value_at(history.get("val_objective_loss"), objective_idx)
        save_data["best_val_objective_epoch"] = objective_idx + 1
        save_data["best_val_objective_top1"] = _value_at(history.get("val_top1"), objective_idx)
        save_data["best_val_objective_top5"] = _value_at(history.get("val_top5"), objective_idx)
        save_data["best_val_objective_macro_f1"] = _value_at(history.get("val_macro_f1"), objective_idx)
        save_data["best_val_objective_throughput"] = _value_at(history.get("val_throughput"), objective_idx)
    else:
        save_data["best_val_objective_loss"] = best_val_objective_loss

    if event_idx is not None:
        save_data["best_val_event_nll"] = _value_at(history.get("val"), event_idx)
        save_data["best_val_event_epoch"] = event_idx + 1
        save_data["best_val_event_top1"] = _value_at(history.get("val_top1"), event_idx)
        save_data["best_val_event_top5"] = _value_at(history.get("val_top5"), event_idx)
        save_data["best_val_event_macro_f1"] = _value_at(history.get("val_macro_f1"), event_idx)
        save_data["best_val_event_throughput"] = _value_at(history.get("val_throughput"), event_idx)

    save_data["best_val_loss"] = save_data.get("best_val_objective_loss", best_val_objective_loss)
    save_data["best_checkpoint_metric"] = "objective_loss"
    if best_checkpoint_path is not None:
        save_data["best_checkpoint"] = str(best_checkpoint_path)
    
    with metrics_path.open("w", encoding="utf-8") as fh:
        json.dump(save_data, fh, indent=2)


def plot_losses(history: Dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    train_history = history.get("train", [])
    val_history = history.get("val", [])
    epochs_range = range(1, len(train_history) + 1)
    plt.figure(figsize=(6, 4))
    if train_history:
        plt.plot(epochs_range, train_history, label="train")
    val_values = val_history
    if val_values and not all(math.isnan(v) for v in val_values):
        plt.plot(epochs_range, val_values, label="val")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("StatsBomb GPT Training")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def main() -> None:
    split_seed_value = seed if split_seed is None else int(split_seed)
    torch.manual_seed(seed)
    random.seed(seed)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    device_obj = torch.device(device)
    if device_obj.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
        if allow_tf32:
            torch.set_float32_matmul_precision("high")

    dtype_map = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    if dtype not in dtype_map:
        raise ValueError(f"Unsupported dtype: {dtype}. Choose from {', '.join(dtype_map)}.")
    autocast_dtype = dtype_map[dtype]
    use_amp = device_obj.type == "cuda" and dtype in {"bfloat16", "float16"}
    use_grad_scaler = device_obj.type == "cuda" and dtype == "float16"
    non_blocking_device_transfer = device_obj.type == "cuda" and bool(pin_memory)
    if non_blocking_device_transfer:
        print("pin_memory enabled: using non_blocking host->device transfers")
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_grad_scaler)

    allowed_cont_inputs = {
        "abs_time",
        "time",
        "delta_t",
        "loc",
        "goals",
        "home_goals",
        "away_goals",
        "lead_trail",
        "under_pressure",
        "possession_change",
    }
    aux_input_mode_normalized = str(aux_input_mode).strip().lower() if aux_input_mode is not None else "none"
    if aux_input_mode_normalized in {"none", ""}:
        extra_inputs: List[str] = []
    elif aux_input_mode_normalized == "all":
        extra_inputs = ["loc", "goals"]
    else:
        extra_inputs = [item.strip().lower() for item in aux_input_mode_normalized.split(",") if item.strip()]

    normalized_inputs = ["abs_time" if name == "time" else name for name in extra_inputs]
    invalid_inputs = sorted(set(normalized_inputs) - allowed_cont_inputs)
    if invalid_inputs:
        raise ValueError(f"Unknown aux inputs: {invalid_inputs}. Allowed: {sorted(allowed_cont_inputs)}.")

    extras = set(normalized_inputs)

    cont_feature_order: List[str] = []
    if "loc" in extras:
        cont_feature_order.append("loc")
    cont_feature_order.append("abs_time")
    if "delta_t" in extras:
        cont_feature_order.append("delta_t")
    if "goals" in extras:
        cont_feature_order.extend(["home_goals", "away_goals"])
    else:
        if "home_goals" in extras:
            cont_feature_order.append("home_goals")
        if "away_goals" in extras:
            cont_feature_order.append("away_goals")
    if "lead_trail" in extras:
        cont_feature_order.append("lead_trail")
    if "under_pressure" in extras:
        cont_feature_order.append("under_pressure")
    if "possession_change" in extras:
        cont_feature_order.append("possession_change")

    allowed_discrete_heads = ["team", "player", "position"]
    discrete_input_heads = normalize_discrete_heads(
        aux_discrete_input_heads, allowed_discrete_heads, "aux_discrete_input_heads"
    )
    discrete_output_heads = normalize_discrete_heads(
        aux_discrete_output_heads, allowed_discrete_heads, "aux_discrete_output_heads"
    )
    (
        train_loader, val_loader, rare_val_loader, rare_train_dataset, tokenizer,
        long_val_loader, long_train_dataset,
    ) = create_dataloaders(
        data_path=data_path,
        meta_path=meta_path,
        index_path=index_path,
        batch_size=batch_size,
        max_events_per_window=max_events_per_window,
        chunking=chunking,
        train_fixed_chunk_offset=0,
        include_segment_start_chunk=include_segment_start_chunk,
        min_tail_chunk_events=min_tail_chunk_events,
        val_ratio=val_ratio,
        seed=split_seed_value,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        include_optional_features=include_optional_features,
        include_active_lineup_context=use_active_lineup_context,
        include_spatial_context=use_spatial_context,
        include_team_season_context=use_team_season_context,
        max_visible_spatial_players=max_visible_spatial_players,
        rare_index=json.load(open(rare_index_path)) if rare_index_path is not None else None,
        rare_mix_ratio=rare_mix_ratio,
        rare_short_len=rare_short_len,
        rare_long_len=rare_long_len,
        rare_long_prob=rare_long_prob,
        long_index=json.load(open(long_index_path)) if long_index_path is not None else None,
        long_mix_ratio=long_mix_ratio,
        long_short_len=long_short_len,
        long_long_len=long_long_len,
        long_long_prob=long_long_prob,
        )

    print(f"train chunks: {len(train_loader.dataset)}")
    if val_loader is not None:
        print(f"val chunks: {len(val_loader.dataset)}")
    print(f"vocab size: {tokenizer.vocab_size}")
    _goal_ids_for_log = _detect_goal_token_ids(tokenizer) or []
    print(
        f"goal_token_ids: {_goal_ids_for_log} "
        f"({[tokenizer.id_to_token[i] for i in _goal_ids_for_log]})"
    )
    print(f"split_seed: {split_seed_value}, run_seed: {seed}")
    event_id_to_name = list(tokenizer.id_to_token)

    use_delta_t_loss = loss_delta_t_weight > 0.0
    use_loc_loss = loss_loc_weight > 0.0
    use_under_pressure_loss = loss_under_pressure_weight > 0.0
    use_possession_change_loss = loss_possession_change_weight > 0.0
    use_half_end_loss = loss_half_end_weight > 0.0
    model_num_cont_features = sum(2 if name == "loc" else 1 for name in cont_feature_order)
    base_dataset = train_loader.dataset.base_dataset
    meta = getattr(base_dataset, "meta", {}) if base_dataset is not None else {}
    team_vocab_size = len(meta.get("teams", {}).get("id_to_token", []))
    player_vocab_size = len(meta.get("players", {}).get("id_to_token", []))
    position_vocab_size = len(meta.get("positions", {}).get("id_to_token", []))
    team_season_vocab_size = int(getattr(train_loader.dataset, "team_season_vocab_size", 1))

    if "team" in discrete_input_heads or "team" in discrete_output_heads:
        if team_vocab_size == 0:
            raise ValueError("team vocab missing in meta; rebuild dataset with team ids.")
    if "player" in discrete_input_heads or "player" in discrete_output_heads:
        if player_vocab_size == 0:
            raise ValueError("player vocab missing in meta; rebuild dataset with player ids.")
    if "position" in discrete_input_heads or "position" in discrete_output_heads:
        if position_vocab_size == 0:
            raise ValueError("position vocab missing in meta; rebuild dataset with position ids.")
    if use_active_lineup_context and player_vocab_size == 0:
        raise ValueError("active lineup context requires player vocab; rebuild dataset with player ids.")

    train_label_counts, train_label_total, train_label_stats_source = compute_train_label_stats(
        train_loader.dataset.base_dataset,
        train_loader.dataset.match_indices,
        tokenizer.vocab_size,
        index_path=index_path,
    )
    train_label_freq = train_label_counts.to(torch.float64) / max(train_label_total, 1)
    train_label_prob = train_label_freq[train_label_counts > 0]
    train_label_entropy = (
        float((-(train_label_prob * torch.log(train_label_prob))).sum().item())
        if train_label_prob.numel() > 0
        else float("nan")
    )
    logit_adjustment = None
    if logit_adjustment_tau and logit_adjustment_tau != 0.0:
        logit_adjustment = torch.zeros_like(train_label_freq, dtype=torch.float64)
        nonzero = train_label_freq > 0
        logit_adjustment[nonzero] = torch.log(train_label_freq[nonzero])
        logit_adjustment = logit_adjustment * float(logit_adjustment_tau)
    rare_token_mask_p005 = (train_label_counts > 0) & (train_label_freq < rare_token_threshold_p005)
    rare_token_mask_p001 = (train_label_counts > 0) & (train_label_freq < rare_token_threshold_p001)
    print(
        "train label stats: "
        f"targets={train_label_total}, entropy={train_label_entropy:.4f}, "
        f"rare<{rare_token_threshold_p005:.3%}={int(rare_token_mask_p005.sum().item())}, "
        f"rare<{rare_token_threshold_p001:.3%}={int(rare_token_mask_p001.sum().item())}, "
        f"source={train_label_stats_source}"
    )
    if logit_adjustment is not None:
        nonzero_count = int((train_label_freq > 0).sum().item())
        print(f"logit adjustment: tau={logit_adjustment_tau}, nonzero_classes={nonzero_count}")

    print(f"aux_input_mode: {aux_input_mode_normalized}")
    print(f"cont_feature_order: {cont_feature_order} (num_cont_features={model_num_cont_features})")
    print(f"min_tail_chunk_events: {min_tail_chunk_events}")
    print(f"discrete_input_heads: {discrete_input_heads}")
    print(f"discrete_output_heads: {discrete_output_heads}")
    print(f"use_home_away_input_embed: {'team' in discrete_input_heads}")
    print(f"use_active_lineup_context: {use_active_lineup_context}")
    print(f"use_spatial_context: {use_spatial_context}")
    print(f"use_team_season_context: {use_team_season_context}")
    print(f"team_season_vocab_size: {team_season_vocab_size}")
    print(f"max_visible_spatial_players: {max_visible_spatial_players}")
    print(f"delta_t_tiny_threshold: {delta_t_tiny_threshold}")
    print(f"loss_delta_t_tiny_weight: {loss_delta_t_tiny_weight}")
    if rare_train_dataset is not None:
        print(
            f"rare mix curriculum: ratios={list(rare_mix_schedule_ratios)} "
            f"progress={list(rare_mix_schedule_progress)}"
        )
    if long_train_dataset is not None:
        if long_mix_schedule_ratios:
            print(
                f"long-time mix curriculum: ratios={list(long_mix_schedule_ratios)} "
                f"progress={list(long_mix_schedule_progress)}; "
                f"short_len={long_short_len} long_len={long_long_len} long_prob={long_long_prob}"
            )
        else:
            print(
                f"long-time mix: ratio={long_mix_ratio} (flat, no curriculum); "
                f"short_len={long_short_len} long_len={long_long_len} long_prob={long_long_prob}"
            )

    gpt_config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=max_events_per_window,
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        dropout=dropout,
        bias=bias,
        use_relative_attention_bias=use_relative_attention_bias,
        relative_attention_distance_buckets=relative_attention_distance_buckets,
        relative_attention_time_buckets=relative_attention_time_buckets,
        wide_ffn_layers=wide_ffn_layers,
        num_moe_experts=num_moe_experts,
        num_experts_per_token=num_experts_per_token,
        num_cont_features=model_num_cont_features,
        team_vocab_size=team_vocab_size if "team" in set(discrete_input_heads + discrete_output_heads) else 0,
        team_season_vocab_size=team_season_vocab_size if use_team_season_context else 0,
        player_vocab_size=(
            player_vocab_size
            if ("player" in set(discrete_input_heads + discrete_output_heads) or use_active_lineup_context)
            else 0
        ),
        position_vocab_size=position_vocab_size if "position" in set(discrete_input_heads + discrete_output_heads) else 0,
        discrete_input_heads=discrete_input_heads,
        discrete_output_heads=discrete_output_heads,
        use_active_lineup_context=use_active_lineup_context,
        use_spatial_context=use_spatial_context,
        use_team_season_context=use_team_season_context,
        team_season_alpha=team_season_alpha,
        loss_event_weight=loss_event_weight,
        loss_delta_t_weight=loss_delta_t_weight,
        loss_soft_condition_weight=loss_soft_condition_weight,
        loss_delta_t_tiny_weight=loss_delta_t_tiny_weight,
        loss_team_weight=loss_team_weight,
        loss_player_weight=loss_player_weight,
        loss_position_weight=loss_position_weight,
        loss_loc_weight=loss_loc_weight,
        loss_under_pressure_weight=loss_under_pressure_weight,
        loss_possession_change_weight=loss_possession_change_weight,
        loss_seq_id_weight=loss_seq_id_weight,
        seq_id_tok_embd_dim=seq_id_tok_embd_dim,
        goal_token_ids=_detect_goal_token_ids(tokenizer),
        loss_half_end_weight=loss_half_end_weight,
        delta_t_tiny_threshold=delta_t_tiny_threshold,
        loc_huber_delta=loc_huber_delta,
    )
    model = GPT(gpt_config).to(device_obj)
    if compile:
        model = torch.compile(model)

    optimizer = AdamW(model.parameters(), lr=learning_rate, betas=(beta1, beta2), weight_decay=weight_decay)

    history: Dict[str, Any] = {
        "train": [],
        "train_event_nll": [],
        "train_steps": [],
        "train_throughput": [],
        "train_rare_mix_ratio": [],
        "train_long_mix_ratio": [],
        "val": [],
        "val_objective_loss": [],
        "val_steps": [],
        "val_perplexity": [],
        "val_top1": [],
        "val_top5": [],
        "val_top10": [],
        "val_macro_f1": [],
        "val_macro_specificity": [],
        "val_adj": [],
        "val_adj_objective_loss": [],
        "val_adj_perplexity": [],
        "val_adj_top1": [],
        "val_adj_top5": [],
        "val_adj_top10": [],
        "val_adj_macro_f1": [],
        "val_adj_macro_specificity": [],
        "val_adj_prediction_entropy": [],
        "val_prediction_entropy": [],
        "val_rare_nll_p005": [],
        "val_rare_nll_p001": [],
        "val_rare_support_p005": [],
        "val_rare_support_p001": [],
        "val_delta_t_mae": [],
        "val_delta_t_rmse": [],
        "val_delta_t_median_ae": [],
        "val_delta_t_p90_ae": [],
        "val_delta_t_bias": [],
        "val_delta_t_pred_mean": [],
        "val_delta_t_target_mean": [],
        "val_delta_t_count": [],
        "val_train_gap": [],
        "val_throughput": [],
        "val_seq_id_bce": [],
        "val_seq_id_acc": [],
        "val_half_end_bce": [],
        "val_half_end_acc": [],
        "seq_id_phase": [],
        "disc_warmup_phase": [],
        "rare_threshold_p005": rare_token_threshold_p005,
        "rare_threshold_p001": rare_token_threshold_p001,
        "train_label_total": int(train_label_total),
        "train_label_entropy": train_label_entropy,
        "train_label_stats_source": train_label_stats_source,
        "logit_adjustment_tau": logit_adjustment_tau,
    }
    if throughput_debug:
        history["train_throughput_compute"] = []
        history["train_throughput_wall"] = []
        history["train_data_wait_time"] = []
        history["train_compute_time"] = []
        history["train_step_time"] = []
        history["train_data_wait_pct"] = []
        history["train_padding_efficiency"] = []
        history["train_token_slots"] = []
    best_val_objective_loss = float("inf")
    best_val_objective_loss_epoch = -1
    best_checkpoint_path: Optional[Path] = None

    global_step = 0
    start_epoch = 0
    record_interval_steps = log_interval * log_record_multiplier if log_interval > 0 else 0
    metrics_path = out_path / "metrics.json"

    if resume_from_checkpoint and init_from_checkpoint:
        raise ValueError("Set only one of resume_from_checkpoint or init_from_checkpoint.")

    def _canonical_state_key(key: str) -> str:
        for prefix in ("_orig_mod.", "module."):
            while key.startswith(prefix):
                key = key[len(prefix):]
        return key

    def _load_init_checkpoint(path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(f"Init checkpoint not found: {path}")
        print(f"Initializing from checkpoint weights: {path}")
        checkpoint = torch.load(path, map_location=device_obj, weights_only=False)
        state_dict = checkpoint.get("model", checkpoint)
        if not isinstance(state_dict, dict):
            raise ValueError(f"Unexpected checkpoint format in {path}")

        cleaned_state = {}
        mismatched_keys = []
        unexpected_keys = []
        model_state = model.state_dict()
        canonical_to_model_key: Dict[str, str] = {}
        for model_key in model_state.keys():
            canonical = _canonical_state_key(model_key)
            canonical_to_model_key.setdefault(canonical, model_key)

        for key, value in state_dict.items():
            if not isinstance(value, torch.Tensor):
                continue
            canonical_key = _canonical_state_key(key)
            target_key = canonical_to_model_key.get(canonical_key)
            if target_key is None:
                unexpected_keys.append(key)
                continue
            if model_state[target_key].shape != value.shape:
                mismatched_keys.append((target_key, tuple(value.shape), tuple(model_state[target_key].shape)))
                continue
            cleaned_state[target_key] = value

        missing_keys, _ = model.load_state_dict(cleaned_state, strict=False)
        loaded_ratio = len(cleaned_state) / max(len(model_state), 1)

        if unexpected_keys:
            print(f"  Skipped {len(unexpected_keys)} unexpected keys (not in current model).")
        if mismatched_keys:
            preview = ", ".join(f"{k} {src}->{dst}" for k, src, dst in mismatched_keys[:3])
            more = "..." if len(mismatched_keys) > 3 else ""
            print(f"  Skipped {len(mismatched_keys)} keys with shape mismatch: {preview}{more}")
        if missing_keys:
            print(f"  Missing {len(missing_keys)} keys after init load (expected for new heads).")
        print(
            f"  Loaded {len(cleaned_state)}/{len(model_state)} model tensors "
            f"({loaded_ratio:.1%} match ratio)."
        )
        if loaded_ratio < float(init_min_loaded_ratio):
            raise ValueError(
                f"Init checkpoint match ratio {loaded_ratio:.1%} is below "
                f"init_min_loaded_ratio={float(init_min_loaded_ratio):.1%}. "
                "Likely wrong checkpoint/config pair."
            )
        print("Init checkpoint loaded (optimizer state not restored).")

    if init_from_checkpoint:
        _load_init_checkpoint(Path(init_from_checkpoint))

    # Load checkpoint if resuming
    if resume_from_checkpoint:
        checkpoint_path = Path(resume_from_checkpoint)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        print(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device_obj, weights_only = False)
        
        # Load model state
        model.load_state_dict(checkpoint["model"])
        print("Loaded model weights")
        
        # Load optimizer state
        optimizer.load_state_dict(checkpoint["optimizer"])
        print("Loaded optimizer state")
        
        # Restore training state
        # Checkpoints are typically saved at the end of an epoch (after validation).
        # If saved at end of epoch N, we resume from epoch N+1.
        # If saved during epoch N (mid-epoch validation), we'll restart epoch N (some batches redone).
        saved_epoch = checkpoint.get("epoch", 0)
        start_epoch = saved_epoch + 1  # Resume from next epoch (handles end-of-epoch saves)
        global_step = checkpoint.get("global_step", 0)
        best_val_objective_loss = checkpoint.get(
            "best_val_objective_loss",
            checkpoint.get("best_val_loss", float("inf")),
        )
        print(
            f"Resuming from epoch {start_epoch} (checkpoint was at epoch {saved_epoch}), "
            f"global_step {global_step}, best_val_objective_loss {best_val_objective_loss:.4f}"
        )
        
        # Try to load history from metrics.json if it exists
        if metrics_path.exists():
            try:
                with metrics_path.open("r", encoding="utf-8") as fh:
                    saved_metrics = json.load(fh)
                    # Restore history if available
                    if "train" in saved_metrics:
                        history["train"] = saved_metrics.get("train", [])
                    if "val" in saved_metrics:
                        history["val"] = saved_metrics.get("val", [])
                    if "val_objective_loss" in saved_metrics:
                        history["val_objective_loss"] = saved_metrics.get("val_objective_loss", [])
                    if "val_perplexity" in saved_metrics:
                        history["val_perplexity"] = saved_metrics.get("val_perplexity", [])
                    if "val_top1" in saved_metrics:
                        history["val_top1"] = saved_metrics.get("val_top1", [])
                    if "val_top5" in saved_metrics:
                        history["val_top5"] = saved_metrics.get("val_top5", [])
                    if "val_top10" in saved_metrics:
                        history["val_top10"] = saved_metrics.get("val_top10", [])
                    if "val_macro_f1" in saved_metrics:
                        history["val_macro_f1"] = saved_metrics.get("val_macro_f1", [])
                    if "val_macro_specificity" in saved_metrics:
                        history["val_macro_specificity"] = saved_metrics.get("val_macro_specificity", [])
                    if "val_adj" in saved_metrics:
                        history["val_adj"] = saved_metrics.get("val_adj", [])
                    if "val_adj_objective_loss" in saved_metrics:
                        history["val_adj_objective_loss"] = saved_metrics.get("val_adj_objective_loss", [])
                    if "val_adj_perplexity" in saved_metrics:
                        history["val_adj_perplexity"] = saved_metrics.get("val_adj_perplexity", [])
                    if "val_adj_top1" in saved_metrics:
                        history["val_adj_top1"] = saved_metrics.get("val_adj_top1", [])
                    if "val_adj_top5" in saved_metrics:
                        history["val_adj_top5"] = saved_metrics.get("val_adj_top5", [])
                    if "val_adj_top10" in saved_metrics:
                        history["val_adj_top10"] = saved_metrics.get("val_adj_top10", [])
                    if "val_adj_macro_f1" in saved_metrics:
                        history["val_adj_macro_f1"] = saved_metrics.get("val_adj_macro_f1", [])
                    if "val_adj_macro_specificity" in saved_metrics:
                        history["val_adj_macro_specificity"] = saved_metrics.get("val_adj_macro_specificity", [])
                    if "val_adj_prediction_entropy" in saved_metrics:
                        history["val_adj_prediction_entropy"] = saved_metrics.get("val_adj_prediction_entropy", [])
                    if "val_prediction_entropy" in saved_metrics:
                        history["val_prediction_entropy"] = saved_metrics.get("val_prediction_entropy", [])
                    if "val_rare_nll_p005" in saved_metrics:
                        history["val_rare_nll_p005"] = saved_metrics.get("val_rare_nll_p005", [])
                    if "val_rare_nll_p001" in saved_metrics:
                        history["val_rare_nll_p001"] = saved_metrics.get("val_rare_nll_p001", [])
                    if "val_rare_support_p005" in saved_metrics:
                        history["val_rare_support_p005"] = saved_metrics.get("val_rare_support_p005", [])
                    if "val_rare_support_p001" in saved_metrics:
                        history["val_rare_support_p001"] = saved_metrics.get("val_rare_support_p001", [])
                    if "val_delta_t_mae" in saved_metrics:
                        history["val_delta_t_mae"] = saved_metrics.get("val_delta_t_mae", [])
                    if "val_delta_t_rmse" in saved_metrics:
                        history["val_delta_t_rmse"] = saved_metrics.get("val_delta_t_rmse", [])
                    if "val_delta_t_median_ae" in saved_metrics:
                        history["val_delta_t_median_ae"] = saved_metrics.get("val_delta_t_median_ae", [])
                    if "val_delta_t_p90_ae" in saved_metrics:
                        history["val_delta_t_p90_ae"] = saved_metrics.get("val_delta_t_p90_ae", [])
                    if "val_delta_t_bias" in saved_metrics:
                        history["val_delta_t_bias"] = saved_metrics.get("val_delta_t_bias", [])
                    if "val_delta_t_pred_mean" in saved_metrics:
                        history["val_delta_t_pred_mean"] = saved_metrics.get("val_delta_t_pred_mean", [])
                    if "val_delta_t_target_mean" in saved_metrics:
                        history["val_delta_t_target_mean"] = saved_metrics.get("val_delta_t_target_mean", [])
                    if "val_delta_t_count" in saved_metrics:
                        history["val_delta_t_count"] = saved_metrics.get("val_delta_t_count", [])
                    if "val_train_gap" in saved_metrics:
                        history["val_train_gap"] = saved_metrics.get("val_train_gap", [])
                    if "train_event_nll" in saved_metrics:
                        history["train_event_nll"] = saved_metrics.get("train_event_nll", [])
                    if "val_steps" in saved_metrics:
                        history["val_steps"] = saved_metrics.get("val_steps", [])
                    if "train_throughput" in saved_metrics:
                        history["train_throughput"] = saved_metrics.get("train_throughput", [])
                    if "train_rare_mix_ratio" in saved_metrics:
                        history["train_rare_mix_ratio"] = saved_metrics.get("train_rare_mix_ratio", [])
                    if "train_long_mix_ratio" in saved_metrics:
                        history["train_long_mix_ratio"] = saved_metrics.get("train_long_mix_ratio", [])
                    if throughput_debug and "train_throughput_compute" in saved_metrics:
                        history["train_throughput_compute"] = saved_metrics.get("train_throughput_compute", [])
                    if throughput_debug and "train_throughput_wall" in saved_metrics:
                        history["train_throughput_wall"] = saved_metrics.get("train_throughput_wall", [])
                    if throughput_debug and "train_data_wait_time" in saved_metrics:
                        history["train_data_wait_time"] = saved_metrics.get("train_data_wait_time", [])
                    if throughput_debug and "train_compute_time" in saved_metrics:
                        history["train_compute_time"] = saved_metrics.get("train_compute_time", [])
                    if throughput_debug and "train_step_time" in saved_metrics:
                        history["train_step_time"] = saved_metrics.get("train_step_time", [])
                    if throughput_debug and "train_data_wait_pct" in saved_metrics:
                        history["train_data_wait_pct"] = saved_metrics.get("train_data_wait_pct", [])
                    if throughput_debug and "train_padding_efficiency" in saved_metrics:
                        history["train_padding_efficiency"] = saved_metrics.get("train_padding_efficiency", [])
                    if throughput_debug and "train_token_slots" in saved_metrics:
                        history["train_token_slots"] = saved_metrics.get("train_token_slots", [])
                    if "val_throughput" in saved_metrics:
                        history["val_throughput"] = saved_metrics.get("val_throughput", [])
                    print("Loaded training history from metrics.json")
            except Exception as e:
                print(f"Warning: Could not load history from metrics.json: {e}")
        
        # Restore best checkpoint path - check if ckpt_best.pt exists in output directory
        potential_best_path = out_path / "ckpt_best.pt"
        if potential_best_path.exists():
            best_checkpoint_path = potential_best_path
            print(f"Found existing best checkpoint: {best_checkpoint_path}")
        
        print("Checkpoint loaded successfully!")

    steps_per_epoch_estimate = max(len(train_loader), 1)
    total_planned_steps = max(epochs * steps_per_epoch_estimate, 1)
    if warmup_steps > 0:
        effective_warmup_steps = min(int(warmup_steps), total_planned_steps)
    elif warmup_ratio > 0:
        effective_warmup_steps = min(int(total_planned_steps * float(warmup_ratio)), total_planned_steps)
    else:
        effective_warmup_steps = 0

    def get_scheduled_lr(step_index: int) -> float:
        if effective_warmup_steps <= 0:
            return learning_rate
        if step_index < effective_warmup_steps:
            return learning_rate * float(step_index + 1) / float(effective_warmup_steps)
        return learning_rate

    initial_lr = get_scheduled_lr(global_step)
    for param_group in optimizer.param_groups:
        param_group["lr"] = initial_lr
    if effective_warmup_steps > 0:
        print(
            f"lr warmup enabled: {effective_warmup_steps} steps "
            f"({100.0 * effective_warmup_steps / total_planned_steps:.1f}% of {total_planned_steps} planned steps)"
        )

    def write_checkpoint(filename: str) -> Path:
        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "model_config": gpt_config,
            "config": config,
            "epoch": epoch,
            "global_step": global_step,
            "best_val_objective_loss": best_val_objective_loss,
            "best_val_loss": best_val_objective_loss,
            "tokenizer": {
                "pad_token_id": tokenizer.pad_token_id,
                "id_to_token": tokenizer.id_to_token,
                "token_to_id": tokenizer.token_to_id,
            },
        }
        path = out_path / filename
        torch.save(checkpoint, path)
        return path

    def register_checkpoint(path: Path) -> None:
        nonlocal best_checkpoint_path
        if best_checkpoint_path is not None and best_checkpoint_path != path:
            try:
                if best_checkpoint_path.exists():
                    best_checkpoint_path.unlink()
            except OSError:
                pass
        best_checkpoint_path = path

    # ── Sequence identification setup ─────────────────────────────────────────
    # NOTE: the fake-sequence adversarial branch was retired (see the note
    # near the top of this file). It is inert while loss_seq_id_weight = 0.
    use_seq_id_loss = loss_seq_id_weight > 0.0
    fake_dataset: Optional[FakeSequenceDataset] = None
    if use_seq_id_loss and seq_id_fake_path:
        raise RuntimeError(
            "loss_seq_id_weight > 0 requires data/fake_sequence_dataset.py, "
            "which was retired and is not shipped with this supplement. "
            "Set loss_seq_id_weight = 0 in your config."
        )
    elif use_seq_id_loss:
        print("[seq_id] no seq_id_fake_path set — phase 1 will use on-the-fly only (phase 2 mode from start)")
    seq_id_phase = 1 if (fake_dataset is not None) else 2
    seq_id_loss_ema = float("nan")      # EMA of training seq_id BCE
    seq_id_running_acc_ema = float("nan")  # EMA of step-level seq_id accuracy
    seq_id_ema_alpha = 0.2              # EMA smoothing factor (~5-step window)
    # GAN phase: True = discriminator warmup (transformer detached from seq_id grad),
    #            False = generator update active (gradient flows to transformer).
    discriminator_warmup_phase = True

    # NLL-onset gate for seq_id task. When the gate is disabled (threshold==0
    # AND min/max steps both 0), seq_id is active from step 1.
    seq_id_onset_gate_active = use_seq_id_loss and (
        seq_id_nll_onset_threshold > 0.0 or seq_id_onset_max_steps > 0
    )
    seq_id_task_active = use_seq_id_loss and not seq_id_onset_gate_active
    nll_ema = float("nan")
    nll_derivative = float("nan")

    # Wall-clock emergency checkpoint.
    train_start_time = time.time()
    emergency_save_done = False

    train_base_dataset = train_loader.dataset.base_dataset
    train_match_indices = list(train_loader.dataset.match_indices)
    train_rare_schedule = (
        normalize_mix_schedule(rare_mix_schedule_ratios, rare_mix_schedule_progress, name="rare_mix_schedule")
        if rare_train_dataset is not None
        else []
    )
    train_long_schedule = (
        normalize_mix_schedule(long_mix_schedule_ratios, long_mix_schedule_progress, name="long_mix_schedule")
        if long_train_dataset is not None
        else []
    )
    train_persistent_workers = persistent_workers and num_workers > 0
    if random_chunk_offset_per_epoch and chunking == "fixed" and train_persistent_workers:
        print(
            "random_chunk_offset_per_epoch enabled: forcing non-persistent train workers "
            "so offsets refresh each epoch."
        )
        train_persistent_workers = False

    def build_normal_train_dataset_for_epoch(offset: int) -> StatsBombWindowedDataset:
        return StatsBombWindowedDataset(
            base_dataset=train_base_dataset,
            tokenizer=tokenizer,
            match_indices=train_match_indices,
            max_events_per_window=max_events_per_window,
            chunking=chunking,
            fixed_chunk_offset=offset,
            include_segment_start_chunk=include_segment_start_chunk,
            min_tail_chunk_events=min_tail_chunk_events,
            include_optional_features=include_optional_features,
            include_active_lineup_context=use_active_lineup_context,
            include_spatial_context=use_spatial_context,
            include_team_season_context=use_team_season_context,
            max_visible_spatial_players=max_visible_spatial_players,
        )

    def build_train_loader_for_epoch(offset: int, rare_ratio: float, long_ratio: float) -> DataLoader:
        train_dataset_epoch = build_normal_train_dataset_for_epoch(offset)

        # Collect any active fine-tuning sources (rare + long-time gaps).
        # Each entry: (dataset, mix_ratio). The normal pool gets the remainder.
        extras: List[Tuple[Any, float]] = []
        eff_rare = max(0.0, min(1.0, float(rare_ratio)))
        if rare_train_dataset is not None and eff_rare > 0.0:
            extras.append((rare_train_dataset, eff_rare))
        eff_long = max(0.0, min(1.0, float(long_ratio)))
        if long_train_dataset is not None and eff_long > 0.0:
            extras.append((long_train_dataset, eff_long))

        if not extras:
            return DataLoader(
                train_dataset_epoch,
                batch_size=batch_size,
                shuffle=True,
                num_workers=num_workers,
                pin_memory=pin_memory,
                persistent_workers=train_persistent_workers,
                collate_fn=windowed_collate_fn,
            )

        extras_sum = sum(r for _, r in extras)
        if extras_sum >= 1.0:
            # Clip so normal still gets a non-negative slice; renormalise extras.
            scale = 0.999 / extras_sum
            extras = [(d, r * scale) for d, r in extras]
            extras_sum = sum(r for _, r in extras)
        n_normal = len(train_dataset_epoch)
        datasets = [train_dataset_epoch] + [d for d, _ in extras]
        normal_w = (1.0 - extras_sum) / max(n_normal, 1)
        weights = [normal_w] * n_normal
        for d, r in extras:
            weights.extend([r / max(len(d), 1)] * len(d))
        combined_train = ConcatDataset(datasets)
        combined_train.base_dataset = train_base_dataset
        combined_train.match_indices = train_match_indices
        combined_train.team_season_vocab_size = getattr(train_dataset_epoch, "team_season_vocab_size", 1)
        sampler = WeightedRandomSampler(
            weights=weights,
            num_samples=n_normal,
            replacement=True,
        )
        return DataLoader(
            combined_train,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=train_persistent_workers,
            collate_fn=windowed_collate_fn,
        )

    for epoch in range(start_epoch, epochs):
        if rare_train_dataset is not None:
            rare_train_dataset.set_epoch(epoch)
        if long_train_dataset is not None:
            long_train_dataset.set_epoch(epoch)
        current_rare_mix_ratio = (
            rare_mix_ratio_for_epoch(epoch, epochs, train_rare_schedule)
            if train_rare_schedule
            else max(0.0, float(rare_mix_ratio if rare_train_dataset is not None else 0.0))
        )
        current_long_mix_ratio = (
            rare_mix_ratio_for_epoch(epoch, epochs, train_long_schedule)
            if train_long_schedule
            else max(0.0, float(long_mix_ratio if long_train_dataset is not None else 0.0))
        )
        if chunking == "fixed":
            offset_cap = min(max_events_per_window - 1, max(0, int(chunk_offset_max)))
            epoch_chunk_offset = random.randint(0, offset_cap) if (random_chunk_offset_per_epoch and offset_cap > 0) else 0
            train_loader = build_train_loader_for_epoch(epoch_chunk_offset, current_rare_mix_ratio, current_long_mix_ratio)
            print(
                f"epoch {epoch + 1}/{epochs}: fixed chunk offset {epoch_chunk_offset} "
                f"(include_segment_start_chunk={include_segment_start_chunk}, "
                f"rare_mix_ratio={current_rare_mix_ratio:.3f}, long_mix_ratio={current_long_mix_ratio:.3f})"
            )
        else:
            train_loader = build_train_loader_for_epoch(0, current_rare_mix_ratio, current_long_mix_ratio)
            print(
                f"epoch {epoch + 1}/{epochs}: "
                f"rare_mix_ratio={current_rare_mix_ratio:.3f}, long_mix_ratio={current_long_mix_ratio:.3f}"
            )
        print(f"epoch {epoch + 1}/{epochs}: starting ({len(train_loader)} steps)")
        history["train_rare_mix_ratio"].append(float(current_rare_mix_ratio))
        history["train_long_mix_ratio"].append(float(current_long_mix_ratio))

        model.train()
        running_loss = 0.0
        running_event_nll_sum = 0.0
        running_event_token_count = 0
        running_individual_losses = defaultdict(float)
        steps = 0
        epoch_tokens = 0
        epoch_token_slots = 0
        epoch_compute_time = 0.0
        epoch_data_wait_time = 0.0
        epoch_step_time = 0.0

        train_iter = iter(train_loader)
        while True:
            if max_steps_per_epoch is not None and steps >= max_steps_per_epoch:
                break
            if throughput_debug:
                step_start = time.perf_counter()
                data_wait_start = time.perf_counter()
            try:
                batch = next(train_iter)
            except StopIteration:
                break
            if throughput_debug:
                epoch_data_wait_time += time.perf_counter() - data_wait_start
            step = steps + 1
            compute_start = time.perf_counter()
            current_lr = get_scheduled_lr(global_step)
            for param_group in optimizer.param_groups:
                param_group["lr"] = current_lr

            # Inject fake sequences for the sequence-identification task.
            if seq_id_task_active and seq_id_fake_ratio > 0:
                inject_fake_sequences(
                    batch=batch,
                    fake_dataset=fake_dataset,
                    model=model if seq_id_phase == 2 else None,
                    device=device_obj,
                    pad_id=tokenizer.pad_token_id,
                    fake_ratio=seq_id_fake_ratio,
                    b_prime_ratio=seq_id_b_prime_ratio,
                    onthefly_ratio=seq_id_onthefly_ratio if seq_id_phase == 2 else 0.0,
                    corrupt_ratio=seq_id_corrupt_ratio if seq_id_phase == 2 else 0.0,
                    phase=seq_id_phase,
                    prefix_ratio=seq_id_prefix_ratio,
                    temperature=seq_id_temperature,
                    top_k=seq_id_top_k,
                )

            input_ids, labels_event, model_kwargs = prepare_model_inputs(
                batch=batch,
                device=device_obj,
                use_delta_t_loss=use_delta_t_loss,
                use_loc_loss=use_loc_loss,
                use_under_pressure_loss=use_under_pressure_loss,
                use_possession_change_loss=use_possession_change_loss,
                use_seq_id_loss=seq_id_task_active,
                cont_feature_order=cont_feature_order,
                discrete_input_heads=discrete_input_heads,
                discrete_output_heads=discrete_output_heads,
                use_active_lineup_context=use_active_lineup_context,
                use_spatial_context=use_spatial_context,
                use_team_season_context=use_team_season_context,
                non_blocking=non_blocking_device_transfer,
                use_half_end_loss=use_half_end_loss,
            )

            autocast_ctx = (
                torch.autocast(device_type=device_obj.type, dtype=autocast_dtype, enabled=True)
                if use_amp
                else nullcontext()
            )
            with autocast_ctx:
                if seq_id_task_active:
                    model_kwargs["detach_seq_id"] = discriminator_warmup_phase
                logits_event, loss, individual_losses = model(
                    input_ids,
                    targets=labels_event,
                    **model_kwargs,
                )
                if logit_adjustment is not None:
                    logit_adjustment_device = logit_adjustment.to(
                        device=logits_event.device,
                        dtype=logits_event.dtype,
                    )
                    adjusted_logits_event = logits_event - logit_adjustment_device
                    adjusted_loss_event = GPT._masked_cross_entropy(adjusted_logits_event, labels_event)
                    loss = loss - model.config.loss_event_weight * individual_losses["event"]
                    loss = loss + model.config.loss_event_weight * adjusted_loss_event
                    individual_losses["event"] = adjusted_loss_event
            if use_grad_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if grad_clip and grad_clip > 0:
                if use_grad_scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            if use_grad_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            
            with torch.no_grad():
                mask = labels_event != -1
                valid_tokens = int(mask.sum().item())
                epoch_tokens += valid_tokens
                if throughput_debug:
                    epoch_token_slots += int(labels_event.numel())
                if valid_tokens > 0:
                    logits_flat = logits_event[mask]
                    if logit_adjustment is not None:
                        logits_flat = logits_flat - logit_adjustment.to(
                            device=logits_flat.device,
                            dtype=logits_flat.dtype,
                        )
                    labels_flat = labels_event[mask]
                    log_probs = F.log_softmax(logits_flat, dim=-1)
                    nll_per_token = -log_probs[torch.arange(labels_flat.size(0), device=device_obj), labels_flat]
                    running_event_nll_sum += float(nll_per_token.sum().item())
                    running_event_token_count += valid_tokens
            epoch_compute_time += time.perf_counter() - compute_start
            if throughput_debug:
                epoch_step_time += time.perf_counter() - step_start

            running_loss += loss.item()
            for loss_name, loss_value in individual_losses.items():
                running_individual_losses[loss_name] += loss_value.item()

            # Smoothed event-NLL slope for the seq_id onset gate.
            if valid_tokens > 0:
                step_event_nll = float(nll_per_token.mean().item())
                if math.isnan(nll_ema):
                    nll_ema = step_event_nll
                    nll_derivative = float("nan")
                else:
                    new_nll_ema = (1.0 - seq_id_nll_ema_alpha) * nll_ema + seq_id_nll_ema_alpha * step_event_nll
                    nll_derivative = nll_ema - new_nll_ema   # positive = improving
                    nll_ema = new_nll_ema

            # NLL-onset gate: activate seq_id task once the LM is settled, with
            # a hard step floor and ceiling.
            if seq_id_onset_gate_active and not seq_id_task_active:
                if seq_id_onset_max_steps > 0 and global_step >= seq_id_onset_max_steps:
                    seq_id_task_active = True
                    print(
                        f"[seq_id] forced activation at step {global_step} "
                        f"(reached onset_max_steps={seq_id_onset_max_steps})"
                    )
                elif (
                    global_step >= seq_id_onset_min_steps
                    and seq_id_nll_onset_threshold > 0.0
                    and not math.isnan(nll_derivative)
                    and nll_derivative < seq_id_nll_onset_threshold
                ):
                    seq_id_task_active = True
                    print(
                        f"[seq_id] NLL derivative {nll_derivative:.5f} < "
                        f"{seq_id_nll_onset_threshold} at step {global_step} — seq_id task activated"
                    )

            # Seq-id EMA tracking and phase/GAN cycle logic.
            if seq_id_task_active and "seq_id" in individual_losses:
                step_seq_id = individual_losses["seq_id"].item()
                if math.isnan(seq_id_loss_ema):
                    seq_id_loss_ema = step_seq_id
                else:
                    seq_id_loss_ema = (1.0 - seq_id_ema_alpha) * seq_id_loss_ema + seq_id_ema_alpha * step_seq_id

                if "seq_id_step_acc" in individual_losses:
                    step_acc = individual_losses["seq_id_step_acc"].item()
                    if math.isnan(seq_id_running_acc_ema):
                        seq_id_running_acc_ema = step_acc
                    else:
                        seq_id_running_acc_ema = (1.0 - seq_id_ema_alpha) * seq_id_running_acc_ema + seq_id_ema_alpha * step_acc

                # Phase 1→2 fake-source transition (unchanged).
                if seq_id_phase == 1 and seq_id_loss_ema < seq_id_phase_threshold:
                    seq_id_phase = 2
                    print(
                        f"[seq_id] Phase 1→2 at step {global_step}: "
                        f"ema={seq_id_loss_ema:.4f} < threshold={seq_id_phase_threshold}"
                    )

                # GAN discriminator warmup → generator active.
                if discriminator_warmup_phase and seq_id_loss_ema < seq_id_disc_warmup_threshold:
                    discriminator_warmup_phase = False
                    print(
                        f"[seq_id GAN] step {global_step}: discriminator trained "
                        f"(ema={seq_id_loss_ema:.4f}) → generator update now active"
                    )
                # Generator active → re-warm discriminator when accuracy degrades.
                elif (
                    not discriminator_warmup_phase
                    and seq_id_disc_rewarm
                    and not math.isnan(seq_id_running_acc_ema)
                    and seq_id_running_acc_ema < seq_id_gen_floor_threshold
                ):
                    discriminator_warmup_phase = True
                    print(
                        f"[seq_id GAN] step {global_step}: accuracy degraded "
                        f"(acc_ema={seq_id_running_acc_ema:.3f}) → discriminator re-warming"
                    )

            steps += 1
            global_step += 1

            # One-shot wall-clock emergency checkpoint.
            if (
                save_checkpoints
                and not emergency_save_done
                and emergency_save_seconds > 0.0
                and (time.time() - train_start_time) >= emergency_save_seconds
            ):
                elapsed = time.time() - train_start_time
                emergency_path = write_checkpoint("ckpt_last.pt")
                emergency_save_done = True
                print(
                    f"[emergency-checkpoint] step {global_step}, "
                    f"elapsed {elapsed:.0f}s ≥ {emergency_save_seconds:.0f}s "
                    f"— wrote {emergency_path}"
                )

            if step % log_interval == 0 or step == 1:
                avg_loss = running_loss / steps
                train_event_nll = running_event_nll_sum / max(running_event_token_count, 1)
                loss_str = (
                    f"epoch {epoch + 1}/{epochs} step {step}: "
                    f"train loss {avg_loss:.4f}, train_nll {train_event_nll:.4f}, lr {current_lr:.2e}"
                )
                if running_individual_losses:
                    individual_strs = [f"{k}: {v/steps:.4f}" for k, v in running_individual_losses.items()]
                    loss_str += f" ({', '.join(individual_strs)})"
                print(loss_str)

            # Validation during training
            should_validate = (eval_every_n_steps > 0 and val_loader is not None and global_step % eval_every_n_steps == 0)
            if should_validate:
                val_metrics = evaluate(
                    model,
                    val_loader,
                    device_obj,
                    use_delta_t_loss,
                    use_loc_loss,
                    seq_id_task_active,
                    cont_feature_order,
                    discrete_input_heads,
                    discrete_output_heads,
                    rare_token_mask_p005,
                    rare_token_mask_p001,
                    autocast_dtype,
                    use_amp,
                    logit_adjustment,
                    event_id_to_name,
                    max_val_steps,
                    non_blocking_device_transfer,
                    use_half_end_loss=use_half_end_loss,
                )
                val_loss = val_metrics["loss"]
                val_objective_loss = val_metrics["objective_loss"]
                running_train_nll = running_event_nll_sum / max(running_event_token_count, 1)
                history["val_steps"].append({
                    "epoch": epoch + 1,
                    "step": global_step,
                    "loss": val_loss,
                    "objective_loss": val_objective_loss,
                    "perplexity": val_metrics["perplexity"],
                    "top1": val_metrics["top1"],
                    "top5": val_metrics["top5"],
                    "top10": val_metrics["top10"],
                    "macro_f1": val_metrics["macro_f1"],
                    "macro_specificity": val_metrics["macro_specificity"],
                    "adj_loss": val_metrics["adj_loss"],
                    "adj_objective_loss": val_metrics["adj_objective_loss"],
                    "adj_perplexity": val_metrics["adj_perplexity"],
                    "adj_top1": val_metrics["adj_top1"],
                    "adj_top5": val_metrics["adj_top5"],
                    "adj_top10": val_metrics["adj_top10"],
                    "adj_macro_f1": val_metrics["adj_macro_f1"],
                    "adj_macro_specificity": val_metrics["adj_macro_specificity"],
                    "adj_prediction_entropy": val_metrics["adj_prediction_entropy"],
                    "prediction_entropy": val_metrics["prediction_entropy"],
                    "rare_nll_p005": val_metrics["rare_nll_p005"],
                    "rare_nll_p001": val_metrics["rare_nll_p001"],
                    "rare_support_p005": val_metrics["rare_support_p005"],
                    "rare_support_p001": val_metrics["rare_support_p001"],
                    "throughput_tokens_per_sec": val_metrics["throughput_tokens_per_sec"],
                    "delta_t_mae": val_metrics["delta_t_mae"],
                    "delta_t_rmse": val_metrics["delta_t_rmse"],
                    "delta_t_median_ae": val_metrics["delta_t_median_ae"],
                    "delta_t_p90_ae": val_metrics["delta_t_p90_ae"],
                    "delta_t_bias": val_metrics["delta_t_bias"],
                    "delta_t_pred_mean": val_metrics["delta_t_pred_mean"],
                    "delta_t_target_mean": val_metrics["delta_t_target_mean"],
                    "delta_t_count": val_metrics["delta_t_count"],
                    "delta_t_worst_types": val_metrics["delta_t_worst_types"],
                    "train_val_gap": val_loss - running_train_nll,
                    "individual_losses": val_metrics.get("individual_losses", {}),
                })
                val_log = (
                    f"[validation] step {global_step}: val nll {val_loss:.4f}, "
                    f"val objective {val_objective_loss:.4f}, "
                    f"top1 {val_metrics['top1']:.3f}, top5 {val_metrics['top5']:.3f}, "
                    f"macro_f1 {val_metrics['macro_f1']:.3f}, "
                    f"macro_spec {val_metrics['macro_specificity']:.3f}"
                )
                if val_metrics["delta_t_count"] > 0:
                    val_log += (
                        f", dt_mae {val_metrics['delta_t_mae']:.3f}m, "
                        f"dt_p90 {val_metrics['delta_t_p90_ae']:.3f}m, "
                        f"dt_bias {val_metrics['delta_t_bias']:.3f}m"
                    )
                if logit_adjustment is not None:
                    val_log += (
                        f", adj_nll {val_metrics['adj_loss']:.4f}, "
                        f"adj_top1 {val_metrics['adj_top1']:.3f}, "
                        f"adj_macro_f1 {val_metrics['adj_macro_f1']:.3f}"
                    )
                print(val_log)
                
                if save_checkpoints and val_objective_loss < best_val_objective_loss:
                    best_val_objective_loss = val_objective_loss
                    best_val_objective_loss_epoch = epoch + 1
                    best_path = write_checkpoint("ckpt_best.pt")
                    register_checkpoint(best_path)
                    print(f"[checkpoint] new best saved at {best_path}")
                
                save_metrics(history, metrics_path, best_val_objective_loss, best_checkpoint_path)
                model.train()

        # End of epoch
        epoch_train_loss = running_loss / max(steps, 1)
        epoch_train_nll = running_event_nll_sum / max(running_event_token_count, 1)
        history["train"].append(epoch_train_loss)
        history["train_event_nll"].append(epoch_train_nll)
        train_throughput = epoch_tokens / epoch_compute_time if epoch_compute_time > 0 and epoch_tokens > 0 else 0.0
        history["train_throughput"].append(train_throughput)
        if throughput_debug:
            train_throughput_wall = epoch_tokens / epoch_step_time if epoch_step_time > 0 and epoch_tokens > 0 else 0.0
            data_wait_pct = (100.0 * epoch_data_wait_time / epoch_step_time) if epoch_step_time > 0 else 0.0
            padding_efficiency = (epoch_tokens / epoch_token_slots) if epoch_token_slots > 0 else 0.0
            history["train_throughput_compute"].append(train_throughput)
            history["train_throughput_wall"].append(train_throughput_wall)
            history["train_data_wait_time"].append(epoch_data_wait_time)
            history["train_compute_time"].append(epoch_compute_time)
            history["train_step_time"].append(epoch_step_time)
            history["train_data_wait_pct"].append(data_wait_pct)
            history["train_padding_efficiency"].append(padding_efficiency)
            history["train_token_slots"].append(int(epoch_token_slots))
            print(
                f"epoch {epoch + 1}/{epochs}: avg train loss {epoch_train_loss:.4f}, "
                f"train_nll {epoch_train_nll:.4f}, throughput_compute {train_throughput:.0f} tok/s, "
                f"throughput_wall {train_throughput_wall:.0f} tok/s, data_wait {data_wait_pct:.1f}%, "
                f"pad_eff {100.0 * padding_efficiency:.1f}%"
            )
        else:
            print(
                f"epoch {epoch + 1}/{epochs}: avg train loss {epoch_train_loss:.4f}, "
                f"train_nll {epoch_train_nll:.4f}, throughput {train_throughput:.0f} tok/s"
            )

        if val_loader is not None:
            val_metrics = evaluate(
                model,
                val_loader,
                device_obj,
                use_delta_t_loss,
                use_loc_loss,
                seq_id_task_active,
                cont_feature_order,
                discrete_input_heads,
                discrete_output_heads,
                rare_token_mask_p005,
                rare_token_mask_p001,
                autocast_dtype,
                use_amp,
                logit_adjustment,
                event_id_to_name,
                max_val_steps,
                non_blocking_device_transfer,
                use_half_end_loss=use_half_end_loss,
            )
            val_loss = val_metrics["loss"]
            val_objective_loss = val_metrics["objective_loss"]
            history["val"].append(val_loss)
            history["val_objective_loss"].append(val_objective_loss)
            history["val_perplexity"].append(val_metrics["perplexity"])
            history["val_top1"].append(val_metrics["top1"])
            history["val_top5"].append(val_metrics["top5"])
            history["val_top10"].append(val_metrics["top10"])
            history["val_macro_f1"].append(val_metrics["macro_f1"])
            history["val_macro_specificity"].append(val_metrics["macro_specificity"])
            history["val_adj"].append(val_metrics["adj_loss"])
            history["val_adj_objective_loss"].append(val_metrics["adj_objective_loss"])
            history["val_adj_perplexity"].append(val_metrics["adj_perplexity"])
            history["val_adj_top1"].append(val_metrics["adj_top1"])
            history["val_adj_top5"].append(val_metrics["adj_top5"])
            history["val_adj_top10"].append(val_metrics["adj_top10"])
            history["val_adj_macro_f1"].append(val_metrics["adj_macro_f1"])
            history["val_adj_macro_specificity"].append(val_metrics["adj_macro_specificity"])
            history["val_adj_prediction_entropy"].append(val_metrics["adj_prediction_entropy"])
            history["val_prediction_entropy"].append(val_metrics["prediction_entropy"])
            history["val_rare_nll_p005"].append(val_metrics["rare_nll_p005"])
            history["val_rare_nll_p001"].append(val_metrics["rare_nll_p001"])
            history["val_rare_support_p005"].append(val_metrics["rare_support_p005"])
            history["val_rare_support_p001"].append(val_metrics["rare_support_p001"])
            history["val_delta_t_mae"].append(val_metrics["delta_t_mae"])
            history["val_delta_t_rmse"].append(val_metrics["delta_t_rmse"])
            history["val_delta_t_median_ae"].append(val_metrics["delta_t_median_ae"])
            history["val_delta_t_p90_ae"].append(val_metrics["delta_t_p90_ae"])
            history["val_delta_t_bias"].append(val_metrics["delta_t_bias"])
            history["val_delta_t_pred_mean"].append(val_metrics["delta_t_pred_mean"])
            history["val_delta_t_target_mean"].append(val_metrics["delta_t_target_mean"])
            history["val_delta_t_count"].append(val_metrics["delta_t_count"])
            history["val_train_gap"].append(val_loss - epoch_train_nll)
            history["val_throughput"].append(val_metrics["throughput_tokens_per_sec"])
            history["val_seq_id_bce"].append(val_metrics.get("seq_id_bce", float("nan")))
            history["val_seq_id_acc"].append(val_metrics.get("seq_id_acc", float("nan")))
            history["val_half_end_bce"].append(val_metrics.get("half_end_bce", float("nan")))
            history["val_half_end_acc"].append(val_metrics.get("half_end_acc", float("nan")))
            history["seq_id_phase"].append(seq_id_phase)
            history["disc_warmup_phase"].append(int(discriminator_warmup_phase))
            val_log = (
                f"epoch {epoch + 1}/{epochs}: val nll {val_loss:.4f}, "
                f"val objective {val_objective_loss:.4f}, "
                f"top1 {val_metrics['top1']:.3f}, top5 {val_metrics['top5']:.3f}, "
                f"macro_f1 {val_metrics['macro_f1']:.3f}, "
                f"macro_spec {val_metrics['macro_specificity']:.3f}, "
                f"gap {val_loss - epoch_train_nll:.4f}"
            )
            if val_metrics["delta_t_count"] > 0:
                val_log += (
                    f", dt_mae {val_metrics['delta_t_mae']:.3f}m, "
                    f"dt_p90 {val_metrics['delta_t_p90_ae']:.3f}m, "
                    f"dt_bias {val_metrics['delta_t_bias']:.3f}m"
                )
            if logit_adjustment is not None:
                val_log += (
                    f", adj_nll {val_metrics['adj_loss']:.4f}, "
                    f"adj_top1 {val_metrics['adj_top1']:.3f}, "
                    f"adj_macro_f1 {val_metrics['adj_macro_f1']:.3f}"
                )
            if seq_id_task_active and not math.isnan(val_metrics.get("seq_id_bce", float("nan"))):
                val_log += (
                    f", seq_id_bce {val_metrics['seq_id_bce']:.4f}, "
                    f"seq_id_acc {val_metrics['seq_id_acc']:.3f} "
                    f"(phase {seq_id_phase})"
                )
            if use_half_end_loss and not math.isnan(val_metrics.get("half_end_bce", float("nan"))):
                val_log += (
                    f", half_end_bce {val_metrics['half_end_bce']:.4f}, "
                    f"half_end_acc {val_metrics['half_end_acc']:.3f}"
                )
            print(val_log)

            # Epoch-based phase 1→2 fallback: pre-generated fakes are keyed to
            # fixed window positions, but random_chunk_offset_per_epoch shifts
            # win_start every epoch, so lookups miss after epoch 1. Force phase 2
            # at the epoch boundary if the EMA threshold hasn't fired on its own.
            if seq_id_task_active and seq_id_phase == 1 and (epoch + 1) >= seq_id_phase1_max_epochs:
                seq_id_phase = 2
                print(
                    f"[seq_id] Phase 1→2 forced at end of epoch {epoch + 1} "
                    f"(seq_id_phase1_max_epochs={seq_id_phase1_max_epochs}, "
                    f"ema={seq_id_loss_ema:.4f})"
                )

            if save_checkpoints:
                write_checkpoint("ckpt_last.pt")
            if save_checkpoints and val_objective_loss < best_val_objective_loss:
                best_val_objective_loss = val_objective_loss
                best_val_objective_loss_epoch = epoch + 1
                best_path = write_checkpoint("ckpt_best.pt")
                register_checkpoint(best_path)
                print(f"[checkpoint] new best saved at {best_path}")
            
            # Early stopping
            if early_stopping_patience > 0 and best_val_objective_loss_epoch >= 0:
                epochs_since_best = (epoch + 1) - best_val_objective_loss_epoch
                if epochs_since_best >= early_stopping_patience:
                    print(
                        f"[early stopping] No objective improvement for {epochs_since_best:.1f} "
                        f"epochs. Best: {best_val_objective_loss:.4f}"
                    )
                    break
            
            save_metrics(history, metrics_path, best_val_objective_loss, best_checkpoint_path)
        else:
            history["val"].append(float("nan"))
            history["val_objective_loss"].append(float("nan"))
            history["val_perplexity"].append(float("nan"))
            history["val_top1"].append(float("nan"))
            history["val_top5"].append(float("nan"))
            history["val_top10"].append(float("nan"))
            history["val_macro_f1"].append(float("nan"))
            history["val_macro_specificity"].append(float("nan"))
            history["val_adj"].append(float("nan"))
            history["val_adj_objective_loss"].append(float("nan"))
            history["val_adj_perplexity"].append(float("nan"))
            history["val_adj_top1"].append(float("nan"))
            history["val_adj_top5"].append(float("nan"))
            history["val_adj_top10"].append(float("nan"))
            history["val_adj_macro_f1"].append(float("nan"))
            history["val_adj_macro_specificity"].append(float("nan"))
            history["val_adj_prediction_entropy"].append(float("nan"))
            history["val_prediction_entropy"].append(float("nan"))
            history["val_rare_nll_p005"].append(float("nan"))
            history["val_rare_nll_p001"].append(float("nan"))
            history["val_rare_support_p005"].append(0)
            history["val_rare_support_p001"].append(0)
            history["val_delta_t_mae"].append(float("nan"))
            history["val_delta_t_rmse"].append(float("nan"))
            history["val_delta_t_median_ae"].append(float("nan"))
            history["val_delta_t_p90_ae"].append(float("nan"))
            history["val_delta_t_bias"].append(float("nan"))
            history["val_delta_t_pred_mean"].append(float("nan"))
            history["val_delta_t_target_mean"].append(float("nan"))
            history["val_delta_t_count"].append(0)
            history["val_train_gap"].append(float("nan"))
            history["val_throughput"].append(0.0)
        
        if rare_val_loader is not None:
            rare_val_metrics = evaluate(
                model,
                rare_val_loader,
                device_obj,
                use_delta_t_loss,
                use_loc_loss,
                seq_id_task_active,
                cont_feature_order,
                discrete_input_heads,
                discrete_output_heads,
                rare_token_mask_p005,
                rare_token_mask_p001,
                autocast_dtype,
                use_amp,
                logit_adjustment,
                event_id_to_name,
                max_val_steps,
                non_blocking_device_transfer,
                use_half_end_loss=use_half_end_loss,
            )
            print(
                f"epoch {epoch + 1}/{epochs} [rare val]: "
                f"nll {rare_val_metrics['loss']:.4f}, "
                f"top1 {rare_val_metrics['top1']:.3f}, "
                f"macro_f1 {rare_val_metrics['macro_f1']:.3f}, "
                f"rare_nll_p001 {rare_val_metrics['rare_nll_p001']:.4f}"
            )
            history.setdefault("rare_val", []).append(rare_val_metrics["loss"])
            history.setdefault("rare_val_nll_p001", []).append(rare_val_metrics["rare_nll_p001"])
            history.setdefault("rare_val_top1", []).append(rare_val_metrics["top1"])
            history.setdefault("rare_val_macro_f1", []).append(rare_val_metrics["macro_f1"])

    save_metrics(history, metrics_path, best_val_objective_loss, best_checkpoint_path)
    plot_losses(history, out_path / plot_filename)

    config_path = out_path / "config_used.json"
    with config_path.open("w", encoding="utf-8") as fh:
        json.dump(config, fh, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
