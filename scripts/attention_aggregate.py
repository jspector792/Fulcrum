"""Aggregate attention-distance statistics across validation sequences.

Notes on attention extraction
-----------------------------
This codebase does NOT use a HuggingFace-style `output_attentions=True`
flag. The custom GPT in model.py uses `torch.nn.functional.scaled_dot_product_attention`
(SDPA flash path) when no relative bias is set; SDPA does not expose the
softmax attention matrix. The non-flash code path inside
`CausalSelfAttention.forward` does compute the softmax weights explicitly,
so we use a context-manager monkey-patch that swaps each attention
module's `forward` to a version that runs the slow path and saves the
softmax weights on the module. The original forwards are restored on
exit.

This is fine for audit sample sizes (n_samples a few hundred at most).
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import runpy
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from data.statsbomb_dataset import StatsBombMatchDataset
from data.statsbomb_sequence import _train_val_indices
from goal_experiments_simplified import (
    load_model,
    resolve_cont_feature_order, build_cont_features,
    prepare_match,
)
from model import CausalSelfAttention


# ── Attention capture ────────────────────────────────────────────────────────

@contextmanager
def capture_attention_weights(model: torch.nn.Module):
    """Patch every CausalSelfAttention to capture softmax attention weights.

    Yields a dict {module_name: list_of_(B, n_head, T, T) cpu tensors}.
    Captures accumulate across multiple forward passes; clear the lists if
    you want a fresh batch.
    """
    captures: Dict[str, List[torch.Tensor]] = {}
    originals: Dict[str, callable] = {}

    def _make_forward(mod: CausalSelfAttention, cap_list: List[torch.Tensor]):
        def fwd(x: torch.Tensor, time_values: Optional[torch.Tensor] = None) -> torch.Tensor:
            B, T, C = x.size()
            q, k, v = mod.c_attn(x).split(mod.n_embd, dim=2)
            head_dim = C // mod.n_head
            k = k.view(B, T, mod.n_head, head_dim).transpose(1, 2)
            q = q.view(B, T, mod.n_head, head_dim).transpose(1, 2)
            v = v.view(B, T, mod.n_head, head_dim).transpose(1, 2)
            attn_bias = (
                mod._build_causal_attention_bias(
                    seq_len=T, device=x.device, dtype=q.dtype, time_values=time_values,
                )
                if mod.use_relative_attention_bias else None
            )
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            if attn_bias is not None:
                att = att + attn_bias
            else:
                causal = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
                att = att.masked_fill(causal, float("-inf"))
            att = F.softmax(att, dim=-1)
            # Save on CPU in float32 to keep memory under control across many samples.
            cap_list.append(att.detach().to(dtype=torch.float32, device="cpu"))
            # No dropout — eval-only path.
            y = att @ v
            y = y.transpose(1, 2).contiguous().view(B, T, C)
            y = mod.c_proj(y)
            return y
        return fwd

    for name, m in model.named_modules():
        if isinstance(m, CausalSelfAttention):
            captures[name] = []
            originals[name] = m.forward
            m.forward = _make_forward(m, captures[name])
    try:
        yield captures
    finally:
        for name, m in model.named_modules():
            if isinstance(m, CausalSelfAttention) and name in originals:
                m.forward = originals[name]


# ── Distance helpers ─────────────────────────────────────────────────────────

def _query_position_distances(
    attn: torch.Tensor,  # (n_head, T, T)
) -> torch.Tensor:
    """Per-query expected position distance E_p[|q - p|].

    Returns (n_head, T): for each head and query position q, the expected
    absolute distance |q - p| under the attention distribution attn[h, q, :].
    """
    n_head, T, _ = attn.shape
    positions = torch.arange(T, dtype=torch.float32)
    rel = (positions.view(1, T, 1) - positions.view(1, 1, T)).abs()  # (1, T, T)
    return (attn * rel).sum(dim=-1)  # (n_head, T)


def _query_position_p95(
    attn: torch.Tensor,
) -> torch.Tensor:
    """Per-query 95th-percentile attended position distance.

    For each (head, q), interpret the row attn[h, q, :] as a probability mass
    over positions, compute the CDF over |q - p| sorted ascending, and find
    the smallest distance d such that the cumulative mass up to d ≥ 0.95.
    """
    n_head, T, _ = attn.shape
    positions = torch.arange(T, dtype=torch.float32)
    distances = (positions.view(1, T, 1) - positions.view(1, 1, T)).abs()  # (1, T, T)
    sorted_d, order = torch.sort(distances.expand(n_head, T, T), dim=-1)    # (n_head, T, T)
    # Gather the attn weights along the same order.
    sorted_attn = torch.gather(attn, dim=-1, index=order)
    cdf = sorted_attn.cumsum(dim=-1)
    hit = cdf >= 0.95
    idx = hit.float().argmax(dim=-1)        # (n_head, T) — first True index
    # If no row crosses 0.95 (numerically possible if all mass is on padding-ish
    # logits before softmax), fall back to the max distance.
    no_hit = ~hit.any(dim=-1)
    if no_hit.any():
        idx = idx.clone()
        idx[no_hit] = sorted_d.size(-1) - 1
    return torch.gather(sorted_d, -1, idx.unsqueeze(-1)).squeeze(-1)         # (n_head, T)


# ── Args ─────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Aggregate attention-distance stats over a validation sample.")
    p.add_argument("--config", default=None, help="Training config (for index_path, meta_path).")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--index_path", default=None)
    p.add_argument("--meta_path", default=None)
    p.add_argument("--n_samples", type=int, default=500)
    p.add_argument("--context_events", type=int, default=200,
                   help="Number of seed events per sample (also the sequence length used for attention).")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None)
    p.add_argument("--allow_tf32", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = args.allow_tf32
        torch.backends.cudnn.allow_tf32 = args.allow_tf32

    cfg_overrides: Dict = {}
    if args.config:
        cfg_overrides = runpy.run_path(args.config)

    def _pick(cli_val, key, fallback):
        if cli_val:
            return cli_val
        v = cfg_overrides.get(key)
        return str(v) if isinstance(v, str) and v.strip() else fallback

    meta_path = _pick(args.meta_path, "meta_path", "data/processed_fused/meta_statsbomb_entity_active_spatial.pkl")
    index_path = _pick(args.index_path, "index_path", "data/processed_fused/statsbomb_entity_active_spatial_index.json")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading model from {args.checkpoint}")
    model, ckpt_cfg = load_model(Path(args.checkpoint), device)
    model.eval()

    cont_feature_order = resolve_cont_feature_order(ckpt_cfg, model.config.num_cont_features)
    use_team_season = bool(getattr(model.config, "use_team_season_context", False))
    need_lineup = (
        bool(getattr(model.config, "use_active_lineup_context", False))
        or "player" in (getattr(model.config, "discrete_output_heads", None) or [])
    )
    discrete_in = list(getattr(model.config, "discrete_input_heads", None) or [])
    include_optional = (
        any(x in {"under_pressure", "possession_change"} for x in cont_feature_order) or need_lineup
    )

    print(f"Loading dataset")
    dataset = StatsBombMatchDataset(
        data_path=None, meta_path=meta_path, index_path=index_path,
        map_location="cpu", include_optional_features=include_optional,
    )

    split_seed = int(ckpt_cfg.get("split_seed") or cfg_overrides.get("split_seed") or 42)
    val_ratio = float(ckpt_cfg.get("val_ratio", cfg_overrides.get("val_ratio", 0.1)))
    _, val_idx = _train_val_indices(len(dataset), val_ratio, split_seed)
    if not val_idx:
        raise SystemExit("Validation split is empty; cannot run attention audit.")

    rng = random.Random(args.seed)
    sampled_match_idxs = rng.sample(val_idx, k=min(args.n_samples, len(val_idx)))
    print(f"Sampling {len(sampled_match_idxs)} matches from {len(val_idx)} val matches.")

    n_layers = model.config.n_layer
    n_heads = model.config.n_head

    # Stats[layer][head] -> list of (mean_attn_distance, p95_attn_distance) per sample
    means: List[List[List[float]]] = [[[] for _ in range(n_heads)] for _ in range(n_layers)]
    p95s:  List[List[List[float]]] = [[[] for _ in range(n_heads)] for _ in range(n_layers)]

    use_amp = device.type == "cuda"
    autocast_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if use_amp else nullcontext()
    )

    for n_processed, match_idx in enumerate(sampled_match_idxs, 1):
        pm = prepare_match(
            dataset, int(match_idx), args.context_events,
            cont_feature_order, use_team_season, need_lineup,
            model.config.block_size,
        )
        if pm is None or pm.seed_len < 4:
            continue
        T = pm.seed_len

        # Build a single-row tensor batch from the seed.
        def _bt(attr):
            return getattr(pm, attr)[-T:].unsqueeze(0).to(device)

        idx_tok    = _bt("seed_tokens").to(torch.long)
        team_ids   = _bt("seed_team_ids").to(torch.long)        if "team"   in discrete_in else None
        tseas_ids  = _bt("seed_team_season_ids").to(torch.long) if use_team_season else None
        ha_ids     = _bt("seed_home_away_ids").to(torch.long)   if ("team" in discrete_in or need_lineup) else None
        player_ids = _bt("seed_player_ids").to(torch.long)      if "player" in discrete_in else None
        abs_time   = _bt("seed_abs_time").to(torch.float32)
        delta_t    = _bt("seed_delta_t").to(torch.float32)
        loc_xy     = _bt("seed_loc_xy").to(torch.float32)
        hg         = _bt("seed_home_goals").to(torch.float32)
        ag         = _bt("seed_away_goals").to(torch.float32)
        lt         = _bt("seed_lead_trail").to(torch.float32)
        up         = _bt("seed_under_pressure").to(torch.float32)
        pc         = _bt("seed_possession_change").to(torch.float32)
        lhpi       = _bt("seed_lineup_home_player_ids").to(torch.long)   if need_lineup else None
        lapi       = _bt("seed_lineup_away_player_ids").to(torch.long)   if need_lineup else None
        lhm        = _bt("seed_lineup_home_mask").to(torch.uint8)        if need_lineup else None
        lam        = _bt("seed_lineup_away_mask").to(torch.uint8)        if need_lineup else None

        cf = build_cont_features(
            cont_feature_order, loc_xy, abs_time, delta_t, hg, ag, lt, up, pc,
            model.config.num_cont_features,
        )

        with torch.no_grad(), autocast_ctx, capture_attention_weights(model) as captures:
            # We don't care about the model's outputs — just the captured attention.
            _ = model(
                idx_tok,
                cont_features=cf, time_values=abs_time,
                inputs_team=team_ids, inputs_team_season=tseas_ids,
                inputs_home_away=ha_ids, inputs_player=player_ids,
                lineup_home_player_ids=lhpi, lineup_away_player_ids=lapi,
                lineup_home_mask=lhm, lineup_away_mask=lam,
            )

        # Captures is keyed by module name like "transformer.h.0.attn".
        # Sort by the layer index.
        keys = sorted(
            captures.keys(),
            key=lambda s: int(s.split("transformer.h.")[1].split(".")[0])
            if "transformer.h." in s else -1,
        )
        for layer_idx, key in enumerate(keys):
            cap_list = captures[key]
            if not cap_list:
                continue
            attn = cap_list[0][0]  # (n_head, T, T) — drop the batch dim
            mean_per_head = _query_position_distances(attn).mean(dim=-1)   # (n_head,)
            p95_per_head  = _query_position_p95(attn).mean(dim=-1)         # (n_head,)
            for h in range(n_heads):
                means[layer_idx][h].append(float(mean_per_head[h].item()))
                p95s [layer_idx][h].append(float(p95_per_head[h].item()))

        if n_processed % 50 == 0:
            print(f"  processed {n_processed}/{len(sampled_match_idxs)}")

    # Aggregate and write CSV.
    csv_path = out_dir / "attention_aggregate_stats.csv"
    print(f"Writing {csv_path}")
    with csv_path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["layer", "head",
                    "mean_attn_distance_mean", "mean_attn_distance_std",
                    "p95_attn_distance_mean", "p95_attn_distance_std"])
        for layer_idx in range(n_layers):
            for h in range(n_heads):
                mvals = means[layer_idx][h]
                pvals = p95s[layer_idx][h]
                if not mvals:
                    w.writerow([layer_idx, h, "", "", "", ""])
                    continue
                mt = torch.tensor(mvals, dtype=torch.float32)
                pt = torch.tensor(pvals, dtype=torch.float32)
                w.writerow([
                    layer_idx, h,
                    float(mt.mean().item()), float(mt.std(unbiased=False).item()),
                    float(pt.mean().item()), float(pt.std(unbiased=False).item()),
                ])

    # Print summary table.
    print("\nlayer head |  mean   p95")
    for layer_idx in range(n_layers):
        for h in range(n_heads):
            mvals = means[layer_idx][h]
            pvals = p95s[layer_idx][h]
            if not mvals:
                continue
            mm = sum(mvals) / len(mvals)
            pm_ = sum(pvals) / len(pvals)
            print(f"  {layer_idx:>3} {h:>3}  | {mm:6.2f} {pm_:6.2f}")

    # ── Figure ────────────────────────────────────────────────────────────
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        print(f"matplotlib unavailable ({exc}); skipping figure.")
        return

    mean_grid = torch.zeros(n_layers, n_heads)
    p95_grid  = torch.zeros(n_layers, n_heads)
    for layer_idx in range(n_layers):
        for h in range(n_heads):
            if means[layer_idx][h]:
                mean_grid[layer_idx, h] = sum(means[layer_idx][h]) / len(means[layer_idx][h])
                p95_grid [layer_idx, h] = sum(p95s [layer_idx][h]) / len(p95s [layer_idx][h])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, grid, title in zip(axes, [mean_grid, p95_grid], ["mean attn distance", "p95 attn distance"]):
        im = ax.imshow(grid.numpy(), aspect="auto", cmap="viridis", origin="lower")
        ax.set_xlabel("head")
        ax.set_ylabel("layer")
        ax.set_xticks(range(n_heads))
        ax.set_yticks(range(n_layers))
        ax.set_title(title)
        plt.colorbar(im, ax=ax, label="positions")
    fig.suptitle(f"Attention distance — {len(sampled_match_idxs)} val sequences")
    fig.tight_layout()
    fig_path = out_dir / "attention_aggregate.png"
    fig.savefig(fig_path, dpi=150)
    print(f"Figure → {fig_path}")


if __name__ == "__main__":
    main()
