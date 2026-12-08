"""Train a tabular LEM on converted StatsBomb data.

Recipe follows upstream "0001 Train Tabular LEMs.py" (full mode): Adam,
lr 1e-3, batch 1024, BCEWithLogits on 101-way one-hot targets, dropout 0.3,
4 epochs, validation on 100k fixed rows every 10k batches, best-val
checkpoint kept. Optional additions for the convergence runs: --patience
(stop after that many evals without a relative val-loss improvement of at
least --min_rel_improvement; --epochs then acts as a cap) and --deadline (a
Unix time after which training stops cleanly so the caller can still simulate).
The architecture is upstream lib/lem.py's MLP (the one the
paper's parameter counts correspond to), not 0001's MLP, which cannot run as
released (it is built with input_size = seq_len).

The 6x-expanded training table of upstream arrange_data_for_tabular is not
materialised: each training row (event j, variable v) is assembled on the
fly. One epoch is one pass over a random permutation of all 6 * n_events
(event, variable) pairs, which is what an epoch over upstream's shuffled
table is.

Usage:
    python experiments/lem_baseline/train_lem.py --data_dir out/lem_baseline/data \
        --out_dir out/lem_baseline/holdout_mlp10m --hidden 2220 2220 2220
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from lem_core import CONTEXT_VARS, EVENT_VARS, MLP, N_EVENT, OUTPUT_SIZE, assemble_inputs, build_match_features, n_params


def load_split(path: Path, seq_len: int):
    df = pd.read_parquet(path)
    feats, targets = [], []
    for _, g in df.groupby("match_id", sort=False):
        f, t = build_match_features(g[EVENT_VARS + CONTEXT_VARS].to_numpy(np.int16), seq_len)
        feats.append(f)
        targets.append(t)
    return torch.from_numpy(np.concatenate(feats)), torch.from_numpy(np.concatenate(targets))


def batch_tensors(feats, targets, rows, device):
    ev = torch.div(rows, N_EVENT, rounding_mode="floor")
    var = rows % N_EVENT
    f, t = feats[ev].to(device, non_blocking=True), targets[ev].to(device, non_blocking=True)
    var = var.to(device)
    x = assemble_inputs(f.long(), t.long(), var)
    y = t.long().gather(1, var.unsqueeze(1)).squeeze(1).clamp(0, OUTPUT_SIZE - 1)
    return x, F.one_hot(y, OUTPUT_SIZE).float()


@torch.no_grad()
def evaluate(model, feats, targets, rows, device, batch_size, criterion):
    model.eval()
    losses = []
    for i in range(0, len(rows), batch_size):
        x, y = batch_tensors(feats, targets, rows[i:i + batch_size], device)
        losses.append(criterion(model(x), y).item())
    model.train()
    return float(np.mean(losses))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", type=Path, required=True)
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--seq_len", type=int, default=3)
    p.add_argument("--hidden", type=int, nargs="+", default=[2220, 2220, 2220])
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch_size", type=int, default=1024)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--eval_every", type=int, default=10_000)
    p.add_argument("--val_rows", type=int, default=100_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val_seed", type=int, default=42,
                   help="Seed for the fixed validation subset, kept separate from --seed so every training seed "
                        "is scored on the same rows.")
    p.add_argument("--patience", type=int, default=0,
                   help="Stop after this many consecutive evals without a relative val-loss improvement of at "
                        "least --min_rel_improvement over the best so far. 0 (default) disables it (upstream recipe).")
    p.add_argument("--min_rel_improvement", type=float, default=1e-4)
    p.add_argument("--deadline", type=float, default=None,
                   help="Unix time; training stops after the first batch past it (final eval and outputs still written).")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--allow_tf32", action="store_true", help="TF32 matmuls on Ampere+ GPUs.")
    p.add_argument("--max_batches", type=int, default=None, help="Debug: stop after this many batches.")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    t0 = time.time()
    tr_f, tr_t = load_split(args.data_dir / "train.parquet", args.seq_len)
    va_f, va_t = load_split(args.data_dir / "val.parquet", args.seq_len)
    if device.type == "cuda":  # ~2 GB for the full training set as int16
        tr_f, tr_t, va_f, va_t = (x.to(device) for x in (tr_f, tr_t, va_f, va_t))
    print(f"loaded {len(tr_t):,} train / {len(va_t):,} val events in {time.time() - t0:.0f}s")

    g = torch.Generator().manual_seed(args.seed)
    val_g = torch.Generator().manual_seed(args.val_seed)
    val_rows = torch.randperm(len(va_t) * N_EVENT, generator=val_g)[:args.val_rows]
    if device.type == "cuda":
        val_rows = val_rows.to(device)

    model = MLP(args.seq_len, args.hidden, OUTPUT_SIZE, dropout_rate=args.dropout).to(device)
    print(f"MLP {args.hidden} seq_len={args.seq_len}: {n_params(model):,} parameters")
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    log_path = args.out_dir / "train_log.csv"
    log_path.write_text("epoch,batch,train_loss,val_loss,elapsed_s\n")
    best, step, running = float("inf"), 0, []
    best_for_patience, evals_since_improvement = float("inf"), 0
    stop_reason, last_eval_step, epoch = "max_epochs", -1, 0
    t0 = time.time()

    def run_eval() -> bool:
        """Evaluate, log, keep ckpt_best.pt; return True if patience is exhausted."""
        nonlocal best, best_for_patience, evals_since_improvement, running, last_eval_step
        val = evaluate(model, va_f, va_t, val_rows, device, args.batch_size * 4, criterion)
        train_loss = np.mean(running) if running else float("nan")
        with log_path.open("a") as fh:
            fh.write(f"{epoch},{step},{train_loss:.6f},{val:.6f},{time.time() - t0:.0f}\n")
        print(f"epoch {epoch} batch {step}: train {train_loss:.5f} val {val:.5f}", flush=True)
        running, last_eval_step = [], step
        if val < best:
            best = val
            torch.save(model.state_dict(), args.out_dir / "ckpt_best.pt")
        if val < best_for_patience * (1.0 - args.min_rel_improvement):
            best_for_patience, evals_since_improvement = val, 0
        else:
            evals_since_improvement += 1
        return args.patience > 0 and evals_since_improvement >= args.patience

    stop = False
    for epoch in range(args.epochs):
        perm = torch.randperm(len(tr_t) * N_EVENT, generator=g)
        if device.type == "cuda":
            perm = perm.to(device)
        for i in range(0, len(perm) - args.batch_size + 1, args.batch_size):  # drop_last, as upstream
            x, y = batch_tensors(tr_f, tr_t, perm[i:i + args.batch_size], device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running.append(loss.item())
            step += 1
            if step % args.eval_every == 0 or step == args.max_batches:
                if run_eval():
                    stop, stop_reason = True, "patience"
            if not stop and step == args.max_batches:
                stop, stop_reason = True, "max_batches"
            if not stop and args.deadline is not None and time.time() >= args.deadline:
                stop, stop_reason = True, "deadline"
                print(f"deadline reached at epoch {epoch} batch {step}; stopping", flush=True)
            if stop:
                break
        if stop:
            break
    if last_eval_step != step:  # final partial interval
        run_eval()
    torch.save(model.state_dict(), args.out_dir / "ckpt_last.pt")
    (args.out_dir / "model_config.json").write_text(json.dumps({
        "seq_len": args.seq_len, "hidden": args.hidden, "dropout": args.dropout,
        "n_params": n_params(model), "best_val_loss": best, "batches": step,
        "epochs_run": epoch + 1, "stop_reason": stop_reason,
        "train_events": len(tr_t), "val_events": len(va_t), "args": {k: str(v) for k, v in vars(args).items()},
    }, indent=2))
    print(f"done ({stop_reason}): {step} batches, {epoch + 1} epoch(s), best val {best:.5f}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
