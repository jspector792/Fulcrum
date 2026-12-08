"""
Baseline 1-step Markov chain model for event sequence prediction.

This module provides a simple non-neural baseline that models transitions
between event types using maximum likelihood estimation with Laplace smoothing.
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from typing import Any, Dict

import numpy as np
import torch


def build_markov(train_loader, alpha: float = 1.0) -> Dict[str, Any]:
    """
    Build a 1-step Markov chain transition model from training data.

    Args:
        train_loader: DataLoader for training sequences. Each batch should have
            a "labels" tensor of shape (B, T) with event token IDs, where
            padding is indicated by -1.
        alpha: Laplace smoothing parameter (default: 1.0).

    Returns:
        Dictionary containing:
            - "probs": (num_events, num_events) numpy array of transition probabilities
            - "start_probs": (num_events,) numpy array of first-event probabilities (optional)
            - "vocab_size": vocabulary size
            - "total_transitions": number of observed transitions before smoothing
    """
    # Get vocab size from tokenizer
    tokenizer = train_loader.dataset.tokenizer
    vocab_size = tokenizer.vocab_size
    pad_token_id = tokenizer.pad_token_id  # input_ids use pad_token_id
    pad_id = -1  # labels use -1 for padding

    # Initialize count matrices
    counts = np.zeros((vocab_size, vocab_size), dtype=np.int64)
    start_counts = np.zeros(vocab_size, dtype=np.int64)

    print(f"Building Markov model from training data (vocab_size={vocab_size})...")

    # Loop over all training sequences
    for batch_idx, batch in enumerate(train_loader):
        input_ids = batch["input_ids"]  # shape (B, T)
        labels = batch["labels"]  # shape (B, T), pad = -1

        # Process each sequence in the batch
        for seq_idx in range(input_ids.size(0)):
            input_seq = input_ids[seq_idx]  # shape (T,)
            label_seq = labels[seq_idx]  # shape (T,)
            
            # Build full sequence: input_ids[0], labels[0], labels[1], ..., labels[T-1]
            # This reconstructs the original sequence [e0, e1, e2, ..., eT]
            # Note: input_ids use pad_token_id, labels use -1 for padding
            first_token = input_seq[0].item()
            full_seq = torch.cat([torch.tensor([first_token], dtype=torch.long), label_seq])
            
            # Build valid mask
            valid_first = (first_token != pad_token_id) and (0 <= first_token < vocab_size)
            valid_labels = (label_seq != pad_id) & (label_seq >= 0) & (label_seq < vocab_size)
            valid_mask = torch.cat([torch.tensor([valid_first], dtype=torch.bool), valid_labels])

            if not valid_mask.any().item():
                continue

            # Find first valid position for start_counts
            first_valid_idx = torch.where(valid_mask)[0]
            if len(first_valid_idx) > 0:
                first_valid = int(full_seq[first_valid_idx[0]].item())
                if 0 <= first_valid < vocab_size:
                    start_counts[first_valid] += 1

            # Count transitions: for each valid position t, if t+1 is also valid, count the transition
            for t in range(len(full_seq) - 1):
                if valid_mask[t].item() and valid_mask[t + 1].item():
                    i = int(full_seq[t].item())
                    j = int(full_seq[t + 1].item())
                    if 0 <= i < vocab_size and 0 <= j < vocab_size:
                        counts[i, j] += 1

        if (batch_idx + 1) % 100 == 0:
            print(f"  Processed {batch_idx + 1} batches...")

    print(f"Total transitions counted: {counts.sum()}")

    # Apply Laplace smoothing and normalize
    probs = counts + alpha
    row_sums = probs.sum(axis=1, keepdims=True)
    # Avoid division by zero for rows with no counts
    row_sums = np.where(row_sums == 0, 1.0, row_sums)
    probs = probs / row_sums  # shape (vocab_size, vocab_size)

    # Normalize start_counts
    start_sum = start_counts.sum()
    if start_sum > 0:
        start_probs = start_counts / start_sum
    else:
        # Uniform prior if no starts observed
        start_probs = np.ones(vocab_size) / vocab_size

    return {
        "probs": probs,
        "start_probs": start_probs,
        "vocab_size": vocab_size,
        "total_transitions": int(counts.sum()),
    }


def evaluate_markov(markov_model: Dict[str, Any], val_loader) -> Dict[str, Any]:
    """
    Evaluate the Markov model on validation data using the same metrics as the transformer.

    Args:
        markov_model: Dictionary returned by build_markov() containing:
            - "probs": (vocab_size, vocab_size) transition probability matrix
            - "start_probs": (vocab_size,) first-event probabilities
            - "vocab_size": vocabulary size
        val_loader: DataLoader for validation sequences.

    Returns:
        Dictionary with metrics matching the transformer evaluate() function:
            - "loss": mean NLL
            - "perplexity": perplexity
            - "top1": top-1 accuracy
            - "top5": top-5 accuracy
            - "top10": top-10 accuracy
            - "throughput_tokens_per_sec": evaluation throughput
            - "per_type": per-event-type metrics
            - "num_tokens": total number of tokens evaluated
    """
    probs = markov_model["probs"]
    vocab_size = markov_model["vocab_size"]
    tokenizer = val_loader.dataset.tokenizer
    pad_token_id = tokenizer.pad_token_id  # input_ids use pad_token_id
    pad_id = -1  # labels use -1 for padding

    # Metrics accumulators
    total_token_nll = 0.0
    total_tokens = 0
    correct_top1 = 0
    correct_top5 = 0
    correct_top10 = 0

    # Per-type metrics
    per_type_counts = defaultdict(int)
    per_type_correct_top1 = defaultdict(int)
    per_type_token_nll = defaultdict(float)
    per_class_counts = np.zeros(vocab_size, dtype=np.int64)
    tp = np.zeros(vocab_size, dtype=np.int64)
    fp = np.zeros(vocab_size, dtype=np.int64)
    fn = np.zeros(vocab_size, dtype=np.int64)

    start_time = time.time()

    print("Evaluating Markov model on validation set...")

    for batch_idx, batch in enumerate(val_loader):
        input_ids = batch["input_ids"]  # shape (B, T)
        labels = batch["labels"]  # shape (B, T), pad = -1

        # Process each sequence in the batch
        for seq_idx in range(input_ids.size(0)):
            input_seq = input_ids[seq_idx]  # shape (T,)
            label_seq = labels[seq_idx]  # shape (T,)
            
            # For evaluation, we predict labels[t] given input_ids[t]
            # This matches the transformer's setup: predict next event given current event
            for t in range(len(input_seq)):
                # Skip if either current or next event is padding
                if input_seq[t].item() == pad_token_id or label_seq[t].item() == pad_id:
                    continue
                
                i = int(input_seq[t].item())  # current event
                j = int(label_seq[t].item())  # true next event

                if not (0 <= i < vocab_size and 0 <= j < vocab_size):
                    continue

                # Get predicted distribution
                pred_dist = probs[i]  # shape (vocab_size,)

                # NLL contribution
                pred_prob = pred_dist[j]
                nll = -math.log(pred_prob + 1e-12)
                total_token_nll += nll
                total_tokens += 1

                # Top-k accuracy
                top_indices = np.argsort(pred_dist)[::-1]  # descending order
                pred = int(top_indices[0])
                if pred == j:
                    correct_top1 += 1
                if j in top_indices[:5]:
                    correct_top5 += 1
                if j in top_indices[:10]:
                    correct_top10 += 1

                # Per-type metrics
                per_type_counts[j] += 1
                if pred == j:
                    per_type_correct_top1[j] += 1
                per_type_token_nll[j] += nll
                per_class_counts[j] += 1
                if pred == j:
                    tp[j] += 1
                else:
                    fn[j] += 1
                    if 0 <= pred < vocab_size:
                        fp[pred] += 1

        if (batch_idx + 1) % 100 == 0:
            print(f"  Processed {batch_idx + 1} batches...")

    elapsed = time.time() - start_time

    if total_tokens == 0:
        return {
            "loss": float("nan"),
            "perplexity": float("nan"),
            "top1": float("nan"),
            "top5": float("nan"),
            "top10": float("nan"),
            "macro_f1": float("nan"),
            "macro_specificity": float("nan"),
            "throughput_tokens_per_sec": 0.0,
            "per_type": {},
            "num_tokens": 0,
        }

    # Aggregate metrics
    mean_nll = total_token_nll / total_tokens
    perplexity = math.exp(mean_nll)
    top1_acc = correct_top1 / total_tokens
    top5_acc = correct_top5 / total_tokens
    top10_acc = correct_top10 / total_tokens
    throughput = total_tokens / max(elapsed, 1e-8)
    precision = tp.astype(np.float64) / np.maximum(tp + fp, 1)
    recall = tp.astype(np.float64) / np.maximum(tp + fn, 1)
    denom = precision + recall
    f1 = np.where(denom > 0, 2.0 * precision * recall / denom, 0.0)
    tn = total_tokens - (tp + fp + fn)
    specificity = tn.astype(np.float64) / np.maximum(tn + fp, 1)
    classes_with_support = per_class_counts > 0
    if np.any(classes_with_support):
        macro_f1 = float(np.mean(f1[classes_with_support]))
        macro_specificity = float(np.mean(specificity[classes_with_support]))
    else:
        macro_f1 = float("nan")
        macro_specificity = float("nan")

    # Per-type metrics
    per_type_metrics = {}
    for token_id, count in per_type_counts.items():
        nll_t = per_type_token_nll[token_id] / count
        acc_t = per_type_correct_top1[token_id] / count
        per_type_metrics[token_id] = {"nll": nll_t, "top1": acc_t, "count": count}

    return {
        "loss": mean_nll,
        "perplexity": perplexity,
        "top1": top1_acc,
        "top5": top5_acc,
        "top10": top10_acc,
        "macro_f1": macro_f1,
        "macro_specificity": macro_specificity,
        "throughput_tokens_per_sec": throughput,
        "per_type": per_type_metrics,
        "num_tokens": total_tokens,
    }
