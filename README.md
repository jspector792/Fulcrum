# Code Supplement

Reference implementation for the paper. Everything needed to reproduce
the reported training runs, ablations, simulations, and figures — given
your own StatsBomb open-data license (see the **Data** section below).

---

## What is included

```
LICENSE                          MIT
requirements.txt                 Python 3.10 + third-party pins
analyze_season_results.py        stats + plots for one season run
markov_baseline.py               non-learned baseline for comparison

configurator.py                  config-file / --key=value loader exec'd by train.py

config/                          training configs (file names match the paper's model names)
  statsbomb_foundation.py        root defaults
  no_curriculum.py               full architecture + data paths, no curriculum;
                                 every other config imports this one
  base_{pre,fine}tune.py         base model (fixed 0.5 rare-event, then long-gap curriculum)
  holdout_{pre,fine}tune.py      holdout model (2024-25 EPL/La Liga/Liga F/FA WSL removed)
  base_minus_{player,team,team_season,entity_active}_{pre,fine}tune.py
                                 input-ablation models
  event_only_{pre,fine}tune.py   event-only model (no entity inputs/heads)
  {dual_025,long_only}_pretrain.py
                                 curriculum-composition ablations
  simultaneous_025.py            curriculum-order ablation (matched exposure):
  rare_first_stage{1,2}.py         simultaneous / rare-first / long-first
  long_first_stage{1,2}.py

data/                            data-preparation pipeline
  prepare_statsbomb.py           raw StatsBomb → processed shards + meta
  statsbomb_dataset.py           torch Dataset wrapper
  statsbomb_sequence.py          windowed sequence dataloader
  get_rare_sequences.py          builds the rare-event curriculum index
  get_long_time_sequences.py     builds the long-time-gap curriculum index

model.py                         GPT model + all training/aux heads
train.py                         training loop
simulate_season.py               structured full-season simulation
simulate_sequence_dense.py       one-game dense trace simulator
simulate_game.py                 (legacy) game simulator
simulate_counterfactual_substitution.py    single player-swap CF
simulate_counterfactual_sweep.py           full-lineup silent-swap CF sweep
goal_experiments_simplified.py             batched match simulator + curriculum
utils/replacement_embeddings.py             synthetic position embeddings

scripts/
  attention_aggregate.py         attention-distance aggregation
  filter_index_holdout.py        builds the holdout-training index
  epl_summary_table.py           EPL 2024-25 table: every model + prior-season/Elo/Poisson baselines
  export_reference_traces.py     real-data reference traces + rules for the hallucination audit
  audit_hallucinations.py        hallucination / plausibility audit of dense simulation traces

figure_scripts/                  scripts producing the paper's figures
  analyze_season_stability.py    stability across simulation seeds
  attention_aggregate.py         attention-distance plots
  game_diagnostics.py            per-game trace diagnostics
  league_sim_table.py            league-level results table
  liverpool_{combined,extra,location_heatmaps,plots}.py  CF-sweep figures
  stability_plots.py             cross-seed stability plots

experiments/
  counterfactuals/liverpool_sweep/tier_{0,1,2}_subs_{0..6}.json
                                 21 counterfactual grid-cell specs
  embedding_audit/                embedding audit + paper-UMAP figure pipeline
    README.md                     detailed layout, prerequisites, reproduction
    build_audit_pkls.py           rebuilds the derived helper pkls (see below)
    data/                         builder output directory (initially empty)
    embedding_audit/              Python package (loaders, analysis, pipelines)
    scripts/                      three portable bash driver scripts
  lem_baseline/                   Large Events Model baseline (AGPL-licensed; see NOTICE.md)
    README.md                     pipeline, setup matching, and design choices
    convert_statsbomb.py          StatsBomb JSON -> LEM event standard, FULCRUM holdout split
    lem_core.py, train_lem.py     LEM model + training (adapted from upstream)
    simulate_lem.py               EPL 2024-25 season simulation (same CSV schema as ours)
    run_pipeline.sh               convert -> train -> simulate -> figure, no Slurm
    submit.sh, *.sbatch           optional Slurm templates
    tests/smoke_test.py           end-to-end CPU test on synthetic data
```

---

## What is EXCLUDED 

### No StatsBomb data
This paper's training data was obtained under
StatsBomb Ltd's academic/institutional data license, not their public
[Open Data](https://github.com/statsbomb/open-data) program — the public
repo does not cover the full league/season range listed below. Equivalent academic or
commercial access (see https://statsbomb.com) is required to replicate all results; once obtained, populate
`data/raw/` using the same league/season folder layout StatsBomb's public
open-data repo uses, and run `data/prepare_statsbomb.py` to regenerate
every input the training pipeline consumes.

### No trained checkpoints
Model checkpoints (`.pt` files, ~1–2 GB each) are omitted to
avoid embedding proprietary aggregates. The training recipe is fully
specified by the `config/` files 

### No derived aggregate pkls
The embedding audit reads three helper pickles
(`player_to_position.pkl`, `player_to_team.pkl`, `position_categories.pkl`)
that are lightweight aggregates over the processed shards. Rather than
ship StatsBomb-derived aggregates, we ship the builder:

```bash
python experiments/embedding_audit/build_audit_pkls.py
```

This regenerates all three files (into `experiments/embedding_audit/data/`)
from your own processed shards + meta, in a couple of minutes.

### No `data/fake_sequence_dataset.py`
An adversarial-training branch we experimented with and retired. Every
config in `config/` sets `loss_seq_id_weight = 0`, so `train.py`'s
sequence-identification branch is inert. The stub in `train.py` raises
a clear error if anyone flips `loss_seq_id_weight > 0` without shipping
the retired module.

---

## Data — how to reconstruct the training set

Everything trains on data that lives outside this supplement. If you have
StatsBomb Private Data, populate `data/raw/` with the following
league × season folders. The exact competition/season
combinations used in the paper's models (as reported by our index) are:

| League folder                                     | Seasons              |
|---------------------------------------------------|----------------------|
| `England - Premier League`                        | 2015_2016 – 2025_2026 |
| `Italy - Serie A`                                 | 2015_2016 – 2025_2026 |
| `Spain - La Liga`                                 | 2020_2021 – 2025_2026 |
| `Germany - 1. Bundesliga`                         | 2020_2021 – 2025_2026 |
| `USA - Major League Soccer`                       | 2020 – 2026           |
| `Spain - Liga F`                                  | 2021_2022 – 2025_2026 |
| `Germany - Frauen Bundesliga`                     | 2020_2021 – 2025_2026 |
| `USA - NWSL`                                      | 2021 – 2025           |
| `England - FAWSL (FA Women's Super League)`       | 2020_2021 – 2025_2026 |
| `Italy - Serie A Women`                           | 2020_2021 – 2025_2026 |
| `Europe - UEFA Euro`                              | 2020                  |

Folder names must match exactly; the layout under each is
`<raw>/<league>/<season>/events/*.json` plus `matches.json`, `lineups/`,
and optional `three_sixty/`. The StatsBomb open-data repo already uses
this layout — cloning it and pointing `--raw-root` there is sufficient.

StatsBomb's own catalog maps these league names to numeric
`competition_id` / `season_id` pairs; look those up via
`open-data/data/competitions.json` in their repo. Total dataset size
after preprocessing: ~19,300 matches → ~4 GB of processed shards.

---

## Reproduction recipe

Assuming this supplement is unpacked into a working directory and you've
placed raw StatsBomb open-data under `data/raw/`:

```bash
# 0. Install dependencies (Python 3.10+)
pip install -r requirements.txt

# 1. Preprocess raw StatsBomb into fused shards + meta + index.
#    Enable both optional-feature sets (active-lineup + spatial 360).
python data/prepare_statsbomb.py \
    --raw-root  data/raw \
    --output-dir data/processed_fused \
    --dataset-name statsbomb_entity_active_spatial \
    --include-active-lineup-context \
    --include-spatial-context

# 2. Build the curriculum indices (rare-event + long-time-gap).
python data/get_rare_sequences.py
python data/get_long_time_sequences.py

# 3. Pretrain the base model (fixed 0.5 rare-event curriculum, ~10 epochs).
python train.py config/base_pretrain.py

# 4. Fine-tune (fixed 0.5 long-time-gap curriculum, ~5 epochs).
python train.py config/base_finetune.py

# 5. Any ablation you want to reproduce follows the same pattern:
python train.py config/holdout_pretrain.py              # then holdout_finetune.py
python train.py config/base_minus_player_pretrain.py    # then base_minus_player_finetune.py
python train.py config/event_only_pretrain.py           # then event_only_finetune.py
python train.py config/no_curriculum.py                 # single stage

# 6. Full-season simulations from any trained checkpoint:
python simulate_season.py \
    --config     config/base_finetune.py \
    --checkpoint out/retrain_curriculum/fixed_05_finetune/ckpt_best.pt \
    --league     "England - Premier League" \
    --season     2024_2025 \
    --out_file   out/season_sim/epl_2024_2025.csv \
    --rollouts_per_game 1 --active_batch_size 256 --allow_tf32

# 7. Batched per-match simulation (e.g. a 40-game subset):
python goal_experiments_simplified.py \
    --config     config/base_finetune.py \
    --checkpoint out/retrain_curriculum/fixed_05_finetune/ckpt_best.pt \
    --out_dir    out/goal_experiments/sample \
    --rollouts_per_game 2 --active_batch_size 128 --allow_tf32

# 8. Counterfactual full-lineup sweep (Liverpool experiment).
#    The 21 cell JSONs under experiments/counterfactuals/liverpool_sweep/
#    encode the schedule × sub-depth grid described in the paper.
python simulate_counterfactual_sweep.py \
    --checkpoint out/retrain_curriculum/fixed_05_finetune/ckpt_best.pt \
    --config     config/base_finetune.py \
    --experiments experiments/counterfactuals/liverpool_sweep/tier_0_subs_*.json \
    --allow_tf32

# 9. Embedding audit + paper UMAPs (see experiments/embedding_audit/README.md
#    for details on inputs, outputs, and environment overrides).
python experiments/embedding_audit/build_audit_pkls.py
bash   experiments/embedding_audit/scripts/run_figure_general_audit.sh
bash   experiments/embedding_audit/scripts/run_figure_two_labeled_umaps.sh
bash   experiments/embedding_audit/scripts/run_figure_collect_and_make_pls_tables.sh

# 10. EPL 2024-25 summary table. Reads <out_root>/<model>/simulations/epl_2024_2025.csv
#     for every trained model and adds the prior-season, Elo and Poisson baselines.
python scripts/epl_summary_table.py --out_root out --raw_data_dir data/raw

# 11. Hallucination audit of dense traces (needs the step-8 sweep outputs).
python scripts/export_reference_traces.py \
    --seed_summaries 'out/counterfactuals/liverpool_sweep/*/*/run_summary.json' \
    --out_dir out/hallucination_audit/reference
python scripts/audit_hallucinations.py \
    --group 'unperturbed=out/counterfactuals/liverpool_sweep/tier_*_subs_0/*/traces/*.csv' \
    --group 'heavily_substituted=out/counterfactuals/liverpool_sweep/tier_*_subs_[2-6]/*/traces/*.csv' \
    --stress_test heavily_substituted \
    --group 'real_paired=out/hallucination_audit/reference/reference_traces/paired/*.csv' \
    --reference_dir out/hallucination_audit/reference \
    --out_dir out/hallucination_audit

# 12. LEM baseline (see experiments/lem_baseline/README.md). Needs the holdout
#     index from scripts/filter_index_holdout.py.
bash experiments/lem_baseline/run_pipeline.sh
```

## Figure reproduction

Scripts in `figure_scripts/` and `experiments/embedding_audit/` generate
the underlying plots and statistics for every figure in the paper. Final
multi-panel figure composition (layout, cross-model/cross-seed overlays,
manual annotations) was done by hand and is not scripted end-to-end —
reviewers should expect to reproduce the constituent panels and their
underlying statistics, not a pixel-identical copy of the submitted PDF
figure. The table below maps each figure/table to the script(s) that
produce its underlying content.

| Paper figure/table | Script | Notes |
|---|---|---|
| Fig. 1 (accuracy) | `figure_scripts/game_diagnostics.py` | |
| Fig. S-overscoring | `figure_scripts/game_diagnostics.py` | same script, base-model run |
| Fig. (embeddings/UMAP) | `experiments/embedding_audit/scripts/run_figure_two_labeled_umaps.sh` | produces the two labelled paper UMAP SVGs (team-by-league, player-by-position); underlying probe statistics via `run_figure_general_audit.sh` and `run_figure_collect_and_make_pls_tables.sh` |
| Fig. (location heatmaps) | `figure_scripts/liverpool_location_heatmaps.py` | dense-trace generation via counterfactual-sweep code, run on unperturbed lineups (see note below) |
| Fig. (stability) | `figure_scripts/stability_plots.py` | vary `--seed` (see below) |
| Table (EPL 2024-25, all models + baselines) | `scripts/epl_summary_table.py` | model rows need each model's `simulations/epl_2024_2025.csv` |
| Table (hallucination audit) | `scripts/export_reference_traces.py` → `scripts/audit_hallucinations.py` | |
| LEM baseline rows / figure | `experiments/lem_baseline/` → `figure_scripts/game_diagnostics.py` | |

### Holdout ablation

The holdout ablation (`config/holdout_pretrain.py` / `holdout_finetune.py`)
trains on a filtered index that excludes 2024-25 seasons for four target
leagues (EPL, La Liga, Liga F, FA WSL). Build that filtered index with:

```bash
python scripts/filter_index_holdout.py
```

Simulations against this checkpoint must pass
`--full_index_path data/processed_fused/statsbomb_entity_active_spatial_index.json`
so the held-out matches are visible for evaluation, and `--synthetic_patch`
so the model's untrained team-season embedding rows are back-filled from
prior seasons.

### Curriculum-order ablation

`simultaneous_025.py`, `rare_first_stage{1,2}.py` and `long_first_stage{1,2}.py`
isolate curriculum *order* at matched total exposure: each run is 10 epochs
with 2.5 exposure-epochs of each curriculum and 5.0 of normal data.

| Run | Epochs 0–4 | Epochs 5–9 |
|---|---|---|
| `simultaneous_025` | rare 0.25 + long 0.25 | rare 0.25 + long 0.25 |
| `rare_first_stage{1,2}` | rare 0.5 | long 0.5 |
| `long_first_stage{1,2}` | long 0.5 | rare 0.5 |

Stage 2 *resumes* stage 1 (`resume_from_checkpoint`), carrying over the
optimizer state, global step and LR schedule, so each sequential run is one
continuous 10-epoch run. All runs use the same constant post-warmup LR (3e-4)
and 0.5 epochs of warmup, early stopping is off, and every run is evaluated
from its final `ckpt_last.pt`:

```bash
python train.py config/rare_first_stage1.py
python train.py config/rare_first_stage2.py
python simulate_season.py --config config/rare_first_stage2.py \
    --checkpoint out/curriculum_order/rare_first_stage2/ckpt_last.pt ...
```

---

## License

MIT — see `LICENSE`.
