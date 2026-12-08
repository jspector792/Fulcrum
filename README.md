# Fulcrum: An autoregressive transformer for realistic soccer match simulation

Fulcrum is a GPT-style causal transformer trained autoregressively on
19,343 professional soccer matches (StatsBomb event data, 11 men's and
women's competitions). It models matches as event sequences with learned
player and team embeddings, and uses two training curricula (a rare-event
curriculum and a long-time-gap curriculum) to reproduce realistic scoring
rates and match tempo over full-match rollouts. Trained models can simulate
full matches and seasons, and support counterfactual experiments such as
lineup substitutions.

This repository contains the code used to train the models, run the
simulations, and produce the analyses reported in the paper.

**Paper:** Jonah Spector, Joseph Ehlert, Jack Kilshaw, Maddalena Torricelli,
and Brennan Klein. *Fulcrum: An autoregressive transformer for realistic
soccer match simulation.* AAAI 2027.
Extended version with supplementary material: https://arxiv.org/abs/XXXX.XXXXX

Paper figure and table numbers below refer to the extended version, where
supplementary sections, figures and tables are numbered S1, S2, ….

---

## Contents

- [Installation](#installation)
- [Repository layout](#repository-layout)
- [Data](#data)
- [Reproduction recipe](#reproduction-recipe)
- [Paper figures and tables](#paper-figures-and-tables)
- [What is not included](#what-is-not-included)
- [Citation](#citation)
- [License](#license)

---

## Installation

Python 3.10 or newer, and a recent PyTorch 2.x environment.

```bash
git clone https://github.com/jspector792/Fulcrum.git
cd Fulcrum
pip install -r requirements.txt
```

Training was run on a single NVIDIA A100 GPU. Simulation and analysis
scripts also run on smaller GPUs.

---

## Repository layout

```
LICENSE                          MIT (except experiments/lem_baseline/, see License)
requirements.txt                 Python 3.10 + third-party minimum versions
analyze_season_results.py        stats + plots for one season run
markov_baseline.py               non-learned 1-step Markov baseline (Table 1)

configurator.py                  config-file / --key=value loader exec'd by train.py

config/                          training configs
  statsbomb_foundation.py        root defaults
  no_curriculum.py               full architecture + data paths, no curriculum;
                                 every other config imports this one
  base_{pre,fine}tune.py         base model (fixed 0.5 rare-event, then long-gap curriculum)
  holdout_{pre,fine}tune.py      held-out model (2024-25 EPL/La Liga/Liga F/FA WSL removed)
  base_minus_{player,team}_{pre,fine}tune.py
                                 embedding ablations ("Minus player", "Minus team")
  event_only_{pre,fine}tune.py   event-only model (no entity inputs/heads)
  simultaneous_025.py            curriculum-order ablations at matched exposure:
  rare_first_stage{1,2}.py         simultaneous / rare-first / long-first
  long_first_stage{1,2}.py
  base_minus_{team_season,entity_active}_{pre,fine}tune.py,
  {dual_025,long_only}_pretrain.py
                                 additional ablations not reported in the paper

data/                            data-preparation pipeline
  prepare_statsbomb.py           raw StatsBomb -> processed shards + meta
  statsbomb_dataset.py           torch Dataset wrapper
  statsbomb_sequence.py          windowed sequence dataloader
  get_rare_sequences.py          builds the rare-event curriculum index
  get_long_time_sequences.py     builds the long-time-gap curriculum index

model.py                         GPT model + all training/aux heads
train.py                         training loop
simulate_season.py               structured full-season simulation
simulate_sequence_dense.py       one-game dense trace simulator
simulate_game.py                 (legacy) game simulator
simulate_counterfactual_substitution.py    single player-swap counterfactual
simulate_counterfactual_sweep.py           full-lineup counterfactual sweep
goal_experiments_simplified.py             batched match simulator + curriculum
utils/replacement_embeddings.py             synthetic position embeddings

scripts/
  attention_aggregate.py         attention-distance aggregation
  filter_index_holdout.py        builds the held-out training index
  epl_summary_table.py           EPL 2024-25 table: every model + prior-season/Elo/Poisson baselines
  export_reference_traces.py     real-data reference traces + rules for the plausibility audit
  audit_hallucinations.py        plausibility audit of dense simulation traces

figure_scripts/                  scripts producing the paper's figures
  analyze_season_stability.py    summary statistics across simulation seeds
  stability_plots.py             league-table stability plots across simulation seeds
  attention_aggregate.py         attention-distance heatmaps
  game_diagnostics.py            simulation-accuracy figure
  liverpool_plots.py             counterfactual-sweep statistics
  liverpool_extra.py             defensive-shape statistics for the sweep
  liverpool_combined.py          combined counterfactual figure
  liverpool_location_heatmaps.py simulated vs. real event-location heatmaps
  league_sim_table.py            single-run base vs. held-out league summary
                                 (not reported in the paper)

experiments/
  counterfactuals/liverpool_sweep/tier_{0,1,2}_subs_{0..6}.json
                                 21 counterfactual grid-cell specs
  embedding_audit/               embedding audit, PLS analysis + paper UMAP pipeline
    README.md                    detailed layout, prerequisites, reproduction
    build_audit_pkls.py          rebuilds the derived helper pkls (see below)
    data/                        builder output directory (initially empty)
    embedding_audit/             Python package (loaders, analysis, pipelines)
    scripts/                     three bash driver scripts
  lem_baseline/                  Large Events Model baseline (AGPL-licensed; see NOTICE.md)
    README.md                    pipeline, setup matching, and design choices
    convert_statsbomb.py         StatsBomb JSON -> LEM event standard, Fulcrum holdout split
    lem_core.py, train_lem.py    LEM model + training (adapted from upstream)
    simulate_lem.py              EPL 2024-25 season simulation (same CSV schema as ours)
    run_pipeline.sh              convert -> train -> simulate, no Slurm
    submit.sh, *.sbatch          optional Slurm templates
    tests/smoke_test.py          end-to-end CPU test on synthetic data
```

---

## Data

The models are trained on data obtained under StatsBomb Ltd's
academic/institutional data license. StatsBomb's public Open Data release
does not cover the full league/season range used in the paper, so
equivalent academic or commercial access (see https://statsbomb.com) is
required to replicate the results. No StatsBomb data, or files derived from
it, are included in this repository.

Once you have access, populate `data/raw/` with the following
league × season folders:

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

Folder names must match exactly. The layout under each is
`<raw>/<league>/<season>/events/*.json`, plus `matches.json`, `lineups/`,
and optional `three_sixty/`. Per-league match counts are given in Table S1.
Total dataset size after preprocessing is ~19,300 matches, or ~4 GB of
processed shards.

---

## Reproduction recipe

```bash
# 1. Preprocess raw StatsBomb into fused shards + meta + index.
#    Enable both optional-feature sets (active-lineup + spatial 360).
python data/prepare_statsbomb.py \
    --raw-root  data/raw \
    --output-dir data/processed_fused \
    --dataset-name statsbomb_entity_active_spatial \
    --include-active-lineup-context \
    --include-spatial-context

# 2. Build the held-out training index (excludes the four 2024-25 target seasons).
python scripts/filter_index_holdout.py \
    --input_index  data/processed_fused/statsbomb_entity_active_spatial_index.json \
    --output_index data/processed_fused/statsbomb_holdout_index.json \
    --exclude "England - FA Women's Super League::2024_2025" \
    --exclude "England - Premier League::2024_2025" \
    --exclude "Spain - La Liga::2024_2025" \
    --exclude "Spain - Liga F::2024_2025"

# 3. Build the curriculum indices (rare-event + long-time-gap).
#    Build one pair from the full index (rare_event_index.json,
#    long_time_index.json) and one pair from the held-out index
#    (rare_event_index_holdout.json, long_time_index_holdout.json),
#    all written to data/processed_fused/.
python data/get_rare_sequences.py
python data/get_long_time_sequences.py

# 4. Pretrain the base model (fixed 0.5 rare-event curriculum, ~10 epochs).
python train.py config/base_pretrain.py

# 5. Fine-tune (fixed 0.5 long-time-gap curriculum, up to 5 epochs with early stopping).
python train.py config/base_finetune.py

# 6. Every other model follows the same pattern:
python train.py config/holdout_pretrain.py              # then holdout_finetune.py
python train.py config/base_minus_player_pretrain.py    # then base_minus_player_finetune.py
python train.py config/base_minus_team_pretrain.py      # then base_minus_team_finetune.py
python train.py config/event_only_pretrain.py           # then event_only_finetune.py
python train.py config/no_curriculum.py                 # single stage

#    Independently trained seeds (Section S5, Table S4) override the
#    training seed and output directories on the command line, e.g.:
python train.py config/holdout_pretrain.py --seed=2 \
    --out_dir=out/retrain_curriculum/ablations/holdout_pretrain_seed2
python train.py config/holdout_finetune.py --seed=2 \
    --init_from_checkpoint=out/retrain_curriculum/ablations/holdout_pretrain_seed2/ckpt_best.pt \
    --out_dir=out/retrain_curriculum/ablations/holdout_finetune_seed2

# 7. Full-season simulation from any trained checkpoint:
python simulate_season.py \
    --config     config/base_finetune.py \
    --checkpoint out/retrain_curriculum/fixed_05_finetune/ckpt_best.pt \
    --league     "England - Premier League" \
    --season     2024_2025 \
    --out_file   out/season_sim/epl_2024_2025.csv \
    --rollouts_per_game 1 --active_batch_size 256 --allow_tf32

#    Held-out model simulations need two extra flags (see "Held-out model"
#    below). For the rollout-stability and multi-league analyses
#    (Section S9, Table S5, Figure S2), repeat with different --seed values
#    and --league set to each of the four held-out leagues.

# 8. Batched per-match simulation (e.g. a 40-game subset):
python goal_experiments_simplified.py \
    --config     config/base_finetune.py \
    --checkpoint out/retrain_curriculum/fixed_05_finetune/ckpt_best.pt \
    --out_dir    out/goal_experiments/sample \
    --rollouts_per_game 2 --active_batch_size 128 --allow_tf32

# 9. Counterfactual full-lineup sweep (Liverpool experiment, Section 5.6).
#    The 21 cell JSONs under experiments/counterfactuals/liverpool_sweep/
#    encode the schedule × substitution-depth grid described in the paper.
python simulate_counterfactual_sweep.py \
    --checkpoint out/retrain_curriculum/fixed_05_finetune/ckpt_best.pt \
    --config     config/base_finetune.py \
    --experiments experiments/counterfactuals/liverpool_sweep/tier_0_subs_*.json \
    --allow_tf32
#    For the held-out robustness check (Section S13), run the same sweep
#    against the held-out checkpoint with --full_index_path and --synthetic_patch.

# 10. Embedding audit, PLS tables + paper UMAPs (see experiments/embedding_audit/README.md
#     for details on inputs, outputs, and environment overrides).
python experiments/embedding_audit/build_audit_pkls.py
bash   experiments/embedding_audit/scripts/run_figure_general_audit.sh
bash   experiments/embedding_audit/scripts/run_figure_two_labeled_umaps.sh
bash   experiments/embedding_audit/scripts/run_figure_collect_and_make_pls_tables.sh

# 11. EPL 2024-25 summary table. Reads <out_root>/<model>/simulations/epl_2024_2025.csv
#     for every trained model and adds the prior-season, Elo and Poisson baselines.
python scripts/epl_summary_table.py --out_root out --raw_data_dir data/raw

# 12. Plausibility audit of dense traces (needs the step-9 sweep outputs).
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

# 13. LEM baseline (see experiments/lem_baseline/README.md). Needs the
#     held-out index from step 2.
bash experiments/lem_baseline/run_pipeline.sh
```

### Held-out model

The held-out model (`config/holdout_pretrain.py` / `holdout_finetune.py`)
trains on the filtered index from step 2, which excludes the 2024-25
seasons of the Premier League, La Liga, Liga F and FA WSL, together with
curriculum indices built from that same filtered index.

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

The paper reports three independently trained seeds per ordering (rows 4–6
of Table S4); vary `--seed` and `--out_dir` as in step 6.

---

## Paper figures and tables

Scripts in `figure_scripts/`, `scripts/` and `experiments/embedding_audit/`
generate the underlying plots and statistics for every figure and table in
the paper. Final multi-panel composition (layout, overlays, annotations) was
done by hand, so expect to reproduce the constituent panels and their
statistics rather than a pixel-identical copy of each figure. Summary
tables that aggregate several simulation runs (for example, means and
standard errors across seeds) are straightforward to compute from the CSVs
written by the simulation scripts.

| Paper item | Script(s) | Notes |
|---|---|---|
| Table 1 (validation metrics) | `train.py`, `markov_baseline.py` | validation metrics are logged during training |
| Figure 1 (simulation accuracy) | `figure_scripts/game_diagnostics.py` | held-out model, EPL 2024-25 |
| Figure 2 (event locations) | `figure_scripts/liverpool_location_heatmaps.py` | dense traces from the step-9 sweep on unperturbed lineups |
| Table 2 (goal differential by rank gap) | `simulate_season.py` | computed from the held-out model's simulated season and standings |
| Figure 3 (team and player embeddings) | `experiments/embedding_audit/scripts/run_figure_two_labeled_umaps.sh` | team-by-league and player-by-position UMAPs |
| Figure 4 (counterfactuals) | `figure_scripts/liverpool_plots.py`, `figure_scripts/liverpool_extra.py` → `figure_scripts/liverpool_combined.py` | base model, step-9 sweep |
| Table 3 (ablations) | `scripts/epl_summary_table.py` | |
| Figure S1 (base-model simulation accuracy) | `figure_scripts/game_diagnostics.py` | same script, base-model run |
| Figure S2 (season-standings stability) | `figure_scripts/stability_plots.py`, `figure_scripts/analyze_season_stability.py` | repeated `simulate_season.py` runs with different `--seed` |
| Figure S3 (attention structure) | `scripts/attention_aggregate.py` → `figure_scripts/attention_aggregate.py` | |
| Figure S4 (event locations, all events and passes) | `figure_scripts/liverpool_location_heatmaps.py` | |
| Table S1 (matches per league) | `data/prepare_statsbomb.py` | counts from the processed index |
| Tables S2–S3 (plausibility audit) | `scripts/export_reference_traces.py` → `scripts/audit_hallucinations.py` | |
| Table S4 (all models and baselines) | `scripts/epl_summary_table.py`, `experiments/lem_baseline/` | model rows need each model's `simulations/epl_2024_2025.csv` |
| Table S5 (multi-league simulation) | `simulate_season.py`, `figure_scripts/analyze_season_stability.py` | held-out model, repeated seeds per league |
| Tables S6–S9 (PLS analysis) | `experiments/embedding_audit/scripts/run_figure_collect_and_make_pls_tables.sh` | |
| Section S13 (held-out counterfactual check) | `simulate_counterfactual_sweep.py` | held-out checkpoint with `--full_index_path` and `--synthetic_patch` |

---

## What is not included

### StatsBomb data
See [Data](#data).

### Trained checkpoints
Model checkpoints (`.pt` files, ~1–2 GB each) are omitted to avoid
distributing StatsBomb-derived artifacts. The training recipe is fully
specified by the `config/` files.

### Derived aggregate pickles
The embedding audit reads three helper pickles
(`player_to_position.pkl`, `player_to_team.pkl`, `position_categories.pkl`)
that are lightweight aggregates over the processed shards. Rather than
ship StatsBomb-derived aggregates, we ship the builder:

```bash
python experiments/embedding_audit/build_audit_pkls.py
```

This regenerates all three files (into `experiments/embedding_audit/data/`)
from your own processed shards + meta in a couple of minutes.

---

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{spector2027fulcrum,
  title     = {Fulcrum: An autoregressive transformer for realistic soccer match simulation},
  author    = {Spector, Jonah and Ehlert, Joseph and Kilshaw, Jack and Torricelli, Maddalena and Klein, Brennan},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

---

## License

The code in this repository is released under the MIT License (see
`LICENSE`), except for `experiments/lem_baseline/`, which adapts code from
the [Large Events Model](https://github.com/nvsclub/LargeEventsModel) and is
licensed under the GNU Affero General Public License (see
`experiments/lem_baseline/LICENSE` and `experiments/lem_baseline/NOTICE.md`).
That folder imports nothing from the rest of the repository and is not
imported by it.