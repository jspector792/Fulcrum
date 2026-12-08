# Embedding audit

Static-embedding audit and paper-UMAP figure pipeline for the trained
`team`, `team_season`, and `player` embedding tables. This experiment
produces:

1. Per-model general audit statistics (block coherence, logistic and
   permutation probes, PCA / PLS component-class probes, Cohen's d
   effect sizes).
2. Consolidated PLS effect-size and significance tables across the
   `fixed_05` and `holdout` fine-tuned models.
3. Two labelled paper-style UMAP SVG panels from the holdout model:
   - team embeddings coloured by league, with Euro national teams labelled;
   - player embeddings coloured by broad position type, with a fixed set
     of named players labelled.

## Layout

```
experiments/embedding_audit/
  build_audit_pkls.py                   builder for the three helper pkls
  data/                                 (output of build_audit_pkls.py)
  embedding_audit/                      Python package
    configs/q1_configs.py               attribute lists per embedding type
    data/                               data loaders (embeddings, attributes,
                                        raw match files, PLS table builders)
    analysis/                           audit analysis + paper UMAP plotting
    pipelines/run_q1.py                 CLI entry point
    pipelines/q1_static.py              full static audit pipeline
    pipelines/collect_q1_results.py     summary collector
  scripts/
    figure_audit_job_list.csv           (model, embedding_type) job rows
    run_figure_general_audit.sh         step 1 driver
    run_figure_two_labeled_umaps.sh     step 2 driver
    run_figure_collect_and_make_pls_tables.sh   step 3 driver
```

## Prerequisites

- The processed StatsBomb shards + meta pkl + index JSON produced by
  `data/prepare_statsbomb.py` (see the top-level README for how to
  reconstruct them from your own StatsBomb Open Data licence).
- Trained checkpoints for the models you want to audit. By default the
  scripts and story-table builder look for:
    - `out/retrain_curriculum/fixed_05_finetune/ckpt_best.pt`
    - `out/retrain_curriculum/ablations/holdout_finetune/ckpt_best.pt`
- The three helper pkls under `experiments/embedding_audit/data/`,
  which are regenerated from the processed shards + meta by
  `build_audit_pkls.py` (see below).

## How to run

Every command below is run from the supplement root (the directory that
contains `config/`, `data/`, `model.py`, `experiments/`).

```bash
# 0. Build the helper pkls once (~2 minutes on the processed shards).
python experiments/embedding_audit/build_audit_pkls.py

# 1. General audit for every (model, embedding_type) row in
#    scripts/figure_audit_job_list.csv. Writes per-run summary.csv +
#    raw PLS component tables under:
#      out/embedding_audit_figures/general_audit_no_umap/<run_name>/<embedding_type>/
bash experiments/embedding_audit/scripts/run_figure_general_audit.sh

# 2. Two labelled paper UMAP SVGs (holdout model). Writes to:
#      out/embedding_audit_figures/two_labeled_paper_umaps/<run_name>/<embedding_type>/figures/
bash experiments/embedding_audit/scripts/run_figure_two_labeled_umaps.sh

# 3. Collect summaries, build PLS effect-size tables, and rebuild the
#    position-type PLS story tables:
bash experiments/embedding_audit/scripts/run_figure_collect_and_make_pls_tables.sh
```

Each script honours a small set of environment-variable overrides (see the
comment block at the top of the script) — checkpoint path, output
directory, and helper-pkl paths. Defaults match the on-disk paths above.

## Main outputs

Under `out/embedding_audit_figures/general_audit_no_umap/`:

- `combined_summary.csv`
- `compact_summary.csv`
- `pls_component_p_values.csv`
- `pls_significant_components.csv`
- `pls_class_summary.csv`
- `pls_component_summary.csv`
- `pls_significant_effects_summary.csv`
- `pls_significant_effects_long.csv`
- `pls_effect_size_tables/index.csv`

Under `out/embedding_audit_figures/two_labeled_paper_umaps/<run>/<type>/figures/`:

- `<attribute>_paper_umap.svg`

Under `out/embedding_audit_figures/position_pls_story_tables/`:

- `position_type_component_interpretations.csv`
- `position_type_class_effect_matrix_long.csv`
- `position_type_component_extreme_players.csv`
- `position_group_on_position_type_pls_axes.csv`
- `labeled_players_position_type_pls_scores.csv`

## Notes for reviewers

- `figure_audit_job_list.csv` defines the six audit jobs (three embedding
  types × fixed_05 / holdout). Edit or replace it to audit a different
  model or a different attribute set.
- `analysis/paper_umap.py` and `data/make_position_pls_story_tables.py`
  contain a fixed list of nine StatsBomb player ids used to label the
  player UMAP panel (Haaland, Yamal, Pedri, Kimmich, Dimarco, A. Davies,
  Van Dijk, Alisson, Courtois). These labels are the figure content
  disclosed in the paper; removing them would break the figure.
- All cluster-specific launcher wrappers (SBATCH directives, Apptainer
  image, absolute `/projects/…` and `/scratch/…` paths) have been
  removed. The three shell scripts run as ordinary bash on any machine
  that can run `python -m embedding_audit.pipelines.run_q1` against your
  own checkpoints and processed data.
