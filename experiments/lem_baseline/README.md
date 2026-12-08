# LEM baseline on StatsBomb

The tabular Large Events Model (Mendes-Neves et al., "A
Scalable Approach for Unified Large Events Models in Soccer") trained on our StatsBomb
data with the **FULCRUM holdout split**, simulating EPL 2024/25 and producing the inputs for
`figure_scripts/game_diagnostics.py`.

This folder is kept license-separate from FULCRUM; see `NOTICE.md`.

## Pipeline

On the cluster, from the supplement root:

```bash
bash experiments/lem_baseline/submit.sh                  # convert (CPU), then train+simulate (GPU) after it succeeds
bash experiments/lem_baseline/submit.sh --skip-convert   # data already converted
```

| Job | Partition / resources | Time limit | Does |
|---|---|---|---|
| `convert.sbatch` | `netsi_standard`, 16 CPUs, 48 GB | 3 h | step 1, then prints the split sanity checks |
| `train_simulate.sbatch` | `gpu`, 1 A100, 8 CPUs, 64 GB | 8 h | steps 2–4 in one allocation |

Matches are located in the raw tree by `match_id`, not by league folder name. Raw folder
names can differ from the index (FA WSL is stored as
`England - FAWSL (FA Women's Super League)`).

| Step | Script | Output |
|---|---|---|
| 1. Convert raw StatsBomb JSON → LEM event standard; assign splits | `convert_statsbomb.py` | `out/lem_baseline/data/{train,val,test}.parquet`, `test_fixtures.csv`, `mapping_tally_*.csv`, `manifest.json` |
| 2. Train MLP (seq_len 3, 3×2220, 10,174,361 params) | `train_lem.py` | `ckpt_best.pt`, `train_log.csv`, `model_config.json` |
| 3. Seed each fixture with 3 real events, roll out to game end | `simulate_lem.py` | `simulations/epl_2024_2025.csv`, `delta_t_by_event_base.csv`, `traces.parquet` |
| 4. Figure | `game_diagnostics.py` (FULCRUM, unchanged) | `simulations/accuracy_figure.png` |

## Matching the FULCRUM setup

- **Training data:** excludes the
  2024/25 seasons of EPL, La Liga, FA WSL and Liga F.
- **Train/val split:** FULCRUM's own rule (`_train_val_indices`: index order, shuffled with
  `random.Random(42)`, the first 10% go to validation). LEM therefore validates on exactly
  the matches FULCRUM validated on.
- **Test fixtures:** EPL 2024/25 from the full index. The converter aborts if any of them
  appear in the training index.
- **Seeding:** 3 real events. With seq_len 3, that is LEM's entire context window.
- **Model size:** the largest published LEM (10.2M parameters). Every published size is at
  most 10.2M; FULCRUM is roughly 60–70M (see the size judgement call below).
- **Output definitions** mirror `simulate_season.py`:
  - actual scores are taken from `matches.json`, so they include own goals;
  - `total_events_actual` counts the whole real match;
  - `total_events_simulated` counts generated events only;
  - reference counts are scaled by the number of rollouts.

## Data judgement calls 

### Event mapping (`convert_statsbomb.py:map_event`)

Upstream was built for Wyscout v3. Its 32 types do not all exist in StatsBomb:

| # | Call | Alternative |
|---|---|---|
| 1 | **Dropped:** Ball Receipt\*, Pressure, Ball Recovery, Foul Won, Error, Own Goal For, Half Start, Starting XI, subs/tactical/player on-off, camera events. Wyscout has no receipt or pressure events. | Map Ball Recovery → `touch` or `interception` |
| 2 | `Block` → `interception` | `clearance` |
| 3 | Aerial duels: only StatsBomb's loser record (`Duel / Aerial Lost`) becomes `aerial_duel`. The winner's pass or clearance keeps its own type. Wyscout logs an aerial duel for both players. | Also emit `aerial_duel` (a=1) for events with `aerial_won` |
| 4 | `touch` = Miscontrol (a=0) and Shield (a=1) | — |
| 5 | `game_interruption` = Injury Stoppage and Referee Ball-Drop only. Wyscout's frequent ball-out-of-play interruptions have no StatsBomb event and are **not synthesised**. | Insert one after passes and clearances with outcome `Out` |
| 6 | `offside` = StatsBomb `Offside` events only. Passes with outcome `Pass Offside` stay passes (a=0). | Insert an `offside` token after them |
| 7 | `acceleration` and `fairplay` are never produced (no StatsBomb equivalent). | — |
| 8 | Long pass if length ≥ 49.2 yd (Wyscout's 45 m) | Different threshold |
| 9 | Override order copied from upstream: set-piece pass type, then the cross flag, then the long-pass flag. So crossed corners become `cross`, and cards override fouls. | Keep set pieces as set pieces |
| 10 | Duel types: Tackle → `defensive_duel`, Dribbled Past → `defensive_duel` (a=0), Dispossessed → `offensive_duel` (a=0), 50/50 → `loose_ball_duel`. | — |
| 11 | Goalkeeper: Shot Saved\* / Penalty Saved\* → `save`; Shot Faced / Goal Conceded / Penalty Conceded → `shot_against`; Sweeper / Collected / Punch / Smother → `goalkeeper_exit` | — |
| 12 | Missing locations reuse the previous event's location. End tokens copy the last event's h, x and y, with t=0 and a=0 (upstream appended a copy of the last event). | — |

`mapping_tally_*.csv` records every StatsBomb → LEM mapping with counts. Review it after
the first real conversion.

### Game state and time

| # | Call | Alternative |
|---|---|---|
| 13 | The minute/second context is the **real** clock of the previous event, as in upstream. The simulator advances its clock by sampled `t`, which is capped at 100 s, so simulated clocks run slightly slow after long real gaps. | Context clock = sum of clipped gaps (consistent with the simulator, unlike upstream) |
| 14 | Goals in the context and in the simulator are shots with a=1, so **own goals are never counted**. That is upstream's rule and also FULCRUM's current behaviour (`docs/issues.md`). Actual scores include own goals for both models. | Count `own_goal` for the opponent |
| 15 | Extra-time and penalty periods (>2) are dropped. League matches don't have them. | — |
| 16 | Reference Δt in `delta_t_by_event_base.csv` uses the LEM-format, 100 s-clipped gaps, so reference and generated values are on the same scale. | Unclipped real gaps |
| 17 | Upstream's end-of-half heuristics are kept: half time is forced after 52', full time after 97'. They were tuned on Wyscout data. | Re-tune on StatsBomb stoppage times |

### Training and evaluation

| # | Call | Alternative |
|---|---|---|
| 18 | **Size:** 10.2M, the largest published LEM and the closest to FULCRUM. FULCRUM's exact count is printed at model build (`number of parameters: …M`) in its training log on the cluster. The backbone alone is about 50.3M (16 × 3.15M), plus about 1k parameters per player and team (embedding + output head), so roughly 60–70M in total. | Scale LEM up to about 65M (≈ 3×6000), outside anything the paper tested |
| 19 | Upstream recipe unchanged, with no tuning on our data: Adam 1e-3, batch 1024, 4 epochs, dropout 0.3. | Tune; FULCRUM was tuned |
| 20 | Checkpoint = best validation loss, the same rule FULCRUM uses. Upstream's benchmark loaded its epoch-3 file. | Last checkpoint |
| 21 | One rollout per fixture by default. `game_diagnostics.py` plots only the first `simulation_id` in (a), (b) and (e)–(g); extra rollouts only add to (c) and (d). | More rollouts |
| 22 | Panels (b), (c) and (d) count events in **LEM's event standard**, which has fewer events per match than FULCRUM's tokens because several StatsBomb types are dropped (call 1). The two figures are each internally consistent but not comparable count-for-count. | Also report FULCRUM tokens mapped to LEM types |
| 23 | LEM has no team or player inputs, so per-fixture pairing in (g) measures generic matches against real fixtures. Say so in the caption. | — |

- **Stopping rule:** stop after `PATIENCE=10` evals (one every 10k batches) without a relative val-loss improvement of at least `MIN_REL_IMPROVEMENT=1e-4`. `MAX_EPOCHS=50` is a cap. `ckpt_best.pt` is still the best-val checkpoint.
- **Validation rows:** fixed by `--val_seed 42`, so every seed is scored on the same rows.
- **Time guard:** each seed's training gets an even share of the job's remaining time, after reserving `SIM_RESERVE_MIN=15` min per seed for simulation. That share is passed as `--deadline`. A seed that hits it stops cleanly with `stop_reason: deadline` in `model_config.json` and is still simulated, and the job log warns that it may not have converged.
- **Simulation seed:** each seed's simulation uses its training seed.
