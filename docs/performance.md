# Performance

Closed-loop results per machine and use case, all measured inside the simulator on terrains
not used for training. The metric is plan-surface residual reduction (compaction residual
for the roller) over a fixed run time, with conformance (cells within tolerance), the use-case
completion score and fuel per m³ alongside. Numbers are not comparable to real machines.

How to regenerate

- `PYTHONPATH=. python tools/strategies_table.py <kind> 150 model=strategy,...` → `runs/<kind>/models/strategies.{json,md}`
  (three terrain suites plus one standard-plan suite per use case; the training tab ranks presets by the mean)
- `PYTHONPATH=. python tools/uc_report.py <kind> model1,model2 150 201` → `runs/<kind>/reports/`
  (per-second logs, residual / conformance / completion over time, training curves, summary chart)
- `python -m earthloop.cli --machine <kind> report --model <name>` → training curves of one model

## Excavator · cut_load

All numbers are closed-loop results inside this simulator on terrains not used for
training. They compare learning strategies against the rule-based teacher under the same
deployment stack (input clipping, hybrid loading, stall recovery). They are not comparable
to results measured on real machines.

**Protocol.** 21 unseen terrains in three suites, 240 s per run:

- Standard plan, ground deformation ±15% (terrains 201–208)
- Diversified scenarios, ±15% (301–308): random lift thickness 0.10–0.25 m, cut depth, soil and mid-job starts
- Diversified + strong deformation, ±30% (401–405)

The metric is plan-surface residual reduction. "% of teacher" is relative to the teacher's
reduction in the same suite.

![Learning strategies](images/perf/excavator_strategies.png)

| Rank | Model | Strategy | Standard | Diversified | Strong ±30% | Mean % of teacher |
|---|---|---|---|---|---|---|
| ref | teacher | Rule-based operator with ground truth | 28.9% | 25.3% | 36.3% | 100% |
| 1 | **sp_ft** | DAgger model fine-tuned on diversified data (default) | 33.5% | 27.0% | 19.9% | **93%** |
| 2 | sp_ft_aug | + mirror and input-noise augmentation | 25.4% | 23.0% | 19.7% | 78% |
| 3 | exp_b2 | Surface-token masking | 22.3% | 24.3% | 20.9% | 77% |
| 4 | sp_dag1 | DAgger + input clipping | 31.6% | 15.3% | 17.8% | 73% |
| 5 | sp_dag1 (no clip) | DAgger before the root-cause fix | 22.2% | 16.0% | 18.0% | 63% |
| 6 | sp_v3 | BC + loading-phase oversampling | 19.1% | 15.4% | 21.9% | 62% |
| 7 | exp_b0 | Surface std floor + clipping | 23.8% | 17.7% | 10.3% | 60% |
| 8 | sp_div_aug | Diversified + augmentation, from scratch | 12.4% | 9.2% | 25.9% | 50% |
| 9 | sp_t2 | Terrain-varied data + DAgger, from scratch | 10.0% | 10.4% | 16.3% | 40% |
| 10 | sp_div | Diversified, from scratch | 7.9% | 11.1% | 13.9% | 36% |
| 11 | sp_v2 | Behavior cloning only | 8.3% | 10.0% | 6.7% | 29% |
| 12 | exp_b1 | 25-step action chunking | 6.7% | 2.5% | 1.8% | 13% |

Only `sp_ft` and `sp_dag1` are included in the repository. The other rows are kept for
reference. The comparison can be rerun with `tools/vs_models.py` and `tools/strat_chart.py`.


## Dozer

**Protocol.** Six suites of unseen terrains, 150 s per run, teacher and three models under
the same deployment stack (input clipping, planner return and stockpile legs, geofence):

- `std`: standard plan (random task), ground deformation ±15 % (terrains 201–204)
- `div`: randomized scenario (strip size, depth, material, task), ±15 % (301–304)
- `hard`: randomized scenario, ±30 % (401–403)
- `cut_carry`, `spread_fill`, `backfill`: standard plan with the task fixed (201–203), so a
  model that is good at one task cannot hide a weak one

**Recipe (v3).** 10 teacher episodes × 150 s on randomized scenarios → BC (`dz_v3_bc`, 60 epochs
with early stop) → DAgger round 1 (4 episodes, fine-tune from BC at lr 5e-4, `dz_v3_dag1`) →
DAgger round 2 (`dz_v3_dag2`). Shipped model: `dz_v3_dag2`.

![Dozer strategies](images/perf/dozer_strategies.png)

| Rank | Model | Strategy | std | div | hard | cut_carry | spread_fill | backfill | Mean % of teacher | l/m³ (std) |
|---|---|---|---|---|---|---|---|---|---|---|
| ref | teacher | Rule-based operator with ground truth | 17.7 % | 13.9 % | 17.7 % | 17.5 % | 15.5 % | 20.2 % | 100 % | 0.065 |
| 1 | **dz_v3_dag2** | BC + two DAgger rounds (default) | 26.9 % | 4.6 % | 15.0 % | 28.5 % | 2.0 % | 13.2 % | **85 %** | 0.053 |
| 2 | dz_v3_dag1 | BC + one DAgger round | 21.2 % | 10.8 % | 15.0 % | 21.1 % | 1.7 % | 4.0 % | 72 % | 0.063 |
| 3 | dz_v3_bc | Behavior cloning only | 14.5 % | 13.7 % | 14.9 % | 11.8 % | 6.0 % | 9.0 % | 69 % | 0.104 |

Reading the table:

- On the cut task the DAgger models beat the teacher (28.5 % vs 17.5 % in 150 s) because the
  policy pushes a fuller blade and reverses less; conformance 46 % vs 18 %.
- `spread_fill` is the open weak point of every model (2–6 % vs 15.5 %): the policy spreads
  thin and spends fuel on the stockpile zone (2.3 l/m³ vs 0.08 for the teacher). The stockpile
  loading leg is already the planner's; the spread phase itself needs more teacher data or a
  spread-specific fine-tune.
- `div` punishes `dz_v3_dag2` (4.6 %, min 0 %): one of the four randomized scenarios stalls it.
  The previous generation's `dz_v2_dag1` scored 91 % on the three terrain suites alone; on the
  same three suites `dz_v3_dag2` scores 90 %, so the per-task suites are what changed the ranking.

**Validation gates** (`validate --model dz_v3_dag2`, 3 episodes × 150 s, standard plan):
residual reduction 18.4 %, conformance 31.6 %, completion score 45 %, 0 overcut cells,
0 safety violations, inference p99 0.35 ms. Before the planner took over the reverse overshoot
past the lane start (0.3.1), every episode ended in a geofence violation.

![Dozer summary](images/perf/dozer_summary.png)

### cut_carry

Terrain 201, 150 s, teacher vs the three models (`tools/uc_report.py dozer`):

| Actor | Residual | Conformance | Completion | Fuel |
|---|---|---|---|---|
| teacher | 0.300 → 0.247 m (−17.7 %) | 18.5 % | 74 % | 0.74 l (0.066 l/m³) |
| dz_v3_bc | 0.300 → 0.235 m (−21.6 %) | 38.4 % | 48 % | 0.77 l (0.050 l/m³) |
| dz_v3_dag1 | 0.300 → 0.237 m (−21.0 %) | 37.1 % | 47 % | 0.94 l (0.062 l/m³) |
| **dz_v3_dag2** | 0.300 → 0.215 m (−28.3 %) | 48.3 % | 51 % | 0.89 l (0.046 l/m³) |

![cut_carry over time](images/perf/dozer_uc_cut_carry.png)

The completion score of the models stays below the teacher's because the spill criterion
(`spilled_max_m3`) counts the windrows the policy leaves beside the lane.

### spread_fill

| Actor | Residual | Conformance | Completion | Fuel |
|---|---|---|---|---|
| teacher | 0.300 → 0.253 m (−15.6 %) | 11.2 % | 37 % | 0.87 l (0.092 l/m³) |
| dz_v3_bc | 0.300 → 0.285 m (−5.2 %) | 6.7 % | 36 % | 0.98 l (0.282 l/m³) |
| dz_v3_dag1 | 0.300 → 0.275 m (−8.4 %) | 11.2 % | 71 % | 1.03 l (0.180 l/m³) |
| **dz_v3_dag2** | 0.300 → 0.281 m (−6.2 %) | 10.6 % | 71 % | 1.22 l (0.267 l/m³) |

![spread_fill over time](images/perf/dozer_uc_spread_fill.png)

### backfill

| Actor | Residual | Conformance | Completion | Fuel |
|---|---|---|---|---|
| teacher | 0.800 → 0.654 m (−18.3 %) | 10.7 % | 37 % | 0.91 l (0.125 l/m³) |
| dz_v3_bc | 0.800 → 0.697 m (−12.9 %) | 13.9 % | 56 % | 0.85 l (0.138 l/m³) |
| dz_v3_dag1 | 0.800 → 0.772 m (−3.5 %) | 0.0 % | 67 % | 0.64 l (0.550 l/m³) |
| **dz_v3_dag2** | 0.800 → 0.723 m (−9.6 %) | 0.0 % | 43 % | 0.71 l (0.209 l/m³) |

![backfill over time](images/perf/dozer_uc_backfill.png)

### Training curves (`dz_v3_dag2`)

Fine-tuned from `dz_v3_dag1` on the round-2 DAgger set; the best validation epoch is the
first one (action MAE 0.085, R² 0.87, residual-gain R² 0.27), so the round mostly re-anchors
the policy on its own state distribution rather than fitting new actions.

![Training curves](images/perf/dozer_train_dz_v3_dag2.png)

## Roller

**Protocol.** Five suites, 150 s per run: `std`, `div`, `hard` as for the dozer, plus
`compact_static` and `compact_vibratory` with the task fixed. The residual is in compaction
units (1.0 = specification), the planner sets the pass-stage amplitude and drives the lane
change for every actor.

**Recipe (v3).** Same as the dozer: BC on 10 randomized episodes (`rl_v3_bc`), two DAgger
rounds (`rl_v3_dag1`, `rl_v3_dag2`). Shipped model: `rl_v3_bc`.

![Roller strategies](images/perf/roller_strategies.png)

| Rank | Model | Strategy | std | div | hard | compact_static | compact_vibratory | Mean % of teacher | l/m³ (std) |
|---|---|---|---|---|---|---|---|---|---|
| ref | teacher | Rule-based operator with ground truth | 23.3 % | 17.5 % | 15.6 % | 11.3 % | 23.3 % | 100 % | 0.037 |
| 1 | **rl_v3_bc** | Behavior cloning only (default) | 8.0 % | 9.7 % | 11.4 % | 8.1 % | 8.5 % | **54 %** | 0.071 |
| 2 | rl_v3_dag2 | BC + two DAgger rounds | 5.3 % | 8.7 % | 8.6 % | 7.0 % | 4.9 % | 42 % | 0.150 |
| 3 | rl_v3_dag1 | BC + one DAgger round | 3.6 % | 5.6 % | 5.7 % | 5.7 % | 3.3 % | 30 % | 0.955 |

Reading the table:

- DAgger makes the roller worse, the opposite of the dozer and the excavator. The roller's
  only policy decisions are speed and when to turn; the DAgger labels come from a teacher that
  keys its turn on lane completion from the true compaction map, which the policy cannot see,
  so the relabelled data teaches turns the observation does not support.
- The gap to the teacher is the pass count: the policy rolls at the same speed but turns late
  and sometimes idles mid-lane (`compact_vibratory` 8.5 % vs 23.3 %). Static compaction is
  closer (8.1 % vs 11.3 %) because the static cap limits what any actor can do in 150 s.
- Previous generation `rl_v2_dag2`: 34 % on the three terrain suites; `rl_v3_bc` on the same
  three suites: 54 %.

**Validation gates** (`validate --model rl_v3_bc`, 3 episodes × 150 s): residual reduction
7.6 %, conformance 7.7 %, completion 54 %, 0 over-compacted cells, 0 safety violations,
inference p99 0.31 ms.

![Roller summary](images/perf/roller_summary.png)

### compact_vibratory

Terrain 201, 150 s (`tools/uc_report.py roller`):

| Actor | Residual (compaction units) | Conformance | Completion | Fuel |
|---|---|---|---|---|
| teacher | 0.283 → 0.216 (−23.5 %) | 23.9 % | 63 % | 0.51 l (0.036 l/m³) |
| **rl_v3_bc** | 0.283 → 0.261 (−7.7 %) | 1.4 % | 51 % | 0.32 l (0.073 l/m³) |
| rl_v3_dag1 | 0.283 → 0.270 (−4.6 %) | 1.7 % | 51 % | 0.37 l (0.142 l/m³) |
| rl_v3_dag2 | 0.283 → 0.278 (−1.6 %) | 0.0 % | 50 % | 0.34 l (0.491 l/m³) |

![compact_vibratory over time](images/perf/roller_uc_compact_vibratory.png)

### compact_static

| Actor | Residual (compaction units) | Conformance | Completion | Fuel |
|---|---|---|---|---|
| teacher | 0.283 → 0.250 (−11.4 %) | 0.0 % | 50 % | 0.50 l (0.084 l/m³) |
| **rl_v3_bc** | 0.283 → 0.259 (−8.4 %) | 0.0 % | 50 % | 0.43 l (0.094 l/m³) |
| rl_v3_dag1 | 0.283 → 0.266 (−5.9 %) | 0.9 % | 50 % | 0.39 l (0.119 l/m³) |
| rl_v3_dag2 | 0.283 → 0.267 (−5.5 %) | 0.0 % | 50 % | 0.39 l (0.139 l/m³) |

![compact_static over time](images/perf/roller_uc_compact_static.png)

### Training curves (`rl_v3_bc`)

44 epochs with early stop; action MAE 0.11, R² 0.67, residual-gain R² 0.56. The low action R²
compared with the dozer reflects the roller's near-constant travel command: most of the
variance is in the turn decision.

![Training curves](images/perf/roller_train_rl_v3_bc.png)
