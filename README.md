# EarthLoop

**Closed-loop learning and validation simulator for autonomous earthwork machines: excavator, dozer and roller.**

EarthLoop reproduces the full end-to-end loop of a learning-based earthwork machine in software:
on-machine sensing, field-to-control-center data transfer, policy training, signed model
deployment, and autonomous digging with a safety layer. No hardware is required. Every
sensor, the machine, the soil and the dump truck are simulated, while signal shapes and
pipeline stages follow a real field setup (multi-IMU arm, LiDAR, dual-antenna RTK, hydraulic
pressures, CAN joystick, edge computer).

The control objective is task-level: the policy emits joystick commands that cut the ground
down to a design (plan) surface lift by lift, and the residual between the plan surface and
the LiDAR SLAM ground model is what the policy learns to reduce. Loaded material is dumped
into a truck within arm reach.

![UI stages](docs/images/ui_stages.png)

```
 Field machine (edge)                     link              Control center
 ┌──────────────────────────────┐                 ┌──────────────────────────────┐
 │ IMU x3, swing encoder,       │                 │ bundle receive + verify      │
 │ LiDAR x2, RTK x2, hydraulics │  1-min bundles  │ dataset build                │
 │ CAN joystick                 │ ──────────────▶ │ transformer policy training  │
 │  → time sync → state est.    │                 │ validation gates             │
 │  → compression               │                 │ signed package + rollback    │
 │  ◀──────── model package ─────────────────────│ 3D control view              │
 │ safety monitor → autonomy    │                 └──────────────────────────────┘
 └──────────────────────────────┘
```

---

## Features

- **Sensors and machine**: 4-DoF excavator kinematics, hydraulic response, soil cutting
  resistance (cohesion, density, heterogeneity), bucket fill and spill, dump truck with bed
  geometry.
- **Perception**: LiDAR SLAM ground map on a 0.25 m grid, plan-surface residual field encoded
  as 9 bearing tokens.
- **Data pipeline**: PTP-style time sync, 50 Hz resampling, delta + quantization compression
  (about 2.4x), one-minute bundles with store-and-forward on link loss.
- **Learning**: NumPy transformer policy (two streams: proprioception and surface tokens,
  discrete 11-bin action head, about 76k parameters), behavior cloning, DAgger, fine-tuning,
  selectable learning strategies.
- **Scenario randomization**: terrain deformation, lift thickness 0.10–0.25 m, cut depth,
  soil properties, mid-job starts on partially excavated ground.
- **Deployment**: model package with weights, normalization stats and SHA-256, validation
  gates, rollback to previous versions, default model fallback.
- **Autonomy and safety**: hybrid control (learned digging, planner-driven truck loading),
  geofence, deadman, e-stop, stall recovery, input clipping.
- **Web control view**: 3D scene (point cloud, plan, residual, machine, truck), live telemetry
  channels, pipeline buttons, learning-strategy selector with live learning curves, KO/EN UI.
- No deep-learning framework needed. Only `numpy`, `flask` and `matplotlib`.
- **Three machine kinds** share the pipeline, the model and the deployment runtime. A machine
  is a config file (`machines/<kind>.json`) plus a kit (`earthloop/machines/<kind>.py`) that
  supplies the simulator, the teacher, the plan type, the sensor rig and the UI payloads.

---

## Machines and use cases

| Kind | Machine | Use cases (`plan.task`) | Objective map | Learned / planner split |
|---|---|---|---|---|
| `excavator` | 21 t crawler, 4-DoF arm | `cut_load` cut a sector to the plan surface and load the truck | LiDAR SLAM ground vs plan, bearing tokens | digging / truck loading, stall recovery |
| `dozer` | 20 t crawler, lift/tilt blade | `cut_carry` cut a strip and push the material off the far end · `spread_fill` spread a stockpile to a fill grade · `backfill` fill a trench from a windrow | LiDAR SLAM ground vs plan, lane tokens | push, spread, dump / reverse and align |
| `roller` | 12 t single-drum vibratory | `compact_static` · `compact_vibratory` to a target relative compaction | drum CMV map (intelligent compaction) vs target, lane tokens | speed, steering, amplitude in the pass / lane change |

Select the machine with `--machine KIND` on any command, with `EARTHLOOP_MACHINE`, or with the
**Machine** selector in the web UI; the use case with `--set plan.task=...` or the **Task** field of
the plan tab. Each machine keeps its own workspace (`runs/`, `runs/dozer/`, `runs/roller/`), so
datasets and models with different channel layouts never mix.

Each use case is declared in one block of `machines/<kind>.json`; the kit code implements only
the physics and the teacher, so changing or adding a use case is a config edit:

```json
{
  "key": "cut_load",
  "ko": "절토 후 덤프트럭 상차", "en": "Cut to plan surface and load the truck",
  "objective": {"direction": "cut", "metric": "rmse_m", "tolerance": 0.05,
                "horizon_s": 2.0, "advantage_beta": 1.0},
  "done":      {"conformance_min": 0.9, "overcut_cells_max": 12, "loaded_min_ratio": 0.8, "spilled_max_m3": 0.5},
  "gates":     {"surface_rmse_reduction_min": 0.03}
}
```

- `objective` is what the learning loop optimizes: the sign of the plan residual that counts as
  work left (`cut`, `fill`, `compact`), the objective-record column the dataset labels and sample
  weights are built from, the conformance/overcut tolerance, and the label horizon and advantage
  weighting (defaults come from `dataset.objective` in `config.json`).
- `done` is the completion spec: limits on conformance, overcut/overfill/over-compacted cells,
  spilled material and, for the excavator, the loaded share of the cut. The HUD, the plan tab, the
  acquire log, the validation gate `task_completion` and the autorun report all show the score, so
  model versions can be compared on "how much of the job got done".
- `gates` overrides `validate.gates` for this use case.

The work pattern each teacher follows, the earthwork practice it is based on, what is
not covered, and the observation/action layout are documented per machine in
[`docs/uc_excavator.md`](docs/uc_excavator.md), [`docs/uc_dozer.md`](docs/uc_dozer.md) and
[`docs/uc_roller.md`](docs/uc_roller.md).

| Machine selector | Dozer: cut and carry (teacher) | Dozer: backfill (teacher) |
|---|---|---|
| ![](docs/images/machine_select.png) | ![](docs/images/dozer_2_cut_carry_teacher.png) | ![](docs/images/dozer_4_backfill_teacher.png) |
| **Dozer: autonomous (policy + return planner)** | **Roller: vibratory compaction (teacher)** | **Roller: autonomous** |
| ![](docs/images/dozer_5_autorun.png) | ![](docs/images/roller_2_vibratory_teacher.png) | ![](docs/images/roller_5_autorun.png) |

---

## Installation

Requirements: Python 3.10 or newer, a WebGL-capable browser (Chrome or Edge). No GPU needed.

### Windows

Batch files are in `scripts\windows\`. Run them in order:

| Step | File | What it does |
|---|---|---|
| 1 | `1_setup.bat` | Creates `.venv` and installs the dependencies |
| 2 | `2_get_data.bat` | Optional. Restores the raw dataset zip, or regenerates data with the simulator |
| 3 | `3_run.bat [kind]` | Starts the web UI at http://127.0.0.1:8800 (`3_run.bat dozer` for another machine) |
| 4 | `4_autorun_headless.bat [kind]` | Optional. 120 s headless run of the default model |

`2_get_data.bat` looks for `EarthLoop_data.zip` given as an argument, in the project folder,
in `Downloads`, or at the URL set in `DATA_URL`. If nothing is found it offers to regenerate
the data.

### macOS / Linux

```bash
git clone https://github.com/mac999/earthloop.git
cd earthloop
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run.py serve --port 8800        # open http://127.0.0.1:8800
python run.py --machine dozer          # same, for the dozer
```

The repository ships the default model (`sp_ft`) and its base model (`sp_dag1`), so the
autonomous mode works right after installation. Raw telemetry and datasets are not stored
in git. Generate them with the pipeline commands below.

---

## Usage

### Web UI

The top tabs follow the pipeline. **KO / EN** switches the UI language.

| Order | Tab | What to do |
|---|---|---|
| 1 | Monitor | Press **Play**. The rule-based teacher digs and loads the truck while sensors and joystick labels are recorded. Buttons 1–3 on the left acquire, compress and transfer data |
| 2 | Earthwork Plan | Set sector, radii, depth and lift thickness, then **Apply plan** |
| 3 | Training | Pick a learning strategy (ranked by % of teacher), press **Dataset**, then **Start training**. Loss and validation curves update live |
| 4 | Model Deploy | **validate**, then **Send to field**. **Rollback** restores the previous model |
| 5 | Field Autorun | Press **Autonomous (model)**. The policy cuts to the plan surface and loads the truck |

| Data capture | Learning strategy |
|---|---|
| ![](docs/images/1_data_capture.png) | ![](docs/images/2_learning_strategy.png) |
| **Training** | **Model loading** |
| ![](docs/images/3_training.png) | ![](docs/images/4_model_loading.png) |
| **Autonomous digging** | **Truck loading** |
| ![](docs/images/5_autorun_dig.png) | ![](docs/images/5b_autorun_loading.png) |

### Command line

```bash
python -m earthloop.cli machines                      # machine kinds and their use cases
python -m earthloop.cli info                          # config, data and active model summary
python -m earthloop.cli --machine dozer info          # the same for another machine
python -m earthloop.cli acquire --episodes 4 --seconds 120
python -m earthloop.cli compress
python -m earthloop.cli transfer
python -m earthloop.cli dataset
python -m earthloop.cli train --epochs 30
python -m earthloop.cli --set train.init_from=sp_dag1 --set train.lr=0.0005 train   # fine-tune
python -m earthloop.cli validate
python -m earthloop.cli deploy --model sp_ft --force
python -m earthloop.cli autorun --seconds 120
python -m earthloop.cli pipeline                      # acquire → … → deploy in one go
python -m earthloop.cli serve --port 8800
python -m earthloop.cli --machine roller --set plan.task=compact_static pipeline   # dozer/roller: same commands
```

Any config value can be overridden with `--set key.path=value`, for example
`--set simulation.scenario.randomize=true --set simulation.terrain.variation=0.3`.

**Soil materials.** `simulation.soil.material` names a preset in `materials/<name>.json`
(sand, silt, mixed, clay, gravel): Mohr-Coulomb strength, unit weight, tool adhesion and
friction, Proctor compaction data, heterogeneity and boulders. Any value can be overridden
under `simulation.soil`. Tool resistance follows the fundamental earthmoving equation
(`resistance_model: fee`, Reece/McKyes wedge model with the material's c, φ, γ and the tool's
rake angle); the excavator keeps `legacy`, the original empirical law its shipped models were
trained with. The roller's compaction gain and reachable density follow the material's
Proctor curve (moisture vs optimum), and its CMV reading depends on stiffness and amplitude.
Acquisition with `simulation.scenario.materials` picks a material per episode.

**Cost.** Every simulator integrates engine power (drawbar or hydraulic power plus idle,
`machine.engine`) into energy, fuel and working time. They appear in the HUD, the completion
metrics (`fuel_l`, `fuel_l_per_m3`, `s_per_m3`, usable in `done`), the autorun and validation
reports and the comparison tools, and `objective.cost` (`fuel_weight`, `time_weight`) can
price them into the training labels.

**Work pattern.** `use_cases[].pattern` declares how the teacher works the job: lane order
(`sequential`, `centre_out`, `alternate`), downhill preference and blade fill for the dozer,
band width, stroke and load threshold for the excavator, pass stages (static → high
amplitude → low amplitude → static), pass cap per lane and the lane-done share for the
roller. Changing the demonstrated practice is therefore a config edit, and its effect on
fuel and time can be compared.

The ground is synthetic by default (`simulation.terrain`: `slope_deg`, `roughness_m`, `relief`
octaves of wavelength and amplitude, `variation` per episode). Set `simulation.terrain.source` to
a measured DEM (`.npy`, `.npz` with `z`, or ESRI ASCII `.asc`) to work on real ground: it is
resampled to `grid_m` and centred on the site, and slope, relief and variation are then ignored
while plan and soil randomization still apply. `simulation.terrain.backend` names the ground
implementation (`heightfield` built in); a particle ground such as an Isaac Sim add-in
implements the `TerrainBackend` protocol in `earthloop/terrain.py` and nothing above it
changes.

Shared tunables live in `config.json`; everything that depends on the machine (geometry,
sensors, channel layout, plan type, teacher, use cases, workspace, strategy presets) lives in
`machines/<kind>.json` and is merged on top. Learning strategies are presets under
`train.strategies`; `train.strategy` selects the default.

---

## Project layout

```
earthloop/
  config.json            shared tunables (site, link, model, training, gates, UI)
  machines/              per-machine settings merged on top: excavator.json, dozer.json, roller.json
  materials/             soil presets: strength, unit weight, adhesion, Proctor data
  run.py                 launcher (no args = web UI)
  earthloop/
    machines/            machine kits: base.py (interface), excavator.py, dozer.py, roller.py
    sensors.py           site-level sensors (LiDAR, RTK, hydraulics, CAN); kits add the rest
    soil.py              material presets, FEE tool-soil resistance
    kinematics.py        arm kinematics, dual-antenna heading
    terrain.py           TerrainBackend protocol, height-field ground, compaction layer, blade footprints, heaps
    plan.py              CutPlan (sector), StripPlan (cut / fill strips), CompactionPlan
    slam.py              LiDAR SLAM ground map, plan-generic residual field
    scene.py             scene builder (kit-driven)
    truck.py             dump truck and bed geometry
    sim/machine.py       excavator: hydraulic arm, bucket fill and spill
    sim/operator.py      excavator teacher
    sim/vehicle.py       tracked/wheeled vehicle base
    sim/dozer.py         dozer blade physics and teacher
    sim/roller.py        drum compaction physics, CMV, teacher
    model.py             NumPy transformer, backprop, Adam
    policy.py            runtime policy with input normalization and clipping
    loading.py           excavator truck-loading planner, stall recovery
    engine.py            real-time engine behind the web UI, machine switching
    pipeline/            acquire, compress, transfer, dataset, train, dagger,
                         validate, deploy, autorun, strategy
    web/                 Flask app, Three.js viewport (one model per machine kind), panels
  scripts/windows/       setup, data restore and run batch files
  tools/                 test_all (functional tests), uc_report (per-use-case report), vs_models, record, capture
  runs/models/           shipped excavator models and evaluation results
  runs/dozer/models/     shipped dozer models
  runs/roller/models/    shipped roller models
```

### Adding a machine kind

1. `machines/<kind>.json`: `machine` (geometry, `label`, `use_cases` with `done` specs), `sensors`,
   `calibration`, `dataset.obs_channels/act_channels`, `plan`, `simulation.operator/scenario`,
   `deploy`, `train.strategies/mirror`, `project.workspace`.
2. A simulator and a teacher under `earthloop/sim/`, a plan type under `earthloop/plan.py` (or reuse
   `StripPlan`), and a kit under `earthloop/machines/<kind>.py` implementing the `MachineKit`
   interface documented in `earthloop/machines/base.py`.
3. Register the kit in `earthloop/machines/__init__.py` and add a 3D model in
   `web/static/js/viewport.js` (`_buildMachine`).

The pipeline stages, the model, the deployment runtime and the web UI need no change.

---

## Experiments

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

![Learning strategies](runs/models/strategies.png)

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

### Dozer and roller: learning strategies

Same protocol as the excavator table: three suites of unseen terrains (std: standard plan
±15 %, div: random task / material / depth ±15 %, hard: random ±30 %), 150 s per run, mean
plan-residual reduction relative to the teacher's. Teacher data: 10 episodes × 150 s with a
material preset (sand … gravel) and a use case drawn per episode; `*_bc` behavior cloning,
`*_dag1` one DAgger round fine-tuned from it, `*_dag2` a second round. FEE resistance,
Proctor compaction and the pattern blocks were active for all rows. Rerun with
`tools/strategies_table.py`; the tables are in `runs/<kind>/models/strategies.md`.

| Machine | Model | std | div | hard | Mean % of teacher | Fuel l/m³ (std) |
|---|---|---|---|---|---|---|
| Dozer | teacher | 17.6 % | 13.9 % | 17.6 % | 100 % | 0.066 |
| Dozer | **dz_v2_dag1** (shipped) | 18.7 % | 13.7 % | 12.2 % | **91 %** | 0.069 |
| Dozer | dz_v2_bc | 16.3 % | 14.3 % | 10.4 % | 85 % | 0.086 |
| Dozer | dz_v2_dag2 | 18.4 % | 8.8 % | 9.5 % | 74 % | 0.062 |
| Roller | teacher | 22.8 % | 16.9 % | 15.3 % | 100 % | 0.039 |
| Roller | **rl_v2_dag2** (shipped) | 7.0 % | 5.8 % | 5.8 % | **34 %** | 0.119 |
| Roller | rl_v2_bc | 3.3 % | 4.8 % | 3.2 % | 21 % | 0.242 |
| Roller | rl_v2_dag1 | 2.3 % | 2.1 % | 3.0 % | 14 % | 0.412 |

Per use case on terrain 201 (`tools/uc_report.py`, 150 s, residual reduction, teacher /
`dz_v2_dag1` / `dz_v2_dag2`): cut_carry 18 / 19 / 24 %, backfill 18 / 4 / 16 %, spread_fill
16 / 3 / 6 %. The strategy ranking is dominated by the cut suite, where `dag1` is best; the
second DAgger round is what makes the fill tasks work, at a cost on the cut suites, so the
two models are complementary and the shipped default follows the declared protocol. The
roller policy reaches a third of the teacher in both modes. Fuel per m³ separates the models
more than residual reduction does: the roller BC model burns six times the teacher's fuel
per unit of compaction for a third of the progress.

What the first generation taught: the dozer's return leg and the roller's lane change had to
be solved in the teacher (lane-done share, pass cap, lane-change geometry) before any policy
could learn them; with those in place one DAgger round took the dozer from 35 % to 91 % of the
teacher, the same jump the excavator showed.

---

## Insights

1. **Measure closed-loop, not offline.** `sp_ft` has the lowest validation R² (0.35) of all
   models yet drives best. Model selection and deployment gates use closed-loop runs.
2. **Check that the test set really varies.** An early "unseen terrain" test reused one
   terrain seed. Once fixed, a hidden 0% case appeared (mean 27.6%, min 0%).
3. **Watch the worst case, not the mean.** The root-cause fix barely moved the mean
   (27.6% → 26.4%) but raised the worst terrain from 0% to 20.8% and cut σ from 10.9 to 3.8.
4. **Teacher defects become student defects.** Dumping at 12% fill, spilling, chattering at the
   stroke end and overshooting the bed were all copied until the teacher was fixed.
5. **DAgger is the biggest lever.** Behavior cloning alone gave 8.5%; one DAgger round gave
   33.6%, slightly above the teacher on fixed terrain.
6. **Fine-tune, don't restart.** On the same diversified data, training from scratch reached
   36% of teacher and fine-tuning the DAgger model reached 93%. At this data scale, scratch
   models underfit.
7. **Augmentation cuts both ways.** Mirror and noise augmentation lowered the fine-tuned model
   (93% → 78%) but helped a scratch model on strongly deformed ground (36% → 71% of teacher).
8. **Near-constant features are dangerous.** A truck corner hid one edge of the residual
   patch. That feature had std 0.0016 in training, so normalized input hit 639σ, the action
   head saturated and the machine froze (0 m³ dug). Input clipping (0 → 4.08 m³), a std floor
   and a truck-placement check fixed it. Four earlier patches to stall recovery had not.
9. **Policy entropy flags trouble.** Under occlusion the normalized action entropy rose from
   0.42 to 0.78, a usable signal for handing control to a planner or an operator.
10. **Let planners do what geometry already solves.** Truck pose and bed size are known, so
    planner-driven loading beat learning it (88% vs 22%).
11. **Some ideas do not fit this setup.** Action chunking with a discrete head and phase
    oversampling both made the policy worse.
12. **Students do not extrapolate.** At ±30% deformation every model drops to about half of the
    teacher. Training data stays within ±15%, and the teacher sees ground truth.

---

## Limitations

- Physics is a low-order approximation (hydraulic trends, soil resistance trends), not
  rigid-body or DEM simulation.
- The LiDAR point cloud is sampled from the terrain grid and carries no intensity.
- No real-machine validation yet. The teacher uses privileged ground truth, which likely
  explains the remaining conformance gap.
- Dozer material flow and roller compaction are saturation-type empirical models (blade load,
  outflow under a raised edge, gain per pass vs speed and amplitude), not calibrated against
  measured machines.
- The dozer and roller ship with first-generation models only (see the table above); the
  learning-strategy comparison was run for the excavator.

## Roadmap

- Extend data collection to ±30% deformation and fine-tune again.
- KL-regularized PPO fine-tuning on top of the imitation policy, using plan residual as reward.
- Move physics to a GPU simulator with measured actuator models.
- Non-privileged teacher (SLAM-only) to measure the information gap.
- ROS 2 node, CAN output and watchdog for trials on a real machine.
- Dozer and roller: scenario-diverse fine-tuning and the strategy comparison, a shared site where
  the three machines work the same strip in sequence (cut, spread, compact).

## Version history

| Version | Date | Changes |
|---|---|---|
| 0.3.0 | 2026-11-08 | Soil materials (`materials/*.json`) with FEE tool resistance and Proctor compaction; fuel, energy and time counters with per-m³ metrics, completion criteria and training-label costs; use-case `pattern` blocks (lane order, downhill, blade fill, roller pass stages); `TerrainBackend` protocol and `simulation.terrain.backend`; blade-load mound and follow camera; functional test suite, per-use-case reports and strategy tables for every machine; second-generation dozer/roller models (`dz_v2_dag1` 91 % of teacher, `rl_v2_dag2` 34 %) |
| 0.2.0 | 2026-11-08 | Multi-machine architecture: machine kits and `machines/<kind>.json`, dozer (cut_carry, spread_fill, backfill) and roller (static, vibratory) with their own simulators, teachers, plans and sensor rigs; use cases declared in config (objective, completion, gates); runtime machine selector, follow camera and per-kind 3D models in the web UI; terrain relief octaves and DEM source; functional test suite (`tools/test_all.py`), per-use-case reports (`tools/uc_report.py`), recording for any machine (`tools/record.py`); first dozer/roller models (`dz_dag1`, `rl_dag1`) |
| 0.1.0 | 2026-10-21 | Excavator closed-loop simulator: sensors, SLAM residual objective, NumPy transformer policy, DAgger, validation gates, deployment with rollback, hybrid loading planner, web control view, learning-strategy comparison (`sp_ft` 93 % of teacher) |

## License

MIT
