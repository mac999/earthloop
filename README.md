# EarthLoop

**Closed-loop learning and validation simulator for autonomous earthwork excavators.**

EarthLoop reproduces the full end-to-end loop of a learning-based excavator in software:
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

---

## Installation

Requirements: Python 3.10 or newer, a WebGL-capable browser (Chrome or Edge). No GPU needed.

### Windows

Batch files are in `scripts\windows\`. Run them in order:

| Step | File | What it does |
|---|---|---|
| 1 | `1_setup.bat` | Creates `.venv` and installs the dependencies |
| 2 | `2_get_data.bat` | Optional. Restores the raw dataset zip, or regenerates data with the simulator |
| 3 | `3_run.bat` | Starts the web UI at http://127.0.0.1:8800 |
| 4 | `4_autorun_headless.bat` | Optional. 120 s headless run of the default model |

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
python -m earthloop.cli info                          # config, data and active model summary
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
```

Any config value can be overridden with `--set key.path=value`, for example
`--set simulation.scenario.randomize=true --set simulation.terrain.variation=0.3`.

All tunables live in `config.json`. Learning strategies are presets under
`train.strategies`; `train.strategy` selects the default.

---

## Project layout

```
earthloop/
  config.json            all tunables, learning-strategy presets
  run.py                 launcher (no args = web UI)
  earthloop/
    sensors.py           IMU, encoder, LiDAR, RTK, hydraulics, CAN signal models
    kinematics.py        arm kinematics, dual-antenna heading
    terrain.py           ground grid, point cloud, excavation
    plan.py              sector cut plan, lifts
    slam.py              LiDAR SLAM ground map, residual field
    scene.py             scene builder, scenario randomization, truck placement
    truck.py             dump truck and bed geometry
    sim/machine.py       hydraulic arm, bucket fill and spill
    sim/operator.py      rule-based reactive teacher
    model.py             NumPy transformer, backprop, Adam
    policy.py            runtime policy with input normalization and clipping
    loading.py           truck-loading planner, stall recovery
    engine.py            real-time engine behind the web UI
    pipeline/            acquire, compress, transfer, dataset, train, dagger,
                         validate, deploy, autorun, strategy
    web/                 Flask app, Three.js viewport, panels
  scripts/windows/       setup, data restore and run batch files
  tools/                 evaluation, comparison chart, screen capture
  runs/models/           shipped models and evaluation results
```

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

Other results:

- Truck loading accuracy: 22% with the learned policy alone, 88% with the hybrid loading planner.
- Inference latency p99: about 1.5 ms headless, 3–5 ms with the web UI running (budget 10 ms).
- Tolerance conformance (cells within ±5 cm of the plan): 56–71% of the teacher's.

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

## Roadmap

- Extend data collection to ±30% deformation and fine-tune again.
- KL-regularized PPO fine-tuning on top of the imitation policy, using plan residual as reward.
- Move physics to a GPU simulator with measured actuator models.
- Non-privileged teacher (SLAM-only) to measure the information gap.
- ROS 2 node, CAN output and watchdog for trials on a real machine.

## License

MIT
