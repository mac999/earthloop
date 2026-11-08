# Excavator use cases

Machine: 21 t crawler excavator, 4-DoF arm (swing, boom, arm, bucket), 1.0 m³ bucket,
undercarriage fixed for the duration of a job. Config: `machines/excavator.json`.

Every use case below is one entry of `machine.use_cases[]`; the fields `objective`,
`done` and `gates` are read by the pipeline, so changing a limit is a config edit.

## cut_load — cut a sector to the plan surface and load the truck

### Earthwork practice the teacher follows

| Practice | Implemented as | Config |
|---|---|---|
| Bench excavation: take the cut down one lift at a time, never straight to final grade | `CutPlan.next_target` returns the current lift's target elevation per cell | `plan.lift_thickness_m` (0.15), `plan.depth_below_surface_m` |
| Work the bench systematically from the outer band inward so the cut face stays readable | band sweep: outer band end to end, then one band inward | `plan.band_width_m` (≈ bucket width) |
| Keep the swing angle to the truck under 90°; truck inside reach, clear of the cut | truck placed automatically at 55° from the sector centre, 7.2 m, on flat ground, bed corners outside the residual map | `truck.bearing_deg`, `truck.radius_m`, `truck.clear_from_plan_deg` |
| Fill the bucket to at least 70 % before travelling to the truck | load threshold 0.70 m³ ± 25 % per episode | `simulation.operator.load_min_m3`, `load_min_jitter` |
| Dig cycle 15–20 s for this class | ~18 s | `simulation.operator.cycle_s` |
| Design-surface protection (machine control): never cut below the plan floor | enforced in the simulator, not only in the teacher | built in |
| Dump only when the bucket is over the bed, curl the bucket while carrying | `DUMP` phase requires `truck.can_receive`, bucket curled in `LIFT`/`SWING` | built in |

Phases, re-inferred from observations every step (no internal latch): `approach →
penetrate → drag → lift → swing → dump → return`.

### Not covered

- Repositioning the undercarriage to a new bench, ramps, bench height limits.
- Trimming of slopes, trenching with a narrow bucket, obstacle avoidance.

### Objective and completion

```json
"objective": {"direction": "cut", "metric": "rmse_m", "tolerance": 0.05, "horizon_s": 2.0, "advantage_beta": 1.0},
"done":      {"conformance_min": 0.9, "overcut_cells_max": 12, "loaded_min_ratio": 0.8, "spilled_max_m3": 0.5}
```

- Residual = LiDAR SLAM ground − plan surface; positive residual is work left.
- Done when 90 % of plan cells are within ±5 cm, at most 12 cells are below the plan,
  at least 80 % of the cut volume went into the truck and under 0.5 m³ was spilled.

### Pattern (config)

```json
"pattern": {"band_width_m": 1.1, "stroke_m": 2.5, "load_min_m3": 0.7}
```
Band width of the sweep, stroke length per drag, bucket fill that triggers loading.

### What the policy controls and what the planner does

- Policy: the four joystick axes during digging (approach, penetrate, drag).
- Planner (`LoadingPlanner`): lift, swing to the truck, dump, once the bucket is full —
  the target pose is known from survey, there is no resistance to adapt to.
- `StallRecovery`: if no volume is cut for 20 s the planner takes the bucket back to the
  dig point and takes one scoop.

### Observations (24) and actions (4)

Joint angles and rates, bucket tip geometry relative to the plan and the ground, hydraulic
pressures (payload and dig resistance are inferred from them, not read from the simulator),
truck bearing/range/over-bed, residual RMSE, plus 9 bearing tokens of the residual map.
Actions: `joy_left_x` swing, `joy_left_y` arm, `joy_right_x` bucket, `joy_right_y` boom.

### Reference behaviour

Teacher 240 s on the standard plan: residual 0.45 → ~0.32 m, see README "Experiments".
