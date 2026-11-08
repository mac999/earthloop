# Roller use cases

Machine: 12 t single smooth-drum vibratory roller, drum 2.1 m × r 0.75 m, 30 Hz.
Config: `machines/roller.json`. Plan type: `CompactionPlan` — the same strip as the dozer,
but the "surface" is relative compaction (1.0 = specification) and the objective map is the
drum's compaction meter value (CMV), georeferenced with RTK (intelligent compaction).

| Parameter | Default | Meaning |
|---|---|---|
| `plan.length_m`, `plan.width_m` | 16, 8 | strip size |
| `plan.lane_width_m` | 1.9 | drum width 2.1 m → about 10 % overlap, 5 lanes on 8 m |
| `plan.target_compaction` | 0.98 | relative density to reach |
| `plan.passes` | 6 | nominal pass count the plan assumes (information only) |
| `simulation.soil.initial_compaction` | 0.70 ± 0.06 | loose lift before rolling |
| `simulation.compaction.*` | | gain per pass static 0.12 / vibratory 0.30, speed reference 1 m/s, caps 1.0 (static) / 1.12 (vibratory), settlement 0.08 m per unit |

## Work pattern

| Practice | Implemented as | Config |
|---|---|---|
| Lane overlap 10–20 % | 1.9 m lanes under a 2.1 m drum | `plan.lane_width_m` |
| Roll each lane forward and back; both directions compact | `FORWARD` to the far end, `BACKWARD` to the start | built in |
| Turn outside the fill, never on it | `SHIFT` backs out beyond the start line before entering the next lane | built in |
| Constant speed 2–6 km/h, slower passes compact more | 1.1 m/s; gain scales with `speed_ref / v` | `operator.pass_speed`, `compaction.speed_ref_m_s` |
| No vibration while stationary; amplitude control off where the target is reached (IC practice) | compaction only applies while moving; the teacher switches vibration off when the drum is over a cell within 0.02 of target | built in |
| Static rolling cannot over-compact; vibration past the target does | separate caps: static 1.0, vibratory 1.12; over-compacted cells count against `overcut_cells_max` | `compaction.cap_static`, `cap` |
| Lane finished when all its cells are within tolerance | `next_target` moves to the next lane | built in |

Phases: `align → forward → backward → shift`.

### Pattern (config, per use case)

```json
"pattern": {"lane_order": "sequential", "lane_done_share": 0.9, "max_passes_per_lane": 7,
            "vibration_off_below_deficit": 0.02,
            "stages": [{"mode": "static", "passes": 1}, {"mode": "vibratory", "amplitude": 1.0, "passes": 3},
                       {"mode": "vibratory", "amplitude": 0.5, "passes": 2}, {"mode": "static", "passes": 99}]}
```

- `stages`: the pass sequence per lane (static breakdown pass, high-amplitude passes,
  low-amplitude pass, static finish); each entry counts forward and backward passes.
- `lane_done_share`: a lane counts as finished once this share of its cells is within
  tolerance (the stragglers are strip-edge cells the drum only grazes).
- `max_passes_per_lane`: after this many passes the roller moves to the next lane that still
  needs work and comes back later.
- `vibration_off_below_deficit`: amplitude control cutoff under the drum.

Compaction gain and the reachable density follow the material's Proctor data
(`materials/<name>.json`): the farther the moisture content from the optimum, the smaller
the gain per pass and the lower the cap. CMV depends on the material stiffness and the
amplitude. Fuel and working time are integrated per step (`machine.engine`).

### Not covered

- Frequency selection; lift thickness; edge and structure proximity rules.
- CMV speed dependence and the harmonic-ratio computation itself (it is read as a noisy
  stiffness-scaled value: σ 2 with vibration, 6 without).

## compact_static — static compaction with the drum weight

- The vibration circuit is locked out by machine control (`sim.vib_enabled = False`), so a
  policy command on the vibration axis has no effect.
- Compaction saturates at 1.0: the use case cannot over-compact, but needs more passes.

```json
"objective": {"direction": "compact", "metric": "rmse_m", "tolerance": 0.03, "horizon_s": 4.0},
"done":      {"conformance_min": 0.9, "overcut_cells_max": 10},
"gates":     {"surface_rmse_reduction_min": 0.02}
```

## compact_vibratory — vibratory compaction

- Vibration amplitude is the third action axis (negative = off); the eccentric mass follows
  the command with a 0.6 s lag.
- Passing over cells already at target with vibration on pushes them past 1.0 toward the
  cap 1.12; cells more than 0.03 above target count as over-compacted.

```json
"objective": {"direction": "compact", "metric": "rmse_m", "tolerance": 0.03, "horizon_s": 4.0},
"done":      {"conformance_min": 0.9, "overcut_cells_max": 10},
"gates":     {"surface_rmse_reduction_min": 0.03}
```

## What the policy controls and what the planner does

- Policy: steering and travel speed during a pass.
- Planner (`RollerHybrid`), geometry and pass pattern:
  - the lane change — off the lane, wrong heading, or backed out past the turning area →
    back out and enter the next lane; hands over once aligned at the start and no longer
    reversing (`deploy.hybrid_return`);
  - the vibration amplitude from the current stage of the pass pattern (`deploy.hybrid_amplitude`);
    the stage amplitude is also an observation (`stage_amp`), so the policy sees which pass it is on.
- Stall recovery after 25 s without compaction progress.
- Safety: body geofence = strip plus 3 m plus the turning area behind the start; overload
  = wheel slip above 60 %.

## Observations (17) and actions (3)

Speed, yaw rate, pitch, slip, vibration amplitude and frequency, CMV and the compaction
estimated from it, lateral offset and heading error to the lane, position along the strip,
IC-map deficit and pass count under the drum, three hydraulic pressures, residual RMSE,
plus 7 lane tokens × 12 cells of the compaction residual map.
Actions: `joy_left_x` steer, `joy_left_y` travel, `joy_right_x` vibration amplitude.

## Reference behaviour (teacher, 300 s, seed 0)

| Use case | Residual (compaction units) | Conformance | Over-compacted |
|---|---|---|---|
| compact_vibratory | 0.283 → 0.214 (−24.3 %) | 42 % | 0 |
| compact_static | 0.283 → 0.245 (−13.3 %) | 12 % | 0 |

Known issue: on terrain 201 the teacher stops improving after about 60 s (lane change);
see `progress.md`.
