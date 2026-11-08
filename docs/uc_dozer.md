# Dozer use cases

Machine: 20 t crawler dozer, lift/tilt blade 3.4 × 1.1 m, 3.2 m³ capacity, drawbar 230 kN.
Config: `machines/dozer.json`. Plan type: `StripPlan` — a rectangular strip with lanes
across its width; `u` runs along the push direction, `v` across.

Strip geometry shared by all three use cases:

| Parameter | Default | Meaning |
|---|---|---|
| `plan.length_m`, `plan.width_m` | 16, 8 | strip size |
| `plan.lane_width_m` | 3.0 | blade width minus overlap → 3 lanes on an 8 m strip |
| `plan.lift_thickness_m` | 0.10 | layer cut or placed per pass |
| `plan.spoil_length_m` | 5.0 | dump zone beyond the far end (cut_carry) |
| `plan.source_length_m` | 8.0 | stockpile / windrow zone behind the start (fill tasks) |
| `plan.source_surplus` | 1.6 | stockpile volume relative to the fill need |

## Work pattern common to the three use cases

| Practice | Implemented as | Config |
|---|---|---|
| Slot / back-track dozing: push along a lane, reverse along the same lane | lanes worked one at a time; `REVERSE` brings the blade edge back to the lane start | `plan.lane_width_m` |
| Push distance 15–50 m is most efficient, keep under 100 m | strip 12–20 m | `plan.length_m`, `scenario.length_range_m` |
| Load the blade with a thin cut at the start of the pass, then carry with the edge at ground level | `PUSH` cuts one layer (edge target = uncut ground ahead − lift, never below the plan); `CARRY` once the load reaches 70 % of capacity | `simulation.operator.load_full_m3` (2.4 m³ ± 20 %) |
| Push at 2–4 km/h, reverse at 6–8 km/h | 1.1 m/s push, 2.6 m/s reverse | `machine.track.*`, `operator.push_speed`, `carry_speed` |
| Raise the blade when reversing | +0.45 m above ground | built in |
| Design-surface protection: never cut below the plan floor, never place above the plan ceiling | floor and ceiling functions enforced in the simulator for every cell the blade touches | built in |
| Lane order readable from the residual map | lanes in order, inside a lane from the start forward (sweep order) | built in |

Phases, re-inferred from observations every step (travel direction is part of the
observation, so a reverse leg continues to the start without a latch):
`reverse → approach → push → carry → dump` (cut), `reverse → load → carry → spread` (fill).

### Pattern (config, per use case)

```json
"pattern": {"lane_order": "sequential", "prefer_downhill": true, "load_full_ratio": 0.75, "carry_clearance_m": 0.02}
```

- `lane_order`: `sequential` (one side to the other), `centre_out` (middle lane first, used
  for backfill so the trench walls are supported), `alternate` (every other lane first).
- `prefer_downhill`: the strip heading is flipped at scene build if the far end is higher,
  so pushing goes downhill (cut_carry).
- `load_full_ratio`: blade fill that ends the cut and starts the carry.
- `carry_clearance_m`: edge height above the ground while carrying.

Resistance follows the FEE with the material's strength (`simulation.soil.material`), plus
the drag of the load; fuel and working time are integrated per step (`machine.engine`).

### Not covered

- Blade angling (6-way blade is lift/tilt only here).
- Side-by-side dozing for wide areas, slot dozing with spoil walls.
- Stockpiles are worked from the toe with a 0.3 m bite cap; the tracks climb what is left.

## cut_carry — cut the strip to grade and push the material off the far end

- Target surface: original ground − `plan.depth_m` (0.3 m), three 0.1 m layers.
- Material is carried past the strip end and dumped in the spoil zone (blade raised while
  moving, the load flows out under the edge). The spoil zone has no ceiling.
- Objective `direction: cut`: residual = ground − plan, positive is work left.

```json
"objective": {"direction": "cut", "metric": "rmse_m", "tolerance": 0.05, "horizon_s": 3.0},
"done":      {"conformance_min": 0.9, "overcut_cells_max": 10, "spilled_max_m3": 1.0}
```

## spread_fill — spread a stockpile over the strip up to the fill grade

- Target surface: original ground + `plan.fill_m` (0.3 m), placed in 0.1 m layers.
- A flat-topped stockpile (1:1 side slopes) is built behind the strip start with 1.6× the
  needed volume. `LOAD` cuts it down to original grade from the toe; `SPREAD` holds the edge
  at the layer target so the load flows out up to that level and no higher.
- Lanes whose stockpile share is used up (< 0.5 m³) are worked last.
- Objective `direction: fill`: residual negative where material is still needed; cells above
  the plan count as overfill (`overcut_cells`).

```json
"objective": {"direction": "fill", "metric": "rmse_m", "tolerance": 0.05, "horizon_s": 3.0},
"done":      {"conformance_min": 0.9, "overcut_cells_max": 10, "spilled_max_m3": 2.0}
```

## backfill — fill a trench back to the original ground from the windrow behind it

- Scene: a trench `plan.trench_width_m` (4 m) along `u` × strip width, `plan.trench_depth_m`
  (0.8 m) deep, cut into the original ground; a windrow behind it holds 1.6× its volume.
- The work region is the trench footprint only; target = original ground, so the plan
  counts 8 layers of 0.1 m.
- Same phases and protection as spread_fill.

```json
"objective": {"direction": "fill", "metric": "rmse_m", "tolerance": 0.05, "horizon_s": 3.0},
"done":      {"conformance_min": 0.9, "overcut_cells_max": 10, "spilled_max_m3": 2.0}
```

## What the policy controls and what the planner does

- Policy: steer, travel, blade tilt and lift while the blade is engaged or loaded inside
  the work region (push, carry, spread, dump).
- Planner (`DozerHybrid`), geometry only:
  - the reverse-and-align leg — blade empty past the far end, off the lane (`deploy.hybrid_edge_margin_m`
    outside the strip edge), or still reversing past the lane start → back to the lane start,
    blade raised; hands over once aligned at the start and no longer reversing (`deploy.hybrid_return`);
  - for the fill tasks, the stockpile loading leg — edge on the original grade through the source
    zone until the blade holds `deploy.hybrid_load_full_ratio` of its capacity (`deploy.hybrid_load`);
    the policy then carries and spreads.
- Stall recovery: no material moved for 25 s → the same return leg.
- Safety: body geofence = strip plus source/spoil zones plus the manoeuvring area behind the
  start (blade offset + 5 m lane-change back-up) plus 3 m; recovery drives toward the centre
  of the allowed area. Track stall = push resistance above 115 % of drawbar.

## Observations (20) and actions (4)

Speed, yaw rate, pitch, slip, blade lift/tilt and their rates, blade edge height relative
to the SLAM ground and to the plan, lateral offset and heading error to the lane, position
along the strip, four hydraulic pressures, push resistance and blade load inferred from
them, residual RMSE, plus 7 lane tokens × 12 cells of the residual map.
Actions: `joy_left_x` steer, `joy_left_y` travel, `joy_right_x` tilt, `joy_right_y` lift.

## Reference behaviour (teacher, 300 s, seed 0)

| Use case | Residual | Conformance | Notes |
|---|---|---|---|
| cut_carry | 0.300 → 0.243 m (−18.5 %) | 22 % | 9 cycles, 34.6 m³ moved to spoil |
| spread_fill | 0.300 → 0.255 m (−14.9 %) | 11 % | 16.8 m³ stockpile |
| backfill | 0.800 → 0.624 m (−22.0 %) | 30 % | 0.8 m trench |

A 40 m³ job needs more than 300 s; episodes are 150 s for data collection.
