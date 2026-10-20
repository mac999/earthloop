# Performance by learning strategy, relative to the teacher

Unseen terrains: 8 standard + 8 diversified (±15% ground deformation) + 5 diversified with strong deformation (±30%), 240 s each. Same deployment setup for all (input clipping, loading hybrid, stall recovery).

| Rank | Model | Learning strategy | Standard plan ±15% (201–208): residual reduction / min / ≥20% / conformance / vs teacher | Diversified ±15% (301–308): residual reduction / min / ≥20% / conformance / vs teacher | Diversified + strong deformation ±30% (401–405): residual reduction / min / ≥20% / conformance / vs teacher | Mean vs teacher |
|---|---|---|---|---|---|---|
| ref | teacher | Rule-based reactive operator (uses true terrain and bucket load); reference | 28.9% / 26.7% / 8/8 / 28.1% / 100% | 25.3% / 11.5% / 4/8 / 31.7% / 100% | 36.3% / 24.8% / 5/5 / 53.9% / 100% | 100% |
| 1 | sp_ft | Fine-tuned from sp_dag1 weights on diversified data (default) | 33.5% / 26.0% / 8/8 / 20.0% / 116% | 27.0% / 12.4% / 5/8 / 17.8% / 107% | 19.9% / 14.3% / 2/5 / 28.5% / 55% | 93% |
| 2 | sp_ft_aug | Above + mirror and noise augmentation | 25.4% / 14.3% / 5/8 / 11.8% / 88% | 23.0% / 4.5% / 4/8 / 17.1% / 91% | 19.7% / 8.0% / 2/5 / 29.5% / 54% | 78% |
| 3 | exp_b2 | exp_b0 + random surface token masking | 22.3% / 9.5% / 3/8 / 13.9% / 77% | 24.3% / 8.6% / 5/8 / 22.8% / 96% | 20.9% / 5.2% / 3/5 / 31.6% / 58% | 77% |
| 4 | sp_dag1 | 1 DAgger round + ±5σ inference input clipping (after the fix) | 31.6% / 22.0% / 8/8 / 17.2% / 109% | 15.3% / 7.2% / 2/8 / 11.2% / 61% | 17.8% / 5.8% / 3/5 / 28.5% / 49% | 73% |
| 5 | sp_dag1 (no clip) | 1 DAgger round, before the root-cause fix; no input clipping | 22.2% / 1.7% / 6/8 / 10.4% / 77% | 16.0% / 0.9% / 4/8 / 15.2% / 63% | 18.0% / 6.2% / 2/5 / 31.1% / 49% | 63% |
| 6 | sp_v3 | BC + oversampled loading phase | 19.1% / 7.8% / 4/8 / 10.7% / 66% | 15.4% / 2.8% / 2/8 / 14.8% / 61% | 21.9% / 2.3% / 1/5 / 36.0% / 60% | 62% |
| 7 | exp_b0 | Surface std floor 0.05 + clipping in training and inference | 23.8% / 9.4% / 7/8 / 20.6% / 82% | 17.7% / 4.4% / 3/8 / 19.7% / 70% | 10.3% / 2.2% / 1/5 / 24.1% / 28% | 60% |
| 8 | sp_div_aug | Above + left/right mirror and input noise augmentation, from scratch | 12.4% / 1.9% / 2/8 / 10.7% / 43% | 9.2% / 4.0% / 1/8 / 11.1% / 36% | 25.9% / 4.5% / 3/5 / 38.9% / 71% | 50% |
| 9 | sp_t2 | Trained from scratch on terrain-varied data + DAgger | 10.0% / 2.3% / 0/8 / 4.6% / 35% | 10.4% / 2.6% / 1/8 / 10.5% / 41% | 16.3% / 3.5% / 1/5 / 26.0% / 45% | 40% |
| 10 | sp_div | Randomized lift, depth, soil and mid-job start + DART, from scratch | 7.9% / 3.3% / 0/8 / 4.4% / 27% | 11.1% / 3.6% / 1/8 / 9.9% / 44% | 13.9% / 7.3% / 1/5 / 25.0% / 38% | 36% |
| 11 | sp_v2 | Behavior cloning of teacher demos only (no DAgger) | 8.3% / 1.8% / 0/8 / 5.7% / 29% | 10.0% / 3.4% / 1/8 / 10.3% / 39% | 6.7% / 0.0% / 1/5 / 15.7% / 18% | 29% |
| 12 | exp_b1 | exp_b0 + 25-step action chunking | 6.7% / 0.0% / 0/8 / 6.0% / 23% | 2.5% / 0.0% / 0/8 / 5.2% / 10% | 1.8% / 0.4% / 0/5 / 12.2% / 5% | 13% |
