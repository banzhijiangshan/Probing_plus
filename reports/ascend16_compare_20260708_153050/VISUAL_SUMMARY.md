# Ascend 16-NPU Visualization Summary

## Mean Step Metrics

| mode | mean_step_ms | median_step_ms | p95_step_ms | mean_loss | final_loss | samples | overhead_vs_baseline_pct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 4.2809 | 3.6755 | 8.8452 | 1.7402 | 0.0081 | 272 | 0.0000 |
| probing | 8.0781 | 7.9220 | 9.2402 | 1.7402 | 0.0081 | 272 | 88.7025 |
| torch_profiler | 4.0705 | 4.0408 | 4.4312 | 1.7402 | 0.0081 | 272 | -4.9140 |

## Generated Figures

- `figures/step_time_heatmaps.png`
- `figures/loss_and_overhead.png`
- `figures/rank_step_time_distribution.png`
- `figures/probing_effective_data_examples.png`
