# Aggregate sources for the v28 figures and seed summaries

These CSVs contain archived aggregate values. No predictions, sensor-level
observations, timestamps, model weights, or dataset labels are distributed here.
The eleven files in `reported_results/` remain the frozen paper supplement.

| File | Scope and archived source |
| --- | --- |
| `fig3b_seed73_region_groups.csv` | Ten narrow PeMS04+08 MAEs (seed 73, five methods by two history groups) from `fedst_traffic_final_test/table3.csv`. The display order is Local, FedAvg, SpecRes, DynSpecRes, CycleDynSpecRes (`cycle`), with rich then three-day within each method. |
| `fig5_gate_response_components.csv` | 192 FP32 gate aggregates from `fedst_traffic_final_test/test_gate_diagnostics.csv`, restricted to the displayed DynSpecRes cohorts. Values are keyed by public dataset, anonymous region ordinal (0–3 within each dataset), history group, seed, block, and diffusion order. |
| `fig6_dev_test_paired_differences.csv` | 198 comparisons from `fedst_traffic_final_test/table5_dev_test_direction.csv`. The 22 `metric=mae` rows give the plotted coordinates `dev_improvement` and `test_improvement` (baseline minus method). |
| `test_metrics_by_seed.csv` | 54 frozen method/seed rows for Tables 1, 4, 6, and 7, plus one deterministic persistence reference with an empty seed. `district_1_mae` and `district_2_mae` follow the order in `city_pair`. |

## Figure 5 aggregation

Use the absolute value of `high_minus_low`. For panel (a), average over the
six block/order combinations within each dataset, region, and seed. Average
these region values across seeds within each dataset and region. The error
bars are the sample SD for the three PeMS04+08 seeds. PeMS03+07 uses seed 73
and has no between-seed SD. For panel (b), average the absolute values
within each dataset, history group, block, and diffusion order across the
displayed regions and seeds. A gate response summarizes the archived
high/low observed-flow contrast. These aggregates do not reproduce the
underlying flow grouping from sensor data.

## Figure 6 grouping

Use the 22 MAE rows. Assign the dual-residual ablations first (method
key beginning `v2_dualres`), then the `0307` city-pair comparisons.
Among the remaining rows, use the main narrow cohort style when both
keys refer to three-seed FedAvg, SpecRes, or DynSpecRes runs and use the
additional baseline style for the other rows. There are 22/22 MAE
comparisons and 197/198 comparisons across all archived metrics with
agreeing directions. These counts summarize comparisons, not
independent observations.
