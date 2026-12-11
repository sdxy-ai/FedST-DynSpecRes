# Compact reference and workflow notes

This directory implements the two-block Chebyshev STGCN with static and traffic-conditioned rank-2 residuals and a Wide-STGCN-LN variant. Optimizers, residual factors and gates remain client-local. `public_state` and `weighted_average` show sample-weighted sharing. Input tensors have shape `[batch, 1, sensors, 12]` and use negative symmetrically normalized local adjacency. Outputs have shape `[batch, sensors, 12]`. Use TRAIN-only normalization and complete 24-step windows. Cycle uses static residuals below 2,016 steps of history. Wide FedBN holds each client's LayerNorm affine parameters private.

From the review package root use `python -B reference/smoke_test.py` with PyTorch. The deterministic synthetic CPU test does not use PeMS files. See the [root README](../README.md) for the offline reported-results check and the Figure 2 and Figure 7 plotting commands.

## Historical GPU entry points

This list records the archived stage order and retained directory names. Start with verified input files and an empty experiment-output tree. Inspect the stage protocols and verify prerequisite files and completion markers. These entry points include training and checkpoint inference.

| Stage | Script or entry point |
|---|---|
| Narrow cohorts | `fedst_traffic_v1/run.py`, `fedst_traffic_v2/run.py`, `fedst_traffic_v3/run.py`, then `fedst_traffic_v4_full/run.py` |
| PeMS03 + PeMS07 seed 73 | `fedst_traffic_v5_pems0307/run.py`, `fedst_traffic_v6_cycle_gate/run.py` |
| Frozen seed-73 and core TEST | `fedst_traffic_final_test/run.py`, then `fedst_traffic_v7_q2_baselines_sig/run.py` |
| Wide and expanded baselines | `fedst_traffic_v8_wide_backbone/run.py`, then `fedst_traffic_v9_eaai_overnight/run.py --supervise` |
| PeMS03 + PeMS07 three-seed completion | `pems0307_3seed_completion/run.py --preflight` with its archived prerequisites, then `pems0307_3seed_completion/run.py` |

All paths are within `research/PhD_Study3/`. The compact implementation demonstrates model and sharing behavior. Use the historical stage protocols for exact optimizer persistence, BF16 policy, shuffles, microbatches, cached references and run-specific prerequisites.
