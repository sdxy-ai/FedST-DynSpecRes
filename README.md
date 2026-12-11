# FedST-DynSpecRes

Code and reported data for *Traffic-State-Gated Spectral Residuals for Personalized Federated Traffic Forecasting*. The shared Chebyshev STGCN forecasts traffic flow on regional road graphs. FedST-SpecRes adds a client-private rank-2 spatial residual with unit gates. FedST-DynSpecRes uses a sensor-average hidden state at each hidden time step to modulate the residual's three Chebyshev terms. Both methods send only shared parameters.

## Verify the reported results offline

From the directory containing this README, use Python 3.9 or later.

```sh
python -B tools/check_reported.py
```

This standard-library check verifies the 11 files from Supplementary Data S1, 1,260 final Holm-adjusted comparisons, all 19 Table 3 rows, and all 30 Figure 7 means and labels. The published adjusted p-values below 0.001 are rendered as `<0.001` in the printed tables. The S1 raw probabilities and conservative underflow bounds retain their shipped precision. The reported-results check operates on published summaries. Per-window error series are used in the separate statistical workflow below.

## Synthetic smoke test

Use an existing PyTorch environment. This test uses synthetic CPU tensors and checks the model interfaces, shared/private state, and a synthetic optimizer step.

```sh
python -B reference/smoke_test.py
```

## Plot the published data panels on CPU

With Matplotlib and NumPy installed, run:

```sh
python -B tools/plot_replication.py
```

Figure 2(a/b) uses S1 Tables 1 and 4, whose horizon means and sample SDs are supplied to three decimals. Figure 7(a/b) uses the full-precision S1 Figure 7 CSV, with sample SD error bars. Add `--labels` for the two-decimal DynSpecRes labels only. Use `--paper` to show the manuscript's 18 labels in Figure 7: FedAvg and DynSpecRes in panel (a), and all four methods in panel (b). All labels come directly from the full-precision S1 means. The panel order is PeMS04 + PeMS08 and PeMS03 + PeMS07. The data-panel reproductions are written to `outputs/figures/fig2_horizon_scaling.{pdf,png}` and `outputs/figures/fig7_wide_backbone_scaling.{pdf,png}`.

For full-precision Figure 2 inputs, pass `--frozen /path/to/frozen` to the plot command. The path must contain `research/PhD_Study3/` with the Figure 2 archive files below. Figure 7 continues to use S1.

## Replay statistics from archived error series on CPU

The optional `frozen/` directory contains per-client per-origin loss arrays, SHA-256 loss manifests and historical statistics. Obtain that directory separately. For a local copy at the project root:

```sh
python -B tools/replay_statistics.py --family all
```

For another location use `--frozen /path/to/frozen`. Default output is `outputs/statistics/`. Choose a fresh output directory on each replay. Replay checks the loss hashes, then runs the city-stratified Diebold–Mariano/Newey–West HAC tests and synchronized circular bootstrap with 2,000 draws and 288-origin blocks. It verifies archived point estimates, intervals, raw p-values and each **historical** stage's adjusted p-values. Historical replay families are kept under their original names.

The final manuscript uses four separately corrected raw-p families. For Narrow use the 360 PeMS04 + PeMS08 rows in the `narrow` replay output and the 36 PeMS03 + PeMS07 three-seed rows in `narrow-cross-city`. Replace the original 36 single-seed rows before applying Holm once on all 396 raw `p_two_sided` values. Tuning uses 72 rows from `tuning`, Wide_0408 uses 720 from `wide-6arm`, and Wide_0307 uses 72 from `wide-cross-city`. Each uses its own raw `p_two_sided` values. The stage-by-stage `p_holm_global` columns belong to the archived stage comparisons. Match the replayed raw statistics and final adjustments to S1 with:

```sh
python -B tools/check_reported.py --replay-dir outputs/statistics
```

This comparison uses the replayed raw probabilities and preserves S1's archived display precision and underflow bounds.

## Train and evaluate from public data

The historical workflow requires Linux or WSL, GNU timeouts and POSIX file locks. The archived environment used Python 3.9.25, PyTorch 2.8.0/CUDA 12.8, NumPy 2.0.0, SciPy 1.13.1, Matplotlib 3.9.2 and an RTX 3060 Ti. Several launchers explicitly require a GeForce RTX 3060 Ti and some check BF16 support. The following GPU workflows are separate from the offline checks. Check intermediate stage completion and provenance requirements before launching dependent stages.

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -B tools/prepare_data.py --download
```

For offline input staging, use `python -B tools/prepare_data.py --source-root /path/to/extracted_data` with the nine exact paths in [data_sources.json](data_sources.json). The preparer validates byte counts and SHA-256. ASTGCN provides PeMS04 and PeMS08. The pinned ASTGNN revision provides PeMS03 and PeMS07. Upstream terms apply. The preparer can stage archived METIS files from `frozen/`. Otherwise the data code derives partitions and normalization from the raw files.

Each district uses four disjoint seed-73 METIS regions. Two regions use the full TRAIN split and two use its last 864 five-minute entries. Cross-region edges are excluded. Flow is channel 0, with chronological 60/20/20 TRAIN/DEV/TEST splits and complete 12-input/12-target windows. Each client's available TRAIN segment sets its normalization. Optimization seeds are 73, 74 and 75. The wide backbone uses logical batch size 1,024 with microbatch 512 on PeMS04 + PeMS08 and 128 on PeMS03 + PeMS07. Experiments use 50 rounds with two local epochs, L1 loss and persistent Adam (learning rate 0.003, weight decay 0.0001). The launchers preserve the baseline-specific schedules. A cohort selects the first round attaining minimum equal-client DEV MAE on the post-local-update, preaggregation snapshots. The historical DEV precision and selection rules apply to existing checkpoints; TEST inference is FP32. Overall metrics are equal-client averages in raw flow units. H3, H6 and H12 correspond to 15, 30 and 60 minutes.

Historical entry points are listed in [the workflow notes](reference/README.md). They receive generated inputs in their original research directories. The full archived sequence also requires preceding checkpoints, tables, continuation records, provenance and statistics, some of which are supplied only by the original archived run tree. In particular, the Cycle continuation and the PeMS03 + PeMS07 three-seed GPU preflight require their audited parent artifacts. Recreated training may produce different floating-point trajectories. Resume only from outputs generated with the same source tree. Where supported, `FEDST_TIME_LIMIT` sets a stage's wall-clock budget.

## Manuscript cross-reference

Historical paths are relative to `research/PhD_Study3/` in a run tree, or that same subtree under `frozen/` for a separate archive.

| Manuscript item | Data or implementation |
|---|---|
| Figure 1 | Architecture schematic. A and B label highway districts. The model is in `reference/src/`. |
| Table 1, Figure 2(a) | `reported_results/Table_1.csv`; `fedst_traffic_final_test/table1_core_3seed.csv` |
| Table 2 | `reported_results/Table_2.csv`; `fedst_traffic_v7_q2_baselines_sig/expanded_test_table.csv` |
| Figure 3(a/b) | Seed-73 rich and three-day MAE in `fedst_traffic_final_test/table2.csv` and `fedst_traffic_final_test/table3.csv` |
| Figure 4 | Seed-73 private-parameter frontier in `fedst_traffic_v7_q2_baselines_sig/expanded_test_table.csv` |
| Table 3 | `reported_results/Table_3.csv`; `table3_row` in `reported_results/Paired_tests.csv` maps all selected contrasts to the four final families |
| Table 4, Figure 2(b) | `reported_results/Table_4.csv`; `pems0307_3seed_completion/stage1_narrow_pems0307_3seed.csv` |
| Table 5 | `reported_results/Table_5.csv`; matched v2 SpecRes and DualRes cohorts in `fedst_traffic_final_test/table4_dual_ablation.csv` |
| Figure 5 | Gate response by TRAIN flow quartile in `fedst_traffic_final_test/test_gate_diagnostics.csv` |
| Figure 6 | Paired DEV/TEST agreement in `fedst_traffic_final_test/table5_dev_test_direction.csv` |
| Table 6, Figure 7(a) | `reported_results/Table_6.csv`; `fedst_traffic_v9_eaai_overnight/wide_6arm_3seed_table.csv` and `wide_6arm_3seed_raw.csv` |
| Table 7, Figure 7(b) | `reported_results/Table_7.csv`; `pems0307_3seed_completion/stage2_wide_pems0307_3seed.csv` |
| Table A.1 | Manuscript baseline implementation settings. |
| Table A.2 | `reported_results/Table_A2.csv`; `fedst_traffic_v9_eaai_overnight/p2_tuning_summary.csv` and `p2_test_table.csv` |

For three-day PeMS03 + PeMS07 clients, dynamic minus static MAE is +0.493 on the narrow backbone and −0.651 on the wide backbone. Table 3 uses baseline minus method, so the signs are reversed. Round directly from full precision when computing display labels. The original research tree's `paper3_assets/build_v2.py` is a historical asset builder with earlier numbering and cohorts. The public v28 mapping and plotting entry point are this README and `tools/plot_replication.py`. The bundled third-party utilities retain their upstream [license](LICENSE).

[Aggregate plotting sources](plot_sources/README.md) include Figures 3(b), 5, and 6 and archived seed-level summaries for Tables 1, 4, 6, and 7.
