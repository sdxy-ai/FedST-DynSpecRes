# FedST-DynSpecRes

Experiment and analysis code for the EAAI v6 revised manuscript. FedST-DynSpecRes predicts traffic flow on regional road graphs with a shared Chebyshev STGCN and a private rank-2 spatial residual. A sensor-average state at each hidden time step modulates its three Chebyshev terms. The static SpecRes variant uses the same residual with unit gates. Neither variant sends private parameters.

## Reproduce the published results without training

Use Python 3.9 or later on Linux or WSL. The published run used Python 3.9.25, PyTorch 2.8.0 with CUDA 12.8, NumPy 2.0.0, SciPy 1.13.1, Matplotlib 3.9.2 and an RTX 3060 Ti. The statistics and figure scripts use only CPU resources. Copy the author-supplied frozen artifact tree into frozen/ to run this section; it is separate from the Git source checkout. The retraining workflow below starts from the upstream PeMS files and does not require that tree.

~~~bash
git clone https://github.com/sdxy-ai/FedST-DynSpecRes.git
cd FedST-DynSpecRes
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.0.0 scipy==1.13.1 matplotlib==3.9.2
python -B tools/replay_statistics.py --family all
python -B tools/plot_replication.py
~~~

The first script reruns the original city-stratified Diebold?Mariano and Newey?West HAC calculation, the 2,000-replicate circular 288-step block bootstrap, and family-wise Holm correction. It uses the released per-client, per-window error series, checks their SHA256, and compares the recomputed estimates, confidence intervals and p-values against the archived CSV. Its default output is outputs/statistics. The figure script recreates the updated three-seed data panels in Figures 1 and 6, with sample standard deviations, under outputs/figures. The six original vector PDFs are in the Overleaf v6 revised archive. The optional artifact tree is indexed by manuscript item below.

## Train and evaluate from the raw data

Install the CUDA build of PyTorch for your driver, then the remaining dependencies. GNU timeouts and POSIX file locks in the launchers require Linux or WSL.

~~~bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -B reference/smoke_test.py
python -B tools/prepare_data.py --download
~~~

For offline setup, use **python -B tools/prepare_data.py --source-root /path/to/extracted_data** instead. Place the nine files in that source directory at the relative paths in [data_sources.json](data_sources.json). The setup script checks byte counts and SHA256. PeMS04 and PeMS08 come from [ASTGCN](https://github.com/wanhuaiyu/ASTGCN/tree/master/data). PeMS03 and PeMS07 come from the pinned [ASTGNN revision](https://github.com/guoshnBJTU/ASTGNN/tree/9c2e19b98c4cedf1f35214d8789685b6381b3aad/data). The raw data are obtained from the sources above. The scripts derive the METIS memberships, local weighted adjacencies and TRAIN normalization statistics from those files. An optional local frozen bundle can provide the archived partitions instead.

Each city contributes four disjoint local graphs. Edges that cross region boundaries are excluded from the model. The two data-rich clients per city use all available training history. The two cold-start clients use only the last 864 training steps. Chronological TRAIN/DEV/TEST splits are 60%/20%/20%. A window comprises 12 inputs and 12 future steps, all drawn from one split. Flow is channel 0, sampled every 5 minutes. Mean and standard deviation come from each client's available TRAIN segment.

Train on a clean clone from the repository root. Run these commands in sequence. Each command writes its own outputs beside its launch script in research/PhD_Study3. Check that the training cohorts have completed 50 rounds before continuing. The multi-seed parent cohorts share the same seed-73 partition. Optimization seeds are 73, 74 and 75.

~~~bash
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0
S=research/PhD_Study3
python -B "$S/fedst_traffic_v1/run.py"
python -B "$S/fedst_traffic_v2/run.py"
python -B "$S/fedst_traffic_v3/run.py"
python -B "$S/fedst_traffic_v4_full/run.py"
FEDST_TIME_LIMIT=3650 python -B "$S/fedst_traffic_v5_pems0307/run.py"
python -B "$S/fedst_traffic_v6_cycle_gate/run.py"
python -B "$S/fedst_traffic_final_test/run.py"
python -B "$S/fedst_traffic_v7_q2_baselines_sig/run.py"
FEDST_TIME_LIMIT=3100 python -B "$S/fedst_traffic_v8_wide_backbone/run.py"
python -B "$S/fedst_traffic_v9_eaai_overnight/run.py" --supervise
python -B "$S/pems0307_3seed_completion/run.py" --preflight
python -B "$S/pems0307_3seed_completion/run.py"
~~~

Training uses L1 loss, 50 communication rounds, two local epochs, logical batch 1,024 and persistent Adam (learning rate 0.003, weight decay 0.0001). The wide backbone uses microbatch 512 on PeMS04+08 and 128 on PeMS03+07. The individual historical protocols describe any baseline-specific updates. For continuation, pass --resume to the v4_full, v5, Cycle, v9 supervisor or PeMS03+07 launch entry point that owns the existing checkpoint. Keep the same source tree and runtime environment. Use FEDST_TIME_LIMIT to increase a supported stage's wall-clock budget on slower hardware. Fresh training can yield different floating-point trajectories.

Each run selects the first round with minimum 8-client mean DEV MAE under that cohort's selection protocol. Historical checkpoints retain historical DEV precision and round choices. Newer cohorts use FP32 DEV selection. TEST replay is pure FP32 after selection is frozen. Overall MAE, RMSE and H3/H6/H12 are eight-client macro-averages in raw flow units. Rich and scarce MAE each average four client scores. H3/H6/H12 are pointwise forecast horizons. The PeMS03+07 results use retraining within the new city pair.

## Manuscript-to-artifact map

The paths below identify the tables and statistics produced by the linked experiment source directories. In the archived artifact tree, they are relative to frozen/research/PhD_Study3/. Recomputed runs write to the corresponding experiment folder in the source checkout.

| EAAI v6 item | Experiment | Frozen result |
|---|---|---|
| Table 1, Fig. 1(a) | Narrow PeMS04+08, three seeds, v1?v4_full and frozen TEST | `fedst_traffic_final_test/table1_core_3seed.csv`, `fedst_traffic_final_test/test_metrics.csv` |
| Table 2, Figs. 2?3 | Narrow seed-73 baselines and uplink, with the frozen cross-city comparison for Fig. 2(b) | `fedst_traffic_v7_q2_baselines_sig/expanded_test_table.csv`, `fedst_traffic_final_test/table3.csv` |
| Table 3 | City-stratified tests with paired day-block confidence intervals | `fedst_traffic_v7_q2_baselines_sig/statistics.csv`, `fedst_traffic_v9_eaai_overnight/wide_6arm_3seed_stats.csv`, `pems0307_3seed_completion/stats_pems0307_3seed.csv` |
| Table 4, Fig. 1(b) | Narrow PeMS03+07, three seeds, including Cycle | `pems0307_3seed_completion/stage1_narrow_pems0307_3seed.csv` |
| Table 5 | Temporal FiLM versus its matched v2 SpecRes reference, seeds 74/75 | `fedst_traffic_final_test/table4_dual_ablation.csv` |
| Figs. 4?5 | TEST response at TRAIN flow quartiles and paired DEV/TEST directions | `fedst_traffic_final_test/test_gate_diagnostics.csv`, `fedst_traffic_final_test/table5_dev_test_direction.csv` |
| Table 6, Fig. 6(a) | Wide-STGCN-LN, PeMS04+08, six arms, three seeds | `fedst_traffic_v9_eaai_overnight/wide_6arm_3seed_table.csv`, `fedst_traffic_v9_eaai_overnight/wide_6arm_3seed_raw.csv` |
| Table 7, Fig. 6(b) | Wide-STGCN-LN, PeMS03+07, four arms, three seeds | `pems0307_3seed_completion/stage2_wide_pems0307_3seed.csv` |
| Tables A.1?A.2 | Baseline implementation details and DEV grid search | Manuscript Table A.1, `fedst_traffic_v9_eaai_overnight/p2_tuning_summary.csv`, `fedst_traffic_v9_eaai_overnight/p2_test_table.csv` |

The SpecRes rows in Table 5 use the v2 DualRes cohort. The core three-seed rows in Table 1 use the v3 and v4_full DynSpecRes cohorts. Format numbers directly from the full-precision CSVs to avoid double rounding.

The [reference](reference) directory contains the compact model implementation and synthetic smoke test. The historical runners retain the full baseline, evaluation and aggregation code. The bundled OpenFGL helpers retain their upstream [license](LICENSE). Use the dataset terms at the source repositories for the raw PeMS files.
