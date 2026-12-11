Reported test results for spectral residual personalization in federated traffic forecasting

The eight Table_*.csv files transcribe rounded manuscript results. They support checks against the printed tables. They are not original run logs, model checkpoints, split files or per-window errors. Recomputing the original test statistics requires the per-window errors. Differences calculated from rounded numbers can differ from reported contrasts based on full precision.

Table 1   PeMS04 + PeMS08, narrow, seeds 73-75
Table 2   PeMS04 + PeMS08, narrow, seed 73, ten external baselines and two proposed methods
Table 3   Selected paired comparisons. Positive delta_MAE means the first method has lower error than the second. The 95% intervals use daily blocks of forecast origins, conditional on the fitted models. Holm_p gives the adjusted p-value as summarized in the caption.
Table 4   PeMS03 + PeMS07, narrow, seeds 73-75. The two CycleDynSpecRes private counts refer to clients without and with gates.
Table 5   PeMS04 + PeMS08, temporal ablation with independent checkpoints, seeds 74 and 75
Table 6   PeMS04 + PeMS08, wide with layer normalization, seeds 73-75
Table 7   PeMS03 + PeMS07, wide with layer normalization, seeds 73-75
Table A2  PeMS04 + PeMS08, narrow, seed 73, validation grid and selected test results. Blank cells indicate no grid or no test reported. The comparator is DynSpecRes. The Holm_p field follows the caption.

Table A.1 describes implementation choices and is in the manuscript. All errors are in raw flow units. H3, H6 and H12 are pointwise absolute errors averaged at 15, 30 and 60 minutes. Overall values average client scores equally. Rich, scarce and district columns give subgroup MAE. Suffixes mean and sd refer to the arithmetic mean and sample standard deviation over training seeds. Private parameters are per client. Uplink is the sum over eight clients per round in decimal kilobytes. Time is mean training and validation time in seconds.

See the manuscript for the experimental protocol, provenance and interpretation.


Table_3.csv and Table_A2.csv report adjusted p-values below 0.001 as <0.001. The underlying values in Paired_tests.csv retain the original precision for verification.

Paired_tests.csv covers all 1,260 comparisons used for the four final Holm adjustments. The table3_row field links the 19 reported comparisons to the data rows of Table_3.csv, counted from 1 after the header. Each row uses the baseline error minus the method error. The column seeds indicates a single training seed or the mean paired difference for seeds 73, 74 and 75. Mean12 averages all 12 horizons. Intervals are pointwise daily-block bootstrap intervals. Only the p-values are adjusted.

Narrow (396) comprises 360 PeMS04+PeMS08 comparisons and 36 PeMS03+PeMS07 comparisons. The latter are three-seed comparisons and replace the earlier single-seed results. Narrow includes 24 seed-73 comparisons with a FedBN run on a backbone without normalization parameters. This run is omitted from the main baseline table. Tuning (72) covers the selected FedProx and Ditto settings. Wide_0408 (720) and Wide_0307 (72) cover the two wide-backbone experiments.

Within each family, sort p_raw in ascending order. For rank j starting at 1 in a family of m tests, multiply by (m - j + 1), take the cumulative maximum, and cap the result at 1. The result is p_holm. For rows with numerical underflow, both p columns use the conservative bound <1e-300, verified from the stored two-sided normal test statistics and the family size. Such entries precede the nonzero raw values in these files. Keep p-value columns as text or use arbitrary-precision arithmetic when importing. This summary does not include the original per-window loss data.

Figure_7.csv lists all 30 bar means and sample standard deviations from the underlying results. The last column rounds each mean directly to two decimal places. Only selected bars have numerical labels in the figure.
