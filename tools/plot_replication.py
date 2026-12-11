"""Render the paper's Fig. 2(a/b) and Fig. 7(a/b) from offline summaries."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CITIES = ("PeMS04 + PeMS08", "PeMS03 + PeMS07")
LABELS = {
    "fedavg": "FedAvg", "fedbn": "FedBN (LN)", "city": "City-Cluster",
    "fedala": "FedALA", "specres": "SpecRes", "dynspec": "DynSpecRes",
}
COLORS = dict(zip(LABELS, ("#333333", "#CC79A7", "#009E73", "#E69F00", "#0072B2", "#D55E00")))
NARROW_METHODS = {"fedavg": "FedAvg", "specres": "FedST-SpecRes", "dynspec": "FedST-DynSpecRes"}
HORIZONS = (15, 30, 60)
GROUPS = ("Overall", "Rich", "Scarce")
PAPER_PANEL_A_LABELS = {"fedavg", "dynspec"}


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_methods(path, key, summaries_only=False):
    return {row[key]: row for row in read_rows(path)
            if not summaries_only or row["row_type"] == "three_seed_summary"}


def values(row, columns, spread):
    return ([float(row[k + "_mean"]) for k in columns], [float(row[k + spread]) for k in columns])


def load_reported(folder):
    horizons = []
    for filename in ("Table_1.csv", "Table_4.csv"):
        rows = read_methods(folder / filename, "method")
        horizons.append({key: values(rows[name], ("H3", "H6", "H12"), "_sd")
                         for key, name in NARROW_METHODS.items()})

    wide = []
    indexed = {}
    for row in read_rows(folder / "Figure_7.csv"):
        key = (row["panel"], row["method"], row["group"])
        if key in indexed:
            raise ValueError(f"Duplicate Figure 7 key {key}")
        indexed[key] = row
    for panel in ("a", "b"):
        panel_data = {}
        for method, name in LABELS.items():
            if (panel, name, GROUPS[0]) in indexed:
                bars = [indexed[panel, name, group] for group in GROUPS]
                panel_data[method] = ([float(row["mean_MAE"]) for row in bars],
                                      [float(row["sample_SD"]) for row in bars])
        wide.append(panel_data)
    if len(indexed) != 30 or tuple(len(panel) for panel in wide) != (6, 4):
        raise ValueError("Expected 30 Figure 7 bars across the two city pairs")
    return horizons, wide


def load_frozen(frozen):
    base = frozen / "research/PhD_Study3"
    replication = base / "pems0307_3seed_completion"
    narrow = (
        read_methods(base / "fedst_traffic_final_test/table1_core_3seed.csv", "arm"),
        read_methods(replication / "stage1_narrow_pems0307_3seed.csv", "method", True),
    )
    wide = (
        read_methods(base / "fedst_traffic_v9_eaai_overnight/wide_6arm_3seed_table.csv", "method"),
        read_methods(replication / "stage2_wide_pems0307_3seed.csv", "method", True),
    )
    suffixes = ("_sample_std", "_sd")
    return (
        [{method: values(rows[method], ("h3", "h6", "h12"), suffix)
          for method in NARROW_METHODS} for rows, suffix in zip(narrow, suffixes)],
        [{method: values(rows[method], ("mae", "rich_mae", "scarce_mae"), suffix)
          for method in LABELS if method in rows} for rows, suffix in zip(wide, suffixes)],
    )


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(folder / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_horizons(horizons, output):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), layout="constrained")
    for panel, city, ax, data in zip("ab", CITIES, axes, horizons):
        for method, marker in zip(NARROW_METHODS, ("s", "o", "^")):
            y, sd = map(np.asarray, data[method])
            ax.plot(HORIZONS, y, marker=marker, color=COLORS[method], label=LABELS[method])
            ax.fill_between(HORIZONS, y - sd, y + sd, alpha=.20, color=COLORS[method])
        ax.set(title=f"({panel}) {city} (3-seed mean and SD)", ylabel="TEST MAE",
               xlabel="Forecast horizon (min)", xticks=HORIZONS)
        ax.grid(axis="y", alpha=.3)
        ax.legend(frameon=False)
    save(fig, output, "fig2_horizon_scaling")


def plot_wide(wide, output, label_mode):
    paper = label_mode == "paper"
    size = (10, 3.4) if paper else (8, 3)
    fig, axes = plt.subplots(1, 2, figsize=size, layout="constrained", sharey=True)
    for panel, city, ax, data in zip("ab", CITIES, axes, wide):
        x = np.arange(3)
        width = .83 / len(data)
        for i, (method, (y, sd)) in enumerate(data.items()):
            bars = ax.bar(x + width * (i - (len(data) - 1) / 2), y, width, yerr=sd, capsize=2,
                          label=LABELS[method], color=COLORS[method])
            label_selected = (
                (paper and (panel == "b" or method in PAPER_PANEL_A_LABELS))
                or (label_mode == "dynspec" and method == "dynspec")
            )
            if label_selected:
                ax.bar_label(bars, labels=[f"{value:.2f}" for value in y], padding=2, fontsize=7)
        ax.set(title=f"({panel}) {city} Wide-STGCN-LN", ylabel="TEST MAE", ylim=(0, 34))
        ax.set_xticks(x, ("Overall", "Rich", "3-day scarce"))
        ax.grid(axis="y", alpha=.3)
        ax.legend(loc="upper center", fontsize=7, frameon=False, ncol=3)
    save(fig, output, "fig7_wide_backbone_scaling")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/figures")
    parser.add_argument("--frozen", type=Path,
                        help="Root of the optional frozen artifact containing research/PhD_Study3")
    labels = parser.add_mutually_exclusive_group()
    labels.add_argument("--labels", dest="label_mode", action="store_const", const="dynspec",
                        help="Write two-decimal DynSpecRes labels in Fig. 7")
    labels.add_argument("--paper", dest="label_mode", action="store_const", const="paper",
                        help="Use the 18 label positions shown in the manuscript's Fig. 7")
    args = parser.parse_args()
    try:
        horizons, wide = load_reported(ROOT / "reported_results")
        if args.frozen is None:
            print("Figure 2 uses the rounded S1 Table 1 and Table 4 values.")
        else:
            horizons, archived_wide = load_frozen(args.frozen)
            if archived_wide != wide:
                parser.error("The frozen Figure 7 means or sample SDs differ from S1; compare the original inputs.")
            print("Figure 2 uses full-precision frozen summaries; the archived Figure 7 agrees with S1.")
        print("Figure 7 uses full-precision S1 means and sample SDs.")
    except FileNotFoundError as error:
        parser.error(f"Missing figure input: {error.filename}")
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Serif", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    plot_horizons(horizons, args.output)
    plot_wide(wide, args.output, args.label_mode)


if __name__ == "__main__":
    main()
