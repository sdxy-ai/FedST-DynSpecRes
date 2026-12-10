"""Render the data panels in Figures 1 and 6 from the final three-seed cohorts."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "frozen/research/PhD_Study3"
REPLICATION = BASE / "pems0307_3seed_completion"
LABELS = {
    "fedavg": "FedAvg", "fedbn": "FedBN (LN)", "city": "City-Cluster",
    "fedala": "FedALA", "specres": "SpecRes", "dynspec": "DynSpecRes",
}
COLORS = dict(zip(LABELS, ("#333333", "#CC79A7", "#009E73", "#E69F00", "#0072B2", "#D55E00")))


def load(path, key, summary=False):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return {r[key]: r for r in csv.DictReader(handle) if not summary or r["row_type"] == "three_seed_summary"}


def values(row, columns, spread):
    return ([float(row[k + "_mean"]) for k in columns], [float(row[k + spread]) for k in columns])


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(folder / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/figures")
    args = parser.parse_args()
    if not BASE.is_dir():
        parser.error("Place the frozen result artifact in frozen/ before rendering the figure panels.")
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Serif", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    narrow = (
        load(BASE / "fedst_traffic_final_test/table1_core_3seed.csv", "arm"),
        load(REPLICATION / "stage1_narrow_pems0307_3seed.csv", "method", True),
    )
    wide = (
        load(BASE / "fedst_traffic_v9_eaai_overnight/wide_6arm_3seed_table.csv", "method"),
        load(REPLICATION / "stage2_wide_pems0307_3seed.csv", "method", True),
    )
    cities = ("PeMS04 + PeMS08", "PeMS03 + PeMS07")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), layout="constrained")
    for j, (ax, data) in enumerate(zip(axes, narrow)):
        x = [15, 30, 60]
        for method, marker in zip(("fedavg", "specres", "dynspec"), ("s", "o", "^")):
            y, sd = map(np.asarray, values(data[method], ("h3", "h6", "h12"), "_sample_std" if j == 0 else "_sd"))
            ax.plot(x, y, marker=marker, color=COLORS[method], label=LABELS[method])
            ax.fill_between(x, y - sd, y + sd, alpha=.20, color=COLORS[method])
        ax.set(title=cities[j] + " (3-seed mean and SD)", ylabel="TEST MAE", xlabel="Forecast horizon (min)", xticks=x)
        ax.grid(axis="y", alpha=.3)
        ax.legend(frameon=False)
    save(fig, args.output, "fig1_horizon_scaling")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), layout="constrained", sharey=True)
    for j, (ax, data) in enumerate(zip(axes, wide)):
        methods = [k for k in LABELS if k in data]
        x = np.arange(3)
        width = .83 / len(methods)
        for i, method in enumerate(methods):
            y, sd = values(data[method], ("mae", "rich_mae", "scarce_mae"), "_sample_std" if j == 0 else "_sd")
            ax.bar(x + width * (i - (len(methods) - 1) / 2), y, width, yerr=sd, capsize=2,
                   label=LABELS[method], color=COLORS[method])
        ax.set(title=cities[j] + " Wide-STGCN-LN", ylabel="TEST MAE", ylim=(0, 34))
        ax.set_xticks(x, ("Overall", "Rich", "3-day scarce"))
        ax.grid(axis="y", alpha=.3)
        ax.legend(loc="upper center", fontsize=7, frameon=False, ncol=3)
    save(fig, args.output, "fig6_wide_backbone_scaling")


if __name__ == "__main__":
    main()
