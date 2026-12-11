"""Verify the published S1 results using only the Python standard library."""
import argparse
import csv
import hashlib
import re
from collections import Counter, defaultdict
from decimal import Decimal as D
from pathlib import Path

REPORTED = Path(__file__).resolve().parents[1] / "reported_results"
FAMILY_SIZES = {"Narrow": 396, "Tuning": 72, "Wide_0408": 720, "Wide_0307": 72}
P_BOUND = "<1e-300"
CITIES = {"0408": "PeMS04+PeMS08", "0307": "PeMS03+PeMS07"}
KEY = ("holm_family", "networks", "seeds", "method", "baseline", "group", "horizon")
S1_SHA256 = {
    "Figure_7.csv": "f80751f8e379acadb44e4639222d702daf0608906d2e31750bb769b32cb5bd38",
    "Paired_tests.csv": "088d5ea1a0c23bcce5e533032d5edfecf2f4f568a74459355fc076a56213c5cd",
    "README.txt": "2843a9ab53a7137692f43db3bd5d6feb5ad613ec72e291e5b4c815de05ace3a2",
    "Table_1.csv": "26135ec190759afe15c0c87e1382da5d2d9af221829157797141090f70af9382",
    "Table_2.csv": "c1ff511725d4e2b900c3bc99ee49c7d34b76649819954e0f5f34fa3866b562d5",
    "Table_3.csv": "be9f1e230bbfedae613f093b78983ee9d222e48b7f8f31870d32c5c9fa60ec61",
    "Table_4.csv": "a16749fefb7deb76a023469b9092c752c9cb369d53650217f378bd8c2be0fd00",
    "Table_5.csv": "055904e44fbb770e8f19af27bafab6af800ee94af159392a53a23a364566f1b9",
    "Table_6.csv": "08a61982a8f1010490cbed3e7af24f623504c7f66db0eeee0187ab6c4f517f16",
    "Table_7.csv": "5143e362ee87866dbc14e6a6c9963da4c626c4b3a475e4064a5874dcc107e0f4",
    "Table_A2.csv": "d6ff9eb417f51155801526df56e9486d801ad2515d326a6f944def0916687da1",
}


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def index_by(rows, fields):
    indexed = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        check(key not in indexed, f"Duplicate row {key}")
        indexed[key] = row
    return indexed


def holm(entries):
    """Adjust raw probabilities, bounding censored terms from the normal statistic."""
    censored = []
    numeric = []
    for row in entries:
        if row["p_raw"] == P_BOUND:
            z = abs(D(row["dm_z"]))
            check(z > 0, "Expected a nonzero normal test statistic for underflow")
            # Two-sided Mills bound with sqrt(2/pi) replaced by 1.
            censored.append((row, (-(z * z) / 2).exp() / z))
        else:
            p = D(row["p_raw"])
            check(p.is_finite() and 0 < p <= 1, f"Invalid raw p-value {p}")
            numeric.append((p, row))
    n = len(entries)
    numeric.sort(key=lambda pair: pair[0])
    # Verifies both that censored tests sort first and that they cannot
    # contribute a larger cumulative maximum than the first numeric term.
    upper = max((bound for _, bound in censored), default=D(0))
    check(n * upper < D("1e-300"), "Invalid reported underflow bound")
    if numeric:
        smallest, _ = numeric[0]
        check(upper < smallest and n * upper <= (n - len(censored)) * smallest,
              "Censored range could affect the numeric Holm terms")
    for row, _ in censored:
        yield row, P_BOUND
    previous = D(0)
    for rank, (p, row) in enumerate(numeric, len(censored)):
        previous = max(previous, min(D(1), (n - rank) * p))
        yield row, previous


def display_p(value):
    return "<0.001" if value == P_BOUND or value < D("0.001") else f"{value:.4f}"


def check_families(rows):
    family_rows = defaultdict(list)
    for row in rows:
        name = row["holm_family"]
        check(name in FAMILY_SIZES and int(row["family_size"]) == FAMILY_SIZES[name],
              f"Incorrect family-size declaration in {row}")
        family_rows[name].append(row)
    check({k: len(v) for k, v in family_rows.items()} == FAMILY_SIZES, "Family sizes")
    narrow = Counter(r["networks"] for r in family_rows["Narrow"])
    check(narrow == {CITIES["0408"]: 360, CITIES["0307"]: 36}, "Narrow city membership")
    check(all(r["seeds"] == "73-75" for r in family_rows["Narrow"]
              if r["networks"] == CITIES["0307"]), "Narrow 03/07 must use three-seed rows")
    for family, city in {"Tuning": "0408", "Wide_0408": "0408", "Wide_0307": "0307"}.items():
        check(all(r["networks"] == CITIES[city] for r in family_rows[family]), f"{family} city")
    for name, entries in family_rows.items():
        for row, computed in holm(entries):
            recorded = row["p_holm"] if computed == P_BOUND else D(row["p_holm"])
            check(recorded == computed, f"HOLM mismatch in {name}: {row}")
    return family_rows


def check_table3(rows, table):
    mapped = set()
    for row in rows:
        if not row["table3_row"]:
            continue
        idx = int(row["table3_row"])
        check(1 <= idx <= len(table) and idx not in mapped, f"Invalid Table 3 row {idx}")
        mapped.add(idx)
        displayed = table[idx - 1]
        city = "04/08" if row["networks"] == CITIES["0408"] else "03/07"
        seed = "3-seed" if row["seeds"] == "73-75" else f"seed {row['seeds']}"
        width = "Wide " if row["holm_family"].startswith("Wide_") else ""
        check(displayed["benchmark"] == f"{width}{city} ({seed})", f"Table 3 row {idx} cohort")
        check(displayed["comparison"] == f"{row['method']} vs. {row['baseline']}"
              and all(displayed[k] == row[k] for k in ("group", "horizon")),
              f"Table 3 row {idx} contrast")
        for key in ("delta_MAE", "ci95_low", "ci95_high"):
            check(f"{D(row[key]):.3f}" == displayed[key], f"Table 3 row {idx} {key}")
        p = row["p_holm"]
        check(display_p(p if p == P_BOUND else D(p)) == displayed["Holm_p"],
              f"Table 3 row {idx} Holm p-value")
    check(len(mapped) == len(table) == 19, "Incomplete Table 3")


def check_figure7(bars, tables):
    columns = {"Overall": ("MAE_mean", "MAE_sd"), "Rich": ("rich_mean", "rich_sd"),
               "Scarce": ("scarce_mean", "scarce_sd")}
    keyed = index_by(bars, ("panel", "method", "group"))
    matched = set()
    for panel, table in tables.items():
        for row in table:
            method = row["method"].removeprefix("FedST-")
            for group, (mean_col, sd_col) in columns.items():
                key = (panel, method, group)
                bar = keyed[key]
                mean, sd = D(bar["mean_MAE"]), D(bar["sample_SD"])
                check(sd.is_finite() and sd >= 0, f"Invalid sample SD for {key}")
                check(f"{mean:.2f}" == bar["mean_2dp"], f"Figure 7 mean to two decimals for {key}")
                check(f"{mean:.3f}" == row[mean_col] and f"{sd:.3f}" == row[sd_col],
                      f"Figure 7 mean or sample SD disagrees with the table for {key}")
                matched.add(key)
    check(len(matched) == len(keyed) == 30, "Incomplete Figure 7")


def normalize_method(method, family):
    ids = method.split("+")
    arms = {re.search(r"_([a-z]+)_s?\d\d(?:_|$)", model_id).group(1) for model_id in ids}
    check(len(arms) == 1, f"Different arms in one historical comparison side: {method}")
    name = arms.pop()
    if name == "fedbn":
        return "FedBN (LN)" if family.startswith("Wide_") else "FedBN (narrow)"
    labels = {"city": "City-Cluster", "ditto": "Ditto", "dynspec": "DynSpecRes",
              "fedala": "FedALA", "fedamp": "FedAMP", "fedavg": "FedAvg",
              "fedprox": "FedProx", "fedrep": "FedRep", "local": "Local",
              "specres": "SpecRes", "temporal": "Temporal-Only"}
    return labels[name]


def compare_replayed(directory, reference):
    stages = {"Narrow": ("narrow", "narrow-cross-city"), "Tuning": ("tuning",),
              "Wide_0408": ("wide-6arm",), "Wide_0307": ("wide-cross-city",)}
    numeric = {"delta_MAE": "mean_mae_improvement", "ci95_low": "ci95_low",
               "ci95_high": "ci95_high", "dm_z": "dm_z"}
    for family, locations in stages.items():
        final = []
        for stage in locations:
            for row in csv_rows(directory / stage / "statistics.csv"):
                if stage == "narrow" and row["family"] == "0307":
                    continue
                # The historical adjusted column is deliberately unused.
                p = row["p_two_sided"]
                final.append({
                    "holm_family": family, "networks": CITIES[row["family"]],
                    "seeds": "73-75" if row["seed"] == "mean_73_74_75" else row["seed"],
                    "method": normalize_method(row["method"], family),
                    "baseline": normalize_method(row["baseline"], family),
                    "group": row["group"], "horizon": row["outcome"],
                    "p_raw": P_BOUND if D(p) == 0 else p,
                    **{dest: row[source] for dest, source in numeric.items()},
                })
        reassembled = index_by(final, KEY)
        expected = index_by(reference[family], KEY)
        check(reassembled.keys() == expected.keys(), f"Replay membership differs for {family}")
        max_delta, max_rel_p = D(0), D(0)
        for row, adjusted in holm(final):
            key = tuple(row[col] for col in KEY)
            given = expected[key]
            for field in numeric:
                delta = abs(D(row[field]) - D(given[field]))
                check(delta <= D("1e-10"), f"Replay numerical mismatch {key}: {field}")
                max_delta = max(max_delta, delta)
            for actual, published in ((row["p_raw"], given["p_raw"]), (adjusted, given["p_holm"])):
                if P_BOUND in (actual, published):
                    check(actual == published, f"Replay underflow mismatch {key}")
                else:
                    rel = abs(D(actual) / D(published) - 1)
                    max_rel_p = max(max_rel_p, rel)
                    check(rel <= D("1e-8"), f"Replay probability mismatch {key}")
        print(f"{family}: reassembled {len(final)} raw comparisons; "
              f"max |difference|={max_delta:.3g}, max relative p error={max_rel_p:.3g}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-dir", type=Path, help="compare final Holm families assembled from replay stage outputs")
    args = parser.parse_args()
    names = {path.name for path in REPORTED.iterdir() if path.is_file()}
    check(set(S1_SHA256) <= names, "Supplementary Data S1 files are incomplete")
    for name, digest in S1_SHA256.items():
        check(hashlib.sha256((REPORTED / name).read_bytes()).hexdigest() == digest,
              f"S1 SHA-256 mismatch for {name}")
    print(f"Verified the published SHA-256 of all {len(S1_SHA256)} S1 files.")
    rows = csv_rows(REPORTED / "Paired_tests.csv")
    index_by(rows, KEY)
    families = check_families(rows)
    check_table3(rows, csv_rows(REPORTED / "Table_3.csv"))
    check_figure7(csv_rows(REPORTED / "Figure_7.csv"),
                  {p: csv_rows(REPORTED / f"Table_{n}.csv") for p, n in (("a", 6), ("b", 7))})
    censored = sum(row["p_raw"] == P_BOUND for row in rows)
    print("Checked 1,260 Holm comparisons (Narrow 396, Tuning 72, Wide_0408 720, Wide_0307 72),")
    print(f"{censored} underflow bounds, 19 Table 3 comparisons, and 30 Figure 7 means and sample SDs.")
    if args.replay_dir:
        compare_replayed(args.replay_dir, families)


if __name__ == "__main__":
    main()
