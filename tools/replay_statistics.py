"""Recompute paper statistics from the frozen client loss series."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "research/PhD_Study3"
FROZEN = ROOT / "frozen/research/PhD_Study3"
V7 = "fedst_traffic_v7_q2_baselines_sig"
V8 = "fedst_traffic_v8_wide_backbone"
V9 = "fedst_traffic_v9_eaai_overnight"
REPLICATION = "pems0307_3seed_completion"
FAMILIES = {
    "narrow": (V7, V7),
    "wide73": (V8, V8),
    "tuning": (V9 + "/stages/A", V8),
    "wide-core": (V9 + "/stages/B", V8),
    "wide-6arm": (V9 + "/stages/C", V8),
    "wide-cross-city73": (V9 + "/stages/D", V8),
    "narrow-cross-city": (REPLICATION + "/stages/narrow", V8),
    "wide-cross-city": (REPLICATION + "/stages/wide", V8),
}
KEYS = ("scenario", "family", "seed", "method", "baseline", "group", "outcome")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write(path, entries):
    with path.open("w", newline="", encoding="utf-8") as handle:
        output = csv.DictWriter(handle, fieldnames=list(entries[0]))
        output.writeheader()
        output.writerows(entries)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay(folder, source, dest):
    dest.mkdir(exist_ok=False, parents=True)
    manifest = rows(FROZEN / folder / "loss_manifest.csv")
    for entry in manifest:
        entry["loss_file"] = str(ROOT / entry["loss_file"])
    write(dest / "loss_manifest.csv", manifest)
    expected = rows(FROZEN / folder / "statistics.csv")
    engine_io = SimpleNamespace(
        HERE=dest,
        rows=lambda path: rows(Path(path)),
        sha=digest,
        write=lambda name, data: write(dest / name, data),
        js=lambda name, data: (dest / name).write_text(json.dumps(data, indent=2), encoding="utf-8"),
    )
    sys.modules["run"] = engine_io
    spec = importlib.util.spec_from_file_location("statistics_engine", SOURCE / source / "statistical.py")
    engine = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(engine)
    finally:
        del sys.modules["run"]

    def comparisons():
        for record in expected:
            contrast = {key: record[key] for key in KEYS}
            contrast["method"] = record["method"].split("+")
            contrast["baseline"] = record["baseline"].split("+")
            contrast["column"] = engine.OUTCOMES.index(record["outcome"])
            yield contrast

    engine.planned_tests = comparisons
    engine.execute()
    observed = rows(dest / "statistics.csv")
    assert len(expected) == len(observed)
    errors = []
    for original, result in zip(expected, observed):
        for field in KEYS:
            assert original[field] == result[field], field
        for field in ("mean_mae_improvement", "dm_z", "ci95_low", "ci95_high", "p_two_sided", "p_holm_global"):
            left, right = float(original[field]), float(result[field])
            assert math.isclose(left, right, rel_tol=1e-8, abs_tol=0 if field.startswith("p_") else 1e-10), (field, left, right)
            errors.append(abs(left - right) if left != right else 0)
    return {"comparisons": len(expected), "max_abs_error": max(errors)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/statistics")
    parser.add_argument("--family", choices=(*FAMILIES, "all"), default="all")
    args = parser.parse_args()
    if not FROZEN.is_dir():
        parser.error("Place the frozen result artifact in frozen/ before replaying statistics.")
    series = FAMILIES if args.family == "all" else (args.family,)
    for name in series:
        result = replay(*FAMILIES[name], args.output / name)
        print(name, json.dumps(result))


if __name__ == "__main__":
    main()
