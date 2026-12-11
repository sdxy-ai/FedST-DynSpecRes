"""Recompute historical stage statistics from frozen client loss series."""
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
FROZEN = ROOT / "frozen"
SUBTREE = Path("research/PhD_Study3")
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


def loss_path(frozen, declared):
    name = Path(declared)
    if not name.parts or name.is_absolute() or ".." in name.parts or name.parts[0] != "frozen":
        raise ValueError(f"Invalid frozen-relative loss reference: {declared}")
    root = frozen.resolve()
    path = (root / Path(*name.parts[1:])).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Loss reference leaves the frozen tree: {declared}")
    return path


def input_files(frozen, folder):
    source = frozen / SUBTREE / folder
    required = [source / "loss_manifest.csv", source / "statistics.csv"]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Missing frozen replay input: {path}")
    manifest = rows(required[0])
    for entry in manifest:
        p = loss_path(frozen, entry["loss_file"])
        if not p.is_file():
            raise FileNotFoundError(f"Missing frozen per-origin loss array: {p}")
        entry["loss_file"] = str(p)
    return manifest, rows(required[1])


def replay(source, dest, manifest, expected):
    dest.mkdir(exist_ok=False, parents=True)
    write(dest / "loss_manifest.csv", manifest)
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
    parser.add_argument("--frozen", type=Path, default=FROZEN,
                        help="Directory containing research/PhD_Study3 and archived loss files")
    parser.add_argument("--family", choices=(*FAMILIES, "all"), default="all")
    args = parser.parse_args()
    series = FAMILIES if args.family == "all" else (args.family,)
    required = {}
    for name in series:
        folder, source = FAMILIES[name]
        try:
            required[name] = (source, *input_files(args.frozen, folder))
        except (FileNotFoundError, ValueError) as exc:
            parser.error(str(exc))
        if (args.output / name).exists():
            parser.error(f"Choose a fresh output directory; already present: {args.output / name}")
    for name, (source, manifest, expected) in required.items():
        result = replay(source, args.output / name, manifest, expected)
        print(name, json.dumps(result))


if __name__ == "__main__":
    main()
