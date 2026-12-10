"""Stage the PeMS files and the fixed METIS partitions."""
import argparse
import hashlib
import importlib.util
import json
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = Path("research/PhD_Study3")
COHORTS = {
    "0408": ("fedst_traffic_v0", "fedst_traffic_v1"),
    "0307": ("fedst_traffic_v5_pems0307",),
}


def digest(path):
    with path.open("rb") as handle:
        h = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verified(path, entry):
    return path.is_file() and path.stat().st_size == entry["bytes"] and digest(path) == entry["sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--download", action="store_true")
    source.add_argument("--source-root", type=Path, help="Root with files laid out as in data_sources.json")
    parser.add_argument("--family", choices=("0408", "0307", "all"), default="all")
    args = parser.parse_args()
    experiments = COHORTS["0408"] + COHORTS["0307"] if args.family == "all" else COHORTS[args.family]
    records = json.loads((ROOT / "data_sources.json").read_text(encoding="utf-8"))
    for entry in records:
        path = Path(entry["path"])
        if path.parts[2] not in experiments:
            continue
        dest = ROOT / path
        if dest.exists():
            if not verified(dest, entry):
                parser.error(f"Checksum mismatch: {path}")
            continue
        if not args.download and args.source_root is None:
            parser.error(f"Input missing: {path}. Supply --download or --source-root.")
        dest.parent.mkdir(parents=True, exist_ok=True)
        temp = dest.with_suffix(dest.suffix + ".part")
        try:
            if args.download:
                with urllib.request.urlopen(entry["url"], timeout=120) as handle, temp.open("wb") as stream:
                    shutil.copyfileobj(handle, stream)
            else:
                shutil.copyfile(args.source_root / path, temp)
            if not verified(temp, entry):
                parser.error(f"Checksum mismatch for new download or copy: {path}")
            temp.replace(dest)
        finally:
            temp.unlink(missing_ok=True)
    for name in experiments:
        for source_file in sorted((ROOT / "frozen" / RESEARCH / name).glob("*")):
            if source_file.name not in {"data_audit.json", "client_stats.csv"} and not source_file.name.startswith("partition"):
                continue
            dest = ROOT / RESEARCH / name / source_file.name
            if not dest.exists():
                shutil.copyfile(source_file, dest)
    v0 = ROOT / RESEARCH / "fedst_traffic_v0"
    if "fedst_traffic_v0" in experiments and not (v0 / "partition.npz").is_file():
        spec = importlib.util.spec_from_file_location("traffic_v0", v0 / "run.py")
        data = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(data)
        data.prepare()
    print(f"Verified raw file checksums for {args.family}. Cohort launchers prepare their client windows.")


if __name__ == "__main__":
    main()
