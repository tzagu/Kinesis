"""Usage: python -m src.data.audit_custom [--data-root data]."""

import argparse
from pathlib import Path

from src.data.manifest import audit_custom, summarize, write_csv, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/custom_audit"))
    args = parser.parse_args()
    rows, excluded, issues = audit_custom(args.data_root)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "verified.csv", rows)
    write_csv(args.output / "removed.csv", excluded, ("image_path", "reason"))
    report = {**summarize(rows), "curated_removals": len(excluded), "issues": issues}
    write_json(args.output / "report.json", report)
    for label, count in report["classes"].items():
        print(f"{label:<12} {count:>5}")
    print(f"Verified: {len(rows)}; curated removals: {len(excluded)}; issues: {len(issues)}")
    print(f"Report: {args.output / 'report.json'}")
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
