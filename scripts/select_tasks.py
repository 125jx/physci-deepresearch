"""Create an original-side benchmark subset using only this repository's data."""

import argparse
from collections import Counter
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-ids-file", type=Path, default=ROOT / "config/parity15-task-ids.txt")
    parser.add_argument("--benchmark", type=Path, default=ROOT / "PhySciBench/physcibench.json")
    parser.add_argument("--out", type=Path, default=ROOT / "PhySciBench/physcibench.parity15.json")
    args = parser.parse_args()
    ids = [line.strip() for line in args.task_ids_file.read_text().splitlines()
           if line.strip() and not line.lstrip().startswith("#")]
    if len(ids) != 15 or len(set(ids)) != 15:
        parser.error("Expected 15 unique task IDs")
    records = json.loads(args.benchmark.read_text())
    by_id = {record["id"]: record for record in records}
    if len(by_id) != len(records):
        parser.error("Benchmark contains duplicate IDs")
    missing = set(ids) - by_id.keys()
    if missing:
        parser.error("Unknown task IDs: " + ", ".join(sorted(missing)))
    selected = [by_id[task_id] for task_id in ids]
    counts = Counter(record["type"] for record in selected)
    if len(counts) != 5 or set(counts.values()) != {3}:
        parser.error("Expected three tasks from each of five task types")
    content = json.dumps(selected, ensure_ascii=False, indent=2) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists() and json.loads(args.out.read_text()) != selected:
        parser.error(f"Existing subset differs: {args.out}; choose another --out")
    args.out.write_text(content)
    print(f"Selected {len(selected)} tasks: {dict(counts)}\nBenchmark: {args.out}")


if __name__ == "__main__":
    main()
