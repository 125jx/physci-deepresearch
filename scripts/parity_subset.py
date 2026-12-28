"""Prepare one original-framework parity input from its pinned benchmark JSON."""

import argparse
import hashlib
import json
from pathlib import Path

BENCHMARK_SHA256 = "9bfb2686119bbd3f52675de16e6c6e6add9cc8eb5b0b5a55544bc0e1937b783b"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("task_list", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    payload = args.benchmark.read_bytes()
    if hashlib.sha256(payload).hexdigest() != BENCHMARK_SHA256:
        parser.error("Unexpected source benchmark. Run scripts/download.py with the pinned revision.")
    ids = args.task_list.read_text(encoding="utf-8").split()
    records = {entry["id"]: entry for entry in json.loads(payload)}
    if len(ids) != len(set(ids)) or not ids or any(task not in records for task in ids):
        parser.error("Task list is empty or contains duplicate or unknown IDs.")
    attachment_lock = Path(__file__).resolve().parents[1] / "config/parity/attachments-sha256.json"
    expected = json.loads(attachment_lock.read_text(encoding="utf-8"))
    attachments = {name for task in ids for name in records[task].get("files") or []}
    for name in sorted(attachments):
        path = args.benchmark.parent / "files" / name
        if name not in expected or not path.is_file():
            parser.error(f"Missing pinned parity attachment: {name}")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if expected[name] != digest:
            parser.error(f"Pinned parity attachment checksum mismatch: {name}")
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump([records[task] for task in ids], stream, ensure_ascii=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
