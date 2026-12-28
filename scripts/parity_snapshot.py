"""Bind resumed original-side runs to the same inputs and execution settings."""
import hashlib
import json
import os
from pathlib import Path
import sys
from urllib.parse import urlsplit


def snapshot():
    paths = [*Path("eval").rglob("*.py"), Path("eval/judge_templates.yaml"),
             *Path("config/parity").glob("*"), Path("scripts/run_codex_parity.sh"),
             Path("scripts/parity_subset.py"), Path("scripts/parity_egress.py"),
             Path("scripts/parity_snapshot.py")]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(paths) if p.is_file()}
    return {
        "files": hashes,
        "predictor_endpoint_host": urlsplit(os.environ["PREDICT_LLM_BASE_URL"]).hostname,
        "judge_endpoint_host": urlsplit(os.environ["JUDGE_LLM_BASE_URL"]).hostname,
        "judge_network": os.environ["PHYSCI_JUDGE_NETWORK"],
        "judge_proxy_host": urlsplit(os.getenv("PHYSCI_JUDGE_HTTPS_PROXY", "")).hostname,
    }


def main():
    run = Path(sys.argv[1])
    path = run / "execution-config.json"
    current = snapshot()
    if (run / "predictions.jsonl").exists():
        if not path.exists() or json.loads(path.read_text()) != current:
            raise SystemExit("Resume configuration differs or is missing. Use a fresh output directory.")
    path.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
