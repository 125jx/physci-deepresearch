# Deep Research in Physical Sciences: A Multi-Agent Framework and Comprehensive Benchmark

> A comprehensive benchmark (**PhySciBench**) and a multi-agent framework (**DelveAgent**) for evaluating and advancing deep-research agents in the physical sciences.

[📖 Paper (arXiv)](https://arxiv.org/abs/2606.18648) · [📊 Dataset (HuggingFace)](https://huggingface.co/datasets/littletreee/PhySciBench) · [💻 Evaluation](#evaluation)

<p align="center">
  <img src="assets/fig1_overview.png" width="100%" alt="PhySciBench overview: 200 expert-curated physics & chemistry questions across six task categories spanning the physical-science deep-research workflow.">
</p>

---

## Overview

**PhySciBench** is a benchmark for evaluating deep-research capabilities in the physical sciences. It comprises **200 expert-curated questions**, balanced between **physics and chemistry**, spanning **six task categories** (the `type` field) that reflect real-world scientific workflows:

- `multimodal-qa` — perception and reasoning over scientific figures
- `long-context-qa` — synthesis across full documents and supplementary materials
- `structured-information-extraction` — schema-conformant parsing into JSON/CSV
- `scientific-reasoning` — multi-step, principle-grounded derivation
- `experimental-design` — procedurally complete synthesis/characterization protocols
- `code-generation` — executable computational implementations

State-of-the-art systems struggle on PhySciBench: the strongest baseline, **Gemini Deep Research, reaches only 33.5%** accuracy. Motivated by the failure analysis, the paper introduces **DelveAgent**, a modular multi-agent framework (adaptive planning loop, dual-granularity memory, hierarchical physics-grounded reflection).

This repository is the umbrella home for both the benchmark and (later) the agent.

## Release status

- **Release 1 (this release):** PhySciBench data (on HuggingFace) + a standalone evaluation scorer.
- **DelveAgent and the full experiment code will be released soon.**

## Dataset

PhySciBench is hosted on HuggingFace: **[`littletreee/PhySciBench`](https://huggingface.co/datasets/littletreee/PhySciBench)**.

```bash
# JSON metadata only (~1 MB — enough to score every text-based type)
python scripts/download.py

# also fetch the ~485 MB files/ directory (figures / source PDFs)
python scripts/download.py --with-files
```

Each record in `physcibench.json`:

| Field | Description |
|-------|-------------|
| `id` | Unique id, e.g. `physci-001` |
| `question` | The question text |
| `answer` | Ground-truth answer |
| `category` | Reporting label (`long-form-answer` / `atomic-answer`) |
| `type` | Task category (one of the six above) |
| `files` | Referenced figure/PDF filenames under `files/` |
| `rubrics` | Scoring rubric (for rubric-graded items) |

`physcibench.json` (lightweight) and `files/` (figures/PDFs) are **separable** — the scorer is fully functional on `physcibench.json` alone.

### Dataset Examples

<p align="center">
  <img src="assets/fig2_examples.png" width="100%" alt="Representative PhySciBench items across the six task categories.">
</p>

## Results

Generalist models and agent systems leave substantial headroom on PhySciBench. The composite scoring pipeline combines exact-match grading, rule-based key/value checks, rubric-guided LLM judgement, and sandboxed code execution.

<p align="center">
  <img src="assets/fig3_evaluation_failures.png" width="100%" alt="Evaluation protocol and overall accuracy of base models and generalist agents on PhySciBench, with the failure-mode taxonomy of the strongest baseline.">
</p>

## Evaluation

The standalone scorer takes your model's predictions and grades them against PhySciBench (LLM-as-judge + optional sandboxed code execution).

```bash
# 1. Configure the Predictor and Judge
cp .env.example .env
# Fill in your endpoints and credentials before continuing.
set -a
source .env
set +a

# 2. Download the dataset and attachments for the bundled predictor
python scripts/download.py --with-files

# 3. Produce your model's predictions as predictions.jsonl
#    one JSON object per line: {"id": "physci-001", "response": "..."}
#
#    Bring your own predictions with any system, OR use the bundled baseline
#    generator (queries an OpenAI-compatible endpoint; attaches figures/PDFs
#    from files/ for multimodal / long-context items):
python -m eval.predict --data-dir PhySciBench --out predictions.jsonl \
    --model gpt-5.2 --concurrency 16
#    (model connection via --model/--base-url/--api-key or PREDICT_LLM_* /
#     OPENAI_* env vars; add --no-attach-files for a text-only endpoint or a
#     JSON-only download, and --resume to continue an interrupted run.)

# 4. Score
python -m eval.score --predictions predictions.jsonl --data-dir PhySciBench --out metrics.json
```

### Independent Codex Parity reproduction

The original framework uses its own pinned dataset, Codex container, and standalone scorer. Set up the Predictor and Judge credentials separately using [`.env.example`](.env.example). Set `PHYSCI_JUDGE_NETWORK` to a network that reaches the Judge. The Agent has no Docker egress interface and uses a private Unix socket to reach this repository’s HTTPS proxy. The proxy allows the configured Predictor host and the academic domains in `config/parity/allowed-academic-hosts.txt`. It can use a host CONNECT proxy when required. Only the local relay URL reaches the Agent.

Run from the repository root with Bash, Python 3.12, Docker and `flock`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
# Fill in the Predictor and Judge settings in .env.
set -a
source .env
set +a

python scripts/download.py --with-files
docker build -f config/parity/agent.Dockerfile -t "$PHYSCI_AGENT_IMAGE" .
docker build -f config/parity/judge.Dockerfile -t "$PHYSCI_JUDGE_IMAGE" .
bash scripts/run_codex_parity.sh check-egress &&
  bash scripts/run_codex_parity.sh smoke &&
  bash scripts/run_codex_parity.sh run-1 &&
  bash scripts/run_codex_parity.sh run-2 &&
  bash scripts/run_codex_parity.sh run-3
```

The 15 IDs are listed in [`config/parity/tasks.txt`](config/parity/tasks.txt). Outputs default to `parity-execution/`. For a fresh run, export `PHYSCI_PARITY_OUTPUT_DIR="$PWD/parity-execution/recheck"` before invoking the runner. Completed rounds are protected and incomplete rounds resume from saved predictions when the execution snapshot matches. Each round writes per-task judgments and aggregate metrics in its `scoring/` directory.

See [Adapter PR #29](https://github.com/harbor-index/adapters/pull/29).

The runner uses `gpt-6-sol` and Codex CLI 0.167.0. It grades plain-text prediction records in a separate container using `gpt-5.5`, preserving per-item judgments. The connectivity check uses no model credentials. It verifies that the Predictor endpoint responds, that the academic probe succeeds, and that Hugging Face and direct egress are denied. Set `PHYSCI_ACADEMIC_PROBE_URL` to an approved paper URL to check it. For Parity, retain provider, evidence of both sides' academic access, and each run's `egress.log` and `egress-check.log`.

A normally exited Codex with no usable submission yields a missing answer. If the provider rejects encrypted session content, the runner retries the item once in a fresh session. An unresolved execution failure aborts the round before scoring. Strict scoring also fails if any evaluator result is invalid.

### Other evaluation modes

The predictor CLI also exposes the optional local Terminus-2 backend. See `python -m eval.predict --help` for its setup. Local terminal commands run with the current user’s permissions.

The standalone scorer can evaluate code-generation tasks with the optional E2B sandbox. Without E2B credentials it reports those tasks as skipped. The Harbor parity sample excludes code-generation tasks.

## License

- **Evaluation code:** [Apache License 2.0](LICENSE).
- **PhySciBench dataset:** see [DATA_LICENSE.md](DATA_LICENSE.md) — academic research only; third-party materials remain under their original copyrights; notice-and-takedown via the maintainer email.

## Citation

If you find our work helpful for your research, please consider citing our work.

```bibtex
@article{jiang2026physcidr,
  title   = {Deep Research in Physical Sciences: A Multi-Agent Framework and Comprehensive Benchmark},
  author  = {Jiang, Yigeng and Yang, Tengchao and Cui, Taoyong and Wan, Jiaxing and Wang, Yuan and Wang, Weida and Liu, Zhiyu and Peng, Chuyi and Luo, Binzhao and Gao, Maoli and Huang, Huaihai and Zeng, Yuqianer and Zheng, Ziyang and Huang, Dongchen and Chen, Chao and Liu, Zichao and Shen, Weiping and Pu, Shuchen and Zhou, Siyu and Ma, Runmin and Hu, Yusong and Chao, Fei and Zhang, Bo and Zheng, Xiawu and Wang, Zifu and Bai, Lei and Cai, Yunqi and Zhang, Shufei},
  journal = {arXiv preprint arXiv:2606.18648},
  year    = {2026}
}
```

Judge credentials, endpoint and model resolve from `JUDGE_LLM_*` first, then
shared `OPENAI_*`, then legacy `UTU_LLM_*`. This fork makes the dedicated
Judge settings take precedence. Python entry points do not load .env files.

Strict Parity scoring requires one prediction record per task. A normally
completed solve without an answer writes a null response and scores zero.
Missing records, duplicate IDs, extra IDs and technical grading failures
invalidate the run. Per-task judgments are accompanied by judge-config.json
with effective settings and the Judge template hash.

The upstream JSON/CSV format scoring remains unchanged. In the reviewed CSV
examples, a correct fenced CSV receives 0.2 and a header alone receives 0.6.
These rules apply identically in Harbor. Dataset questions and Rubric contents
are retained from the pinned source.
