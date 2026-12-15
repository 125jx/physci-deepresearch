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
# 1. Download the dataset (see Dataset above)
python scripts/download.py

# 2. Produce your model's predictions as predictions.jsonl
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

# 3. Configure the judge (copy .env.example -> .env and fill in)
cp .env.example .env

# 4. Score
python -m eval.score --predictions predictions.jsonl --data-dir PhySciBench --out metrics.json
```

 ======== 修改部分

当前本仓库支持 **DeepSeek + Terminus-2 本地终端模式**，直接运行
`python -m eval.predict --agent terminus-2 --terminus-environment local`，
不需要 Docker、Codex CLI、sudo 或另一个 benchmark checkout。
预测模型为 `deepseek-v4.1-flash`，judge 为 `gpt-5.5`；完整命令见
[LOCAL_TERMINUS.md](LOCAL_TERMINUS.md)。本地模式复用已安装的 Terminus-2 Python
实现，只把终端环境切换到宿主机；数据加载和评分仍走本仓库入口。
模型命令以当前用户权限执行，工作目录不提供容器隔离，分数也不保证与 Docker 相同。
下面的 Codex 命令保留为旧后端的可选用法，不是当前实验入口。

For the original-side Codex agent (CLI `0.167.0`), run the following from the repository root.
Replace `<MODEL_ID>` with the model's raw ID and configure `OPENAI_API_KEY`,
`OPENAI_BASE_URL`, and `JUDGE_LLM_MODEL` in your environment. Prediction and judging
share the key and base URL; the endpoint must support Responses for Codex and
Chat Completions structured output for the judge.
The scorer does not load `.env` automatically.

```bash
# Generate answers with Codex
python -m eval.predict --agent codex \
    --model '<MODEL_ID>' --data-dir PhySciBench \
    --out predictions_codex.jsonl --concurrency 1 --timeout 3600

# Score with the original evaluator
python -m eval.score --data-dir PhySciBench \
    --predictions predictions_codex.jsonl --out metrics_codex.json
```

`metrics.json` reports the **overall Average Score** plus **per-`category`** and **per-`type`** accuracy / average score.

### Run the independent 15-task Codex subset

This repository runs independently with Python and the locally installed Codex
CLI. It does not import Harbor, inspect a sibling repository, use a shared Docker
image, or call another project's launcher. The fixed 15 IDs (three per task type)
are maintained locally in `config/parity15-task-ids.txt`. Generate the subset
using only this repository's downloaded benchmark:

```bash
python scripts/select_tasks.py
```

Export the same three variables used for the Harbor experiment in this terminal.
Prediction and judging share the API key and base URL; only the judge's model
name is exported. Substitute your own key without storing it in this document:

```bash
read -rsp "API key: " OPENAI_API_KEY
printf '\n'
export OPENAI_API_KEY
export OPENAI_BASE_URL="https://4router.net/v1"
export JUDGE_LLM_MODEL="gpt-5.2"
```

Use the same values in the two independent terminals. No `PREDICT_LLM_*`,
`JUDGE_LLM_API_KEY`, or `JUDGE_LLM_BASE_URL` variables are needed for these commands.
The shared `OPENAI_*` connection takes precedence over old role-specific values.
The prediction endpoint must support Responses API; the judge must support
Chat Completions with nested JSON Schema output. Use raw model identifiers.
The commands do not load `.env` automatically. Install Codex CLI `0.167.0` locally;
`--codex-required-version` checks it before producing answers.

If the Codex version on your PATH differs, install the pinned version locally:

```bash
npm install --prefix .venv/codex-cli --no-save @openai/codex@0.167.0
export PATH="$PWD/.venv/codex-cli/node_modules/.bin:$PATH"
```

Run one round from this repository's root:

```bash
RUN=1
python -m eval.predict --agent codex \
  --model gpt-6-sol \
  --benchmark PhySciBench/physcibench.parity15.json --data-dir PhySciBench \
  --out "parity-runs/parity15-run-$RUN/predictions.jsonl" \
  --concurrency 1 --timeout 1800 --max-retries 1 \
  --reasoning-effort medium --web-search disabled \
  --codex-required-version 0.167.0 \
  --codex-prompt-template config/codex-parity-prompt.txt \
  --codex-answer-file response.txt
python -m eval.score \
  --benchmark PhySciBench/physcibench.parity15.json --data-dir PhySciBench \
  --predictions "parity-runs/parity15-run-$RUN/predictions.jsonl" \
  --out "parity-runs/parity15-run-$RUN/metrics.json" \
  --samples-out "parity-runs/parity15-run-$RUN/judgments.json" --judge-concurrency 1
```

`--model gpt-6-sol` is the prediction model setting for this Python command;
keep it equal to the model name configured in the independent Harbor YAML.
The Python command does not read the Harbor configuration or another repository.

Repeat with `RUN=2` and `RUN=3` using fresh output directories. Each round generates
new answers. For the parity study, complete each round on both implementations
before advancing to the next round.

The local prompt template supplies relative `files/` paths and the `response.txt`
answer contract. The reference answers, rubrics, and judge prompts stay within
this repository. Both prediction and scoring are explicitly restricted to the
15-record subset, so the denominator is 15. `--samples-out` additionally preserves
per-question judgments. Inspect missing predictions and judge errors before
comparing scores. This original-side agent runs on the host with its own Codex
sandbox and tools; no Docker dependency has been added to these commands.

**Shared API configuration**, via env vars (see [`.env.example`](.env.example)):
`OPENAI_API_KEY`, `OPENAI_BASE_URL`, and `JUDGE_LLM_MODEL`. The judge defaults to
`chat.completions`. Role-specific `JUDGE_LLM_API_KEY` / `JUDGE_LLM_BASE_URL` and
`PREDICT_LLM_*` connection values remain optional fallbacks when the shared
`OPENAI_*` connection is unset; they are not required by the commands above.

> **Judge endpoint requirement:** long-form / rubric grading uses structured outputs
> (`chat.completions.parse` with a nested `response_format` schema). Your judge endpoint
> must support nested JSON schemas (`$defs`/`$ref`) — OpenAI GPT models do. Some
> OpenAI-compatible proxies (e.g. certain Gemini bridges) reject `$defs`/`$ref` with HTTP 400;
> use a GPT-class judge for the rubric path in that case. Atomic and structured-extraction
> grading do not require this.

**Code Generation** tasks use an [e2b](https://e2b.dev) sandbox to execute code; e2b is **optional** — if `E2B_API_KEY` is unset, the scorer gracefully skips/annotates code-generation items and still scores the rest.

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







conda activate harbor-physcibench-adaptor
cd /mnt/shared-storage-user/jxing/harbor-adaptor-physcibench/physci-deepresearch

bash ./run_three_rounds.sh