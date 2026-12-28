"""Baseline prediction generator for PhySciBench (`python -m eval.predict`).

Produces the `predictions.jsonl` that `eval.score` consumes: one JSON object per
line, `{"id": "physci-001", "response": "..."}`. This is the *model-under-test*
side of the pipeline (distinct from the LLM-as-judge configured via `JUDGE_LLM_*`).

It is a faithful, dependency-light port of the internal baseline runner
(`baseline/boyue_model.py`): for each benchmark item it builds a single user
message from the question plus any referenced figures/PDFs (base64-attached from
`<data-dir>/files/`), calls an OpenAI-compatible `chat.completions` endpoint with
bounded concurrency + retry, and streams results to disk.

This baseline is a convenience, not a requirement — you may generate
`predictions.jsonl` with any system as long as it matches the two-field schema
above and the `id`s line up with `physcibench.json`.

Model-under-test connection (CLI flag overrides env; env precedence shown):
    --model      / PREDICT_LLM_MODEL     > OPENAI_MODEL
    --base-url   / OPENAI_BASE_URL      > PREDICT_LLM_BASE_URL
    --api-key    / OPENAI_API_KEY       > PREDICT_LLM_API_KEY

Example:
    python -m eval.predict --data-dir PhySciBench --out predictions.jsonl \
        --model gpt-5.2 --concurrency 16

File attachment requires an endpoint that accepts PDF/image content parts; for a
text-only endpoint (or JSON-only download without `files/`) pass
`--no-attach-files` and only the question text is sent.

Use `--agent codex` to generate the same predictions with the Codex CLI instead
of a single LLM request. See README.md for original-side run commands.
Use `--agent terminus-2 --terminus-environment local` for the local host terminal,
or pass `--terminus-image` for Docker. Both reuse the installed Terminus-2 loop;
no Codex CLI is needed. Local model commands run as the current OS user.
"""

import argparse
import asyncio
import base64
import json
import logging
import mimetypes
import os
import pathlib
from collections.abc import Awaitable, Callable

from openai import APIError, APITimeoutError, AsyncOpenAI, RateLimitError

from .data import Sample, load_benchmark

logger = logging.getLogger("eval.predict")

# Exceptions worth retrying (transient / server-side); mirrors boyue_model.py.
_RETRYABLE = (APIError, RateLimitError, APITimeoutError)

_IMAGE_MIME_PREFIX = "image/"


def _env(*names: str, default: str | None = None) -> str | None:
    """Return the first set environment variable among `names` (precedence order)."""
    for name in names:
        val = os.getenv(name)
        if val:
            return val
    return default


def _encode_file(path: pathlib.Path) -> str:
    """Read `path` and return its base64-encoded contents."""
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def build_message_content(
    sample: Sample,
    files_dir: pathlib.Path,
    *,
    attach_files: bool,
    missing_warned: set[str],
):
    """Build the OpenAI `content` for one sample: question text + attached files.

    Returns a plain string when there is nothing to attach (maximally compatible
    with endpoints that reject content arrays), otherwise a list of content parts:
    PDFs become `type:"file"` parts and images become `type:"image_url"` parts,
    mirroring the internal baseline. Remote (`http(s)://`) references and files
    absent from `files_dir` are skipped with a warning — so the JSON-only dataset
    (no `files/`) still runs, just without attachments.
    """
    text = sample.raw_question or ""
    if not attach_files or not sample.files:
        return text

    parts: list[dict] = [{"type": "text", "text": text}]
    for file_name in sample.files:
        if file_name.startswith(("http://", "https://")):
            # A base LLM cannot fetch remote references; skip (documented behavior).
            logger.debug("Sample %s: skipping remote reference %s", sample.id, file_name)
            continue

        path = files_dir / file_name
        if not path.is_file():
            if file_name not in missing_warned:
                logger.warning(
                    "Sample %s: referenced file not found, skipping attachment: %s "
                    "(download files with `python scripts/download.py --with-files`)",
                    sample.id,
                    path,
                )
                missing_warned.add(file_name)
            continue

        b64 = _encode_file(path)
        mime, _ = mimetypes.guess_type(path.as_posix())
        mime = mime or "application/octet-stream"
        if mime.startswith(_IMAGE_MIME_PREFIX):
            parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
        else:  # pdf and any other document
            parts.append(
                {
                    "type": "file",
                    "file": {"file_data": f"data:{mime};base64,{b64}", "filename": path.name},
                }
            )

    # Nothing attachable resolved -> fall back to plain text.
    return parts if len(parts) > 1 else text


async def _predict_one(
    client: AsyncOpenAI,
    model: str,
    sample: Sample,
    content,
    *,
    temperature: float | None,
    max_retries: int,
) -> str | None:
    """Call the model for one sample with exponential-backoff retry.

    Returns the response text, or `None` if all attempts failed (the caller then
    leaves the item out of the output so `--resume` can retry it later and the
    scorer reports it as missing rather than scoring a spurious error string).
    """
    messages = [{"role": "user", "content": content}]
    extra = {"temperature": temperature} if temperature is not None else {}

    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            completion = await client.chat.completions.create(model=model, messages=messages, **extra)
            text = completion.choices[0].message.content
            if not text:
                logger.warning("Sample %s: model returned an empty response.", sample.id)
                return ""
            return text
        except _RETRYABLE as exc:
            last_exc = exc
            if attempt == max_retries:
                break
            # 30s, 60s, 60s, ... (matches boyue_model.py's wait_exponential(min=30, max=60)).
            delay = min(30 * (2 ** (attempt - 1)), 60)
            logger.warning(
                "Sample %s: API error on attempt %d/%d (%s); retrying in %ds.",
                sample.id, attempt, max_retries, exc, delay,
            )
            await asyncio.sleep(delay)
        except Exception as exc:  # noqa: BLE001 - non-retryable; fail this sample only
            logger.error("Sample %s: non-retryable error: %s", sample.id, exc)
            return None

    logger.error("Sample %s: giving up after %d attempts (last error: %s).", sample.id, max_retries, last_exc)
    return None


def _load_done_ids(out_path: pathlib.Path) -> set[str]:
    """Return the set of sample ids already present in an existing `--out` file."""
    done: set[str] = set()
    if not out_path.exists():
        return done
    with open(out_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(str(json.loads(line)["id"]))
            except (json.JSONDecodeError, KeyError):
                continue
    return done


async def run_predictions(
    *,
    benchmark_path: str | pathlib.Path,
    out_path: str | pathlib.Path,
    files_dir: str | pathlib.Path,
    model: str,
    base_url: str | None,
    api_key: str | None,
    concurrency: int = 8,
    limit: int | None = None,
    attach_files: bool = True,
    temperature: float | None = None,
    max_retries: int = 4,
    timeout: float = 3600.0,
    resume: bool = False,
    predictor: Callable[[Sample], Awaitable[str | None]] | None = None,
) -> dict:
    """Generate predictions for every benchmark sample and stream them to `out_path`.

    Results are appended as they complete (JSONL), so a crash keeps finished work;
    pass `resume=True` to skip ids already written. Returns a small run summary.
    """
    out_path = pathlib.Path(out_path)
    files_dir = pathlib.Path(files_dir)

    samples = load_benchmark(benchmark_path)
    if limit is not None:
        samples = samples[:limit]

    done_ids = _load_done_ids(out_path) if resume else set()
    todo = [s for s in samples if s.id not in done_ids]
    logger.info(
        "Loaded %d samples; %d already done, %d to predict (model=%s, attach_files=%s).",
        len(samples), len(done_ids), len(todo), model, attach_files,
    )

    client = None if predictor is not None else AsyncOpenAI(
        api_key=api_key or "xxx", base_url=base_url, timeout=timeout
    )
    semaphore = asyncio.Semaphore(concurrency)
    write_lock = asyncio.Lock()
    missing_warned: set[str] = set()
    counters = {"written": 0, "failed": 0}

    # Append in resume mode (keep prior lines), truncate otherwise.
    mode = "a" if (resume and out_path.exists()) else "w"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, mode, encoding="utf-8") as out_f:

        async def worker(sample: Sample) -> None:
            async with semaphore:
                if predictor is not None:
                    response = await predictor(sample)
                else:
                    content = build_message_content(
                        sample, files_dir, attach_files=attach_files, missing_warned=missing_warned
                    )
                    response = await _predict_one(
                        client, model, sample, content, temperature=temperature, max_retries=max_retries
                    )
            if response is None:
                counters["failed"] += 1
            async with write_lock:
                out_f.write(json.dumps({"id": sample.id, "response": response}, ensure_ascii=False) + "\n")
                out_f.flush()
                counters["written"] += 1
                done = counters["written"] + counters["failed"]
                if done % 10 == 0 or done == len(todo):
                    logger.info("Progress: %d/%d (%d failed).", done, len(todo), counters["failed"])

        workers = [asyncio.create_task(worker(sample)) for sample in todo]
        try:
            await asyncio.gather(*workers)
        except BaseException:
            for task in workers:
                task.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
            raise
        finally:
            if client is not None:
                await client.close()

    summary = {
        "num_samples": len(samples),
        "num_skipped_resume": len(done_ids),
        "num_written": counters["written"],
        "num_failed": counters["failed"],
        "out_path": out_path.as_posix(),
    }
    if counters["failed"]:
        logger.warning(
            "%d sample(s) failed and were NOT written; re-run with --resume to retry them.",
            counters["failed"],
        )
    return summary


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PhySciBench baseline prediction generator")
    parser.add_argument("--agent", choices=("llm", "codex", "terminus-2"), default="llm", help="Prediction backend (default: llm)")
    parser.add_argument("--terminus-image", help="Prewarmed Docker image for --agent terminus-2")
    parser.add_argument("--terminus-environment", choices=("local", "docker"),
                        help="Terminus-2 terminal: defaults to local, or docker when --terminus-image is supplied")
    parser.add_argument("--terminus-no-recording", action="store_true",
                        help="Disable asciinema recording explicitly (the agent loop is unchanged)")
    parser.add_argument("--terminus-prompt-template", help="Prompt template matching the adapted side")
    parser.add_argument("--data-dir", default="PhySciBench", help="Data dir holding physcibench.json and files/ (default: PhySciBench)")
    parser.add_argument("--benchmark", default=None, help="Path to physcibench.json (default: <data-dir>/physcibench.json)")
    parser.add_argument("--out", default="predictions.jsonl", help="Output predictions path (default: predictions.jsonl)")
    parser.add_argument("--model", default=None, help="Model id (default: env PREDICT_LLM_MODEL / OPENAI_MODEL)")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible base URL (default: env OPENAI_BASE_URL / PREDICT_LLM_BASE_URL)")
    parser.add_argument("--api-key", default=None, help="API key (default: env OPENAI_API_KEY / PREDICT_LLM_API_KEY)")
    parser.add_argument("--concurrency", type=int, default=None, help="Max concurrent samples (default: llm=8, agent backends=1)")
    parser.add_argument("--limit", type=int, default=None, help="Predict only the first N samples")
    parser.add_argument("--no-attach-files", dest="attach_files", action="store_false", help="Send question text only (no figures/PDFs)")
    parser.add_argument("--temperature", type=float, default=None, help="Sampling temperature (omitted from the request if unset)")
    parser.add_argument("--max-retries", type=int, default=None, help="Max attempts per sample (default: llm=4, agent backends=1)")
    parser.add_argument("--timeout", type=float, default=3600.0, help="Per-request timeout in seconds (default: 3600)")
    parser.add_argument("--resume", action="store_true", help="Skip ids already present in --out and append")
    codex = parser.add_argument_group("Codex backend (--agent codex)")
    codex.add_argument("--codex-bin", default="codex", help="Codex executable name or path")
    codex.add_argument("--codex-docker-image", help="Run Codex in this prewarmed Docker image instead of on the host")
    codex.add_argument("--codex-docker-network", help="An externally restricted Docker egress network")
    codex.add_argument("--codex-egress-socket", help="Private Unix socket of the original-side HTTPS allowlist")
    codex.add_argument("--codex-strict-failures", action="store_true",
                       help="Abort the run on Codex execution faults; only a missing usable submission scores zero")
    codex.add_argument("--codex-logs-dir", default=None, help="Run logs/workspaces (default: <out-stem>.codex-logs/)")
    codex.add_argument("--reasoning-effort", default=None, help="Codex model_reasoning_effort; match the Harbor-side setting")
    codex.add_argument("--web-search", choices=("disabled", "cached", "live"), default="disabled", help="Codex web search mode (default: disabled)")
    codex.add_argument("--codex-config", action="append", default=[], metavar="KEY=VALUE", help="Additional Codex TOML override; repeatable, applied last")
    codex.add_argument("--codex-full-access", action="store_true", help="Use Harbor-style approval/sandbox bypass inside an externally isolated environment")
    codex.add_argument("--codex-prompt-template", help="Local prompt template with {question} and {attachments}")
    codex.add_argument("--codex-answer-file", default="answer.txt", help="Answer filename in the task workspace")
    codex.add_argument("--codex-required-version", help="Fail if the local Codex CLI version differs")
    parser.set_defaults(attach_files=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s - %(message)s")
    args = _parse_args(argv)

    data_dir = pathlib.Path(args.data_dir)
    benchmark_path = pathlib.Path(args.benchmark) if args.benchmark else data_dir / "physcibench.json"

    model = args.model or _env("PREDICT_LLM_MODEL", "OPENAI_MODEL")
    if not model:
        raise SystemExit("No model configured. Pass --model or set PREDICT_LLM_MODEL / OPENAI_MODEL.")
    base_url = args.base_url or _env("OPENAI_BASE_URL", "PREDICT_LLM_BASE_URL")
    api_key = args.api_key or _env("OPENAI_API_KEY", "PREDICT_LLM_API_KEY")

    concurrency = args.concurrency if args.concurrency is not None else (8 if args.agent == "llm" else 1)
    max_retries = args.max_retries if args.max_retries is not None else (4 if args.agent == "llm" else 1)
    if concurrency < 1 or max_retries < 1 or args.timeout <= 0:
        raise SystemExit("--concurrency, --max-retries, and --timeout must be positive.")
    if args.limit is not None and args.limit < 0:
        raise SystemExit("--limit must be nonnegative.")

    predictor = None
    if args.agent == "terminus-2":
        environment = args.terminus_environment or ("docker" if args.terminus_image else "local")
        if environment == "docker" and not args.terminus_image:
            raise SystemExit("Docker mode requires --terminus-image")
        if not args.terminus_prompt_template:
            args.terminus_prompt_template = pathlib.Path(__file__).resolve().parents[1] / "config/parity-prompt.txt"
        if args.temperature is not None or not args.attach_files or max_retries != 1:
            raise SystemExit("Terminus-2 requires local attachments, no --temperature, and --max-retries 1")
        from .agents.terminus2 import Terminus2Agent
        try:
            predictor = Terminus2Agent(model=model, files_dir=data_dir / "files",
                logs_dir=pathlib.Path(args.out).with_suffix(".terminus-logs"), image=args.terminus_image,
                base_url=base_url, api_key=api_key, timeout=args.timeout, environment=environment,
                record_terminal_session=not args.terminus_no_recording,
                prompt_template=args.terminus_prompt_template).predict
        except (OSError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
    if args.agent == "codex":
        if args.temperature is not None:
            raise SystemExit("--temperature is only supported by --agent llm; configure Codex with --codex-config if supported.")
        from .agents.codex import CodexAgent

        try:
            codex_agent = CodexAgent(
                model=model,
                files_dir=data_dir / "files",
                logs_dir=args.codex_logs_dir or str(pathlib.Path(args.out).with_suffix(".codex-logs")),
                codex_bin=args.codex_bin,
                base_url=base_url,
                api_key=api_key,
                timeout=args.timeout,
                max_attempts=max_retries,
                attach_files=args.attach_files,
                reasoning_effort=args.reasoning_effort,
                web_search=args.web_search,
                config_overrides=args.codex_config,
                full_access=args.codex_full_access,
                prompt_template=args.codex_prompt_template,
                answer_file=args.codex_answer_file,
                required_version=args.codex_required_version,
                docker_image=args.codex_docker_image,
                docker_network=args.codex_docker_network,
                egress_socket=args.codex_egress_socket,
                strict_failures=args.codex_strict_failures,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            raise SystemExit(str(exc)) from exc
        predictor = codex_agent.predict

    summary = asyncio.run(
        run_predictions(
            benchmark_path=benchmark_path,
            out_path=args.out,
            files_dir=data_dir / "files",
            model=model,
            base_url=base_url,
            api_key=api_key,
            concurrency=concurrency,
            limit=args.limit,
            attach_files=args.attach_files,
            temperature=args.temperature,
            max_retries=max_retries,
            timeout=args.timeout,
            resume=args.resume,
            predictor=predictor,
        )
    )
    logger.info("Done. %s", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
