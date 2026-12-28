#!/usr/bin/env bash
# Run or resume a single independent original-framework benchmark replicate.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

python_bin="${PHYSCI_PYTHON:-$PWD/.venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    if [[ -n "${PHYSCI_PYTHON:-}" ]]; then
        printf 'Python interpreter is unavailable: %s\n' "$python_bin" >&2
        exit 1
    fi
    python_bin=$(command -v python)
fi

mode="${1:-}"
case "$mode" in
    check-egress) tasks= ;;
    smoke) tasks=config/parity/smoke-tasks.txt ;;
    run-1|run-2|run-3) tasks=config/parity/tasks.txt ;;
    *) printf 'Usage: %s {check-egress|smoke|run-1|run-2|run-3}\n' "$0" >&2; exit 2 ;;
esac
: "${PHYSCI_AGENT_IMAGE:?Set the independent original-side image ID}"
: "${PREDICT_LLM_BASE_URL:?Set the predictor Responses endpoint}"
if [[ "$mode" != check-egress ]]; then
    : "${PHYSCI_JUDGE_IMAGE:?Set the independent original-side scoring image ID}"
    : "${PHYSCI_JUDGE_NETWORK:?Set a Docker network with access to the Judge endpoint}"
    : "${PREDICT_LLM_API_KEY:?Set the predictor credential}"
    : "${JUDGE_LLM_API_KEY:?Set the judge credential}"
    : "${JUDGE_LLM_BASE_URL:?Set the judge Chat Completions endpoint}"
fi
if [[ "$mode" != check-egress ]]; then
    "$python_bin" -c 'import openai, pydantic, yaml' || {
        printf 'Install original-side requirements into %s before running.\n' "$python_bin" >&2
        exit 1
    }
fi
export JUDGE_LLM_MODEL=gpt-5.5
export JUDGE_LLM_TYPE=chat.completions

data_dir="${PHYSCI_DATA_DIR:-PhySciBench}"
output_dir="${PHYSCI_PARITY_OUTPUT_DIR:-$PWD/parity-execution}"
mkdir -p -- "$output_dir"
output_dir=$(cd -- "$output_dir" && pwd -P)
if [[ "$mode" == check-egress ]]; then
    run_dir=$(mktemp -d "$output_dir/egress-check.XXXXXX")
else
    run_dir="$output_dir/$mode"
    exec 9>"$run_dir.lock"
    if ! flock -n 9; then
        printf 'Round already running: %s\n' "$run_dir" >&2
        exit 1
    fi
    if [[ -f "$run_dir/scoring/metrics.json" ]]; then
        printf 'Refusing to replace completed round: %s\n' "$run_dir" >&2
        exit 1
    fi
    mkdir -p -- "$run_dir"
fi

if [[ "$mode" != check-egress ]]; then
    "$python_bin" scripts/parity_snapshot.py "$run_dir"
fi

socket_dir=$(mktemp -d "$PWD/.eg.XXXXXX")
proxy_socket="$socket_dir/s"
proxy_pid=
cleanup() {
    if [[ -n "$proxy_pid" ]]; then
        kill "$proxy_pid" 2>/dev/null || true
        wait "$proxy_pid" 2>/dev/null || true
    fi
    rm -f -- "$proxy_socket" "$socket_dir"/{tasks.json,agent-image.txt,judge-image.txt}
    rmdir -- "$socket_dir"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
hosts=config/parity/allowed-academic-hosts.txt
cp -- "$hosts" "$run_dir/allowed-academic-hosts.txt"
"$python_bin" scripts/parity_egress.py --socket "$proxy_socket" --hosts "$hosts" \
    --predictor-base-url "$PREDICT_LLM_BASE_URL" >> "$run_dir/egress.log" 2>&1 &
proxy_pid=$!
for ((attempt=0; attempt<50; attempt++)); do
    if [[ -S "$proxy_socket" ]] || ! kill -0 "$proxy_pid" 2>/dev/null; then
        break
    fi
    sleep 0.1
done
if [[ ! -S "$proxy_socket" ]]; then
    printf 'Could not start the private egress proxy. See %s/egress.log.\n' "$run_dir" >&2
    exit 1
fi

# Check connectivity with no API keys. The probe uses the same Docker network,
# Unix socket and in-container relay as the formal Codex invocation.
docker run --rm --pull=never --network none \
    --user "$(id -u):$(id -g)" --cap-drop=ALL --security-opt=no-new-privileges \
    --env HTTP_PROXY= --env HTTPS_PROXY= --env ALL_PROXY= --env NO_PROXY= \
    --env http_proxy= --env https_proxy= --env all_proxy= --env no_proxy= \
    --mount "type=bind,src=$proxy_socket,dst=/run/physci-egress.sock,readonly" \
    --entrypoint /usr/local/bin/agent-entrypoint.sh "$PHYSCI_AGENT_IMAGE" \
    /usr/local/bin/check-egress.sh "${PREDICT_LLM_BASE_URL%/}/models" \
    "${PHYSCI_ACADEMIC_PROBE_URL:-https://api.crossref.org/works?rows=0}" \
    2>&1 | tee -a "$run_dir/egress-check.log"
if [[ "$mode" == check-egress ]]; then
    exit 0
fi

docker image inspect --format '{{.Id}}' "$PHYSCI_AGENT_IMAGE" > "$socket_dir/agent-image.txt"
docker image inspect --format '{{.Id}}' "$PHYSCI_JUDGE_IMAGE" > "$socket_dir/judge-image.txt"
"$python_bin" scripts/parity_subset.py "$data_dir/physcibench.json" "$tasks" "$socket_dir/tasks.json"
for filename in tasks.json agent-image.txt judge-image.txt; do
    if [[ -s "$run_dir/predictions.jsonl" ]] && ! cmp -s "$run_dir/$filename" "$socket_dir/$filename"; then
        printf 'Cannot resume %s: existing %s differs from the current run configuration.\n' "$mode" "$filename" >&2
        exit 1
    fi
    mv -- "$socket_dir/$filename" "$run_dir/$filename"
done

OPENAI_API_KEY="$PREDICT_LLM_API_KEY" OPENAI_BASE_URL="$PREDICT_LLM_BASE_URL" \
"$python_bin" -m eval.predict --agent codex --benchmark "$run_dir/tasks.json" --data-dir "$data_dir" \
    --out "$run_dir/predictions.jsonl" --model gpt-6-sol --codex-required-version 0.167.0 \
    --codex-docker-image "$PHYSCI_AGENT_IMAGE" --codex-egress-socket "$proxy_socket" --codex-strict-failures \
    --codex-full-access --codex-prompt-template config/parity/prompt.txt \
    --codex-answer-file response.txt --reasoning-effort medium --web-search disabled \
    --concurrency 1 --max-retries 1 --timeout 1800 --resume

# Stage only trusted benchmark input and the plain-text prediction records for scoring.
score_dir="$run_dir/scoring"
mkdir -p -- "$score_dir"
cp -- "$run_dir/tasks.json" "$run_dir/predictions.jsonl" "$score_dir/"
judge_proxy_args=()
if [[ -n "${PHYSCI_JUDGE_HTTPS_PROXY:-}" ]]; then
    judge_proxy_args=(--env HTTPS_PROXY --env https_proxy --env NO_PROXY= --env no_proxy=)
fi
HTTPS_PROXY="${PHYSCI_JUDGE_HTTPS_PROXY:-}" https_proxy="${PHYSCI_JUDGE_HTTPS_PROXY:-}" \
docker run --rm --pull=never --network "$PHYSCI_JUDGE_NETWORK" \
    --user "$(id -u):$(id -g)" --cap-drop=ALL --security-opt=no-new-privileges \
    --env JUDGE_LLM_API_KEY --env JUDGE_LLM_BASE_URL --env JUDGE_LLM_MODEL --env JUDGE_LLM_TYPE \
    "${judge_proxy_args[@]}" \
    --mount "type=bind,src=$score_dir,dst=/run-data" "$PHYSCI_JUDGE_IMAGE" \
    --benchmark /run-data/tasks.json --predictions /run-data/predictions.jsonl \
    --data-dir /run-data --judge-concurrency 1 --strict \
    --samples-out /run-data/judgments.json --out /run-data/metrics.json
