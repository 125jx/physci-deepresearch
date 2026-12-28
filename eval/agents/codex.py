"""Original-side Codex CLI agent; no Harbor or adapters dependency.

Like EvoEval's original-side agent, this runner supplies a workspace, invokes
Codex, and reads its answer file. The benchmark's scorer remains authoritative.
"""

import asyncio
import hashlib
import json
import logging
import os
import pathlib
import re
import shutil
import signal
import stat
import subprocess
import tempfile

from ..data import Sample

logger = logging.getLogger(__name__)

# Reuse this exact suffix on the Harbor side when running parity experiments.
ANSWER_INSTRUCTION = (
    "Solve the question using the provided attachments and available tools.\n"
    "Write your complete final answer to answer.txt in the working directory.\n"
    "Follow the question's requested format. For code-generation questions, "
    "include the complete executable code in answer.txt, not just a path to it.\n"
    "Do not ask for human assistance."
)


class NoSubmissionError(RuntimeError):
    """Codex completed successfully without a usable answer file."""


class CodexInfrastructureError(RuntimeError):
    """The attempt did not produce a valid execution result."""


class CodexInvalidEncryptedContentError(CodexInfrastructureError):
    """The predictor rejected encrypted content in the Codex session."""


def _has_invalid_encrypted_content(events_path: pathlib.Path) -> bool:
    with events_path.open(encoding="utf-8", errors="replace") as events:
        for line in events:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if (
                isinstance(event, dict)
                and event.get("type") in {"error", "turn.failed"}
                and "invalid_encrypted_content" in line
            ):
                return True
    return False


def _redact_config(value: str) -> str:
    key, _, _ = value.partition("=")
    if any(word in key.lower() for word in ("key", "token", "secret", "password", "authorization")):
        return key + "=<redacted>"
    return value


class CodexAgent:
    def __init__(
        self,
        *,
        model: str,
        files_dir: str | pathlib.Path,
        logs_dir: str | pathlib.Path,
        codex_bin: str = "codex",
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 3600,
        max_attempts: int = 1,
        attach_files: bool = True,
        reasoning_effort: str | None = None,
        web_search: str = "disabled",
        config_overrides: list[str] | None = None,
        full_access: bool = False,
        prompt_template: str | pathlib.Path | None = None,
        answer_file: str = "answer.txt",
        required_version: str | None = None,
        docker_image: str | None = None,
        docker_network: str | None = None,
        egress_socket: str | pathlib.Path | None = None,
        strict_failures: bool = False,
    ) -> None:
        self.docker_image = docker_image
        if egress_socket and (not docker_image or docker_network):
            raise ValueError("A private egress socket requires Docker and cannot be combined with a Docker network.")
        self.egress_socket = pathlib.Path(egress_socket).resolve(strict=True) if egress_socket else None
        if self.egress_socket and not self.egress_socket.is_socket():
            raise ValueError("Codex egress path must be a Unix socket.")
        self.docker_network = docker_network
        self.strict_failures = strict_failures
        executable = shutil.which("docker" if docker_image else codex_bin)
        if executable is None:
            raise ValueError("Codex CLI not found. Install @openai/codex or pass --codex-bin /path/to/codex.")
        try:
            version = subprocess.run(
                ([executable, "run", "--rm", "--pull=never", "--network=none", docker_image, "codex", "--version"]
                 if docker_image else [executable, "--version"]),
                capture_output=True, text=True, timeout=30, check=True
            ).stdout.strip()
        except subprocess.SubprocessError as exc:
            raise RuntimeError(f"Cannot run {codex_bin} --version: {exc}") from exc
        if timeout <= 0 or max_attempts < 1:
            raise ValueError("Codex timeout and max_attempts must be positive.")
        if required_version and version != f"codex-cli {required_version}":
            raise ValueError(f"Expected codex-cli {required_version}, got {version!r}")
        if pathlib.Path(answer_file).name != answer_file or answer_file in ("", ".", ".."):
            raise ValueError("answer_file must be a single filename")
        if any(not item.partition("=")[0].strip() or "=" not in item for item in config_overrides or []):
            raise ValueError("Each --codex-config must have the form KEY=VALUE.")
        self.executable = str(pathlib.Path(executable).absolute())
        self.model = model
        self.files_dir = pathlib.Path(files_dir).resolve()
        self.timeout = timeout
        self.max_attempts = max_attempts
        self.attach_files = attach_files
        self.full_access = full_access
        self.answer_file = answer_file
        self.prompt_template = pathlib.Path(prompt_template).read_text() if prompt_template else None
        self.config = ['approval_policy="never"', f"web_search={json.dumps(web_search)}"]
        if reasoning_effort is not None:
            self.config.append(f"model_reasoning_effort={json.dumps(reasoning_effort)}")

        self.env = os.environ.copy()
        # Explicit benchmark connection settings must override a user's login
        # provider. Credentials travel only through the subprocess environment.
        if api_key or base_url:
            key = api_key or self.env.get("CODEX_API_KEY") or self.env.get("OPENAI_API_KEY")
            if not key:
                raise ValueError("A custom Codex endpoint requires --api-key, PREDICT_LLM_API_KEY, OPENAI_API_KEY, or CODEX_API_KEY.")
            self.env["CODEX_API_KEY"] = key
            self.env["OPENAI_API_KEY"] = key
            self.config.extend([
                'model_provider="physcibench"',
                'model_providers.physcibench.name="PhySciBench"',
                f"model_providers.physcibench.base_url={json.dumps(base_url or 'https://api.openai.com/v1')}",
                'model_providers.physcibench.wire_api="responses"',
                'model_providers.physcibench.env_key="CODEX_API_KEY"',
            ])
        self.config.extend(config_overrides or [])
        logs_root = pathlib.Path(logs_dir).resolve()
        logs_root.mkdir(parents=True, exist_ok=True)
        self.logs_dir = pathlib.Path(tempfile.mkdtemp(prefix="run-", dir=logs_root))
        metadata = {
            "agent": "codex", "version": version, "model": model,
            "timeout": timeout, "max_attempts": max_attempts,
            "attach_files": attach_files, "full_access": full_access,
            "answer_file": answer_file,
            "config": [_redact_config(value) for value in self.config],
            "docker_image": docker_image, "docker_network": "none" if self.egress_socket else docker_network,
            "egress": "private_https_allowlist" if self.egress_socket else None,
            "strict_failures": strict_failures,
        }
        (self.logs_dir / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        logger.info("Codex %s; logs/workspaces: %s", version, self.logs_dir)

    def _prepare_workspace(self, sample: Sample, workspace: pathlib.Path) -> str:
        """Copy only referenced inputs, never the benchmark answer/rubrics."""
        attachments = []
        if self.attach_files:
            for filename in sample.files:
                if filename.startswith(("http://", "https://")):
                    attachments.append(filename)
                    continue
                relative = pathlib.Path(filename)
                source = (self.files_dir / relative).resolve()
                if relative.is_absolute() or ".." in relative.parts or not source.is_relative_to(self.files_dir):
                    raise ValueError(f"Unsafe attachment path: {filename}")
                if not source.is_file():
                    raise FileNotFoundError(f"Missing attachment: {filename}; run scripts/download.py --with-files.")
                target = workspace / "files" / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
                attachments.append("files/" + relative.as_posix())
        prompt = sample.raw_question
        if self.prompt_template is not None:
            attachment_lines = "\n".join(f"- `{name}`" for name in attachments)
            section = f"\nSupporting files:\n{attachment_lines}\n" if attachments else ""
            return self.prompt_template.format(
                attachment_section=section,
                question=prompt,
                attachments=attachment_lines,
            )
        if attachments:
            prompt += "\n\nAttachments (paths are relative to the working directory):\n"
            prompt += "\n".join(f"- {name}" for name in attachments)
        return prompt + "\n\n" + ANSWER_INSTRUCTION + "\n"

    async def _run(self, prompt: str, attempt_dir: pathlib.Path, workspace: pathlib.Path) -> str:
        command = [
            self.executable, "exec", "--skip-git-repo-check", "--model", self.model,
            "--json", "--output-last-message", str(attempt_dir / "final_message.txt"),
        ]
        if self.full_access:
            command.append("--dangerously-bypass-approvals-and-sandbox")
        else:
            command.extend(["--sandbox", "workspace-write"])
        for value in self.config:
            command.extend(["-c", value])
        command.append("-")
        container_name = None
        if self.docker_image:
            import uuid
            container_name = "physci-codex-" + uuid.uuid4().hex
            command[0] = "codex"
            command[command.index("--output-last-message") + 1] = "/workspace/.codex-final-message.txt"
            codex_home = "/run/physci-codex-home"
            docker = [self.executable, "run", "--init", "--pull=never", "-i",
                      "--name", container_name, "--cpus=1", "--memory=2048m", "--workdir=/workspace",
                      "--mount", f"type=bind,src={workspace},dst=/workspace",
                      "--tmpfs", f"{codex_home}:rw,exec,nosuid,nodev,mode=1777",
                      "-e", f"CODEX_HOME={codex_home}"]
            if self.docker_network or self.egress_socket:
                docker.extend(["--network", self.docker_network or "none", "--cap-drop=ALL",
                               "--security-opt=no-new-privileges", "--user", f"{os.getuid()}:{os.getgid()}",
                               "-e", f"HOME={codex_home}"])
            if self.egress_socket:
                docker.extend(["--mount", f"type=bind,src={self.egress_socket},dst=/run/physci-egress.sock,readonly",
                               "--entrypoint", "/usr/local/bin/agent-entrypoint.sh"])
                for key in ("http_proxy", "https_proxy", "all_proxy", "no_proxy"):
                    docker.extend(["-e", f"{key}=", "-e", f"{key.upper()}="])
            for name in ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL"):
                if name in self.env:
                    docker.extend(["-e", name])
            command = docker + [self.docker_image] + command
        with (attempt_dir / "events.jsonl").open("wb") as stdout, (attempt_dir / "stderr.log").open("wb") as stderr:
            process = await asyncio.create_subprocess_exec(
                *command, cwd=workspace, env=self.env, stdin=asyncio.subprocess.PIPE,
                stdout=stdout, stderr=stderr, start_new_session=(os.name == "posix"),
            )
            try:
                await asyncio.wait_for(process.communicate(prompt.encode("utf-8")), timeout=self.timeout)
            except BaseException:
                # Stop shell/tool descendants as well as the CLI on timeout or cancellation.
                try:
                    if os.name == "posix":
                        os.killpg(process.pid, signal.SIGKILL)
                    elif process.returncode is None:
                        process.kill()
                except ProcessLookupError:
                    pass
                await process.wait()
                raise
            finally:
                if container_name:
                    cleanup = await asyncio.create_subprocess_exec(self.executable, "rm", "-f", container_name,
                        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE)
                    try:
                        _, error = await asyncio.wait_for(cleanup.communicate(), 20)
                    except asyncio.TimeoutError as exc:
                        cleanup.kill()
                        await cleanup.wait()
                        raise CodexInfrastructureError("Docker container cleanup timed out.") from exc
                    if cleanup.returncode and b"No such container" not in error:
                        raise CodexInfrastructureError("Docker failed to remove the Codex container.")
        if process.returncode:
            if _has_invalid_encrypted_content(attempt_dir / "events.jsonl"):
                raise CodexInvalidEncryptedContentError(
                    "Predictor rejected encrypted content (invalid_encrypted_content)."
                )
            raise CodexInfrastructureError(
                f"Codex or Docker exited with code {process.returncode}; see {attempt_dir / 'stderr.log'}"
            )
        return self._read_submission(workspace / self.answer_file)

    @staticmethod
    def _read_submission(answer: pathlib.Path) -> str:
        limit = 4 * 1024 * 1024
        try:
            metadata = answer.lstat()
        except FileNotFoundError:
            raise NoSubmissionError(f"Codex did not produce {answer.name}.") from None
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_size > limit:
            raise NoSubmissionError("The submission must be a regular file of at most 4 MiB.")
        try:
            with answer.open("rb") as stream:
                content = stream.read(limit + 1)
            if len(content) > limit:
                raise NoSubmissionError("The submission exceeded the 4 MiB artifact limit.")
            response = content.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
        except UnicodeDecodeError:
            raise NoSubmissionError("The submission is not UTF-8.") from None
        if not response.strip():
            raise NoSubmissionError(f"Codex produced an empty {answer.name}.")
        return response

    async def predict(self, sample: Sample) -> str | None:
        digest = hashlib.sha256(sample.id.encode()).hexdigest()[:8]
        sample_name = re.sub(r"[^A-Za-z0-9_.-]", "_", sample.id)[:80] + "-" + digest
        attempt = 1
        attempt_limit = self.max_attempts
        while attempt <= attempt_limit:
            attempt_dir = self.logs_dir / sample_name / f"attempt-{attempt}"
            workspace = attempt_dir / "workspace"
            workspace.mkdir(parents=True)
            try:
                prompt = self._prepare_workspace(sample, workspace)
                (attempt_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
                return await self._run(prompt, attempt_dir, workspace)
            except (OSError, ValueError, RuntimeError, asyncio.TimeoutError) as exc:
                message = f"{type(exc).__name__}: {exc}"
                (attempt_dir / "error.txt").write_text(message, encoding="utf-8")
                logger.warning("Sample %s: Codex attempt %d/%d failed: %s", sample.id, attempt, attempt_limit, message)
                if self.strict_failures and attempt == 1 and isinstance(exc, CodexInvalidEncryptedContentError):
                    # A fresh process and workspace start a new provider session.
                    attempt_limit = max(attempt_limit, 2)
                elif self.strict_failures and not isinstance(exc, NoSubmissionError):
                    raise CodexInfrastructureError(
                        f"Codex execution failed for {sample.id}; see {attempt_dir / 'error.txt'}."
                    ) from exc
                if attempt < attempt_limit:
                    await asyncio.sleep(min(2 ** (attempt - 1), 30))
                attempt += 1
        return None
