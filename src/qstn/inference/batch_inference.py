"""Durable provider Batch jobs, independent of QSTN's immediate/local batching."""

import asyncio
import json
import math
import os
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from anthropic import AsyncAnthropic
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletion
from openai.types.completion import Completion

from ..logger import get_logger, tqdm_write
from .claude_batch import build_body as _claude_body  # noqa: F401
from .remote_inference import (
    _decode_chat_choice,
    _decode_completion_choice,
    _get_or_create_runner,
)

logger = get_logger(__name__)
_FORMAT_VERSION = 1
_MAX_REQUESTS = 50_000
_MAX_BYTES = 200_000_000
_CLAUDE_MAX_REQUESTS = 100_000
_CLAUDE_MAX_BYTES = 256_000_000
_TERMINAL = {"ended", "completed", "failed", "expired", "cancelled", "not_submitted"}


@dataclass(frozen=True)
class BatchSurveyJob:
    """Saved survey job handle; collection needs only ``job_file`` and an API client."""

    job_file: Path
    batch_ids: tuple[str, ...]


@dataclass(frozen=True)
class BatchSurveyStatus:
    """Aggregate progress with the individual provider statuses and remote job IDs."""

    total: int
    completed: int
    failed: int
    batches: tuple[dict[str, Any], ...]
    ready: bool


class BatchNotReadyError(RuntimeError):
    """Raised by nonblocking collection when a job is still processing."""

    def __init__(self, status: BatchSurveyStatus):
        """Initialize the pending-job error with its aggregate processing status."""
        self.status = status

        super().__init__(
            f"Provider Batch is still processing: {status.completed}/{status.total} completed, "
            f"{status.failed} failed. Collect later or use wait=True."
        )


class BatchJobError(RuntimeError):
    """Provider job failure or uncertain submission; saved work is never resubmitted."""


def _provider(client: AsyncOpenAI | AsyncAnthropic) -> str:
    if isinstance(client, AsyncAnthropic):
        return "anthropic"

    if isinstance(client, AsyncOpenAI):
        return "openai"

    raise TypeError("Batch requires an AsyncOpenAI or AsyncAnthropic client.")


def _validate_client(client: AsyncOpenAI | AsyncAnthropic) -> None:
    _provider(client)


def _validate_provider(client: AsyncOpenAI | AsyncAnthropic, manifest: dict[str, Any]) -> None:
    if _provider(client) != manifest.get("provider", "openai"):
        raise ValueError("Batch client does not match the provider saved in the job file.")


def _validate_poll_interval(poll_interval: float) -> None:
    if not math.isfinite(poll_interval) or poll_interval <= 0:
        raise ValueError("poll_interval must be a finite positive number of seconds.")


def _run(client: AsyncOpenAI | AsyncAnthropic, coro: Any) -> Any:
    try:
        future = _get_or_create_runner(client).submit(coro)
    except BaseException:
        coro.close()

        raise

    try:
        return future.result()
    except BaseException:
        future.cancel()

        raise


def _write(path: Path, manifest: dict[str, Any], *, create: bool = False) -> None:
    data = json.dumps(manifest, ensure_ascii=False, allow_nan=False)

    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)

    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())

        if create:
            # Link the complete temporary file atomically; fail if the destination exists.
            os.link(temporary, path)
        else:
            os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _load(job_file: str | Path) -> tuple[Path, dict[str, Any]]:
    path = Path(job_file)

    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))

        if manifest["format_version"] != _FORMAT_VERSION:
            raise ValueError("Unsupported Provider Batch job format version.")

        if not isinstance(manifest["requests"], list) or not isinstance(manifest["chunks"], list):
            raise ValueError("Invalid request/chunk data.")

        ids = [item["custom_id"] for item in manifest["requests"]]
        chunk_ids = [item for chunk in manifest["chunks"] for item in chunk["request_ids"]]

        if not ids or len(set(ids)) != len(ids) or sorted(ids) != sorted(chunk_ids):
            raise ValueError("Invalid or duplicate request/chunk mappings.")

        provider = manifest.get("provider", "openai")
        endpoints = {
            "openai": ("/v1/chat/completions", "/v1/completions"),
            "anthropic": ("/v1/messages",),
        }

        if manifest["endpoint"] not in endpoints.get(provider, ()):
            raise ValueError("Invalid Provider Batch endpoint.")

        if not isinstance(manifest["responses"], dict):
            raise ValueError("Invalid response data.")

        from ..prompt_builder import LLMPrompt
        from .batch_serialization import restore

        questionnaires = restore(manifest["questionnaires"])

        if not isinstance(questionnaires, list) or not questionnaires:
            raise ValueError("Invalid questionnaire snapshots.")

        if any(type(prompt) is not LLMPrompt or not len(prompt) for prompt in questionnaires):
            raise ValueError("Invalid questionnaire snapshots.")

        mappings = set()

        for request in manifest["requests"]:
            survey_id = request["survey_id"]

            if type(survey_id) is not int or not 0 <= survey_id < len(questionnaires):
                raise ValueError("Invalid survey mapping in Provider Batch job file.")

            item_id = restore(request["item_id"])

            if (survey_id, item_id) in mappings:
                raise ValueError("Duplicate question mapping in Provider Batch job file.")

            mappings.add((survey_id, item_id))

            if request["url"] != manifest["endpoint"] or not isinstance(request["body"], dict):
                raise ValueError("Invalid request body or endpoint.")

        if set(manifest["responses"]) - set(ids):
            raise ValueError("Unknown response ID in Provider Batch job file.")

        return path, manifest
    except (KeyError, TypeError, AttributeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid Provider Batch job file: {path}.") from exc


def _split(requests: list[dict[str, Any]], provider: str = "openai") -> list[dict[str, Any]]:
    chunks = []
    ids: list[str] = []
    # Include the enclosing requests object and separators for Claude's JSON body.
    size = len(b'{"requests":[]}') if provider == "anthropic" else 0
    initial_size = size
    max_bytes = _CLAUDE_MAX_BYTES if provider == "anthropic" else _MAX_BYTES
    max_requests = _CLAUDE_MAX_REQUESTS if provider == "anthropic" else _MAX_REQUESTS

    for request in requests:
        length = len(_line(request, provider))

        if length + initial_size > max_bytes:
            raise ValueError("One Batch request exceeds the provider file size limit.")

        if ids and (len(ids) >= max_requests or size + length > max_bytes):
            chunks.append({"request_ids": ids, "state": "prepared", "batch_id": None})
            ids, size = [], initial_size

        ids.append(request["custom_id"])
        size += length

    if ids:
        chunks.append({"request_ids": ids, "state": "prepared", "batch_id": None})

    return chunks


def _line(request: dict[str, Any], provider: str = "openai") -> bytes:
    wire = (
        {"custom_id": request["custom_id"], "params": request["body"]}
        if provider == "anthropic"
        else {key: request[key] for key in ("custom_id", "method", "url", "body")}
    )

    return (json.dumps(wire, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def _submit(
    client: AsyncOpenAI | AsyncAnthropic, job_file: str | Path, manifest: dict[str, Any]
) -> BatchSurveyJob:
    _validate_provider(client, manifest)

    if not manifest["requests"]:
        raise ValueError("Provider Batch requires a nonempty survey.")

    path = Path(job_file)
    manifest.update(
        format_version=_FORMAT_VERSION,
        job_id=uuid.uuid4().hex,
        chunks=_split(manifest["requests"], manifest.get("provider", "openai")),
        responses={},
    )

    _write(path, manifest, create=True)

    _run(client, _submit_async(client, path, manifest))

    return BatchSurveyJob(path, tuple(chunk["batch_id"] for chunk in manifest["chunks"]))


async def _submit_async(
    client: AsyncOpenAI | AsyncAnthropic, path: Path, manifest: dict[str, Any]
) -> None:
    try:
        await _submit_chunks_async(client, path, manifest)
    except BaseException:
        manifest["submission_interrupted"] = True
        _write(path, manifest)

        raise


async def _submit_chunks_async(
    client: AsyncOpenAI | AsyncAnthropic, path: Path, manifest: dict[str, Any]
) -> None:
    if manifest.get("provider") == "anthropic":
        from .claude_batch import submit_chunks

        await submit_chunks(client, path, manifest)

        return

    requests = {request["custom_id"]: request for request in manifest["requests"]}

    for index, chunk in enumerate(manifest["chunks"]):
        payload = b"".join(_line(requests[item]) for item in chunk["request_ids"])
        uploaded = await client.files.create(file=("survey.jsonl", payload), purpose="batch")

        chunk.update(input_file_id=uploaded.id, state="submitting")
        _write(path, manifest)

        # Persist intent first. Do not retry batch creation after an ambiguous transport error.

        try:
            batch = await client.with_options(max_retries=0).batches.create(
                input_file_id=uploaded.id,
                endpoint=manifest["endpoint"],
                completion_window="24h",
                metadata={"qstn_job_id": manifest["job_id"], "qstn_chunk": str(index)},
            )
        except Exception as exc:
            raise BatchJobError(
                f"Provider Batch submission interrupted. Job saved at {path}; check status "
                "to recover remote IDs before submitting any new work."
            ) from exc

        chunk.update(batch_id=batch.id, state=batch.status)
        _write(path, manifest)
        logger.info("Submitted Provider Batch %s; job file: %s", batch.id, path)


async def _recover(
    client: AsyncOpenAI | AsyncAnthropic, path: Path, manifest: dict[str, Any]
) -> None:
    if manifest.get("submission_interrupted"):
        for chunk in manifest["chunks"]:
            if chunk["state"] != "prepared":
                continue

            # These chunks never reached remote batch creation. Retain them as explicit
            # errors rather than losing successful chunks or submitting new paid work.

            for custom_id in chunk["request_ids"]:
                manifest["responses"][custom_id] = {
                    "custom_id": custom_id,
                    "error": {
                        "code": "not_submitted",
                        "message": "Submission stopped before this request was submitted.",
                    },
                }

            chunk.update(
                state="not_submitted",
                collected=True,
                counts={"completed": 0, "failed": len(chunk["request_ids"])},
            )

        _write(path, manifest)

    unknown = [
        chunk
        for chunk in manifest["chunks"]
        if chunk["batch_id"] is None and chunk["state"] != "not_submitted"
    ]

    if not unknown:
        return

    if manifest.get("provider") == "anthropic":
        raise BatchJobError(
            f"Cannot identify submitted Claude batch in {path}. No requests were resubmitted; "
            "inspect the provider dashboard and save the remote batch_id in the job file."
        )

    matches: dict[str, list[Any]] = {}

    async for batch in client.batches.list(limit=100):
        metadata = batch.metadata or {}

        if metadata.get("qstn_job_id") == manifest["job_id"]:
            matches.setdefault(metadata.get("qstn_chunk"), []).append(batch)

    for index, chunk in enumerate(manifest["chunks"]):
        if chunk["batch_id"] is not None or chunk["state"] == "not_submitted":
            continue

        found = matches.get(str(index), [])

        if len(found) != 1:
            raise BatchJobError(
                f"Cannot identify submitted batch chunk {index} in {path}. "
                "No requests were resubmitted; inspect the provider dashboard."
            )

        chunk.update(batch_id=found[0].id, state=found[0].status)
        _write(path, manifest)


async def _status_async(
    client: AsyncOpenAI | AsyncAnthropic, path: Path, manifest: dict[str, Any]
) -> BatchSurveyStatus:
    await _recover(client, path, manifest)

    completed = failed = 0
    statuses = []

    for chunk in manifest["chunks"]:
        if not chunk.get("collected"):
            if manifest.get("provider") == "anthropic":
                from .claude_batch import update_status

                await update_status(client, chunk)
            else:
                batch = await client.batches.retrieve(chunk["batch_id"])
                chunk.update(
                    state=batch.status,
                    output_file_id=batch.output_file_id,
                    error_file_id=batch.error_file_id,
                    errors=batch.errors.model_dump() if batch.errors else None,
                    counts=batch.request_counts.model_dump() if batch.request_counts else {},
                )
            _write(path, manifest)

        counts = chunk.get("counts", {})
        completed += counts.get("completed", 0)
        failed += counts.get("failed", 0)
        statuses.append({"batch_id": chunk["batch_id"], "status": chunk["state"]})

    return BatchSurveyStatus(
        total=len(manifest["requests"]),
        completed=completed,
        failed=failed,
        batches=tuple(statuses),
        ready=all(chunk["state"] in _TERMINAL for chunk in manifest["chunks"]),
    )


def _status(client: AsyncOpenAI | AsyncAnthropic, job_file: str | Path) -> BatchSurveyStatus:
    _validate_client(client)
    path, manifest = _load(job_file)
    _validate_provider(client, manifest)

    return _run(client, _status_async(client, path, manifest))


async def _collect_async(
    client: AsyncOpenAI | AsyncAnthropic,
    path: Path,
    manifest: dict[str, Any],
    wait: bool,
    poll_interval: float,
    print_progress: bool,
) -> dict[str, Any]:
    while True:
        status = await _status_async(client, path, manifest)

        if print_progress:
            tqdm_write(
                f"Provider Batch: {status.completed}/{status.total} completed, "
                f"{status.failed} failed; {status.batches}"
            )

        # Save terminal chunks immediately, even while other chunks are running.

        for chunk in manifest["chunks"]:
            if chunk["state"] not in _TERMINAL or chunk.get("collected"):
                continue

            records = {}
            expected_ids = set(chunk["request_ids"])

            if manifest.get("provider") == "anthropic":
                from .claude_batch import collect_records

                records = await collect_records(client, chunk)

            for file_id in (chunk.get("output_file_id"), chunk.get("error_file_id")):
                if not file_id:
                    continue

                content = await client.files.content(file_id)

                for line in content.text.splitlines():
                    if not line.strip():
                        continue

                    try:
                        record = json.loads(line)
                        custom_id = record["custom_id"]

                        if custom_id not in expected_ids or custom_id in records:
                            raise ValueError("Unknown or duplicate response custom_id.")

                        records[custom_id] = record
                    except (KeyError, TypeError, json.JSONDecodeError) as exc:
                        raise ValueError("Invalid Provider Batch response record.") from exc

            manifest["responses"].update(records)
            chunk["collected"] = True
            _write(path, manifest)

        failed_chunks = [c for c in manifest["chunks"] if c["state"] == "failed"]

        if failed_chunks:
            raise BatchJobError(
                f"Batch job validation failed: {[c.get('errors') for c in failed_chunks]}. "
                f"Downloaded results are retained in {path}."
            )

        if status.ready:
            return manifest

        if not wait:
            raise BatchNotReadyError(status)

        await asyncio.sleep(poll_interval)


def _collect(
    client: AsyncOpenAI | AsyncAnthropic,
    job_file: str | Path,
    wait: bool,
    poll_interval: float,
    print_progress: bool,
) -> dict[str, Any]:
    _validate_client(client)
    _validate_poll_interval(poll_interval)
    path, manifest = _load(job_file)
    _validate_provider(client, manifest)

    return _run(client, _collect_async(client, path, manifest, wait, poll_interval, print_progress))


def _decode_response(
    record: dict[str, Any], inference_mode: str, logprobs: bool, patterns: list[tuple[str, str]]
) -> tuple[Any, Any, Any]:
    if "result" in record:
        from .claude_batch import decode_response

        return decode_response(record)

    response = record.get("response")

    if record.get("error") or not response or response.get("status_code") != 200:
        detail = record.get("error") or (response or {}).get("body") or "Missing response"

        raise ValueError(str(detail))

    body = response["body"]

    if inference_mode == "completion":
        choice = Completion.model_validate(body).choices[0]

        return _decode_completion_choice(choice, logprobs, patterns)

    choice = ChatCompletion.model_validate(body).choices[0]

    return _decode_chat_choice(choice, logprobs, patterns)


def _normalize_logprobs(
    record: dict[str, Any],
    inference_mode: str,
    config: Any,
    patterns: list[tuple[str, str]],
    space_char: str,
) -> dict[str, float]:
    """Select answer-token probabilities in the shape expected by QSTN's parsers."""
    choice = record["response"]["body"]["choices"][0]

    if inference_mode == "completion":
        payload = choice["logprobs"]
        tokens = payload["tokens"]
        positions = payload["top_logprobs"]
    else:
        entries = choice["logprobs"]["content"]
        tokens = [entry["token"] for entry in entries]
        positions = [
            {top["token"]: top["logprob"] for top in entry["top_logprobs"]} for entry in entries
        ]

    offset = 0
    text = "".join(tokens)
    start, end = patterns[0]

    if config.ignore_reasoning and end and end in text:
        boundary = text.index(end) + len(end)
        cursor = 0

        for token in tokens:
            cursor += len(token)

            if cursor <= boundary or not text[boundary:cursor].strip():
                offset += 1
            else:
                break
    elif config.ignore_reasoning and start and start in text:
        return {}

    try:
        selected = positions[offset + config.token_position] or {}
    except IndexError:
        return {}

    return {token.lstrip(space_char).lstrip(): value for token, value in selected.items()}
