"""Claude Message Batches transport and request conversion for deferred surveys."""

from pathlib import Path
from typing import Any

from anthropic import AsyncAnthropic


def build_body(body: dict[str, Any]) -> dict[str, Any]:
    """Translate prepared chat parameters into a Claude Messages request.

    Args:
        body: Prepared OpenAI-shaped chat request, including QSTN response constraints.

    Returns:
        Claude Messages parameters with a default output budget of 1024 tokens.

    Raises:
        ValueError: If parameters or media cannot be represented by Claude.
    """
    params = dict(body)
    params.pop("seed", None)  # Claude has no deterministic seed parameter.
    params.pop("stream", None)

    unsupported = {
        "logprobs",
        "top_logprobs",
        "n",
        "frequency_penalty",
        "presence_penalty",
        "logit_bias",
        "tools",
        "tool_choice",
    } & params.keys()

    if unsupported:
        raise ValueError(
            f"Claude Batch does not support these survey options: {sorted(unsupported)}."
        )

    params.setdefault("max_tokens", params.pop("max_completion_tokens", 1024))

    if "stop" in params:
        stop = params.pop("stop")
        params["stop_sequences"] = [stop] if isinstance(stop, str) else stop

    response_format = params.pop("response_format", None)

    if response_format:
        if response_format.get("type") != "json_schema":
            raise ValueError("Claude Batch requires a JSON schema for constrained JSON output.")

        config = dict(params.get("output_config", {}))
        config["format"] = {
            "type": "json_schema",
            "schema": response_format["json_schema"]["schema"],
        }
        params["output_config"] = config

    messages = []

    for message in params["messages"]:
        if message["role"] == "system":
            if "system" in params:
                raise ValueError("Provide the Claude system message through the questionnaire.")

            params["system"] = message["content"]

            continue

        content = message["content"]

        if isinstance(content, list):
            blocks = []

            for block in content:
                if block["type"] == "text":
                    blocks.append(block)
                elif block["type"] == "image_url":
                    url = block["image_url"]["url"]

                    if url.startswith("data:"):
                        header, data = url.split(",", 1)

                        if not header.endswith(";base64"):
                            raise ValueError(
                                "Claude images must use base64 data URLs or HTTPS URLs."
                            )

                        source = {"type": "base64", "media_type": header[5:-7], "data": data}
                    else:
                        source = {"type": "url", "url": url}

                    blocks.append({"type": "image", "source": source})
                else:
                    raise ValueError(f"Unsupported Claude content block: {block['type']}.")

            content = blocks

        messages.append({"role": message["role"], "content": content})

    params["messages"] = messages

    return params


async def submit_chunks(client: AsyncAnthropic, path: Path, manifest: dict[str, Any]) -> None:
    """Submit saved chunks once, persisting intent before each paid creation call."""
    from .batch_inference import BatchJobError, _write

    requests = {request["custom_id"]: request for request in manifest["requests"]}

    for chunk in manifest["chunks"]:
        payload = [
            {"custom_id": key, "params": requests[key]["body"]} for key in chunk["request_ids"]
        ]
        chunk["state"] = "submitting"
        _write(path, manifest)

        try:
            batch = await client.with_options(max_retries=0).messages.batches.create(
                requests=payload
            )
        except Exception as exc:
            raise BatchJobError(
                f"Claude Batch submission interrupted. Job saved at {path}; inspect the provider "
                "dashboard before submitting new work."
            ) from exc

        chunk.update(batch_id=batch.id, state=batch.processing_status)
        _write(path, manifest)


async def update_status(client: AsyncAnthropic, chunk: dict[str, Any]) -> None:
    """Normalize Claude batch progress into the shared completed and failed counts."""
    batch = await client.messages.batches.retrieve(chunk["batch_id"])
    counts = batch.request_counts
    chunk.update(
        state=batch.processing_status,
        counts={
            "completed": counts.succeeded,
            "failed": counts.errored + counts.canceled + counts.expired,
        },
    )


async def collect_records(client: AsyncAnthropic, chunk: dict[str, Any]) -> dict[str, Any]:
    """Download results and reject ambiguous mappings before caching a completed chunk."""
    records = {}
    expected = set(chunk["request_ids"])

    async for result in await client.messages.batches.results(chunk["batch_id"]):
        record = result.model_dump(mode="json")
        key = record["custom_id"]

        if key not in expected or key in records:
            raise ValueError("Unknown or duplicate response custom_id.")

        records[key] = record

    return records


def decode_response(record: dict[str, Any]) -> tuple[str, None, str | None]:
    """Decode Claude text and thinking blocks, reporting individual request failures."""
    result = record["result"]

    if result["type"] != "succeeded":
        raise ValueError(str(result))

    message = result["message"]

    if message.get("stop_reason") == "refusal":
        raise ValueError("Claude refused this request.")

    text = []
    thinking = []

    for block in message["content"]:
        if block["type"] == "text":
            text.append(block["text"])
        elif block["type"] == "thinking":
            thinking.append(block["thinking"])

    if not text:
        raise ValueError("Claude returned no text response.")

    return "".join(text), None, "\n".join(thinking) or None
