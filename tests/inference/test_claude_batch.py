"""Shared deferred API with Claude provider calls mocked; no paid requests."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pandas as pd
import pytest
from anthropic import AsyncAnthropic
from openai import AsyncOpenAI

from qstn import survey_manager as sm
from qstn.inference import batch_inference as batch, remote_inference
from qstn.inference.claude_batch import build_body
from qstn.inference.response_generation import (
    JSONSingleResponseGenerationMethod,
    LogprobResponseGenerationMethod,
)
from qstn.parser.llm_answer_parser import parse_json
from qstn.prompt_builder import LLMPrompt
from qstn.utilities.survey_objects import AnswerOptions, AnswerTexts


@pytest.fixture
def prompt():
    return LLMPrompt(
        pd.DataFrame(
            [
                {"questionnaire_item_id": 1, "question_content": "First?"},
                {"questionnaire_item_id": "two", "question_content": "Second?"},
            ]
        ),
        questionnaire_name="claude-survey",
    )


@pytest.fixture
def provider(monkeypatch):
    client = AsyncAnthropic(api_key="test-only")
    state = SimpleNamespace(requests=[], status="ended", records=None)

    async def create(requests):
        state.requests = requests

        return SimpleNamespace(id="claude-batch", processing_status="in_progress")

    async def retrieve(batch_id):
        assert batch_id == "claude-batch"

        return SimpleNamespace(
            processing_status=state.status,
            request_counts=SimpleNamespace(
                succeeded=len(state.requests) if state.status == "ended" else 0,
                errored=0,
                canceled=0,
                expired=0,
            ),
        )

    async def results(batch_id):
        async def records():
            values = state.records

            if values is None:
                values = [
                    {
                        "custom_id": request["custom_id"],
                        "result": {
                            "type": "succeeded",
                            "message": {
                                "content": [
                                    {"type": "thinking", "thinking": "Reasoning"},
                                    {"type": "text", "text": '{"answer":"yes"}'},
                                ],
                                "usage": {"input_tokens": 20, "output_tokens": 5},
                            },
                        },
                    }
                    for request in reversed(state.requests)
                ]

            for value in values:
                yield SimpleNamespace(model_dump=lambda mode, value=value: value)

        return records()

    api = SimpleNamespace(
        create=AsyncMock(side_effect=create),
        retrieve=AsyncMock(side_effect=retrieve),
        results=AsyncMock(side_effect=results),
    )
    monkeypatch.setattr(client.messages, "batches", api)
    monkeypatch.setattr(client, "with_options", lambda **kwargs: client)

    yield client, state

    remote_inference._shutdown_all_client_loop_runners()
    asyncio.run(client.close())


def test_shared_api_restores_results_and_caches_usage(provider, prompt, tmp_path):
    client, state = provider
    path = tmp_path / "job.json"
    job = sm.submit_survey_single_item_batch(client, prompt, "claude-test", path)

    assert job.batch_ids == ("claude-batch",)
    assert "seed" not in state.requests[0]["params"]
    assert state.requests[0]["params"]["max_tokens"] == 1024

    remote_inference._shutdown_all_client_loop_runners()
    status = sm.get_survey_batch_status(client, path)
    results = sm.collect_survey_batch_results(client, path, print_progress=False)

    assert status.ready and status.completed == 2
    assert list(results[0].results) == [1, "two"]
    assert results[0].results[1].reasoning == "Reasoning"
    assert results[0].results["two"].llm_response == '{"answer":"yes"}'
    assert all(
        record["result"]["message"]["usage"]["input_tokens"] == 20
        for record in json.loads(path.read_text())["responses"].values()
    )

    sm.collect_survey_batch_results(client, path, print_progress=False)

    assert client.messages.batches.results.await_count == 1


def test_pending_and_conduct_execution(provider, prompt, tmp_path):
    client, state = provider
    path = tmp_path / "pending.json"
    sm.submit_survey_battery_batch(client, prompt, "claude-test", path)
    state.status = "in_progress"

    with pytest.raises(batch.BatchNotReadyError) as exc:
        sm.collect_survey_batch_results(client, path, print_progress=False)

    assert exc.value.status.total == 1

    state.status = "ended"
    results = sm.conduct_survey_single_item(
        client,
        prompt,
        "claude-test",
        execution_mode="batch",
        job_file=tmp_path / "conduct.json",
        print_progress=False,
    )

    assert len(results[0].results) == 2


@pytest.mark.parametrize("kind", ["errored", "expired", "canceled", "missing"])
def test_partial_failure(provider, prompt, tmp_path, kind):
    client, state = provider
    path = tmp_path / "job.json"
    sm.submit_survey_single_item_batch(client, prompt, "claude-test", path)
    state.records = (
        []
        if kind == "missing"
        else [{"custom_id": state.requests[0]["custom_id"], "result": {"type": kind}}]
    )

    with pytest.warns(RuntimeWarning, match="2 Claude Batch requests failed"):
        results = sm.collect_survey_batch_results(client, path, print_progress=False)

    assert all(result.llm_response.startswith("Error:") for result in results[0].results.values())


@pytest.mark.parametrize("kind", ["duplicate", "unknown"])
def test_invalid_mapping(provider, prompt, tmp_path, kind):
    client, state = provider
    path = tmp_path / "job.json"
    sm.submit_survey_single_item_batch(client, prompt, "claude-test", path)
    record = {"custom_id": state.requests[0]["custom_id"], "result": {"type": "expired"}}
    state.records = [record, record] if kind == "duplicate" else [{**record, "custom_id": "bad"}]

    with pytest.raises(ValueError, match="Unknown or duplicate"):
        sm.collect_survey_batch_results(client, path, print_progress=False)


def test_json_schema_and_parser(provider, prompt, tmp_path):
    client, state = provider
    prompt.prepare_prompt(
        answer_options=AnswerOptions(
            AnswerTexts(["yes", "no"]),
            response_generation_method=JSONSingleResponseGenerationMethod(),
        )
    )
    path = tmp_path / "job.json"
    sm.submit_survey_single_item_batch(client, prompt, "claude-test", path, max_tokens=300)
    params = state.requests[0]["params"]

    assert params["output_config"]["format"]["type"] == "json_schema"
    assert "response_format" not in params
    assert params["max_tokens"] == 300

    results = sm.collect_survey_batch_results(client, path, print_progress=False)

    assert list(next(iter(parse_json(results).values()))["answer"]) == ["yes", "yes"]


def test_reject_unsupported_before_submission(provider, prompt, tmp_path):
    client, _ = provider
    path = tmp_path / "job.json"

    with pytest.raises(ValueError, match="chat"):
        sm.submit_survey_single_item_batch(
            client, prompt, "claude-test", path, inference_mode="completion"
        )

    prompt.prepare_prompt(
        answer_options=AnswerOptions(
            AnswerTexts(["A", "B"]), response_generation_method=LogprobResponseGenerationMethod()
        )
    )

    with pytest.raises(ValueError, match="logprobs"):
        sm.submit_survey_single_item_batch(client, prompt, "claude-test", path)

    assert not path.exists()
    client.messages.batches.create.assert_not_called()


def test_ambiguous_submission_never_retried(provider, prompt, tmp_path):
    client, _ = provider
    path = tmp_path / "job.json"
    client.messages.batches.create.side_effect = ConnectionError("lost response")

    with pytest.raises(batch.BatchJobError, match="interrupted"):
        sm.submit_survey_single_item_batch(client, prompt, "claude-test", path)

    with pytest.raises(batch.BatchJobError, match="Cannot identify"):
        sm.get_survey_batch_status(client, path)

    assert client.messages.batches.create.await_count == 1


def test_wrong_provider_rejected_before_network(provider, prompt, tmp_path):
    client, _ = provider
    path = tmp_path / "job.json"
    sm.submit_survey_single_item_batch(client, prompt, "claude-test", path)
    other = AsyncOpenAI(api_key="test-only")

    try:
        with pytest.raises(ValueError, match="does not match"):
            sm.get_survey_batch_status(other, path)
    finally:
        asyncio.run(other.close())


def test_image_and_parameter_translation():
    body = build_body(
        {
            "model": "claude-test",
            "seed": 12,
            "stop": "END",
            "max_completion_tokens": 42,
            "messages": [
                {"role": "system", "content": "Be helpful"},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Look"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,YQ=="}},
                        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                    ],
                },
            ],
        }
    )

    assert body["system"] == "Be helpful"
    assert body["max_tokens"] == 42
    assert body["stop_sequences"] == ["END"]
    blocks = body["messages"][0]["content"]

    assert blocks[1]["source"] == {"type": "base64", "media_type": "image/png", "data": "YQ=="}
    assert blocks[2]["source"]["type"] == "url"


def test_claude_chunk_limits(monkeypatch):
    requests = [
        {"custom_id": str(index), "body": {"model": "claude-test", "messages": []}}
        for index in range(3)
    ]
    monkeypatch.setattr(batch, "_CLAUDE_MAX_REQUESTS", 2)

    assert [len(chunk["request_ids"]) for chunk in batch._split(requests, "anthropic")] == [2, 1]

    size = len(batch._line(requests[0], "anthropic")) + len(b'{"requests":[]}')
    monkeypatch.setattr(batch, "_CLAUDE_MAX_BYTES", size)

    assert len(batch._split(requests, "anthropic")) == 3

    monkeypatch.setattr(batch, "_CLAUDE_MAX_BYTES", size - 1)

    with pytest.raises(ValueError, match="exceeds"):
        batch._split(requests, "anthropic")
