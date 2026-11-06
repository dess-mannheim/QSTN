"""OpenAI Batch workflows with provider calls mocked; no paid requests."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pandas as pd
import pytest
from openai import AsyncOpenAI

from qstn import survey_manager as sm
from qstn.inference import batch_inference as batch, remote_inference
from qstn.inference.batch_serialization import restore, snapshot
from qstn.inference.multimodal import AudioInput, VideoInput
from qstn.inference.response_generation import (
    ChoiceResponseGenerationMethod,
    JSONReasoningResponseGenerationMethod,
    JSONSingleResponseGenerationMethod,
    JSONVerbalizedDistribution,
    LogprobResponseGenerationMethod,
)
from qstn.parser.llm_answer_parser import parse_json
from qstn.prompt_builder import LLMPrompt
from qstn.utilities.survey_objects import AnswerOptions, AnswerTexts


class _Counts(SimpleNamespace):
    def model_dump(self):
        return vars(self)


@pytest.fixture
def provider(monkeypatch):
    client = AsyncOpenAI(api_key="test-only")
    state = SimpleNamespace(
        files={}, jobs=[], status="completed", transform=lambda records: records
    )

    async def upload(file, purpose):
        assert purpose == "batch"
        file_id = f"input-{len(state.files)}"
        state.files[file_id] = [json.loads(line) for line in file[1].splitlines()]

        return SimpleNamespace(id=file_id)

    async def create(**kwargs):
        job = SimpleNamespace(id=f"batch-{len(state.jobs)}", status="validating", **kwargs)
        state.jobs.append(job)

        return job

    async def retrieve(job_id):
        job = next(job for job in state.jobs if job.id == job_id)

        return SimpleNamespace(
            id=job_id,
            status=state.status,
            output_file_id=f"output-{job_id}",
            error_file_id=None,
            errors=None,
            request_counts=_Counts(
                total=len(state.files[job.input_file_id]), completed=2, failed=0
            ),
        )

    async def content(file_id):
        job_id = file_id.removeprefix("output-")
        job = next(job for job in state.jobs if job.id == job_id)
        records = []

        for request in state.files[job.input_file_id]:
            mode = request["url"]
            answer = json.dumps({"answer": request["custom_id"]})
            choice = {"index": 0, "finish_reason": "stop", "logprobs": None}

            if mode == "/v1/completions":
                choice["text"] = answer
            else:
                choice["message"] = {"role": "assistant", "content": answer}

            records.append(
                {
                    "custom_id": request["custom_id"],
                    "response": {
                        "status_code": 200,
                        "body": {
                            "id": "response",
                            "created": 0,
                            "model": "test-model",
                            "object": (
                                "text_completion"
                                if mode == "/v1/completions"
                                else "chat.completion"
                            ),
                            "choices": [choice],
                        },
                    },
                    "error": None,
                }
            )

        return SimpleNamespace(text="\n".join(map(json.dumps, state.transform(records))))

    async def listing(**kwargs):
        for job in state.jobs:
            yield job

    monkeypatch.setattr(
        client,
        "files",
        SimpleNamespace(
            create=AsyncMock(side_effect=upload), content=AsyncMock(side_effect=content)
        ),
    )
    monkeypatch.setattr(
        client,
        "batches",
        SimpleNamespace(
            create=AsyncMock(side_effect=create),
            retrieve=AsyncMock(side_effect=retrieve),
            list=listing,
        ),
    )
    monkeypatch.setattr(client, "with_options", lambda **kwargs: client)

    yield client, state
    remote_inference._shutdown_all_client_loop_runners()
    asyncio.run(client.close())


@pytest.fixture
def prompt():
    return LLMPrompt(
        pd.DataFrame(
            [
                {"questionnaire_item_id": 1, "question_content": "First?"},
                {"questionnaire_item_id": "two", "question_content": "Second?"},
            ]
        ),
        questionnaire_name="test-survey",
    )


def test_collect_in_new_session_restores_prompt_and_order(provider, prompt, tmp_path):
    client, state = provider
    path = tmp_path / "job.json"

    sm.submit_survey_single_item_batch(client, prompt, "test-model", path)

    state.transform = lambda records: records[::-1]
    remote_inference._shutdown_all_client_loop_runners()
    del prompt

    results = sm.collect_survey_batch_results(client, path, print_progress=False)

    assert list(results[0].results) == [1, "two"]
    assert results[0].questionnaire.questionnaire_name == "test-survey"
    assert "First?" in results[0].get_questions_transcript()
    assert len(next(iter(parse_json(results).values()))) == 2

    client.files.content.reset_mock()
    client.batches.retrieve.reset_mock()

    assert (
        sm.collect_survey_batch_results(client, path, print_progress=False)[0].results
        == results[0].results
    )

    client.files.content.assert_not_called()
    client.batches.retrieve.assert_not_called()

    assert client.batches.create.await_count == 1


@pytest.mark.parametrize("conduct", [sm.conduct_survey_single_item, sm.conduct_survey_battery])
def test_conduct_waiting_interface(provider, prompt, tmp_path, conduct):
    client, _ = provider

    results = conduct(
        client,
        prompt,
        "test-model",
        execution_mode="batch",
        job_file=tmp_path / "job.json",
        print_progress=False,
    )

    assert len(results) == 1
    assert len(results[0].results) == (1 if conduct == sm.conduct_survey_battery else 2)


def test_pending_collection_and_status(provider, prompt, tmp_path):
    client, state = provider
    path = tmp_path / "job.json"

    sm.submit_survey_single_item_batch(client, prompt, "test-model", path)

    state.status = "in_progress"

    with pytest.raises(batch.BatchNotReadyError) as caught:
        sm.collect_survey_batch_results(client, path, print_progress=False)

    assert caught.value.status.total == 2
    assert not sm.get_survey_batch_status(client, path).ready

    state.status = "completed"

    assert len(sm.collect_survey_batch_results(client, path, print_progress=False)) == 1


def test_wait_polls_without_resubmitting(provider, prompt, tmp_path, monkeypatch):
    client, state = provider
    path = tmp_path / "job.json"

    sm.submit_survey_single_item_batch(client, prompt, "test-model", path)

    state.status = "in_progress"

    async def sleep(interval):
        assert interval == 0.1
        state.status = "completed"

    monkeypatch.setattr(batch.asyncio, "sleep", sleep)

    sm.collect_survey_batch_results(
        client, path, wait=True, poll_interval=0.1, print_progress=False
    )

    assert client.batches.create.await_count == 1


@pytest.mark.parametrize("terminal", ["completed", "expired", "cancelled"])
def test_partial_results_keep_errors_and_successes(provider, prompt, tmp_path, terminal):
    client, state = provider
    path = tmp_path / "job.json"

    sm.submit_survey_single_item_batch(client, prompt, "test-model", path)

    state.status = terminal
    state.transform = lambda records: records[:1]

    with pytest.warns(RuntimeWarning, match="1 OpenAI Batch requests failed"):
        results = sm.collect_survey_batch_results(client, path, print_progress=False)

    assert not results[0].results[1].llm_response.startswith("Error:")
    assert results[0].results["two"].llm_response.startswith("Error:")
    assert "missing_response" in path.read_text()


def test_provider_error_response(provider, prompt, tmp_path):
    client, state = provider
    path = tmp_path / "job.json"

    sm.submit_survey_single_item_batch(client, prompt, "test-model", path)

    def fail(records):
        records[0] = {
            "custom_id": records[0]["custom_id"],
            "error": {"code": "batch_expired", "message": "Expired"},
            "response": None,
        }

        return records

    state.transform = fail

    with pytest.warns(RuntimeWarning):
        results = sm.collect_survey_batch_results(client, path, print_progress=False)

    assert "batch_expired" in results[0].results[1].llm_response
    assert results[0].results[1].reasoning is None


@pytest.mark.parametrize("kind", ["duplicate", "unknown"])
def test_invalid_response_mapping(provider, prompt, tmp_path, kind):
    client, state = provider
    path = tmp_path / "job.json"

    sm.submit_survey_single_item_batch(client, prompt, "test-model", path)

    def corrupt(records):
        if kind == "duplicate":
            return records + records[:1]

        records[0]["custom_id"] = "unknown"

        return records

    state.transform = corrupt

    with pytest.raises(ValueError, match="Unknown or duplicate"):
        sm.collect_survey_batch_results(client, path, print_progress=False)


def test_split_by_count_and_collect_all(provider, prompt, tmp_path, monkeypatch):
    client, _ = provider
    monkeypatch.setattr(batch, "_MAX_REQUESTS", 1)
    path = tmp_path / "job.json"

    job = sm.submit_survey_single_item_batch(client, prompt, "test-model", path)

    assert len(job.batch_ids) == 2
    assert len(sm.collect_survey_batch_results(client, path, print_progress=False)[0].results) == 2


def test_split_byte_boundaries(monkeypatch):
    requests = [
        {"custom_id": str(i), "method": "POST", "url": "/v1/completions", "body": {"prompt": "ä"}}
        for i in range(2)
    ]
    size = len(batch._line(requests[0]))
    monkeypatch.setattr(batch, "_MAX_BYTES", size)

    assert len(batch._split(requests)) == 2

    monkeypatch.setattr(batch, "_MAX_BYTES", size - 1)

    with pytest.raises(ValueError, match="exceeds"):
        batch._split(requests)


def test_ambiguous_submission_recovers_remote_id(provider, prompt, tmp_path):
    client, state = provider
    create = client.batches.create.side_effect

    async def ambiguous(**kwargs):
        await create(**kwargs)

        raise ConnectionError("response lost")

    client.batches.create.side_effect = ambiguous
    path = tmp_path / "job.json"

    with pytest.raises(batch.BatchJobError, match="interrupted"):
        sm.submit_survey_single_item_batch(client, prompt, "test-model", path)

    assert json.loads(path.read_text())["chunks"][0]["batch_id"] is None

    results = sm.collect_survey_batch_results(client, path, print_progress=False)

    assert len(results) == 1
    assert len(state.jobs) == 1


def test_unrecoverable_submission_does_not_retry(provider, prompt, tmp_path):
    client, _ = provider
    client.batches.create.side_effect = ConnectionError("lost")
    path = tmp_path / "job.json"

    with pytest.raises(batch.BatchJobError):
        sm.submit_survey_single_item_batch(client, prompt, "test-model", path)

    with pytest.raises(batch.BatchJobError, match="Cannot identify"):
        sm.get_survey_batch_status(client, path)

    assert client.batches.create.await_count == 1


def test_overwrite_protected(provider, prompt, tmp_path):
    client, _ = provider
    path = tmp_path / "job.json"

    sm.submit_survey_single_item_batch(client, prompt, "test-model", path)

    before = path.read_bytes()

    with pytest.raises(FileExistsError):
        sm.submit_survey_single_item_batch(client, prompt, "test-model", path)

    assert path.read_bytes() == before
    assert client.batches.create.await_count == 1


@pytest.mark.parametrize(
    "method",
    [
        JSONSingleResponseGenerationMethod(),
        JSONReasoningResponseGenerationMethod(),
        JSONVerbalizedDistribution(),
        LogprobResponseGenerationMethod(),
        ChoiceResponseGenerationMethod(constrain_output=False),
    ],
)
def test_snapshot_roundtrip_preserves_prepared_state(prompt, method):
    prompt.prepare_prompt(
        answer_options=AnswerOptions(
            AnswerTexts(["low", "high"], indices=["1", "3"], only_scale=True),
            from_to_scale=True,
            response_generation_method=method,
        )
    )
    prompt.set_base_model_prompt_template(user_prefix="User:", assistant_prefix="Assistant:")
    encoded = snapshot(prompt)
    decoded = restore(json.loads(json.dumps(encoded)))

    assert snapshot(decoded) == encoded
    assert type(decoded.get_question(0).answer_options.response_generation_method) is type(method)


def test_completion_seed_and_prompt_parity(provider, prompt, tmp_path):
    client, state = provider
    prompt.set_base_model_prompt_template(user_prefix="User:", assistant_prefix="Assistant:")
    path = tmp_path / "job.json"

    sm.submit_survey_single_item_batch(
        client, prompt, "test-model", path, seed=7, inference_mode="completion"
    )

    requests = next(iter(state.files.values()))

    assert all(item["body"]["seed"] == requests[0]["body"]["seed"] for item in requests)
    assert "User:" in requests[0]["body"]["prompt"]
    assert len(sm.collect_survey_batch_results(client, path, print_progress=False)[0].results) == 2


def test_image_snapshot_survives_local_file_removal(provider, prompt, tmp_path):
    client, _ = provider
    image = tmp_path / "image.png"
    image.write_bytes(b"test-image")
    prompt.add_image(image)
    path = tmp_path / "job.json"

    sm.submit_survey_single_item_batch(client, prompt, "test-model", path)

    image.unlink()

    results = sm.collect_survey_batch_results(client, path, print_progress=False)

    assert results[0].questionnaire.get_images()[0].source.startswith("data:image/png;base64,")


@pytest.mark.parametrize(
    "media", [AudioInput("data:audio/wav;base64,YQ=="), VideoInput("data:video/mp4;base64,YQ==")]
)
def test_reject_unsupported_media_before_upload(provider, prompt, tmp_path, media):
    client, _ = provider
    prompt.add_media(media)

    with pytest.raises(ValueError, match="text and image"):
        sm.submit_survey_single_item_batch(client, prompt, "test-model", tmp_path / "job.json")

    client.files.create.assert_not_called()


def test_reject_custom_prompt_before_upload(provider, prompt, tmp_path):
    client, _ = provider

    class CustomPrompt(LLMPrompt):
        pass

    prompt.__class__ = CustomPrompt

    with pytest.raises(TypeError, match="CustomPrompt"):
        sm.submit_survey_single_item_batch(client, prompt, "test-model", tmp_path / "job.json")

    client.files.create.assert_not_called()


def test_reject_stream_and_choice_before_upload(provider, prompt, tmp_path):
    client, _ = provider

    with pytest.raises(ValueError, match="streaming"):
        sm.submit_survey_single_item_batch(
            client, prompt, "test-model", tmp_path / "job.json", stream=True
        )

    prompt.prepare_prompt(
        answer_options=AnswerOptions(
            AnswerTexts(["yes", "no"]), response_generation_method=ChoiceResponseGenerationMethod()
        )
    )

    with pytest.raises(ValueError, match="Constrained choice"):
        sm.submit_survey_single_item_batch(client, prompt, "test-model", tmp_path / "job.json")

    client.files.create.assert_not_called()


def test_invalid_version_and_execution_settings(provider, prompt, tmp_path):
    client, _ = provider
    path = tmp_path / "job.json"

    sm.submit_survey_single_item_batch(client, prompt, "test-model", path)

    manifest = json.loads(path.read_text())
    manifest["format_version"] = 100
    path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="version"):
        sm.collect_survey_batch_results(client, path)

    with pytest.raises(ValueError, match="job_file is required"):
        sm.conduct_survey_single_item(client, prompt, execution_mode="batch")

    with pytest.raises(ValueError, match="intermediate"):
        sm.conduct_survey_battery(
            client, prompt, execution_mode="batch", job_file=path, n_save_step=1
        )


def test_battery_json_parser_restores_prepared_schema(provider, prompt, tmp_path):
    client, state = provider
    prompt.prepare_prompt(
        answer_options=AnswerOptions(
            AnswerTexts(["yes", "no"]),
            response_generation_method=JSONSingleResponseGenerationMethod(),
        )
    )
    path = tmp_path / "job.json"

    sm.submit_survey_battery_batch(client, prompt, "test-model", path, item_separator=" | ")

    def reply(records):
        records[0]["response"]["body"]["choices"][0]["message"]["content"] = json.dumps(
            {"First?": {"answer": "yes"}, "Second?": {"answer": "no"}}
        )

        return records

    state.transform = reply

    results = sm.collect_survey_batch_results(client, path, print_progress=False)

    frame = next(iter(parse_json(results).values()))

    assert list(frame["answer"]) == ["yes", "no"]
    assert list(frame["questionnaire_item_id"]) == [1, "two"]
    assert " | " in results[0].results[-1].question


def test_logprob_and_reasoning_decoding(provider, prompt, tmp_path):
    from qstn.parser.llm_answer_parser import parse_logprobs

    client, state = provider
    prompt.prepare_prompt(
        answer_options=AnswerOptions(
            AnswerTexts(["A", "B"]), response_generation_method=LogprobResponseGenerationMethod()
        )
    )
    path = tmp_path / "job.json"

    sm.submit_survey_single_item_batch(client, prompt, "test-model", path)

    def reply(records):
        for record in records:
            choice = record["response"]["body"]["choices"][0]
            choice["message"].update(content="A", reasoning_content="Think carefully")
            choice["logprobs"] = {
                "content": [
                    {
                        "token": "A",
                        "logprob": -0.1,
                        "bytes": [65],
                        "top_logprobs": [
                            {"token": "A", "logprob": -0.1, "bytes": [65]},
                            {"token": "B", "logprob": -2.0, "bytes": [66]},
                        ],
                    }
                ]
            }

        return records

    state.transform = reply

    results = sm.collect_survey_batch_results(client, path, print_progress=False)

    assert results[0].results[1].reasoning == "Think carefully"
    assert results[0].results[1].logprobs == {"A": -0.1, "B": -2.0}
    assert len(next(iter(parse_logprobs(results).values()))) == 2


def test_request_parity_for_unequal_surveys(provider, prompt, tmp_path):
    from qstn.inference.remote_inference import (
        _build_chat_request,
        _create_structured_params,
        _update_logprob_kwargs,
    )
    from qstn.utilities.utils import generate_seeds

    client, state = provider
    prompt.prepare_prompt(
        answer_options=AnswerOptions(
            AnswerTexts(["yes", "no"]),
            response_generation_method=JSONReasoningResponseGenerationMethod(),
        )
    )
    short = prompt.duplicate()
    short._questions = short._questions[:1]
    prompts = [prompt, short]

    sm.submit_survey_single_item_batch(
        client, prompts, "test-model", tmp_path / "job.json", seed=13, temperature=0.5
    )

    actual = [r["body"] for r in next(iter(state.files.values()))]
    expected = []

    for step in range(2):
        current = sm._get_current_batch(prompts, step)
        systems, user_prompts, _, methods = sm._prepare_single_item_batch(current, step)
        schemas = _create_structured_params(len(methods), methods)
        kwargs = {"temperature": 0.5}
        _update_logprob_kwargs(methods, kwargs)

        for system, user, method, schema, seed in zip(
            systems, user_prompts, methods, schemas, generate_seeds(13, len(current))
        ):
            expected.append(
                _build_chat_request(
                    "test-model",
                    [{"role": "system", "content": system}, {"role": "user", "content": user}],
                    seed,
                    schema,
                    method,
                    **kwargs,
                )
            )

    assert actual == expected


def test_job_validation_failure_preserves_manifest(provider, prompt, tmp_path):
    client, state = provider
    path = tmp_path / "job.json"

    sm.submit_survey_single_item_batch(client, prompt, "test-model", path)

    state.status = "failed"

    with pytest.raises(batch.BatchJobError, match="validation failed"):
        sm.collect_survey_batch_results(client, path, print_progress=False)

    assert path.is_file()


def test_corrupt_manifest_mapping_rejected_before_network(provider, prompt, tmp_path):
    client, _ = provider
    path = tmp_path / "job.json"

    sm.submit_survey_single_item_batch(client, prompt, "test-model", path)

    manifest = json.loads(path.read_text())
    manifest["requests"][0]["survey_id"] = -1
    path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="survey mapping"):
        sm.collect_survey_batch_results(client, path, print_progress=False)

    client.batches.retrieve.assert_not_called()


def test_invalid_settings_do_not_submit(provider, prompt, tmp_path):
    client, _ = provider
    path = tmp_path / "job.json"

    with pytest.raises(ValueError, match="poll_interval"):
        sm.conduct_survey_single_item(
            client,
            prompt,
            "test-model",
            execution_mode="batch",
            job_file=path,
            poll_interval=0,
        )

    with pytest.raises(TypeError, match="AsyncOpenAI"):
        sm.submit_survey_single_item_batch(object(), prompt, "test-model", path)

    with pytest.raises(ValueError, match="nonempty"):
        sm.submit_survey_single_item_batch(client, LLMPrompt(), "test-model", path)

    assert not path.exists()

    client.files.create.assert_not_called()


def test_interrupted_wait_cancels_only_local_polling(monkeypatch):
    from concurrent.futures import Future

    future = Future()

    def interrupted():
        raise KeyboardInterrupt()

    monkeypatch.setattr(future, "result", interrupted)

    class Runner:
        def submit(self, coro):
            coro.close()

            return future

    monkeypatch.setattr(batch, "_get_or_create_runner", lambda _: Runner())

    async def sample():
        return None

    with pytest.raises(KeyboardInterrupt):
        batch._run(None, sample())

    assert future.cancelled()


def test_completion_logprobs_use_endpoint_parameters(provider, prompt, tmp_path):
    client, state = provider
    prompt.prepare_prompt(
        answer_options=AnswerOptions(
            AnswerTexts(["A", "B"]),
            response_generation_method=LogprobResponseGenerationMethod(top_logprobs=2),
        )
    )
    path = tmp_path / "job.json"

    sm.submit_survey_single_item_batch(
        client, prompt, "test-model", path, inference_mode="completion"
    )

    assert all(
        r["body"]["logprobs"] == 2 and "top_logprobs" not in r["body"]
        for r in next(iter(state.files.values()))
    )

    def reply(records):
        for record in records:
            choice = record["response"]["body"]["choices"][0]
            choice.update(
                text="A",
                logprobs={
                    "tokens": ["A"],
                    "token_logprobs": [-0.1],
                    "top_logprobs": [{"A": -0.1, "B": -2.0}],
                    "text_offset": [0],
                },
            )

        return records

    state.transform = reply

    results = sm.collect_survey_batch_results(client, path, print_progress=False)

    assert results[0].results[1].logprobs == {"A": -0.1, "B": -2.0}


def test_logprob_position_skips_inline_reasoning():
    config = LogprobResponseGenerationMethod(token_position=0)
    tokens = ["<think>", "thinking", "</think>", " ", "A", "B"]
    record = {
        "response": {
            "body": {
                "choices": [
                    {
                        "logprobs": {
                            "content": [
                                {
                                    "token": token,
                                    "top_logprobs": [{"token": token, "logprob": -0.1}],
                                }
                                for token in tokens
                            ]
                        }
                    }
                ]
            }
        }
    }

    assert batch._normalize_logprobs(record, "chat", config, [("<think>", "</think>")], "Ġ") == {
        "A": -0.1
    }

    config.token_position = 1

    assert batch._normalize_logprobs(record, "chat", config, [("<think>", "</think>")], "Ġ") == {
        "B": -0.1
    }


def test_all_chunk_responses_and_usage_are_cached(provider, prompt, tmp_path):
    client, state = provider
    path = tmp_path / "job.json"

    sm.submit_survey_single_item_batch(client, prompt, "test-model", path)

    def usage(records):
        for record in records:
            record["response"]["body"]["usage"] = {
                "prompt_tokens": 20,
                "completion_tokens": 5,
                "total_tokens": 25,
            }

        return records

    state.transform = usage

    sm.collect_survey_batch_results(client, path, print_progress=False)

    assert all(
        r["response"]["body"]["usage"]["total_tokens"] == 25
        for r in json.loads(path.read_text())["responses"].values()
    )


def test_snapshot_rejects_unknown_class_tag():
    with pytest.raises(ValueError, match="snapshot type"):
        restore({"type": "os.system", "state": {}})


def test_interrupted_multichunk_submission_keeps_unsubmitted_items(
    provider, prompt, tmp_path, monkeypatch
):
    client, state = provider
    monkeypatch.setattr(batch, "_MAX_REQUESTS", 1)
    path = tmp_path / "job.json"
    upload = client.files.create.side_effect

    async def fail_second_upload(**kwargs):
        if state.jobs:
            raise ConnectionError("upload interrupted")

        return await upload(**kwargs)

    client.files.create.side_effect = fail_second_upload

    with pytest.raises(ConnectionError):
        sm.submit_survey_single_item_batch(client, prompt, "test-model", path)

    with pytest.warns(RuntimeWarning, match="1 OpenAI Batch requests failed"):
        results = sm.collect_survey_batch_results(client, path, print_progress=False)

    assert not results[0].results[1].llm_response.startswith("Error:")
    assert "not_submitted" in results[0].results["two"].llm_response
    assert client.batches.create.await_count == 1


def test_stream_in_extra_body_rejected_before_upload(provider, prompt, tmp_path):
    client, _ = provider

    with pytest.raises(ValueError, match="streaming"):
        sm.submit_survey_single_item_batch(
            client, prompt, "test-model", tmp_path / "job.json", extra_body={"stream": True}
        )

    client.files.create.assert_not_called()


@pytest.mark.parametrize("conduct", [sm.conduct_survey_single_item, sm.conduct_survey_battery])
def test_removed_execution_alias_rejected_before_submission(provider, prompt, tmp_path, conduct):
    client, _ = provider
    path = tmp_path / "job.json"

    with pytest.raises(ValueError, match="execution_mode must be"):
        conduct(client, prompt, "test-model", execution_mode="openai_batch", job_file=path)

    assert not path.exists()
    client.files.create.assert_not_called()
