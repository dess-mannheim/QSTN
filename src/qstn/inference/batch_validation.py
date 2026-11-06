"""Validation for deferred survey batches, independent of survey orchestration."""

from pathlib import Path
from typing import Any

from anthropic import AsyncAnthropic
from openai import AsyncOpenAI

from ..prompt_builder import LLMPrompt
from . import batch_inference as provider_batch
from .multimodal import PromptContent, validate_text_only_completion_prompts
from .response_generation import LogprobResponseGenerationMethod, ResponseGenerationMethod
from .utils import InferenceMode


def validate_inputs(
    model: AsyncOpenAI | AsyncAnthropic,
    questionnaires: list[LLMPrompt],
    client_model_name: str,
    inference_mode: InferenceMode,
    generation_kwargs: dict[str, Any],
) -> tuple[list[LLMPrompt], InferenceMode]:
    """Validate submission inputs before preparing or uploading provider batch requests.

    Args:
        model: Client used to access the provider's Batch API.
        questionnaires: Questionnaires normalized by the survey manager.
        client_model_name: Model selected for remote inference.
        inference_mode: Requested chat or text completion mode.
        generation_kwargs: Endpoint parameters to check for unsupported settings.

    Returns:
        Validated questionnaires and inference mode.

    Raises:
        TypeError: If the client is not an AsyncOpenAI or AsyncAnthropic client.
        ValueError: If the model, mode, settings, or questionnaire inputs are unsupported.
    """

    from .multimodal import AudioInput, VideoInput
    from .utils import validate_inference_mode

    provider_batch._validate_client(model)
    inference_mode = validate_inference_mode(inference_mode)

    if provider_batch._provider(model) == "anthropic" and inference_mode != "chat":
        raise ValueError("Claude Batch supports chat inference only.")

    if not client_model_name:
        raise ValueError("client_model_name is required for provider batch.")

    if generation_kwargs.get("stream"):
        raise ValueError("provider batch does not support streaming.")

    transport_settings = {"extra_headers", "extra_query", "timeout"} & generation_kwargs.keys()

    if transport_settings:
        raise ValueError(
            f"Configure SDK transport settings on the client, not Batch request bodies: "
            f"{sorted(transport_settings)}."
        )

    if not questionnaires or any(not len(prompt) for prompt in questionnaires):
        raise ValueError("provider batch requires nonempty questionnaires.")

    for questionnaire in questionnaires:
        media = (*questionnaire._media, *(m for v in questionnaire._item_media.values() for m in v))

        if any(isinstance(m, (AudioInput, VideoInput)) for m in media):
            raise ValueError("provider batch surveys currently support text and image inputs only.")

    return questionnaires, inference_mode


def validate_step(
    inference_mode: InferenceMode,
    prompts: list[PromptContent],
    methods: list[ResponseGenerationMethod | None],
    logprob_config: LogprobResponseGenerationMethod | None,
) -> None:
    """Check prepared prompts and response methods for provider batch compatibility.

    Args:
        inference_mode: Validated chat or text completion mode.
        prompts: Prepared requests for one survey step.
        methods: Response-generation methods materialized for that step.
        logprob_config: Logprob settings applied to the step, if any.

    Raises:
        ValueError: If completion inputs, response constraints, or logprobs are unsupported.
    """

    from .remote_inference import _validate_completion_response_generation_method
    from .response_generation import ChoiceResponseGenerationMethod

    validate_text_only_completion_prompts(inference_mode, prompts)

    if inference_mode == "completion":
        _validate_completion_response_generation_method(methods)

        if logprob_config and not 0 <= logprob_config.top_logprobs <= 5:
            raise ValueError("OpenAI completions support at most 5 top logprobs.")

    for method in methods:
        if isinstance(method, ChoiceResponseGenerationMethod) and method.constrain_output:
            raise ValueError(
                "Constrained choice output uses vLLM extensions, unsupported by provider batch. "
                "Use JSON output or set constrain_output=False."
            )


def validate_body(body: dict[str, Any]) -> None:
    """Validate the final request body after merging SDK extra_body settings.

    Args:
        body: Complete endpoint request body to validate before submission.

    Raises:
        ValueError: If streaming or vLLM-specific structured output is requested.
    """

    if body.get("stream"):
        raise ValueError("provider batch does not support streaming.")

    if "structured_outputs" in body:
        raise ValueError("vLLM structured_outputs are unsupported by provider batch.")


def validate_execution(
    execution_mode: str,
    job_file: str | Path | None,
    n_save_step: int | None,
    intermediate_save_file: str | None,
    poll_interval: float,
) -> None:
    """Validate orchestration settings before preparing or submitting a batch.

    Args:
        execution_mode: Immediate inference or deferred batch execution.
        job_file: Durable job path required for deferred execution.
        n_save_step: Immediate-mode intermediate save interval.
        intermediate_save_file: Immediate-mode intermediate result destination.
        poll_interval: Positive finite seconds between batch status checks.

    Raises:
        ValueError: If execution, persistence, or polling settings are invalid.
    """

    if execution_mode not in ("immediate", "batch"):
        raise ValueError("execution_mode must be 'immediate' or 'batch'.")

    if execution_mode == "batch":
        if job_file is None:
            raise ValueError("job_file is required for deferred batch execution.")

        if n_save_step is not None or intermediate_save_file is not None:
            raise ValueError("provider batch uses job_file instead of intermediate save settings.")

        provider_batch._validate_poll_interval(poll_interval)
    elif job_file is not None:
        raise ValueError("job_file is only used with deferred batch execution.")
