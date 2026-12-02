"""Explicit JSON snapshots for built-in OpenAI Batch questionnaire objects."""

from typing import Any

import numpy as np


def _types() -> dict[str, type]:
    # Import lazily to avoid the prompt-builder / inference import cycle.
    from ..prompt_builder import BaseModelPromptTemplate, LLMPrompt
    from ..utilities.survey_objects import AnswerOptions, AnswerTexts, QuestionnaireItem
    from .multimodal import ImageInput
    from .response_generation import (
        ChoiceResponseGenerationMethod,
        Constraints,
        JSONItem,
        JSONObject,
        JSONReasoningResponseGenerationMethod,
        JSONResponseGenerationMethod,
        JSONSingleResponseGenerationMethod,
        JSONVerbalizedDistribution,
        LogprobResponseGenerationMethod,
    )

    classes = (
        LLMPrompt,
        BaseModelPromptTemplate,
        QuestionnaireItem,
        AnswerOptions,
        AnswerTexts,
        ImageInput,
        Constraints,
        JSONItem,
        JSONObject,
        JSONResponseGenerationMethod,
        JSONSingleResponseGenerationMethod,
        JSONReasoningResponseGenerationMethod,
        JSONVerbalizedDistribution,
        ChoiceResponseGenerationMethod,
        LogprobResponseGenerationMethod,
    )

    return {cls.__name__: cls for cls in classes}


def snapshot(value: Any) -> Any:
    """Encode built-in questionnaire state without pickling or executing custom classes.

    Args:
        value: A built-in questionnaire object or supported data container.

    Returns:
        JSON-compatible snapshot with explicit type and container tags.

    Raises:
        TypeError: If the value contains an unsupported type or subclass.
    """

    if isinstance(value, np.generic):
        value = value.item()

    if value is None or type(value) in (str, int, float, bool):
        return value

    if type(value) is list:
        return [snapshot(item) for item in value]

    if type(value) is tuple:
        return {"type": "tuple", "items": [snapshot(item) for item in value]}

    if type(value) is dict:
        return {"type": "dict", "items": [[snapshot(k), snapshot(v)] for k, v in value.items()]}

    types = _types()
    name = type(value).__name__

    if types.get(name) is not type(value):
        raise TypeError(f"OpenAI Batch cannot persist unsupported type: {type(value).__name__}.")

    state = vars(value)

    if name == "ImageInput":
        state = {"source": value.to_url(), "label": value.label}

    return {"type": name, "state": snapshot(state)}


def restore(value: Any) -> Any:
    """Restore a snapshot using only an explicit registry of built-in classes.

    Args:
        value: JSON data produced by :func:`snapshot`.

    Returns:
        Restored object, preserving materialized response-generation state.

    Raises:
        ValueError: If a type or container tag is invalid.
    """

    if isinstance(value, list):
        return [restore(item) for item in value]

    if not isinstance(value, dict):
        return value

    name = value.get("type")

    if name == "tuple":
        return tuple(restore(item) for item in value["items"])

    if name == "dict":
        return {restore(k): restore(v) for k, v in value["items"]}

    cls = _types().get(name)

    if cls is None:
        raise ValueError(f"Unsupported OpenAI Batch snapshot type: {name!r}.")

    state = restore(value["state"])

    if not isinstance(state, dict):
        raise ValueError("Object snapshot state must be a dictionary.")

    if name == "ImageInput":
        return cls(**state)

    # Constructors would reformat prepared schemas/options or reload source files.

    instance = object.__new__(cls)
    instance.__dict__.update(state)

    return instance
