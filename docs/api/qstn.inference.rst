Inference & Guided Decoding
===========================

Dynamic Pydantic
--------------------------------------------

.. automodule:: qstn.inference.dynamic_pydantic
   :members:
   :undoc-members:
   :show-inheritance:

Response Generation Methods
-----------------------------------------------

.. automodule:: qstn.inference.response_generation
   :members:
   :undoc-members:
   :show-inheritance:


Inference
--------------------------------------------

.. automodule:: qstn.inference.survey_inference
   :members:
   :undoc-members:
   :show-inheritance:


.. automodule:: qstn.inference.local_inference
   :members:
   :undoc-members:
   :show-inheritance:


.. automodule:: qstn.inference.remote_inference
   :members:
   :undoc-members:
   :show-inheritance:


Deferred Batch Jobs
--------------------------------------------

Deferred provider jobs are distinct from local inference batches. Survey submission
and collection helpers are documented in ``qstn.survey_manager``. The same methods
support OpenAI and Claude: ``submit_survey_single_item_batch``,
``submit_survey_battery_batch``, ``get_survey_batch_status``, and
``collect_survey_batch_results``. Routing follows the client passed as ``model``:
``AsyncOpenAI`` selects OpenAI, and ``AsyncAnthropic`` selects Claude.
``client_model_name`` selects the provider's model.

For example, using an existing prepared questionnaire ``prompt``::

    from anthropic import AsyncAnthropic
    from qstn.survey_manager import (
        submit_survey_single_item_batch,
        collect_survey_batch_results,
    )

    client = AsyncAnthropic()  # reads ANTHROPIC_API_KEY
    job = submit_survey_single_item_batch(
        client, prompt, "claude-sonnet-4-6", "claude-job.json", max_tokens=1024
    )
    # Collect later, including from a fresh Python session.
    results = collect_survey_batch_results(client, job.job_file, wait=True)

Use ``AsyncOpenAI()`` and an OpenAI model name with these same methods for OpenAI.
The blocking ``conduct_survey_single_item`` and ``conduct_survey_battery`` helpers
also accept ``execution_mode="batch"`` with a new ``job_file``.

Claude supports chat, text and image inputs, JSON schema constraints on compatible
models, and thinking output. Its output budget defaults to ``max_tokens=1024``;
set this explicitly for longer answers. Claude has no seed parameter, so QSTN's
``seed`` argument is ignored. Completion mode, logprobs, and constrained choice
methods are rejected before submission. The scope here is deferred batches;
immediate Claude inference is not provided by these helpers.

Jobs retain provider identity, request mappings, raw responses and usage. Failed,
expired, canceled, or missing responses become explicit error answers alongside
successful results. Collection caches completed chunks and never resubmits work.
If Claude creation has an ambiguous transport failure, inspect the provider
Console and save the corresponding ``batch_id`` into the affected job-file chunk
before collecting. Claude has no batch metadata for automatic identification;
QSTN raises ``BatchJobError`` rather than guessing or issuing another paid request.

Provider details: `Claude batch processing
<https://platform.claude.com/docs/en/build-with-claude/batch-processing>`_ and
`structured outputs
<https://platform.claude.com/docs/en/build-with-claude/structured-outputs>`_.

.. automodule:: qstn.inference.batch_inference
   :members:
   :show-inheritance:
