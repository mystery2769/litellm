"""
Test for response_format to text.format conversion in completion -> responses bridge
"""

import pytest

from litellm.completion_extras.litellm_responses_transformation.transformation import (
    LiteLLMResponsesTransformationHandler,
)
from litellm.llms.azure_ai.common_utils import AZURE_ENTRA_LITELLM_PARAM_KEYS


def test_transform_response_format_to_text_format_json_schema():
    """Test conversion of response_format with json_schema to text.format"""
    handler = LiteLLMResponsesTransformationHandler()

    # Chat Completion format
    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "person_schema",
            "schema": {
                "type": "object",
                "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
                "required": ["name", "age"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    }

    # Convert to Responses API format
    result = handler._transform_response_format_to_text_format(response_format)

    # Verify conversion
    assert result is not None
    assert "format" in result
    assert result["format"]["type"] == "json_schema"
    assert result["format"]["name"] == "person_schema"
    assert result["format"]["strict"] is True
    assert "schema" in result["format"]
    assert result["format"]["schema"]["type"] == "object"
    assert "properties" in result["format"]["schema"]


def test_transform_response_format_to_text_format_json_object():
    """Test conversion of response_format with json_object to text.format"""
    handler = LiteLLMResponsesTransformationHandler()

    response_format = {"type": "json_object"}

    result = handler._transform_response_format_to_text_format(response_format)

    assert result is not None
    assert "format" in result
    assert result["format"]["type"] == "json_object"


def test_transform_response_format_to_text_format_text():
    """Test conversion of response_format with text to text.format"""
    handler = LiteLLMResponsesTransformationHandler()

    response_format = {"type": "text"}

    result = handler._transform_response_format_to_text_format(response_format)

    assert result is not None
    assert "format" in result
    assert result["format"]["type"] == "text"


def test_transform_response_format_to_text_format_none():
    """Test that None input returns None"""
    handler = LiteLLMResponsesTransformationHandler()

    result = handler._transform_response_format_to_text_format(None)

    assert result is None


def test_transform_request_with_response_format():
    """Test that transform_request correctly handles response_format parameter"""
    handler = LiteLLMResponsesTransformationHandler()

    messages = [
        {"role": "user", "content": "Extract person info: John Doe, 30 years old"}
    ]

    optional_params = {
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "person_schema",
                "schema": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "age": {"type": "integer"},
                    },
                    "required": ["name", "age"],
                    "additionalProperties": False,
                },
                "strict": True,
            },
        }
    }

    litellm_params = {}
    headers = {}

    # Mock logging object
    class MockLoggingObj:
        pass

    litellm_logging_obj = MockLoggingObj()

    result = handler.transform_request(
        model="o3-pro",
        messages=messages,
        optional_params=optional_params,
        litellm_params=litellm_params,
        headers=headers,
        litellm_logging_obj=litellm_logging_obj,
    )

    # Verify that text parameter was set with converted format
    assert "text" in result
    assert result["text"] is not None
    assert "format" in result["text"]
    assert result["text"]["format"]["type"] == "json_schema"
    assert result["text"]["format"]["name"] == "person_schema"
    assert "schema" in result["text"]["format"]


def test_transform_request_includes_extra_headers():
    """Test that transform_request forwards headers as extra_headers for upstream call."""
    handler = LiteLLMResponsesTransformationHandler()
    messages = [{"role": "user", "content": "Hello"}]
    optional_params = {}
    litellm_params = {}

    class MockLoggingObj:
        pass

    headers = {"cf-aig-authorization": "secret-token"}
    result = handler.transform_request(
        model="gpt-5-pro",
        messages=messages,
        optional_params=optional_params,
        litellm_params=litellm_params,
        headers=headers,
        litellm_logging_obj=MockLoggingObj(),
    )
    assert result.get("extra_headers") == headers


def test_transform_request_strips_internal_metadata_to_litellm_metadata():
    handler = LiteLLMResponsesTransformationHandler()
    messages = [{"role": "user", "content": "Hello"}]
    optional_params = {}
    litellm_params = {
        "metadata": {"user_api_key_auth": {"id": "abc"}},
        "litellm_metadata": {"trace_id": "trace-1"},
        "api_key": "sk-test",
    }

    class MockLoggingObj:
        pass

    result = handler.transform_request(
        model="gpt-5-pro",
        messages=messages,
        optional_params=optional_params,
        litellm_params=litellm_params,
        headers={},
        litellm_logging_obj=MockLoggingObj(),
    )

    assert "metadata" not in result
    assert result["litellm_metadata"]["user_api_key_auth"]["id"] == "abc"
    assert result["litellm_metadata"]["trace_id"] == "trace-1"


def test_transform_request_preserves_user_metadata():
    handler = LiteLLMResponsesTransformationHandler()
    messages = [{"role": "user", "content": "Hello"}]
    optional_params = {"metadata": {"customer_id": "cust-123"}}
    litellm_params = {"metadata": {"internal_key": "secret"}}

    class MockLoggingObj:
        pass

    result = handler.transform_request(
        model="gpt-5-pro",
        messages=messages,
        optional_params=optional_params,
        litellm_params=litellm_params,
        headers={},
        litellm_logging_obj=MockLoggingObj(),
    )

    assert result["metadata"] == {"customer_id": "cust-123"}
    assert "internal_key" not in result["metadata"]
    assert result["litellm_metadata"]["internal_key"] == "secret"


def test_transform_request_drops_user_metadata_with_additional_drop_params():
    from litellm.utils import get_optional_params

    handler = LiteLLMResponsesTransformationHandler()
    messages = [{"role": "user", "content": "Hello"}]
    optional_params = get_optional_params(
        model="gpt-4o",
        messages=messages,
        metadata={"customer_id": "cust-123"},
        additional_drop_params=["metadata"],
        custom_llm_provider="openai",
    )
    litellm_params = {"metadata": {"internal_key": "secret"}}

    class MockLoggingObj:
        pass

    result = handler.transform_request(
        model="gpt-4o",
        messages=messages,
        optional_params=optional_params,
        litellm_params=litellm_params,
        headers={},
        litellm_logging_obj=MockLoggingObj(),
    )

    assert "metadata" not in result
    assert result["litellm_metadata"]["internal_key"] == "secret"


def test_translate_responses_chunk_passthrough_chat_completion_chunk():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )

    chat_chunk = {
        "id": "chatcmpl-cache-passthrough",
        "object": "chat.completion.chunk",
        "created": 1779104834,
        "model": "gpt-5.4",
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": "Hi! How can I help?"},
                "finish_reason": None,
            }
        ],
    }

    result = OpenAiResponsesToChatCompletionStreamIterator.translate_responses_chunk_to_openai_stream(
        chat_chunk
    )

    assert result.choices[0].delta.content == "Hi! How can I help?"
    assert result.choices[0].finish_reason is None


class _MockLoggingObj:
    pass


def _azure_entra_extra_body() -> dict[str, str]:
    return {key: f"<{key}>" for key in AZURE_ENTRA_LITELLM_PARAM_KEYS}


@pytest.mark.parametrize(
    ("model", "litellm_params"),
    [
        ("gpt-5.4", {"custom_llm_provider": "azure"}),
        ("gpt-5.4", {"custom_llm_provider": "azure_ai"}),
        ("azure/gpt-5.4", {}),
        ("azure_ai/gpt-5.4", {}),
    ],
)
def test_transform_request_strips_azure_entra_auth_keys_from_extra_body(model, litellm_params):
    handler = LiteLLMResponsesTransformationHandler()
    optional_extra_body = {**_azure_entra_extra_body(), "custom_key": "from_request"}
    deployment_extra_body = {**_azure_entra_extra_body(), "deployment_key": "kept"}
    optional_params = {"extra_body": optional_extra_body}
    request_litellm_params = {**litellm_params, "extra_body": deployment_extra_body}

    result = handler.transform_request(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        optional_params=optional_params,
        litellm_params=request_litellm_params,
        headers={},
        litellm_logging_obj=_MockLoggingObj(),
    )

    assert result["extra_body"] == {"deployment_key": "kept", "custom_key": "from_request"}
    assert optional_extra_body == {**_azure_entra_extra_body(), "custom_key": "from_request"}
    assert deployment_extra_body == {**_azure_entra_extra_body(), "deployment_key": "kept"}
    assert optional_params["extra_body"] is optional_extra_body
    assert request_litellm_params["extra_body"] is deployment_extra_body


def test_transform_request_keeps_azure_auth_keys_in_extra_body_for_openai():
    handler = LiteLLMResponsesTransformationHandler()
    extra_body = {"azure_ad_token": "<azure_ad_token>", "custom_key": "kept"}

    result = handler.transform_request(
        model="gpt-5.4",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={"extra_body": dict(extra_body)},
        litellm_params={"custom_llm_provider": "openai", "extra_body": dict(extra_body)},
        headers={},
        litellm_logging_obj=_MockLoggingObj(),
    )

    assert result["extra_body"] == extra_body


def test_transform_request_omits_extra_body_when_only_azure_ad_token_remains():
    handler = LiteLLMResponsesTransformationHandler()

    result = handler.transform_request(
        model="gpt-5.4",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={"extra_body": {"azure_ad_token": "<azure_ad_token>"}},
        litellm_params={
            "custom_llm_provider": "azure",
            "extra_body": {"azure_ad_token": "<azure_ad_token>"},
        },
        headers={},
        litellm_logging_obj=_MockLoggingObj(),
    )

    assert "extra_body" not in result


def test_transform_request_keeps_top_level_azure_auth_fields():
    handler = LiteLLMResponsesTransformationHandler()
    litellm_params = {
        "custom_llm_provider": "azure",
        "azure_ad_token": "<azure_ad_token>",
        "tenant_id": "<tenant_id>",
        "client_id": "<client_id>",
        "client_secret": "<client_secret>",
        "extra_body": {"azure_ad_token": "<azure_ad_token>", "custom_key": "kept"},
    }

    result = handler.transform_request(
        model="gpt-5.4",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={"extra_body": {"azure_ad_token": "<azure_ad_token>"}},
        litellm_params=litellm_params,
        headers={},
        litellm_logging_obj=_MockLoggingObj(),
    )

    assert result["azure_ad_token"] == "<azure_ad_token>"
    assert result["tenant_id"] == "<tenant_id>"
    assert result["client_id"] == "<client_id>"
    assert result["client_secret"] == "<client_secret>"
    assert result["extra_body"] == {"custom_key": "kept"}
    assert litellm_params["azure_ad_token"] == "<azure_ad_token>"
    assert litellm_params["extra_body"] == {"azure_ad_token": "<azure_ad_token>", "custom_key": "kept"}

