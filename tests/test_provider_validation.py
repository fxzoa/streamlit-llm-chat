"""Unit tests for provider duplicate detection and LLM connection check."""

from unittest.mock import MagicMock, patch

from openai import APIConnectionError

import llm_client
from provider_store import (
    ProviderProfile,
    ProviderStoreData,
    find_duplicate_provider,
    normalize_base_url,
)


def _sample_store() -> ProviderStoreData:
    return ProviderStoreData(
        active_provider_id="openai",
        providers=[
            ProviderProfile(
                id="openai",
                name="OpenAI",
                base_url="https://api.openai.com/v1",
                api_key="sk-test-123",
                model="gpt-4o-mini",
            ),
            ProviderProfile(
                id="ollama",
                name="Ollama",
                base_url="http://localhost:11434/v1/",
                api_key="",
                model="llama3.2",
            ),
        ],
    )


def test_normalize_base_url() -> None:
    assert normalize_base_url("HTTPS://API.OPENAI.COM/v1/") == "https://api.openai.com/v1"
    assert normalize_base_url("  http://localhost:11434/v1  ") == "http://localhost:11434/v1"


def test_find_duplicate_provider_matches_normalized_url_and_key() -> None:
    store = _sample_store()
    dup = find_duplicate_provider(
        store,
        base_url="https://api.openai.com/v1/",
        api_key="sk-test-123",
    )
    assert dup is not None
    assert dup.id == "openai"


def test_find_duplicate_provider_allows_different_key_or_self_edit() -> None:
    store = _sample_store()
    assert (
        find_duplicate_provider(
            store,
            base_url="https://api.openai.com/v1",
            api_key="sk-different",
        )
        is None
    )
    assert (
        find_duplicate_provider(
            store,
            base_url="https://api.openai.com/v1",
            api_key="sk-test-123",
            exclude_id="openai",
        )
        is None
    )


def test_connection_success_and_failure() -> None:
    mock_client = MagicMock()
    with patch("llm_client.OpenAI", return_value=mock_client):
        ok, detail = llm_client.test_connection(
            base_url="https://api.openai.com/v1",
            api_key="sk-test",
            model="gpt-4o-mini",
        )
    assert ok is True
    assert detail == "OK"

    mock_client.chat.completions.create.side_effect = APIConnectionError(
        request=MagicMock()
    )
    with patch("llm_client.OpenAI", return_value=mock_client):
        ok, detail = llm_client.test_connection(
            base_url="https://api.openai.com/v1",
            api_key="sk-test",
            model="gpt-4o-mini",
        )
    assert ok is False
    assert detail != ""
