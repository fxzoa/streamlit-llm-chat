"""OpenAI-compatible LLM chat completion client helpers."""

from collections.abc import Iterator
from openai import BadRequestError, OpenAI, OpenAIError


def build_payload(
    system_prompt: str,
    messages: list[dict[str, str]],
) -> list[dict[str, str]]:
    """Build chat completion messages payload including optional system prompt."""
    payload: list[dict[str, str]] = []
    if system_prompt:
        payload.append({"role": "system", "content": system_prompt})
    payload.extend(messages)
    return payload


def stream_chat_completion(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
) -> Iterator[str]:
    """Stream assistant response chunks from an OpenAI-compatible chat endpoint."""
    client = OpenAI(
        base_url=base_url,
        api_key=api_key or "dummy-key",
    )
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        stream=True,
    )
    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        if delta and delta.content:
            yield delta.content


def test_connection(
    base_url: str,
    api_key: str,
    model: str,
    timeout: float = 10.0,
) -> tuple[bool, str]:
    """Verify endpoint reachability, API key auth, and model availability."""
    client = OpenAI(
        base_url=base_url,
        api_key=api_key or "dummy-key",
        timeout=timeout,
    )
    ping_messages = [{"role": "user", "content": "ping"}]
    try:
        client.chat.completions.create(
            model=model,
            messages=ping_messages,
            max_tokens=1,
        )
        return True, "OK"
    except BadRequestError as exc:
        if "max_completion_tokens" in str(exc):
            try:
                client.chat.completions.create(
                    model=model,
                    messages=ping_messages,
                    max_completion_tokens=1,
                )
                return True, "OK"
            except OpenAIError as retry_exc:
                return False, str(retry_exc)
        return False, str(exc)
    except OpenAIError as exc:
        return False, str(exc)
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)
