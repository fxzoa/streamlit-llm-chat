"""Simple Streamlit LLM Chat Web UI with configurable and persistent default LLM settings."""

from collections.abc import Iterator
import os
from pathlib import Path
from dotenv import load_dotenv, set_key
from openai import OpenAI, OpenAIError
import streamlit as st

ENV_PATH = Path(__file__).resolve().parent / ".env"

FALLBACK_BASE_URL = "https://api.openai.com/v1"
FALLBACK_MODEL = "gpt-4o-mini"
FALLBACK_SYSTEM_PROMPT = "You are a helpful assistant."


def load_default_settings() -> dict[str, str]:
    """Load default LLM settings from .env and environment variables."""
    if ENV_PATH.exists():
        load_dotenv(ENV_PATH, override=True)

    return {
        "base_url": os.getenv("LLM_BASE_URL", FALLBACK_BASE_URL).strip(),
        "api_key": os.getenv("LLM_API_KEY", "").strip(),
        "model": os.getenv("LLM_MODEL", FALLBACK_MODEL).strip(),
        "system_prompt": os.getenv("LLM_SYSTEM_PROMPT", FALLBACK_SYSTEM_PROMPT).strip(),
    }


def save_default_settings(
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
) -> None:
    """Persist current LLM settings as defaults in the local .env file."""
    if not ENV_PATH.exists():
        ENV_PATH.touch()

    set_key(str(ENV_PATH), "LLM_BASE_URL", base_url)
    set_key(str(ENV_PATH), "LLM_API_KEY", api_key)
    set_key(str(ENV_PATH), "LLM_MODEL", model)
    set_key(str(ENV_PATH), "LLM_SYSTEM_PROMPT", system_prompt)


def init_session_state() -> None:
    """Initialize chat history and setting widget keys in Streamlit session state."""
    if "messages" not in st.session_state:
        st.session_state.messages = []

    defaults = load_default_settings()
    st.session_state.setdefault("cfg_base_url", defaults["base_url"])
    st.session_state.setdefault("cfg_api_key", defaults["api_key"])
    st.session_state.setdefault("cfg_model", defaults["model"])
    st.session_state.setdefault("cfg_system_prompt", defaults["system_prompt"])


def reset_to_defaults() -> None:
    """Reload default settings from .env into session state."""
    defaults = load_default_settings()
    st.session_state.cfg_base_url = defaults["base_url"]
    st.session_state.cfg_api_key = defaults["api_key"]
    st.session_state.cfg_model = defaults["model"]
    st.session_state.cfg_system_prompt = defaults["system_prompt"]


def render_sidebar() -> tuple[str, str, str, str]:
    """Render connection settings in the sidebar and return configured values."""
    with st.sidebar:
        st.header("接続設定")

        base_url = st.text_input(
            "接続先 LLM URL (Base URL)",
            key="cfg_base_url",
            placeholder="https://api.openai.com/v1",
            help="OpenAI互換APIのベースURLを指定します（例: http://localhost:11434/v1）。",
        ).strip()

        api_key = st.text_input(
            "API キー",
            key="cfg_api_key",
            type="password",
            placeholder="sk-...",
            help="接続先LLMのAPIキーを入力します。不要なローカルLLM等の場合は空欄でも動作します。",
        ).strip()

        model = st.text_input(
            "モデル名",
            key="cfg_model",
            placeholder="gpt-4o-mini",
            help="使用するモデルIDを指定します（例: gpt-4o-mini, llama3.2）。",
        ).strip()

        with st.expander("詳細設定", expanded=False):
            system_prompt = st.text_area(
                "システムプロンプト",
                key="cfg_system_prompt",
                height=100,
            ).strip()

        col_save, col_reset = st.columns(2)
        with col_save:
            if st.button("デフォルト保存", use_container_width=True, help="現在の設定を .env に保存し、次回起動時のデフォルトにします。"):
                save_default_settings(base_url, api_key, model, system_prompt)
                st.toast("デフォルト設定を .env に保存しました", icon="✅")
        with col_reset:
            if st.button("デフォルト読込", use_container_width=True, help=".env に保存されたデフォルト設定を再読み込みします。"):
                reset_to_defaults()
                st.rerun()

        st.divider()
        if st.button("会話履歴をクリア", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    return base_url, api_key, model, system_prompt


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


def render_chat_history(messages: list[dict[str, str]]) -> None:
    """Display stored chat messages in the main area."""
    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])


def main() -> None:
    """Entry point for the Streamlit LLM Chat application."""
    st.set_page_config(
        page_title="LLM Chat",
        page_icon="💬",
        layout="centered",
    )
    init_session_state()

    base_url, api_key, model, system_prompt = render_sidebar()

    st.title("💬 Simple LLM Chat")
    st.caption(f"接続先: `{base_url or '未設定'}` | モデル: `{model or '未設定'}`")

    render_chat_history(st.session_state.messages)

    if prompt := st.chat_input("メッセージを入力してください..."):
        if not base_url or not model:
            st.error("左側のサイドバーで「接続先 LLM URL」と「モデル名」を指定してください。")
            return

        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            try:
                payload = build_payload(system_prompt, st.session_state.messages)
                response_text = st.write_stream(
                    stream_chat_completion(
                        base_url=base_url,
                        api_key=api_key,
                        model=model,
                        messages=payload,
                    )
                )
                st.session_state.messages.append(
                    {"role": "assistant", "content": str(response_text)}
                )
            except OpenAIError as exc:
                st.error(f"LLM API エラーが発生しました: {exc}")
            except Exception as exc:  # noqa: BLE001
                st.error(f"予期しないエラーが発生しました: {exc}")


if __name__ == "__main__":
    main()
