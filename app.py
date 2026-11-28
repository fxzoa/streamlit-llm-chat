"""Simple Streamlit LLM Chat Web UI with multi-provider management."""

from openai import OpenAIError
import streamlit as st

from llm_client import build_payload, stream_chat_completion, test_connection
from provider_store import (
    FALLBACK_SYSTEM_PROMPT,
    PROVIDER_PRESETS,
    ProviderProfile,
    ProviderStoreData,
    delete_provider,
    find_duplicate_provider,
    generate_provider_id,
    get_provider,
    load_store,
    save_store,
    upsert_provider,
)


def apply_provider_to_editor(profile: ProviderProfile) -> None:
    """Copy a provider profile's fields into sidebar editor session state."""
    st.session_state.cfg_name = profile.name
    st.session_state.cfg_base_url = profile.base_url
    st.session_state.cfg_api_key = profile.api_key
    st.session_state.cfg_model = profile.model
    st.session_state.cfg_system_prompt = profile.system_prompt


def init_session_state() -> None:
    """Initialize chat history, provider store, and widget keys in session state."""
    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "provider_store" not in st.session_state:
        store = load_store()
        st.session_state.provider_store = store
    else:
        store = st.session_state.provider_store

    if st.session_state.pop("_sync_active_provider", False):
        active = get_provider(store, store.active_provider_id)
        st.session_state.selected_provider_id = active.id
        apply_provider_to_editor(active)
    else:
        active = get_provider(store, store.active_provider_id)
        st.session_state.setdefault("selected_provider_id", active.id)
        st.session_state.setdefault("cfg_name", active.name)
        st.session_state.setdefault("cfg_base_url", active.base_url)
        st.session_state.setdefault("cfg_api_key", active.api_key)
        st.session_state.setdefault("cfg_model", active.model)
        st.session_state.setdefault("cfg_system_prompt", active.system_prompt)

    if st.session_state.pop("_clear_add_api_key", False):
        st.session_state.add_api_key = ""

    default_preset_key = "Ollama (Local)"
    default_preset = PROVIDER_PRESETS[default_preset_key]
    st.session_state.setdefault("add_preset", default_preset_key)
    st.session_state.setdefault("add_name", default_preset["name"])
    st.session_state.setdefault("add_base_url", default_preset["base_url"])
    st.session_state.setdefault("add_api_key", "")
    st.session_state.setdefault("add_model", default_preset["model"])
    st.session_state.setdefault("add_system_prompt", FALLBACK_SYSTEM_PROMPT)


def handle_provider_switch() -> None:
    """Switch the active provider and sync sidebar editor fields."""
    store: ProviderStoreData = st.session_state.provider_store
    new_id: str = st.session_state.selected_provider_id
    store.active_provider_id = new_id
    save_store(store)
    apply_provider_to_editor(get_provider(store, new_id))


def handle_preset_change() -> None:
    """Populate new-provider fields when a preset template is selected."""
    preset = PROVIDER_PRESETS.get(st.session_state.add_preset, {})
    st.session_state.add_name = preset.get("name", "")
    st.session_state.add_base_url = preset.get("base_url", "")
    st.session_state.add_model = preset.get("model", "")


def render_provider_switcher(store: ProviderStoreData) -> None:
    """Render the active provider selector at the top of the sidebar."""
    provider_map = {p.id: p for p in store.providers}
    st.selectbox(
        "使用中のプロバイダー",
        options=[p.id for p in store.providers],
        key="selected_provider_id",
        format_func=lambda pid: (
            f"{provider_map[pid].name} ({provider_map[pid].model or '未設定'})"
        ),
        on_change=handle_provider_switch,
        help="登録済みのモデルプロバイダーを切り替えます。",
    )


def validate_and_test_provider(
    store: ProviderStoreData,
    name: str,
    base_url: str,
    api_key: str,
    model: str,
    exclude_id: str | None = None,
) -> bool:
    """Validate required fields, check duplicates, and test LLM connectivity."""
    if not name or not base_url or not model:
        st.warning("プロバイダー名・Base URL・モデル名を入力してください。")
        return False

    duplicate = find_duplicate_provider(
        store,
        base_url=base_url,
        api_key=api_key,
        exclude_id=exclude_id,
    )
    if duplicate is not None:
        st.error(
            f"同じ接続先 URL と API キーの組み合わせが既に「{duplicate.name}」として登録されています。",
            icon=":material/error:",
        )
        return False

    with st.spinner("LLM への接続テストを実行中..."):
        ok, detail = test_connection(
            base_url=base_url,
            api_key=api_key,
            model=model,
        )
    if not ok:
        st.error(
            f"LLM 接続テストに失敗しました: {detail}",
            icon=":material/error:",
        )
        return False

    return True


def render_provider_editor(store: ProviderStoreData) -> ProviderProfile:
    """Render edit/save/delete controls for the currently selected provider."""
    name = st.text_input(
        "プロバイダー名",
        key="cfg_name",
        placeholder="OpenAI / Ollama など",
    ).strip()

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

    col_save, col_delete = st.columns(2)
    with col_save:
        if st.button(
            "設定を保存",
            icon=":material/save:",
            type="primary",
            width="stretch",
            help="現在のプロバイダー設定を providers.json に保存します。",
        ):
            if validate_and_test_provider(
                store,
                name=name,
                base_url=base_url,
                api_key=api_key,
                model=model,
                exclude_id=store.active_provider_id,
            ):
                updated = ProviderProfile(
                    id=store.active_provider_id,
                    name=name,
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    system_prompt=system_prompt,
                )
                new_store = upsert_provider(store, updated)
                save_store(new_store)
                st.session_state.provider_store = new_store
                st.toast(f"「{name}」を保存しました", icon=":material/check_circle:")

    with col_delete:
        can_delete = len(store.providers) > 1
        if st.button(
            "削除",
            icon=":material/delete:",
            disabled=not can_delete,
            width="stretch",
            help="このプロバイダーを削除します（最低1つは残ります）。",
        ):
            new_store = delete_provider(store, store.active_provider_id)
            save_store(new_store)
            st.session_state.provider_store = new_store
            st.session_state._sync_active_provider = True
            st.toast("プロバイダーを削除しました", icon=":material/delete:")
            st.rerun()

    return ProviderProfile(
        id=store.active_provider_id,
        name=name or "未設定",
        base_url=base_url,
        api_key=api_key,
        model=model,
        system_prompt=system_prompt,
    )


def render_add_provider_section(store: ProviderStoreData) -> None:
    """Render an expander to register and switch to a new model provider."""
    with st.expander("プロバイダーを追加", icon=":material/add_circle:", expanded=False):
        st.selectbox(
            "テンプレート",
            options=list(PROVIDER_PRESETS.keys()),
            key="add_preset",
            on_change=handle_preset_change,
        )
        new_name = st.text_input(
            "新しいプロバイダー名",
            key="add_name",
            placeholder="例: Ollama Local",
        ).strip()
        new_base_url = st.text_input(
            "Base URL",
            key="add_base_url",
            placeholder="http://localhost:11434/v1",
        ).strip()
        new_api_key = st.text_input(
            "API キー（任意）",
            key="add_api_key",
            type="password",
            placeholder="sk-...",
        ).strip()
        new_model = st.text_input(
            "モデル名",
            key="add_model",
            placeholder="llama3.2",
        ).strip()
        new_system_prompt = st.text_area(
            "システムプロンプト",
            key="add_system_prompt",
            height=80,
        ).strip()

        if st.button(
            "追加して切り替え",
            icon=":material/add:",
            width="stretch",
        ):
            if not validate_and_test_provider(
                store,
                name=new_name,
                base_url=new_base_url,
                api_key=new_api_key,
                model=new_model,
            ):
                return

            new_id = generate_provider_id(
                new_name,
                {p.id for p in store.providers},
            )
            profile = ProviderProfile(
                id=new_id,
                name=new_name,
                base_url=new_base_url,
                api_key=new_api_key,
                model=new_model,
                system_prompt=new_system_prompt or FALLBACK_SYSTEM_PROMPT,
            )
            new_store = upsert_provider(store, profile, set_active=True)
            save_store(new_store)
            st.session_state.provider_store = new_store
            st.session_state._sync_active_provider = True
            st.session_state._clear_add_api_key = True
            st.toast(f"「{new_name}」を追加しました", icon=":material/check_circle:")
            st.rerun()


def render_sidebar() -> ProviderProfile:
    """Render provider switching, editing, adding, and chat controls in sidebar."""
    store: ProviderStoreData = st.session_state.provider_store
    with st.sidebar:
        st.header("モデルプロバイダー")
        render_provider_switcher(store)
        active_config = render_provider_editor(store)
        render_add_provider_section(store)

        st.divider()
        if st.button(
            "会話履歴をクリア",
            icon=":material/delete_sweep:",
            width="stretch",
        ):
            st.session_state.messages = []
            st.rerun()

    return active_config


def render_chat_history(messages: list[dict[str, str]]) -> None:
    """Display stored chat messages in the main area."""
    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])


def apply_compact_horizontal_padding() -> None:
    """Reduce horizontal margins around the chat area and bottom input."""
    st.html(
        """
        <style>
        .stMainBlockContainer {
            padding-left: 1rem;
            padding-right: 1rem;
            max-width: 100%;
        }
        .stBottom > div {
            padding-left: 1rem;
            padding-right: 1rem;
            max-width: 100%;
        }
        </style>
        """
    )


def main() -> None:
    """Entry point for the Streamlit LLM Chat application."""
    st.set_page_config(
        page_title="LLM Chat",
        page_icon=":material/chat:",
        layout="wide",
    )
    apply_compact_horizontal_padding()
    init_session_state()

    active_config = render_sidebar()

    st.title(":material/chat: Simple LLM Chat")
    st.caption(
        f"プロバイダー: `{active_config.name}` | "
        f"接続先: `{active_config.base_url or '未設定'}` | "
        f"モデル: `{active_config.model or '未設定'}`"
    )

    render_chat_history(st.session_state.messages)

    if prompt := st.chat_input("メッセージを入力してください..."):
        if not active_config.base_url or not active_config.model:
            st.error("左側のサイドバーで「接続先 LLM URL」と「モデル名」を指定してください。")
            return

        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            try:
                payload = build_payload(
                    active_config.system_prompt,
                    st.session_state.messages,
                )
                response_text = st.write_stream(
                    stream_chat_completion(
                        base_url=active_config.base_url,
                        api_key=active_config.api_key,
                        model=active_config.model,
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
