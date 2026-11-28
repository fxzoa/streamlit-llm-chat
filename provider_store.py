"""Persistent multi-provider configuration store for Streamlit LLM Chat."""

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
from urllib.parse import urlsplit, urlunsplit
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
PROVIDERS_PATH = BASE_DIR / "providers.json"

FALLBACK_BASE_URL = "https://api.openai.com/v1"
FALLBACK_MODEL = "gpt-4o-mini"
FALLBACK_SYSTEM_PROMPT = "You are a helpful assistant."


@dataclass
class ProviderProfile:
    """Configuration for a single OpenAI-compatible LLM provider."""

    id: str
    name: str
    base_url: str
    api_key: str
    model: str
    system_prompt: str = FALLBACK_SYSTEM_PROMPT


@dataclass
class ProviderStoreData:
    """Collection of configured providers and the currently active provider ID."""

    active_provider_id: str
    providers: list[ProviderProfile]


PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "OpenAI": {
        "name": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
    },
    "Ollama (Local)": {
        "name": "Ollama (Local)",
        "base_url": "http://localhost:11434/v1",
        "model": "llama3.2",
    },
    "LM Studio (Local)": {
        "name": "LM Studio",
        "base_url": "http://localhost:1234/v1",
        "model": "local-model",
    },
    "OpenRouter": {
        "name": "OpenRouter",
        "base_url": "https://openrouter.ai/api/v1",
        "model": "openai/gpt-4o-mini",
    },
    "Groq": {
        "name": "Groq",
        "base_url": "https://api.groq.com/openai/v1",
        "model": "llama-3.3-70b-versatile",
    },
    "Google Gemini (OpenAI互換)": {
        "name": "Gemini",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "model": "gemini-2.5-flash",
    },
    "カスタム": {
        "name": "",
        "base_url": "",
        "model": "",
    },
}


def load_env_default_provider() -> ProviderProfile:
    """Build an initial provider profile from .env or environment variables."""
    if ENV_PATH.exists():
        load_dotenv(ENV_PATH, override=True)

    return ProviderProfile(
        id="default",
        name=os.getenv("LLM_PROVIDER_NAME", "デフォルト").strip() or "デフォルト",
        base_url=os.getenv("LLM_BASE_URL", FALLBACK_BASE_URL).strip(),
        api_key=os.getenv("LLM_API_KEY", "").strip(),
        model=os.getenv("LLM_MODEL", FALLBACK_MODEL).strip(),
        system_prompt=os.getenv("LLM_SYSTEM_PROMPT", FALLBACK_SYSTEM_PROMPT).strip(),
    )


def generate_provider_id(name: str, existing_ids: set[str]) -> str:
    """Generate a unique slug ID from a provider display name."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    base_id = slug or "provider"
    candidate = base_id
    counter = 2
    while candidate in existing_ids:
        candidate = f"{base_id}-{counter}"
        counter += 1
    return candidate


def load_store(
    providers_path: Path | None = None,
) -> ProviderStoreData:
    """Load provider profiles from JSON, bootstrapping from .env if absent."""
    target_path = providers_path or PROVIDERS_PATH
    if target_path.exists():
        try:
            raw = json.loads(target_path.read_text(encoding="utf-8"))
            raw_providers = raw.get("providers", [])
            providers = [
                ProviderProfile(
                    id=str(item.get("id", "")).strip() or f"provider-{idx}",
                    name=str(item.get("name", "")).strip() or f"Provider {idx}",
                    base_url=str(item.get("base_url", "")).strip(),
                    api_key=str(item.get("api_key", "")).strip(),
                    model=str(item.get("model", "")).strip(),
                    system_prompt=str(
                        item.get("system_prompt", FALLBACK_SYSTEM_PROMPT)
                    ).strip(),
                )
                for idx, item in enumerate(raw_providers, start=1)
                if isinstance(item, dict)
            ]
            if providers:
                active_id = str(raw.get("active_provider_id", "")).strip()
                valid_ids = {p.id for p in providers}
                if active_id not in valid_ids:
                    active_id = providers[0].id
                return ProviderStoreData(
                    active_provider_id=active_id,
                    providers=providers,
                )
        except (OSError, json.JSONDecodeError, TypeError):
            pass

    default_profile = load_env_default_provider()
    return ProviderStoreData(
        active_provider_id=default_profile.id,
        providers=[default_profile],
    )


def save_store(
    store: ProviderStoreData,
    providers_path: Path | None = None,
) -> None:
    """Persist provider profiles and active provider ID to JSON."""
    target_path = providers_path or PROVIDERS_PATH
    payload = {
        "active_provider_id": store.active_provider_id,
        "providers": [asdict(p) for p in store.providers],
    }
    target_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def get_provider(store: ProviderStoreData, provider_id: str) -> ProviderProfile:
    """Return the matching provider profile, falling back to the first entry."""
    for provider in store.providers:
        if provider.id == provider_id:
            return provider
    return store.providers[0]


def upsert_provider(
    store: ProviderStoreData,
    profile: ProviderProfile,
    set_active: bool = False,
) -> ProviderStoreData:
    """Insert or update a provider profile in the store."""
    updated: list[ProviderProfile] = []
    replaced = False
    for existing in store.providers:
        if existing.id == profile.id:
            updated.append(profile)
            replaced = True
        else:
            updated.append(existing)
    if not replaced:
        updated.append(profile)

    active_id = profile.id if set_active else store.active_provider_id
    return ProviderStoreData(active_provider_id=active_id, providers=updated)


def delete_provider(
    store: ProviderStoreData,
    provider_id: str,
) -> ProviderStoreData:
    """Delete a provider profile if more than one exists."""
    if len(store.providers) <= 1:
        return store

    remaining = [p for p in store.providers if p.id != provider_id]
    if not remaining:
        return store

    active_id = store.active_provider_id
    if active_id == provider_id or active_id not in {p.id for p in remaining}:
        active_id = remaining[0].id

    return ProviderStoreData(active_provider_id=active_id, providers=remaining)


def normalize_base_url(base_url: str) -> str:
    """Normalize a provider base URL for duplicate comparison."""
    cleaned = base_url.strip().rstrip("/")
    if not cleaned:
        return ""
    parsed = urlsplit(cleaned)
    if parsed.scheme and parsed.netloc:
        return urlunsplit(
            (
                parsed.scheme.lower(),
                parsed.netloc.lower(),
                parsed.path.rstrip("/"),
                parsed.query,
                parsed.fragment,
            )
        )
    return cleaned.lower()


def find_duplicate_provider(
    store: ProviderStoreData,
    base_url: str,
    api_key: str,
    exclude_id: str | None = None,
) -> ProviderProfile | None:
    """Return an existing provider sharing both normalized base_url and api_key."""
    target_url = normalize_base_url(base_url)
    target_key = api_key.strip()
    if not target_url:
        return None

    for provider in store.providers:
        if exclude_id is not None and provider.id == exclude_id:
            continue
        if (
            normalize_base_url(provider.base_url) == target_url
            and provider.api_key.strip() == target_key
        ):
            return provider
    return None
