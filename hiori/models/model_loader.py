"""Factory for configured model providers."""

from hiori.config import Settings, get_settings
from hiori.models.base import ModelProvider
from hiori.models.dummy_provider import DummyProvider
from hiori.models.llama_server_provider import LlamaServerProvider
from hiori.models.transformers_provider import TransformersProvider


def load_model_provider(settings: Settings | None = None) -> ModelProvider:
    """Load the configured model provider."""

    app_settings = settings or get_settings()
    provider_name = app_settings.model.provider.lower()
    if provider_name == "dummy":
        return DummyProvider()
    if provider_name == "transformers":
        if app_settings.model.engine == "llama_server":
            return LlamaServerProvider(app_settings)
        return TransformersProvider(app_settings)
    raise ValueError(f"Unsupported model provider: {app_settings.model.provider}")
