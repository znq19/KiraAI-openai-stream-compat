"""Plugin-provided Provider for the OpenAI stream-compat bridge."""

from __future__ import annotations

from core.provider import BaseProvider, ModelType

from .model_clients import OpenAIStreamCompatLLMClient

# 公共 OpenAI 兼容客户端：3.0 迁至 core.provider.openai_compatible，
# 2.x 在 core.utils.model_clients。候选链探测，不绑版本号。
try:
    from core.provider.openai_compatible import OpenAICompatibleTTSClient

    try:  # STT 客户端缺失时降级
        from core.provider.openai_compatible import OpenAICompatibleSTTClient
    except Exception:  # pragma: no cover
        OpenAICompatibleSTTClient = None
except ImportError:  # pragma: no cover - legacy frameworks
    from core.utils.model_clients import OpenAICompatibleTTSClient

    try:
        from core.utils.model_clients import OpenAICompatibleSTTClient
    except Exception:
        OpenAICompatibleSTTClient = None

try:  # 官方 openai provider 内置图片/嵌入客户端，缺失时降级为仅 LLM/TTS
    from core.provider.src.openai.model_clients import (
        OpenAIImageClient,
        OpenAIEmbeddingClient,
    )
except Exception:  # pragma: no cover
    OpenAIImageClient = None
    OpenAIEmbeddingClient = None

try:  # v3.5.2+: structured remote model metadata
    from core.provider import ModelMetadata, RemoteModelInfo
    from core.provider.model_sources import fetch_openai_models, models_dev_client
    _HAS_REMOTE_MODEL_INFO = True
except Exception:  # pragma: no cover - older frameworks
    ModelMetadata = RemoteModelInfo = None
    fetch_openai_models = None
    models_dev_client = None
    _HAS_REMOTE_MODEL_INFO = False

DEFAULT_BASE_URL = "https://api.openai.com/v1"


class OpenAIStreamCompatProvider(BaseProvider):
    """OpenAI 流式兼容 Provider"""

    models = {
        ModelType.LLM: OpenAIStreamCompatLLMClient,
        ModelType.TTS: OpenAICompatibleTTSClient,
    }
    if OpenAICompatibleSTTClient is not None:
        models[ModelType.STT] = OpenAICompatibleSTTClient
    if OpenAIImageClient is not None:
        models[ModelType.IMAGE] = OpenAIImageClient
    if OpenAIEmbeddingClient is not None:
        models[ModelType.EMBEDDING] = OpenAIEmbeddingClient

    def __init__(self, provider_id, provider_name, provider_config):
        super().__init__(provider_id, provider_name, provider_config)

    def _base_url(self) -> str:
        return (
            (self.provider_config.get("base_url") or "").strip() or DEFAULT_BASE_URL
        ).rstrip("/")

    async def get_model_list(self, model_type=None):
        """List upstream models for one capability.

        v3.5.2 passes ``ModelType`` and expects ``list[RemoteModelInfo]``.
        Older frameworks call ``get_model_list(str)`` / ``get_llm_list()`` and
        expect plain dictionaries, so keep that legacy shape as a fallback.
        """
        if model_type is not None:
            value = getattr(model_type, "value", model_type)
            supported = {
                getattr(key, "value", key) for key in self.models.keys()
            }
            if value not in supported:
                return []

        if not _HAS_REMOTE_MODEL_INFO:
            return await self.get_llm_list()

        base_url = self._base_url()
        api_key = self.provider_config.get("api_key", "")
        if fetch_openai_models is not None:
            models = await fetch_openai_models(base_url, api_key)
        else:  # pragma: no cover - defensive fallback
            models = await self._fetch_models_legacy(base_url, api_key)
        if models_dev_client is not None:
            provider_id = "openai" if base_url == DEFAULT_BASE_URL else None
            try:
                models = await models_dev_client.enrich_models(
                    models, base_url=base_url, provider_id=provider_id
                )
            except Exception:
                pass
        return models

    async def _fetch_models_legacy(self, base_url: str, api_key: str):
        """Fallback when model_sources helpers are unavailable."""
        import httpx

        headers = {"Authorization": f"Bearer {api_key}"}
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(f"{base_url}/models", headers=headers)
            resp.raise_for_status()
            data = resp.json()
        models = []
        for item in data.get("data", []):
            if not isinstance(item, dict):
                continue
            model_id = item.get("id")
            if not isinstance(model_id, str) or not model_id.strip():
                continue
            models.append(
                RemoteModelInfo(
                    id=model_id,
                    name=item.get("name", model_id),
                    description=item.get("description", ""),
                )
            )
        return models

    async def get_llm_list(self) -> list[dict]:
        """Legacy (pre-3.5.2) model discovery contract."""
        import httpx

        base_url = self._base_url()
        api_key = self.provider_config.get("api_key", "")
        headers = {"Authorization": f"Bearer {api_key}"}
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(f"{base_url}/models", headers=headers)
            resp.raise_for_status()
            data = resp.json()

        models = []
        for item in data.get("data", []):
            model_id = item.get("id", "") if isinstance(item, dict) else ""
            if not model_id:
                continue
            models.append({
                "id": model_id,
                "name": item.get("name", model_id),
                "description": item.get("description", ""),
            })
        return models
