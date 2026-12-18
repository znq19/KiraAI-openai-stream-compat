"""OpenAI Stream Compat — KiraAI 流式兼容桥接 Provider 插件

为 KiraAI 提供 OpenAI 兼容端点的「流式优先 + 信封兜底」LLM 客户端。
Provider 组件位于 ``provider/``，由框架通过 ``ctx.register_provider`` 注册；
本文件只负责插件入口与配置同步。

文件分工（v1.2.0）：
- schema.json            → WebUI「附加功能」插件配置页（默认桥接模式 / 调试日志）
- provider/manifest.json → Provider 类型清单（format 名 = openai-stream-compat）
- provider/schema.json   → Provider 新建表单与模型「桥接设置」字段定义
- provider/provider.py   → OpenAIStreamCompatProvider（模型发现）
- provider/model_clients.py → 流式优先 + 信封兜底的 LLM 客户端
"""

from __future__ import annotations

import json

from core.plugin import BasePlugin, logger

from .runtime import (
    PLUGIN_CFG,
    PLUGIN_DIR,
    PROVIDER_FORMAT,
    cfg_get,
    debug_enabled,
)
from .provider.model_clients import OpenAIStreamCompatLLMClient
from .provider.provider import OpenAIStreamCompatProvider

__all__ = [
    "OpenAIStreamCompatLLMClient",
    "OpenAIStreamCompatPlugin",
    "OpenAIStreamCompatProvider",
]


class OpenAIStreamCompatPlugin(BasePlugin):
    """插件入口：把流式兼容 Provider 注册进框架"""

    def __init__(self, ctx, cfg: dict):
        super().__init__(ctx, cfg)

    async def initialize(self):
        # ── 插件级配置（WebUI 插件配置页，供 Provider/Client 侧读取）──
        mode = str(
            cfg_get(self.plugin_cfg, "section_defaults", "default_mode", "auto")
        ).strip().lower()
        if mode not in ("auto", "stream", "envelope"):
            mode = "auto"
        PLUGIN_CFG["mode"] = mode
        PLUGIN_CFG["debug_log"] = bool(
            cfg_get(self.plugin_cfg, "section_debug", "debug_log", False)
        )
        if debug_enabled():
            logger.info(
                f"[openai-stream-compat] debug: plugin cfg mode={mode} debug_log=True"
            )

        register = getattr(self.ctx, "register_provider", None)
        if callable(register):
            provider_format = await register("provider")
            logger.info(
                f"[openai-stream-compat] registered Provider format "
                f"{provider_format!r} via plugin context"
            )
            return

        # Legacy frameworks without ctx.register_provider: keep the old
        # registry injection path so older KiraAI installations still work.
        self._register_legacy()

    def _register_legacy(self) -> None:
        from core.config.config_field import build_fields
        from core.provider.provider_manager import ProviderManager

        manifest = json.loads(
            (PLUGIN_DIR / "provider" / "manifest.json").read_text(encoding="utf-8")
        )
        schema_path = PLUGIN_DIR / "provider" / "schema.json"
        if not schema_path.exists():
            schema_path = PLUGIN_DIR / "provider-schema.json"
        raw_schema = json.loads(schema_path.read_text(encoding="utf-8"))

        provider_fields = build_fields(raw_schema.get("provider_config") or {})
        model_fields = {}
        for mt, fs in (raw_schema.get("model_config") or {}).items():
            if isinstance(fs, dict):
                model_fields[mt] = build_fields(fs)

        ProviderManager._registry[PROVIDER_FORMAT] = OpenAIStreamCompatProvider
        ProviderManager._manifests[PROVIDER_FORMAT] = manifest
        ProviderManager._manifest_dirs[PROVIDER_FORMAT] = PLUGIN_DIR / "provider"
        ProviderManager._schemas[PROVIDER_FORMAT] = {
            "provider_config": provider_fields,
            "model_config": model_fields,
        }

        providers = self.ctx.config.get("providers", {}) or {}
        reloaded = 0
        for pid, pcfg in providers.items():
            if isinstance(pcfg, dict) and pcfg.get("format") == PROVIDER_FORMAT:
                try:
                    self.ctx.provider_mgr.set_provider(pid, pcfg)
                    reloaded += 1
                except Exception as e:
                    logger.error(
                        f"[openai-stream-compat] reload provider {pid} failed: {e}"
                    )
        logger.info(
            f"[openai-stream-compat] registered (legacy path), "
            f"reloaded {reloaded} instance(s)"
        )

    async def terminate(self):
        unregister = getattr(self.ctx, "unregister_provider", None)
        if callable(unregister):
            try:
                await unregister(PROVIDER_FORMAT)
            except Exception:
                logger.debug(
                    "[openai-stream-compat] provider unregister skipped",
                    exc_info=True,
                )
