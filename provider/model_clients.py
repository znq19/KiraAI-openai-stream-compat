"""Stream-first + envelope-fallback OpenAI-compatible LLM client.

Adapted for KiraAI v3.5.2:
* SDK resources follow the framework lifecycle (``initialize`` / ``terminate``,
  ``self.client``) instead of building a new SDK on every request.
* Managed requests receive messages already prepared by the framework boundary;
  legacy frameworks keep a local media-reference fallback.
* Streams are explicitly closed on early exit, cancellation and errors.
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from openai import APIStatusError, APITimeoutError, APIConnectionError

from core.plugin import logger
from core.provider import BaseModelClient, ModelInfo
from core.provider.llm_model import LLMRequest, LLMResponse, LLMStreamChunk
from core.provider.openai_compatible import OpenAICompatibleLLMClient

from ..runtime import (
    DEFAULT_CONTENT_PATH,
    DEFAULT_ENVELOPE_PATH,
    DEFAULT_REASONING_PATH,
    DEFAULT_TOOL_CALLS_PATH,
    DEFAULT_USAGE_PATH,
    bridge_cfg,
    bridge_mode,
    debug_enabled,
    dig,
    to_dict,
)

try:  # 3.5.0+：流式 usage 形状是 TokenUsage，框架会对它做 .merge()
    from core.provider.token_usage import TokenUsage as _TokenUsage
except Exception:  # 3.4 及以前：保持 dict（逐字节等价）
    _TokenUsage = None

#: v3.5.2+ moves media-reference resolution to the ProviderManager boundary.
_FRAMEWORK_RESOLVES_MEDIA = hasattr(BaseModelClient, "initialize")


def _usage_values(usage: object) -> tuple:
    if usage is None:
        return None, None, None
    if isinstance(usage, dict):
        return (
            usage.get("input_tokens"),
            usage.get("output_tokens"),
            usage.get("cached_tokens"),
        )
    return (
        getattr(usage, "input_tokens", None),
        getattr(usage, "output_tokens", None),
        getattr(usage, "cached_tokens", None),
    )


def _chunk_usage(values: dict) -> object:
    if _TokenUsage is None:
        return values
    return _TokenUsage(
        input_tokens=values.get("input_tokens"),
        output_tokens=values.get("output_tokens"),
        cached_tokens=values.get("cached_tokens"),
    )


async def _close_sdk(sdk) -> None:
    """Best-effort close for clients we created outside the framework lifecycle."""
    close = getattr(sdk, "close", None)
    if callable(close):
        try:
            result = close()
            if hasattr(result, "__await__"):
                await result
        except Exception:
            logger.debug("[openai-stream-compat] SDK close failed", exc_info=True)
        return
    aexit = getattr(sdk, "__aexit__", None)
    if callable(aexit):
        try:
            await aexit(None, None, None)
        except Exception:
            logger.debug("[openai-stream-compat] SDK aexit failed", exc_info=True)


class OpenAIStreamCompatLLMClient(OpenAICompatibleLLMClient):
    """流式优先 + 信封兜底的 OpenAI 兼容 LLM 客户端。"""

    def __init__(self, model: ModelInfo):
        super().__init__(model)

    @asynccontextmanager
    async def _sdk_session(self):
        """Use the framework-managed SDK client when present.

        v3.5.2 initializes ``self.client`` before every managed call. On older
        frameworks (or directly constructed clients that were never initialized)
        fall back to a per-call SDK which is closed on exit.
        """
        managed = getattr(self, "client", None)
        if managed is not None:
            yield managed
            return
        sdk = self._build_client()
        try:
            yield sdk
        finally:
            await _close_sdk(sdk)

    async def _prepare_request_kwargs(self, request: LLMRequest, **overrides) -> dict:
        """Resolve media locally only on legacy frameworks, then build kwargs.

        The parent's synchronous ``_build_request_kwargs`` stays untouched so
        other plugins (e.g. kira_accelerator's thinking injection) can keep
        patching it with the usual synchronous contract.
        """
        if not _FRAMEWORK_RESOLVES_MEDIA:
            try:
                from core.utils.media_refs import resolve_media_references

                messages = await resolve_media_references(request.messages)
                overrides.setdefault("messages", messages)
            except Exception:
                logger.debug(
                    "[openai-stream-compat] legacy media resolution failed; "
                    "using request messages as-is",
                    exc_info=True,
                )
        return self._build_request_kwargs(request, **overrides)

    async def chat(self, request: LLMRequest, **kwargs) -> LLMResponse:
        mode = bridge_mode(self.model)
        if mode == "stream":
            return await self._chat_stream_aggregate(request, **kwargs)
        if mode == "envelope":
            return await self._chat_envelope(request, **kwargs)
        # auto（默认）：流式优先，失败或产出异常时降级为信封解析
        try:
            resp = await self._chat_stream_aggregate(request, **kwargs)
            if not (resp.text_response or resp.reasoning_content or resp.tool_calls):
                raise ValueError("stream produced empty response, fallback to envelope")
            return resp
        except (APITimeoutError, APIConnectionError):
            # 超时 / 连接失败与是否流式无关，重试信封只会再白等一轮 → 直接抛出
            raise
        except APIStatusError as e:
            # 认证 / 限流类错误与是否流式无关，重试信封注定再失败 → 直接抛出
            if e.status_code in (401, 403, 429):
                raise
            # 400/404/415/422/5xx 可能是端点不支持 stream 参数等 → 值得走信封试一次
            logger.warning(
                f"[openai-stream-compat] stream failed (HTTP {e.status_code}), "
                "falling back to envelope mode"
            )
            if debug_enabled():
                logger.info(
                    f"[openai-stream-compat] debug: HTTP {e.status_code} → envelope retry"
                )
            return await self._chat_envelope(request, **kwargs)
        except Exception as e:
            logger.warning(
                f"[openai-stream-compat] stream failed ({type(e).__name__}), "
                "falling back to envelope mode"
            )
            if debug_enabled():
                logger.info(
                    f"[openai-stream-compat] debug: {type(e).__name__} → envelope retry"
                )
            return await self._chat_envelope(request, **kwargs)

    async def _chat_stream_aggregate(self, request: LLMRequest, **kwargs) -> LLMResponse:
        kwargs.pop("stream", None)
        start = time.perf_counter()
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_acc: dict[int, dict] = {}
        usage: object = None
        async for chunk in self.chat_stream(request, **kwargs):
            if chunk.delta_text:
                text_parts.append(chunk.delta_text)
            if chunk.delta_reasoning:
                reasoning_parts.append(chunk.delta_reasoning)
            for frag in chunk.tool_calls_delta:
                idx = frag.get("index", 0)
                acc = tool_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                if frag.get("id"):
                    acc["id"] = frag["id"]
                fn = frag.get("function") or {}
                if fn.get("name"):
                    acc["name"] = fn["name"]
                if fn.get("arguments"):
                    acc["arguments"] += fn["arguments"]
            if chunk.usage:
                usage = chunk.usage
        resp = LLMResponse("".join(text_parts))
        resp.reasoning_content = "".join(reasoning_parts)
        for idx in sorted(tool_acc):
            acc = tool_acc[idx]
            resp.tool_calls.append({
                "id": acc["id"],
                "type": "function",
                "function": {"name": acc["name"], "arguments": acc["arguments"]},
            })
        if usage:
            in_tokens, out_tokens, cached_tokens = _usage_values(usage)
            resp.input_tokens = in_tokens
            resp.output_tokens = out_tokens
            resp.cached_tokens = cached_tokens
        elif debug_enabled():
            logger.info(
                "[openai-stream-compat] debug: stream finished but no usage found "
                "(no usage-only event / usage on chunk / usage in model_extra)"
            )
        resp.time_consumed = round(time.perf_counter() - start, 2)
        return resp

    @staticmethod
    def _extract_usage(event) -> dict | None:
        usage = getattr(event, "usage", None)
        if usage is not None:
            prompt_details = getattr(usage, "prompt_tokens_details", None)
            return {
                "input_tokens": getattr(usage, "prompt_tokens", None),
                "output_tokens": getattr(usage, "completion_tokens", None),
                "cached_tokens": (
                    getattr(prompt_details, "cached_tokens", None)
                    if prompt_details is not None
                    else None
                ),
            }
        extra = getattr(event, "model_extra", None)
        if isinstance(extra, dict):
            u = extra.get("usage")
            if isinstance(u, dict):
                details = u.get("prompt_tokens_details") or {}
                in_t = u.get("prompt_tokens")
                if in_t is None:
                    in_t = u.get("input_tokens")
                out_t = u.get("completion_tokens")
                if out_t is None:
                    out_t = u.get("output_tokens")
                cached = details.get("cached_tokens")
                if cached is None:
                    cached = u.get("cached_tokens")
                return {
                    "input_tokens": in_t,
                    "output_tokens": out_t,
                    "cached_tokens": cached,
                }
        return None

    async def chat_stream(
        self, request: LLMRequest, **kwargs
    ) -> AsyncGenerator[LLMStreamChunk, None]:
        request_kwargs = await self._prepare_request_kwargs(
            request, stream=True, **kwargs
        )
        request_kwargs["stream_options"] = {"include_usage": True}

        async with self._sdk_session() as client:
            stream = await client.chat.completions.create(**request_kwargs)
            try:
                async for event in stream:
                    usage_dict = self._extract_usage(event)

                    # 独立 usage-only 事件（OpenAI 标准流式在最终内容 chunk 后补发）
                    if not event.choices:
                        if usage_dict:
                            yield LLMStreamChunk(
                                is_final=True, usage=_chunk_usage(usage_dict)
                            )
                        continue

                    choice = event.choices[0]
                    delta = choice.delta

                    chunk = LLMStreamChunk()
                    # 非标准端点：usage 直接挂在最后一个带内容的 chunk 上
                    if usage_dict:
                        chunk.usage = _chunk_usage(usage_dict)

                    # Text content
                    if delta.content:
                        chunk.delta_text = delta.content

                    # Reasoning content: standard reasoning_content, or non-standard
                    # reasoning stashed in delta.model_extra (this plugin's raison d'être)
                    reasoning = getattr(delta, "reasoning_content", "") or ""
                    if not reasoning:
                        extra = getattr(delta, "model_extra", None)
                        if isinstance(extra, dict):
                            reasoning = extra.get("reasoning", "") or ""
                    if reasoning:
                        chunk.delta_reasoning = reasoning

                    # Tool calls — pass through raw incremental deltas from SDK
                    if delta.tool_calls:
                        for tc in delta.tool_calls:
                            fragment = {
                                "index": tc.index,
                                "id": tc.id or "",
                                "type": "function",
                                "function": {
                                    "name": tc.function.name
                                    if tc.function and tc.function.name
                                    else "",
                                    "arguments": tc.function.arguments
                                    if tc.function and tc.function.arguments
                                    else "",
                                },
                            }
                            chunk.tool_calls_delta.append(fragment)

                    # Finish reason
                    finish_reason = choice.finish_reason
                    if finish_reason:
                        chunk.is_final = True
                        chunk.finish_reason = finish_reason

                    yield chunk
            finally:
                aclose = getattr(stream, "aclose", None)
                if callable(aclose):
                    try:
                        await aclose()
                    except Exception:
                        logger.debug(
                            "[openai-stream-compat] stream close failed", exc_info=True
                        )

    async def _chat_envelope(self, request: LLMRequest, **kwargs) -> LLMResponse:
        kwargs.pop("stream", None)
        request_kwargs = await self._prepare_request_kwargs(request, **kwargs)

        start = time.perf_counter()
        async with self._sdk_session() as client:
            response = await client.chat.completions.create(**request_kwargs)
        elapsed = round(time.perf_counter() - start, 2)

        bridge = bridge_cfg(self.model)
        env_path_raw = bridge.get("envelope_path")
        if env_path_raw is None:
            env_path = DEFAULT_ENVELOPE_PATH
        elif str(env_path_raw).strip() == "":
            env_path = None  # 空串 = 显式禁用信封兜底
        else:
            env_path = str(env_path_raw).strip()
        content_path = bridge.get("content_path") or DEFAULT_CONTENT_PATH
        reasoning_path = bridge.get("reasoning_path") or DEFAULT_REASONING_PATH
        tool_calls_path = bridge.get("tool_calls_path") or DEFAULT_TOOL_CALLS_PATH
        usage_path = bridge.get("usage_path") or DEFAULT_USAGE_PATH

        resp = LLMResponse("")
        resp.time_consumed = elapsed

        # 信封根：model_extra[envelope_path]（可能为 list，取首个）
        extra = getattr(response, "model_extra", None)
        envelope = None
        if env_path and isinstance(extra, dict):
            envelope = extra.get(env_path)
        if isinstance(envelope, list) and envelope:
            envelope = envelope[0]

        # 标准路径取不到时，退回从信封取（路径相对信封根）
        def _extract(resp_obj, path, alt_path=None):
            val = dig(resp_obj, path)
            if val is not None:
                return val
            if envelope is not None:
                val = dig(envelope, path)
                if val is not None:
                    return val
                if alt_path:
                    val = dig(envelope, alt_path)
                    if val is not None:
                        return val
            return None

        # 推理字段名兼容：reasoning → reasoning_content
        alt_reasoning = None
        if reasoning_path.endswith(".reasoning"):
            alt_reasoning = reasoning_path[: -len(".reasoning")] + ".reasoning_content"

        content = _extract(response, content_path)
        reasoning = _extract(response, reasoning_path, alt_reasoning)
        tool_calls = _extract(response, tool_calls_path)
        usage = _extract(response, usage_path)

        if content is not None:
            resp.text_response = content if isinstance(content, str) else str(content)
        if reasoning is not None:
            resp.reasoning_content = (
                reasoning if isinstance(reasoning, str) else str(reasoning)
            )

        if tool_calls:
            for tc in tool_calls:
                d = to_dict(tc)
                if not d:
                    continue
                fn = d.get("function") or {}
                resp.tool_calls.append({
                    "id": d.get("id", ""),
                    "type": "function",
                    "function": {
                        "name": fn.get("name", "") if isinstance(fn, dict) else "",
                        "arguments": fn.get("arguments", "") if isinstance(fn, dict) else "",
                    },
                })

        if isinstance(usage, dict):
            in_t = usage.get("prompt_tokens")
            if in_t is None:
                in_t = usage.get("input_tokens")
            out_t = usage.get("completion_tokens")
            if out_t is None:
                out_t = usage.get("output_tokens")
            details = usage.get("prompt_tokens_details") or {}
            cached = details.get("cached_tokens")
            if cached is None:
                cached = usage.get("cached_tokens")
            resp.input_tokens = in_t
            resp.output_tokens = out_t
            resp.cached_tokens = cached
        elif usage is not None:
            resp.input_tokens = getattr(usage, "prompt_tokens", None)
            resp.output_tokens = getattr(usage, "completion_tokens", None)
            details = getattr(usage, "prompt_tokens_details", None)
            if details is not None:
                resp.cached_tokens = getattr(details, "cached_tokens", None)

        if not (resp.text_response or resp.reasoning_content or resp.tool_calls):
            logger.warning(
                "[openai-stream-compat] envelope parse returned empty; "
                "check envelope/content paths for this endpoint"
            )
        elif debug_enabled():
            logger.info(
                "[openai-stream-compat] debug: envelope ok "
                f"(content={bool(resp.text_response)} reasoning={bool(resp.reasoning_content)} "
                f"tool_calls={len(resp.tool_calls)} in={resp.input_tokens} out={resp.output_tokens})"
            )
        return resp
