# -*- coding: utf-8 -*-
"""OpenAI 流式兼容桥：3.5.0 下「用量形态」与「流式内容」都必须是对的。

锁住四件事：
  T1 `chat_stream` 产出的文本 / 推理 / 工具增量与假 SSE **逐字一致**（桥接不改内容）；
  T2 产出 chunk 的 `usage` 形态随核心版本（3.4 dict / 3.5.0 TokenUsage），
     且 3.5.0 上 `TokenUsage().merge(chunk.usage)` 可执行（否则框架炸）；
  T3 `chat()`（聚合成非流式）在 3.5.0 上**不再 AttributeError**，且 token 字段正确；
  T4 请求体（model / messages / stream_options）与内核版本无关、无额外字段
     —— 缓存前缀不受本插件影响。

Run: python3 tests/test_usage_and_streaming.py（可用 KIRA_FW 指定框架）
"""
from __future__ import annotations

import asyncio
import copy
import importlib.machinery
import importlib.util
import os
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# 框架的日志写在 <cwd>/data/log.log —— 在 import core.* 之前切到可写目录
os.makedirs("/tmp/osc_test/data", exist_ok=True)
os.chdir("/tmp/osc_test")

FW = os.environ.get("KIRA_FW") or os.environ.get("KIRA_FRAMEWORK_PATH")
if FW and os.path.isdir(os.path.join(FW, "core")):
    sys.path.insert(0, FW)
    (Path(FW) / "data").mkdir(exist_ok=True)

# 以包名导入插件（与框架一致：plugins.<dir>），保证相对导入可用
if "plugins" not in sys.modules:
    pkg = types.ModuleType("plugins")
    pkg.__path__ = [str(ROOT.parent)]
    sys.modules["plugins"] = pkg
ALIAS = "plugins._osc_under_test"
if ALIAS not in sys.modules:
    spec = importlib.machinery.ModuleSpec(ALIAS, None, is_package=True)
    mod = importlib.util.module_from_spec(spec)
    mod.__path__ = [str(ROOT)]
    sys.modules[ALIAS] = mod

from plugins._osc_under_test import main as osc  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(("  PASS  " if cond else "  FAIL  ") + label + ((" — " + str(detail)) if detail else ""))


# ── 假 SDK ────────────────────────────────────────────────────────────────
class _Usage:
    def __init__(self, prompt, completion, cached):
        self.prompt_tokens = prompt
        self.completion_tokens = completion
        self.prompt_tokens_details = types.SimpleNamespace(cached_tokens=cached)


class _Delta:
    def __init__(self, content=None, reasoning=None, tool_calls=None):
        self.content = content
        self.reasoning_content = reasoning
        self.tool_calls = tool_calls
        self.model_extra = {}


class _Choice:
    def __init__(self, delta, finish_reason=None):
        self.delta = delta
        self.finish_reason = finish_reason


class _Event:
    def __init__(self, choices, usage=None):
        self.choices = choices
        self.usage = usage


class _Fn:
    def __init__(self, name=None, arguments=None):
        self.name = name
        self.arguments = arguments


class _TC:
    def __init__(self, index, id=None, name=None, arguments=None):
        self.index = index
        self.id = id
        self.function = _Fn(name, arguments)


class _Stream:
    def __init__(self, events):
        self._events = events

    def __aiter__(self):
        self._it = iter(self._events)
        return self

    async def __anext__(self):
        try:
            return next(self._it)
        except StopIteration:
            raise StopAsyncIteration from None


class _Completions:
    def __init__(self, captured, events):
        self._captured = captured
        self._events = events

    async def create(self, **kwargs):
        self._captured.append(copy.deepcopy(kwargs))
        return _Stream(self._events)


class _Chat:
    def __init__(self, captured, events):
        self.completions = _Completions(captured, events)


class _Client:
    def __init__(self, captured, events):
        self.chat = _Chat(captured, events)


def make_client(captured, events):
    from core.provider import ModelInfo

    info = ModelInfo(
        provider_id="p",
        model_id="m",
        model_name="gpt-test",
        model_type="llm",
        provider_name="compat",
        provider_config={"api_key": "sk-x", "base_url": "https://example.invalid/v1"},
        model_config={"max_tokens": 512, "section_advanced": {}},
    )
    client = osc.OpenAIStreamCompatLLMClient(info)
    client._build_client = lambda: _Client(captured, events)  # type: ignore[assignment]
    if hasattr(client, "initialize"):
        asyncio.run(client.initialize())
    return client


def build_events():
    return [
        _Event([_Choice(_Delta(content="你"))]),
        _Event([_Choice(_Delta(content="好"))]),
        _Event([_Choice(_Delta(reasoning="想一想"))]),
        _Event([_Choice(_Delta(tool_calls=[_TC(0, "call_1", "read_file", '{"pa')]))]),
        _Event([_Choice(_Delta(tool_calls=[_TC(0, None, None, 'th": "a"}')]))]),
        # 独立 usage-only 事件（OpenAI 标准位置）
        _Event([], usage=_Usage(120, 30, 100)),
    ]


def expect_usage(usage):
    try:
        from core.provider.token_usage import TokenUsage

        return (
            isinstance(usage, TokenUsage)
            and usage.input_tokens == 120
            and usage.output_tokens == 30
            and usage.cached_tokens == 100
        )
    except ImportError:
        return (
            isinstance(usage, dict)
            and usage.get("input_tokens") == 120
            and usage.get("output_tokens") == 30
            and usage.get("cached_tokens") == 100
        )


def main():
    from core.agent.message import OpenAIMessage
    from core.provider.llm_model import LLMRequest

    req = LLMRequest(
        messages=[
            OpenAIMessage(role="system", content="SYS"),
            OpenAIMessage(role="user", content="嗨"),
        ],
        system_prompt=[],
    )

    # T1 + T2：流式
    captured: list[dict] = []
    client = make_client(captured, build_events())

    async def collect():
        return [c async for c in client.chat_stream(req)]

    chunks = asyncio.run(collect())
    text = "".join(c.delta_text for c in chunks)
    reasoning = "".join(c.delta_reasoning for c in chunks)
    args = "".join(
        (f.get("function") or {}).get("arguments", "")
        for c in chunks for f in (c.tool_calls_delta or [])
    )
    check("T1 文本增量拼接正确", text == "你好", text)
    check("T1 推理增量透传（reasoning 而非 reasoning_content 的端点）", reasoning == "想一想", reasoning)
    check("T1 工具参数分片按序拼接", args == '{"path": "a"}', args)

    last_usage = next((c.usage for c in reversed(chunks) if c.usage), None)
    check("T2 usage 形态与核心一致且数值正确", expect_usage(last_usage), last_usage)

    try:
        from core.provider.token_usage import TokenUsage

        merged = TokenUsage().merge(last_usage)
        check("T2 框架 merge() 可执行（3.5.0 必需）",
              merged.input_tokens == 120 and merged.cached_tokens == 100, merged)
    except ImportError:
        check("T2 旧核心无需 merge（保持 dict）", isinstance(last_usage, dict))

    # 与"父类自己会构造的 kwargs"逐键比较 ⇒ 本插件没有偷偷加任何字段
    expected_keys = set(
        client._build_request_kwargs(
            req, messages=captured[0]["messages"], stream=True
        )
    )
    # 唯一允许的增量就是 stream_options（请求用量，属既有设计）
    check("T4 请求键集合 = 父类 + stream_options（无其它额外字段）",
          set(captured[0]) == expected_keys | {"stream_options"},
          f"extra={sorted(set(captured[0]) - expected_keys)} missing={sorted(expected_keys - set(captured[0]))}")
    check("T4 stream_options.include_usage 正确", captured[0].get("stream_options") == {"include_usage": True},
          captured[0].get("stream_options"))
    check("T4 消息内容未被改写", captured[0]["messages"][-1].get("content") == "嗨",
          captured[0]["messages"][-1])

    # T3：chat() 聚合路径（本插件的默认 bridge 模式）
    captured2: list[dict] = []
    client2 = make_client(captured2, build_events())

    async def call_chat():
        return await client2.chat(req)

    try:
        resp = asyncio.run(call_chat())
    except Exception as exc:  # noqa: BLE001
        check("T3 chat() 聚合不抛异常", False, f"{type(exc).__name__}: {exc}")
    else:
        check("T3 chat() 聚合不抛异常", True)
        check("T3 聚合文本正确", resp.text_response == "你好", resp.text_response)
        check("T3 聚合 input_tokens", resp.input_tokens == 120, resp.input_tokens)
        check("T3 聚合 output_tokens", resp.output_tokens == 30, resp.output_tokens)
        check("T3 聚合 cached_tokens", resp.cached_tokens == 100, resp.cached_tokens)
        check("T3 工具调用聚合", len(resp.tool_calls) == 1 and
              resp.tool_calls[0]["function"]["name"] == "read_file", resp.tool_calls)

    ok = all(results)
    print(f"\nTOTAL {sum(results)}/{len(results)} passed")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
