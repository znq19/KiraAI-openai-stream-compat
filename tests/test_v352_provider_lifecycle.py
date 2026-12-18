# -*- coding: utf-8 -*-
"""v1.2.0 / KiraAI v3.5.2 适配回归：Provider 注册、模型发现、生命周期与资源关闭。

Run: python3 tests/test_v352_provider_lifecycle.py（KIRA_FW 指定框架）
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

os.makedirs("/tmp/osc_test/data", exist_ok=True)
os.chdir("/tmp/osc_test")

FW = os.environ.get("KIRA_FW") or os.environ.get("KIRA_FRAMEWORK_PATH")
if FW and os.path.isdir(os.path.join(FW, "core")):
    sys.path.insert(0, FW)
    (Path(FW) / "data").mkdir(exist_ok=True)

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


class _Usage:
    def __init__(self, prompt, completion, cached):
        self.prompt_tokens = prompt
        self.completion_tokens = completion
        self.prompt_tokens_details = types.SimpleNamespace(cached_tokens=cached)


class _Delta:
    def __init__(self, content=None):
        self.content = content
        self.reasoning_content = None
        self.tool_calls = None
        self.model_extra = {}


class _Choice:
    def __init__(self, delta, finish_reason=None):
        self.delta = delta
        self.finish_reason = finish_reason


class _Event:
    def __init__(self, choices, usage=None):
        self.choices = choices
        self.usage = usage


class _Stream:
    def __init__(self, events):
        self._events = events
        self.closed = 0

    def __aiter__(self):
        self._it = iter(self._events)
        return self

    async def __anext__(self):
        try:
            return next(self._it)
        except StopIteration:
            raise StopAsyncIteration from None

    async def aclose(self):
        self.closed += 1


class _Completions:
    def __init__(self, sdk):
        self._sdk = sdk

    async def create(self, **kwargs):
        self._sdk.captured.append(copy.deepcopy(kwargs))
        return self._sdk.next_stream


class _Chat:
    def __init__(self, sdk):
        self.completions = _Completions(sdk)


class _SDK:
    def __init__(self):
        self.captured = []
        self.next_stream = None
        self.closed = 0
        self.chat = _Chat(self)

    async def close(self):
        self.closed += 1


def make_model():
    from core.provider import ModelInfo

    return ModelInfo(
        provider_id="p",
        model_id="m",
        model_name="gpt-test",
        model_type="llm",
        provider_name="compat",
        provider_config={"api_key": "sk-x", "base_url": "https://example.invalid/v1"},
        model_config={"max_tokens": 512, "section_advanced": {}},
    )


def test_model_discovery():
    print("\n## 1) 模型发现接口")
    try:
        from core.provider import ModelType, RemoteModelInfo
    except Exception:
        print("  SKIP  (legacy framework without RemoteModelInfo)")
        return
    from plugins._osc_under_test.provider import provider as pv

    calls = []

    async def fake_fetch(base_url, api_key, **kw):
        calls.append((base_url, api_key))
        return [RemoteModelInfo(id="upstream-a", name="Upstream A")]

    class _Enricher:
        async def enrich_models(self, models, **kw):
            calls.append(("enrich", kw))
            return models

    orig_fetch, orig_enrich = pv.fetch_openai_models, pv.models_dev_client
    pv.fetch_openai_models = fake_fetch
    pv.models_dev_client = _Enricher()
    try:
        p = osc.OpenAIStreamCompatProvider(
            "p", "Compat", {"base_url": "https://custom.example/v1", "api_key": "k"}
        )
        models = asyncio.run(p.get_model_list(ModelType.LLM))
        check("LLM 返回 RemoteModelInfo 列表", len(models) == 1 and models[0].id == "upstream-a")
        check("自定义 base URL 被保留", calls[0][0] == "https://custom.example/v1", calls[0])
        check("自定义端点不强制绑定内置 provider", calls[1][1]["provider_id"] is None, calls[1])
        other = asyncio.run(p.get_model_list(ModelType.VIDEO))
        check("不支持的类型返回空列表", other == [], other)
        # 缺少 base_url 时回落到 OpenAI 默认地址
        calls.clear()
        p2 = osc.OpenAIStreamCompatProvider("p2", "Compat", {"api_key": "k"})
        asyncio.run(p2.get_model_list(ModelType.LLM))
        check("空 base_url 回落默认地址", calls[0][0] == pv.DEFAULT_BASE_URL, calls[0])
    finally:
        pv.fetch_openai_models, pv.models_dev_client = orig_fetch, orig_enrich


def test_managed_lifecycle():
    print("\n## 2) SDK 生命周期（initialize / self.client / terminate）")
    client = osc.OpenAIStreamCompatLLMClient(make_model())
    if not hasattr(client, "initialize"):
        print("  SKIP  (legacy framework without initialize)")
        return
    sdk = _SDK()
    sdk.next_stream = _Stream([_Event([_Choice(_Delta("hi"), "stop")])])
    builds = []

    def fake_build():
        builds.append(1)
        return sdk

    client._build_client = fake_build

    async def run():
        await client.initialize()
        from core.provider.llm_model import LLMRequest

        req = LLMRequest(messages=[{"role": "user", "content": "x"}])
        chunks = [c async for c in client.chat_stream(req)]
        resp = await client.chat(req)
        await client.terminate()
        return chunks, resp

    chunks, resp = asyncio.run(run())
    check("initialize 只构建一次 SDK", len(builds) == 1, builds)
    check("流式请求复用受管 SDK", len(sdk.captured) >= 2)
    check("流式内容正确", "".join(c.delta_text for c in chunks) == "hi")
    check("chat 聚合正确", resp.text_response == "hi")
    check("terminate 关闭 SDK", sdk.closed == 1, sdk.closed)


def test_stream_closed_on_early_exit():
    print("\n## 3) 提前退出/异常时关闭响应流")
    client = osc.OpenAIStreamCompatLLMClient(make_model())
    sdk = _SDK()
    stream = _Stream([
        _Event([_Choice(_Delta("a"))]),
        _Event([_Choice(_Delta("b"))]),
    ])
    sdk.next_stream = stream
    client._build_client = lambda: sdk

    async def run():
        from core.provider.llm_model import LLMRequest

        req = LLMRequest(messages=[{"role": "user", "content": "x"}])
        gen = client.chat_stream(req)
        first = await anext(gen)
        await gen.aclose()
        return first

    first = asyncio.run(run())
    check("首帧可读", first.delta_text == "a")
    check("提前退出后关闭 SDK 流", stream.closed >= 1, stream.closed)


def test_media_boundary():
    print("\n## 4) 媒体解析边界")
    from core.provider import BaseModelClient

    resolves_media = hasattr(BaseModelClient, "initialize")
    client = osc.OpenAIStreamCompatLLMClient(make_model())
    from core.provider.llm_model import LLMRequest

    req = LLMRequest(messages=[{"role": "user", "content": "x"}])
    calls = []

    import core.utils.media_refs as mr

    orig = mr.resolve_media_references

    async def spy(messages):
        calls.append(1)
        return [{"role": "user", "content": "resolved"}]

    mr.resolve_media_references = spy
    try:
        kwargs = asyncio.run(client._prepare_request_kwargs(req, stream=True))
    finally:
        mr.resolve_media_references = orig
    if resolves_media:
        check("v3.5.2 不再自行解析媒体", calls == [], calls)
        check("请求沿用边界准备好的消息", kwargs["messages"][0]["content"] == "x", kwargs["messages"])
    else:
        check("旧框架仍保留本地媒体解析", len(calls) == 1, calls)
        check("旧框架消息被替换为解析结果", kwargs["messages"][0]["content"] == "resolved")


def test_plugin_registration():
    print("\n## 5) 公共 Provider 注册/注销")
    calls = []

    class Ctx:
        def __init__(self):
            self.config = {"providers": {}}
            self.provider_mgr = types.SimpleNamespace()

        async def register_provider(self, relative_path):
            calls.append(("register", relative_path))
            return "openai-stream-compat"

        async def unregister_provider(self, provider_format):
            calls.append(("unregister", provider_format))
            return True

    plugin = osc.OpenAIStreamCompatPlugin(Ctx(), {})
    plugin.plugin_cfg = {}
    asyncio.run(plugin.initialize())
    asyncio.run(plugin.terminate())
    check("initialize 调用 ctx.register_provider('provider')",
          calls and calls[0] == ("register", "provider"), calls)
    check("terminate 调用 ctx.unregister_provider(format)",
          len(calls) > 1 and calls[1] == ("unregister", "openai-stream-compat"), calls)


def main():
    test_model_discovery()
    test_managed_lifecycle()
    test_stream_closed_on_early_exit()
    test_media_boundary()
    test_plugin_registration()
    passed = sum(results)
    print(f"\nTOTAL {passed}/{len(results)} passed")
    sys.exit(0 if passed == len(results) else 1)


if __name__ == "__main__":
    main()
