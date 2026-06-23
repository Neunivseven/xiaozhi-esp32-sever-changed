#!/usr/bin/env python3
"""
快速测试当前配置中的 LLM（含 DeepSeek OpenAI 兼容接口）。
用法（在 xiaozhi-server 目录下）:
  python tools/quick_llm_test.py                    # 交互：输入对话，流式打印回复（多轮保留上下文）
  python tools/quick_llm_test.py -m "你好"          # 非交互：只发一句后退出
  python tools/quick_llm_test.py -m "ping" -n 5     # 同一句话连发 5 次（压测）
  DEEPSEEK_API_KEY=sk-xxx python tools/quick_llm_test.py

  # function_call：仿照 core/connection.py + core/providers/llm/openai/openai.py
  # （tools 去重、parallel_tool_calls=False、流式合并 tool_calls、再发 tool 结果续写）
  python tools/quick_llm_test.py --functioncall -m "沈阳今天天气怎么样？请用工具查询。"
  python tools/quick_llm_test.py --functioncall --fc-import -m "查一下农历"
  python tools/quick_llm_test.py --functioncall --fc-import --fc-device-tools -m "设备音量多少？"
  python tools/quick_llm_test.py --functioncall --fc-json ./my_tools.json -m "测试"

  # DeepSeek V4 默认「思考模式」：带 tool_calls 时下一轮必须在 assistant 中带 reasoning_content
  # （https://api-docs.deepseek.com/guides/thinking_mode#tool-calls ）。
  # 默认与主项目 openai 适配器一致：对 api.deepseek.com 发送 extra_body thinking=disabled（等同官方 Non-thinking Tool Calls）。
  # 若要测思考链 + 工具，请加：--fc-thinking（脚本会流式累积 reasoning_content 并写回 messages）。

依赖（最小集，无需 loguru）:
  pip install PyYAML httpx openai

交互模式下输入 exit / quit / q 或 Ctrl+D 结束。

说明：
- 若 data/.config.yaml 存在且含 manager-api.url，完整运行时配置会从 API 合并；
  本脚本只做「默认 config.yaml + data/.config.yaml」的本地合并，与纯本地部署一致。
- 服务端若启用智控台拉配置，请以智控台实际下发的 LLM 为准，可把对应条目拷到本地 LLM 段落测试。
- --fc-import 会 import 项目内 ToolManager+ServerPluginExecutor，需完整 Python 路径与插件依赖；
  失败时退回内置示例 tools。
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
import uuid
import unicodedata
from collections import Counter
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _read_yaml(path: str):
    try:
        import yaml  # PyYAML（requirements 未单独列出时常见缺失，见下方提示）
    except ImportError:
        print(
            "缺少 PyYAML，请安装：pip install PyYAML\n"
            "或安装完整依赖：pip install -r requirements.txt"
        )
        raise SystemExit(1)
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _merge_configs(default, custom):
    """与 config.config_loader.merge_configs 等价，避免导入 manage_api_client（依赖 httpx）。"""
    from collections.abc import Mapping

    if not isinstance(default, Mapping) or not isinstance(custom, Mapping):
        return custom
    merged = dict(default)
    for key, value in custom.items():
        if (
            key in merged
            and isinstance(merged[key], Mapping)
            and isinstance(value, Mapping)
        ):
            merged[key] = _merge_configs(merged[key], value)
        else:
            merged[key] = value
    return merged


def _merge_local_configs():
    default = _read_yaml(os.path.join(ROOT, "config.yaml"))
    custom_path = os.path.join(ROOT, "data", ".config.yaml")
    if os.path.isfile(custom_path):
        custom = _read_yaml(custom_path)
        if custom.get("manager-api", {}).get("url"):
            print(
                "提示: data/.config.yaml 含 manager-api；完整合并需在线拉取。"
                "仅本地合并用于快速探测；若与线上一致请核对智控台 LLM 配置。\n"
            )
        return _merge_configs(default, custom)
    return default


# ----- function_call：与 openai.py 对齐的 tools 去重（不 import 项目 logger）-----


def _nfkc_key(name: str) -> str:
    return unicodedata.normalize("NFKC", name).strip().casefold()


def _tool_item_function_name(item: dict) -> str | None:
    fn = item.get("function")
    if isinstance(fn, dict):
        n = fn.get("name")
        if n is not None and str(n).strip():
            return str(n).strip()
    n = item.get("name")
    if n is not None and str(n).strip():
        return str(n).strip()
    return None


def dedupe_tools_for_chat_completions(tools: list | None) -> list | None:
    """对齐 core/providers/llm/openai/openai.py::dedupe_chat_completion_tools。"""
    if tools is None:
        return None
    if not isinstance(tools, list):
        return tools
    orig = len(tools)
    tools = copy.deepcopy(tools)
    seen: set[str] = set()
    out: list = []
    dropped_dup = 0
    dropped_noname = 0
    dropped_names: list[str] = []
    for item in tools:
        if not isinstance(item, dict):
            continue
        name = _tool_item_function_name(item)
        if name is None:
            dropped_noname += 1
            continue
        k = _nfkc_key(name)
        if k in seen:
            dropped_dup += 1
            dropped_names.append(name)
            continue
        seen.add(k)
        out.append(item)
    if dropped_dup or dropped_noname:
        print(
            f"[tools 去重] 原始={orig} 输出={len(out)} "
            f"丢弃(无名)={dropped_noname} 丢弃(重复)={dropped_dup} 示例名={dropped_names[:6]}"
        )
    return out


def summarize_tool_names(tools: list | None) -> tuple[list[str], list[str]]:
    names: list[str] = []
    for t in tools or []:
        if isinstance(t, dict):
            n = _tool_item_function_name(t)
            if n:
                names.append(n)
    c = Counter(_nfkc_key(n) for n in names)
    dups = [k for k, v in c.items() if v > 1]
    return names, dups


def _merge_tool_calls(tool_calls_list: list, tools_call) -> None:
    """对齐 core/connection.py::_merge_tool_calls（流式增量）。"""
    if not tools_call:
        return
    for tool_call in tools_call:
        tool_index = getattr(tool_call, "index", None)
        if tool_index is None:
            fn = getattr(tool_call, "function", None)
            name = getattr(fn, "name", None) if fn is not None else None
            if name:
                tool_index = len(tool_calls_list)
            else:
                tool_index = len(tool_calls_list) - 1 if tool_calls_list else 0
        while tool_index >= len(tool_calls_list):
            tool_calls_list.append({"id": "", "name": "", "arguments": ""})
        if tool_call.id:
            tool_calls_list[tool_index]["id"] = tool_call.id
        fn = getattr(tool_call, "function", None)
        if fn is not None:
            if fn.name:
                tool_calls_list[tool_index]["name"] = fn.name
            if fn.arguments:
                tool_calls_list[tool_index]["arguments"] += fn.arguments


def _builtin_sample_tools() -> list[dict[str, Any]]:
    """与仓库插件 schema 结构一致的最小示例（不执行真实插件）。"""
    return [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "获取某地天气（测试用）",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {"type": "string", "description": "城市名"},
                        "lang": {"type": "string", "description": "语言代码"},
                    },
                    "required": ["lang"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_lunar",
                "description": "查询农历（测试用）",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "handle_exit_intent",
                "description": "退出对话（测试勿真退）",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "say_goodbye": {"type": "string"},
                    },
                },
            },
        },
    ]


def _builtin_device_mcp_tools() -> list[dict[str, Any]]:
    """与设备 MCP sanitize 后命名一致的一组示例（用于压 tools 数量/唯一性）。"""
    specs = [
        ("self_get_device_status", "设备状态", {}),
        ("self_audio_speaker_set_volume", "设置音量", {"volume": {"type": "integer"}}),
        ("self_lamp_get_state", "灯状态", {}),
        ("self_lamp_turn_on", "开灯", {}),
        ("self_lamp_turn_off", "关灯", {}),
        ("self_motor_get_state", "电机状态", {}),
        ("self_motor_forward", "前进", {}),
        ("self_motor_backward", "后退", {}),
        ("self_motor_stop", "停止", {}),
    ]
    out = []
    for name, desc, props in specs:
        out.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": desc,
                    "parameters": {
                        "type": "object",
                        "properties": props,
                        "required": list(props.keys()) if props else [],
                    },
                },
            }
        )
    return out


def try_load_project_plugin_tools(cfg: dict) -> list[dict[str, Any]] | None:
    """用 ToolManager + ServerPluginExecutor 拉取与线上一致的插件 tools 描述（无 WebSocket/无 MCP）。"""
    try:
        from plugins_func.loadplugins import auto_import_modules
        from core.providers.tools.unified_tool_manager import ToolManager
        from core.providers.tools.server_plugins.plugin_executor import ServerPluginExecutor
        from core.providers.tools.base.tool_types import ToolType
    except ImportError as e:
        print(f"[--fc-import] 无法导入项目模块: {e}")
        return None

    class _Conn:
        __slots__ = ("config",)

        def __init__(self, config: dict):
            self.config = config

    try:
        auto_import_modules("plugins_func.functions")
        conn = _Conn(cfg)
        tm = ToolManager(conn)
        tm.register_executor(ToolType.SERVER_PLUGIN, ServerPluginExecutor(conn))
        descs = tm.get_function_descriptions()
        print(f"[--fc-import] 已从配置加载插件工具 {len(descs)} 条")
        return descs
    except Exception as e:
        print(f"[--fc-import] 构建工具列表失败: {e}")
        return None


def _stub_tool_result(name: str, arguments_json: str) -> str:
    """模拟工具返回（仅测试链路，不调真实 API）。"""
    try:
        args = json.loads(arguments_json) if arguments_json else {}
    except json.JSONDecodeError:
        args = {}
    loc = args.get("location") or "本地"
    if name == "get_weather":
        return json.dumps(
            {"source": "stub", "location": loc, "summary": "晴 22°C", "ok": True},
            ensure_ascii=False,
        )
    if name == "get_lunar":
        return json.dumps({"source": "stub", "lunar": "正月初一（示例）"}, ensure_ascii=False)
    if name == "handle_exit_intent":
        return json.dumps({"source": "stub", "note": "测试未执行退出"}, ensure_ascii=False)
    if name.startswith("self_"):
        return json.dumps(
            {"source": "stub", "tool": name, "ok": True, "mock": "device"},
            ensure_ascii=False,
        )
    return json.dumps({"source": "stub", "tool": name, "args": args}, ensure_ascii=False)


def _openai_extra_body_for_host(
    base_url: str, *, fc_thinking: bool = False
) -> dict[str, Any]:
    """与主项目 LLM 适配器一致：部分厂商需在 extra_body 中关闭 thinking。

    DeepSeek V4 默认 thinking=enabled；带 tool_calls 时若未在下一轮原样带回
    assistant 的 reasoning_content 会 400（官方文档 Thinking Mode - Tool Calls）。
    默认关闭 thinking，行为与官方 Non-thinking Tool Calls 示例一致。
    若 fc_thinking=True，则不对 DeepSeek 注入 disabled（须由调用方累积并回传 reasoning_content）。
    """
    from urllib.parse import urlparse

    domain = urlparse(str(base_url)).netloc or ""
    extra: dict[str, Any] = {}
    if "bigmodel.cn" in domain:
        extra["thinking"] = {"type": "disabled"}
    if "deepseek.com" in domain and not fc_thinking:
        extra["thinking"] = {"type": "disabled"}
    return extra


def _make_openai_client(llm_cfg: dict, trust_env: bool):
    import httpx
    from openai import OpenAI

    api_key = llm_cfg.get("api_key")
    base_url = llm_cfg.get("base_url") or llm_cfg.get("url")
    timeout_cfg = llm_cfg.get("timeout")
    if isinstance(timeout_cfg, dict):
        custom_timeout = httpx.Timeout(
            pool=timeout_cfg.get("pool", 2.0),
            connect=timeout_cfg.get("connect", 3.0),
            write=timeout_cfg.get("write", 5.0),
            read=timeout_cfg.get("read", 120.0),
        )
    elif isinstance(timeout_cfg, (int, float)) and timeout_cfg > 0:
        custom_timeout = httpx.Timeout(timeout_cfg)
    else:
        custom_timeout = httpx.Timeout(300.0)
    http_client = httpx.Client(trust_env=trust_env, timeout=custom_timeout)
    return OpenAI(api_key=api_key, base_url=base_url, http_client=http_client)


def _optional_numeric_params(llm_cfg: dict) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in ("max_tokens", "temperature", "top_p", "frequency_penalty"):
        v = llm_cfg.get(key)
        if v is None or v == "":
            continue
        try:
            if key == "max_tokens":
                out[key] = int(v)
            else:
                out[key] = float(v)
        except (ValueError, TypeError):
            pass
    return out


def _iter_openai_stream_chunks(llm_cfg: dict, dialogue: list, *, trust_env: bool = False):
    """
    与 core.providers.llm.openai 的流式调用一致（OpenAI 兼容 HTTP），
    不 import 项目内模块，避免拉取 loguru 等全量依赖。

    trust_env=False：忽略 HTTP_PROXY / ALL_PROXY 等，避免本机 socks 代理未装 socksio 时报
    Unknown scheme for proxy URL 'socks://...'。
    """
    try:
        import httpx
        from openai import OpenAI
    except ImportError as e:
        print(
            "缺少依赖，请执行: pip install httpx openai\n"
            f"详情: {e}"
        )
        raise SystemExit(1)

    api_key = llm_cfg.get("api_key")
    base_url = llm_cfg.get("base_url") or llm_cfg.get("url")
    model_name = llm_cfg.get("model_name")
    if not api_key or not base_url or not model_name:
        raise ValueError("LLM 配置缺少 api_key、url/base_url 或 model_name")

    timeout_cfg = llm_cfg.get("timeout")
    if isinstance(timeout_cfg, dict):
        custom_timeout = httpx.Timeout(
            pool=timeout_cfg.get("pool", 2.0),
            connect=timeout_cfg.get("connect", 3.0),
            write=timeout_cfg.get("write", 5.0),
            read=timeout_cfg.get("read", 60.0),
        )
    elif isinstance(timeout_cfg, (int, float)) and timeout_cfg > 0:
        custom_timeout = httpx.Timeout(timeout_cfg)
    else:
        custom_timeout = httpx.Timeout(300.0)

    # 使用自定义 httpx 客户端；默认不信任环境变量代理（规避 SOCKS 需额外依赖）
    http_client = httpx.Client(trust_env=trust_env, timeout=custom_timeout)
    client = OpenAI(api_key=api_key, base_url=base_url, http_client=http_client)

    request_params = {
        "model": model_name,
        "messages": dialogue,
        "stream": True,
    }
    eb = _openai_extra_body_for_host(base_url)
    if eb:
        request_params.setdefault("extra_body", {}).update(eb)

    stream = client.chat.completions.create(**request_params)
    try:
        for chunk in stream:
            if not getattr(chunk, "choices", None):
                continue
            delta = chunk.choices[0].delta
            content = getattr(delta, "content", "") or ""
            if content:
                yield content
    finally:
        stream.close()


def _run_one_turn(
    llm_cfg: dict,
    dialogue: list,
    *,
    trust_env: bool,
) -> tuple[bool, str]:
    """
    对当前 dialogue 发起一次流式请求；成功返回 (True, 完整助手文本)，失败 (False, "")。
    """
    t0 = time.perf_counter()
    first = None
    full: list[str] = []
    try:
        for chunk in _iter_openai_stream_chunks(llm_cfg, dialogue, trust_env=trust_env):
            if chunk:
                full.append(chunk)
                if first is None:
                    first = time.perf_counter() - t0
                    print("\n助手: ", end="", flush=True)
                print(chunk, end="", flush=True)
        elapsed = time.perf_counter() - t0
        text = "".join(full)
        print()
        print(
            f"[首字延迟 {first:.2f}s  总耗时 {elapsed:.2f}s  长度 {len(text)}]"
            if first is not None
            else f"[总耗时 {elapsed:.2f}s  无输出]"
        )
        return True, text
    except Exception as e:
        print()
        print(f"请求失败: {type(e).__name__}: {e}")
        err_s = str(e).lower()
        if "429" in err_s or "rate" in err_s or "busy" in err_s or "负载" in str(e):
            print("（疑似限流或服务繁忙，可稍后重试或换时段）")
        return False, ""


def _fc_stream_one_round(
    client,
    llm_cfg: dict,
    dialogue: list,
    tools: list | None,
    *,
    fc_thinking: bool = False,
) -> tuple[bool, str, list, str]:
    """
    单次 Chat Completions（含 tools），对齐 openai.response_with_functions 的请求形态。
    返回 (成功, 助手可见文本, 合并后的 tool_calls_list, reasoning_content 拼接)；    失败 (_, _, [], "")。
    """
    model_name = llm_cfg.get("model_name")
    base_url = llm_cfg.get("base_url") or llm_cfg.get("url") or ""
    tools_use = dedupe_tools_for_chat_completions(copy.deepcopy(tools))
    names, dups = summarize_tool_names(tools_use)
    print(f"\n[function_call] 本轮 tools={len(tools_use or [])} names={names}")
    if dups:
        print(f"[function_call] 警告: NFKC 归一化后重复键={dups}")

    request_params: dict[str, Any] = {
        "model": model_name,
        "messages": dialogue,
        "stream": True,
        "tools": tools_use,
        "parallel_tool_calls": False,
    }
    request_params.update(_optional_numeric_params(llm_cfg))
    eb = _openai_extra_body_for_host(base_url, fc_thinking=fc_thinking)
    if eb:
        request_params.setdefault("extra_body", {}).update(eb)

    dbg = {k: v for k, v in request_params.items() if k != "tools"}
    dbg["tools_count"] = len(tools_use or [])
    print(f"[function_call] create 参数摘要: {json.dumps(dbg, ensure_ascii=False)[:800]}")

    tool_calls_list: list[dict[str, str]] = []
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    try:
        stream = client.chat.completions.create(**request_params)
    except Exception as e:
        print(f"[function_call] chat.completions.create 失败: {type(e).__name__}: {e}")
        err_s = str(e).lower()
        if "unique" in err_s or "400" in str(e):
            print(
                f"[function_call] 疑似 tools 相关 400；本地解析到的 function.name 列表: {names}"
            )
        if "reasoning_content" in err_s:
            print(
                "[function_call] 提示: DeepSeek 思考模式要求在 tool 后续轮带回 assistant 的 "
                "reasoning_content；默认已 extra_body thinking=disabled。"
                "若需 CoT，请加 --fc-thinking 并确保流式拼接 reasoning_content。"
            )
        return False, "", [], ""

    print("\n助手: ", end="", flush=True)
    t0 = time.perf_counter()
    first = None
    try:
        for chunk in stream:
            if not getattr(chunk, "choices", None):
                continue
            delta = chunk.choices[0].delta
            rc = getattr(delta, "reasoning_content", None) or ""
            if rc:
                reasoning_parts.append(rc)
            content = getattr(delta, "content", None) or ""
            if content:
                text_parts.append(content)
                if first is None:
                    first = time.perf_counter() - t0
                print(content, end="", flush=True)
            tcalls = getattr(delta, "tool_calls", None)
            if tcalls:
                _merge_tool_calls(tool_calls_list, tcalls)
    finally:
        stream.close()
    print()
    full_text = "".join(text_parts)
    full_reasoning = "".join(reasoning_parts)
    if fc_thinking and full_reasoning:
        print(
            f"[function_call] 本轮流式 reasoning_content 共 {len(full_reasoning)} 字符"
            "（将写入本轮 assistant，供下一次 chat.completions 使用）"
        )
    elapsed = time.perf_counter() - t0
    if first is not None:
        print(f"[function_call] 首字 {first:.2f}s 总 {elapsed:.2f}s 文本长度 {len(full_text)}")
    else:
        print(f"[function_call] 总 {elapsed:.2f}s 无文本增量（可能仅有 tool_calls）")

    # 补全缺失的 tool_call id（与线上部分网关兼容）
    for tc in tool_calls_list:
        if not tc.get("id"):
            tc["id"] = f"call_{uuid.uuid4().hex[:24]}"
    return True, full_text, tool_calls_list, full_reasoning


def run_function_call_flow(
    llm_cfg: dict,
    *,
    user_message: str,
    system_prompt: str,
    trust_env: bool,
    tools: list,
    max_rounds: int,
    fc_thinking: bool = False,
) -> int:
    """多轮：模型 tool_calls -> 写入 assistant/tool -> 再请求，直到无工具或达上限。"""
    client = _make_openai_client(llm_cfg, trust_env)
    dialogue: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
    ]

    for rnd in range(max_rounds):
        print(
            f"\n=== function_call API 第 {rnd + 1} 次请求（本模式最多 {max_rounds} 次，"
            f"有「多步工具链」才会用满；当前 messages 条数={len(dialogue)}）==="
        )
        ok, assistant_text, tc_list, reasoning_text = _fc_stream_one_round(
            client, llm_cfg, dialogue, tools, fc_thinking=fc_thinking
        )
        if not ok:
            return 1
        usable = [tc for tc in tc_list if (tc.get("name") or "").strip()]
        if not usable:
            if assistant_text or reasoning_text:
                m: dict[str, Any] = {"role": "assistant", "content": assistant_text or ""}
                if reasoning_text:
                    m["reasoning_content"] = reasoning_text
                dialogue.append(m)
            print(
                "[function_call] 模型本轮未再发起 tool_calls，流程正常结束。"
                "（单工具天气类通常共 2 次 API：①要工具 ②根据工具结果回复；"
                "只有「先查日期再查天气」等多步链才会出现第 3、4 次。）"
            )
            return 0
        # assistant + tool_calls（DeepSeek 思考模式须带 reasoning_content，见官方 Tool Calls 文档）
        tool_calls_payload = []
        for tc in usable:
            tool_calls_payload.append(
                {
                    "id": tc["id"],
                    "type": "function",
                    "function": {
                        "name": tc["name"],
                        "arguments": tc["arguments"] if tc.get("arguments") else "{}",
                    },
                }
            )
        asst_msg: dict[str, Any] = {"role": "assistant", "tool_calls": tool_calls_payload}
        if assistant_text:
            asst_msg["content"] = assistant_text
        if reasoning_text:
            asst_msg["reasoning_content"] = reasoning_text
        dialogue.append(asst_msg)
        for tc in usable:
            result = _stub_tool_result(tc["name"], tc.get("arguments") or "")
            print(f"[stub tool] {tc['name']}({tc.get('arguments')!r}) -> {result[:200]}...")
            dialogue.append(
                {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": result,
                }
            )
        # 若已达最后一轮仍有工具需求，不再请求，避免死循环
        if rnd == max_rounds - 1:
            print("[function_call] 已达 max_rounds，不再续写。")
            return 0
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="LLM 连通性快速测试（交互或非交互）")
    parser.add_argument(
        "--llm-name",
        default=None,
        help="覆盖 selected_module.LLM（默认读配置文件）",
    )
    parser.add_argument(
        "-m",
        "--message",
        default=None,
        help="非交互：只发送这一条用户消息然后退出；不传则进入交互多轮对话",
    )
    parser.add_argument(
        "-n",
        "--requests",
        type=int,
        default=1,
        help="与 -m 合用：同一句话重复请求次数（压测）；交互模式下忽略",
    )
    parser.add_argument(
        "--system",
        default=None,
        help="system 提示词（默认：简短乐于助人的助手）",
    )
    parser.add_argument(
        "--env-proxy",
        action="store_true",
        help="使用系统环境变量中的 HTTP(S) 代理；默认关闭（避免 socks:// 需 pip install httpx[socks]）",
    )
    parser.add_argument(
        "--functioncall",
        "--fc",
        action="store_true",
        help="function_call 模式：带 tools 流式请求，合并 tool_calls，stub 执行工具后续写（对齐主项目 openai 适配器）",
    )
    parser.add_argument(
        "--fc-import",
        action="store_true",
        help="从项目 ToolManager+ServerPluginExecutor 加载 config 中 Intent.function_call 的插件 tools（需完整依赖）",
    )
    parser.add_argument(
        "--fc-device-tools",
        action="store_true",
        help="在 tools 列表末尾追加一组设备 MCP 风格示例工具（模拟线上一共十几条 tools）",
    )
    parser.add_argument(
        "--fc-json",
        default=None,
        metavar="PATH",
        help="从 JSON 文件加载 tools 数组（OpenAI 格式），与内置/--fc-import 合并",
    )
    parser.add_argument(
        "--fc-max-rounds",
        type=int,
        default=4,
        help="含 tools 的 chat.completions 最多请求次数（上限，非固定跑满；单工具天气通常 2 次即可结束）",
    )
    parser.add_argument(
        "--fc-thinking",
        action="store_true",
        help="DeepSeek：不注入 thinking=disabled，并流式累积 reasoning_content 写回 assistant（对齐官方 Thinking+Tool 示例）",
    )
    args = parser.parse_args()

    os.chdir(ROOT)

    try:
        cfg = _merge_local_configs()
    except Exception as e:
        print(f"读取配置失败: {e}")
        return 1

    llm_key = args.llm_name or cfg.get("selected_module", {}).get("LLM")
    if not llm_key:
        print("配置中未设置 selected_module.LLM")
        return 1

    llm_block = cfg.get("LLM", {}).get(llm_key)
    if not llm_block:
        print(f"未找到 LLM.{llm_key}")
        return 1

    llm_cfg = dict(llm_block)
    # 环境变量覆盖 api_key（不写日志）
    for env in ("DEEPSEEK_API_KEY", "OPENAI_API_KEY", "LLM_API_KEY"):
        v = os.environ.get(env)
        if v:
            llm_cfg["api_key"] = v
            print(f"已用环境变量 {env} 覆盖 api_key")
            break

    api_key = llm_cfg.get("api_key", "")
    if not api_key or "你的" in str(api_key):
        print("请在 config.yaml / data/.config.yaml 中填写有效 api_key，或设置 DEEPSEEK_API_KEY")
        return 1

    llm_type = llm_cfg.get("type", llm_key)
    print(f"模块名: {llm_key}  适配器 type: {llm_type}")
    base = llm_cfg.get("base_url") or llm_cfg.get("url", "")
    print(f"base_url: {base}")
    print(f"model_name: {llm_cfg.get('model_name', '')}")

    if llm_type != "openai":
        print(
            f"本快速脚本仅直接测试 type=openai 的接口（当前为 {llm_type}）。\n"
            "请改用虚拟环境安装完整依赖后运行主服务，或临时把该 LLM 的 type 设为 openai。"
        )
        return 1

    # ----- function_call 专项（与主项目 openai 适配器请求形态一致）-----
    if args.functioncall:
        tools: list[dict[str, Any]] = []
        if args.fc_import:
            loaded = try_load_project_plugin_tools(cfg)
            if loaded and len(loaded) > 0:
                tools = loaded
            else:
                print("[function_call] 回退到内置示例 tools")
                tools = _builtin_sample_tools()
        else:
            tools = _builtin_sample_tools()
        if args.fc_device_tools:
            tools = tools + _builtin_device_mcp_tools()
        if args.fc_json:
            try:
                with open(args.fc_json, "r", encoding="utf-8") as f:
                    extra = json.load(f)
            except Exception as e:
                print(f"读取 --fc-json 失败: {e}")
                return 1
            if not isinstance(extra, list):
                print("--fc-json 文件顶层须为 JSON 数组（tools 列表）")
                return 1
            tools.extend(extra)
        tools = dedupe_tools_for_chat_completions(tools) or []
        names, dups = summarize_tool_names(tools)
        if dups:
            print(f"[function_call] 合并后仍有重复键（不应出现）: {dups}")
        system_fc = args.system or (
            "你是语音助手。用户问天气时必须调用 get_weather，参数 location 为城市名、lang 为 zh_CN；"
            "不要编造实时气温。若需农历可调用 get_lunar。"
        )
        user_fc = args.message or (
            "沈阳今天天气怎么样？请调用 get_weather，location 为沈阳，lang 为 zh_CN。"
        )
        print(f"[function_call] 用户句: {user_fc}")
        return run_function_call_flow(
            llm_cfg,
            user_message=user_fc,
            system_prompt=system_fc,
            trust_env=args.env_proxy,
            tools=tools,
            max_rounds=max(1, int(args.fc_max_rounds)),
            fc_thinking=args.fc_thinking,
        )

    system_content = args.system or "你是一个乐于助人的助手，回答简洁清晰。"

    # ----- 非交互：-m 重复 -n 次（同一 dialogue，仅 user 一条时可理解为压测）-----
    if args.message is not None:
        dialogue = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": args.message},
        ]
        errors = 0
        for i in range(args.requests):
            print(f"\n--- 第 {i + 1}/{args.requests} 次请求 ---")
            ok, _ = _run_one_turn(llm_cfg, dialogue, trust_env=args.env_proxy)
            if not ok:
                errors += 1
        return 1 if errors == args.requests else 0

    # ----- 交互多轮 -----
    dialogue = [{"role": "system", "content": system_content}]
    print("交互模式：输入你的问题，回车发送；exit / quit / q 或 Ctrl+D 结束。")
    print(f"system 提示: {system_content[:80]}{'...' if len(system_content) > 80 else ''}\n")

    errors = 0
    turns = 0
    while True:
        try:
            user_text = input("用户> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n结束。")
            break
        if not user_text:
            continue
        if user_text.lower() in ("exit", "quit", "q"):
            print("结束。")
            break

        dialogue.append({"role": "user", "content": user_text})
        ok, assistant_text = _run_one_turn(
            llm_cfg, dialogue, trust_env=args.env_proxy
        )
        turns += 1
        if ok and assistant_text:
            dialogue.append({"role": "assistant", "content": assistant_text})
        else:
            errors += 1
            # 失败时去掉本轮 user，避免坏上下文堆积；也可保留，此处选择移除
            dialogue.pop()

    return 0 if errors == 0 or turns == 0 else (1 if errors == turns else 0)


if __name__ == "__main__":
    raise SystemExit(main())
