import copy
import json
import unicodedata
from collections import Counter

import httpx
import openai
from openai.types import CompletionUsage
from config.logger import setup_logging
from core.utils.util import check_model_key
from core.providers.llm.base import LLMProviderBase
from urllib.parse import urlparse

TAG = __name__
logger = setup_logging()


def _normalize_function_name_key(name: str) -> str:
    """与厂商侧 tool 名称唯一性校验对齐（兼容全角符号等 Unicode 变体）。"""
    return unicodedata.normalize("NFKC", name).strip().casefold()


def _extract_openai_tool_function_name(item: dict) -> str | None:
    """从单条 tool 定义中取出 OpenAI/DeepSeek 使用的函数名（兼容顶层 name）。"""
    fn = item.get("function")
    if isinstance(fn, dict):
        n = fn.get("name")
        if n is not None and str(n).strip():
            return str(n).strip()
    n = item.get("name")
    if n is not None and str(n).strip():
        return str(n).strip()
    return None


def dedupe_chat_completion_tools(tools):
    """
    发往 Chat Completions 前最后一次保证 tools 内 function.name 全局唯一。
    防止上游列表重复、NFKC 不等价字符串、或缓存被误改导致 DeepSeek 400。
    无合法 function.name 的条目会被丢弃（避免厂商把多条「无名」工具当成同名空串而 400）。
    """
    if tools is None:
        return None
    if not isinstance(tools, list):
        return tools
    orig_len = len(tools)
    tools = copy.deepcopy(tools)
    seen_name = set()
    out = []
    dropped = 0
    dropped_names: list[str] = []
    dropped_no_name = 0
    for item in tools:
        if not isinstance(item, dict):
            dropped += 1
            continue
        name = _extract_openai_tool_function_name(item)
        if name is None:
            dropped_no_name += 1
            logger.bind(tag=TAG).warning(
                "丢弃缺少 function.name 的 tools 条目（易引起厂商报 Tool names must be unique）: %s",
                str(item)[:400],
            )
            continue
        nk = _normalize_function_name_key(name)
        if nk in seen_name:
            dropped += 1
            dropped_names.append(name)
            continue
        seen_name.add(nk)
        out.append(item)
    if dropped or dropped_no_name:
        logger.bind(tag=TAG).warning(
            "Chat Completions tools 已去重: 移除重复=%d、无名称=%d（示例重复名 %s），%d -> %d 条",
            dropped,
            dropped_no_name,
            dropped_names[:8],
            orig_len,
            len(out),
        )
    return out


def summarize_tools_for_error_log(tools) -> str:
    """便于在 connection 侧打印的一行摘要（与 dedupe 后结构一致）。"""
    raw_tools = tools or []
    names: list[str] = []
    for t in raw_tools:
        if not isinstance(t, dict):
            continue
        n = _extract_openai_tool_function_name(t)
        if n:
            names.append(n)
    c = Counter(_normalize_function_name_key(n) for n in names)
    dups = [k for k, v in c.items() if v > 1]
    return (
        f"tools条数={len(raw_tools)} 可解析name数={len(names)} "
        f"归一化重复键={dups} 名称示例前16个={names[:16]}"
    )


def log_chat_completion_tools_rejection(request_params: dict, exc: BaseException) -> None:
    """create 或流式迭代失败时记录 tools 重复诊断（如 DeepSeek 400 Tool names must be unique）。"""
    raw_tools = request_params.get("tools") or []
    if not raw_tools:
        return
    err_s = str(exc).lower()
    exc_typ = type(exc).__name__
    if not (
        exc_typ == "BadRequestError"
        or "unique" in err_s
        or "invalid_request" in err_s
        or "400" in str(exc)
    ):
        return
    names: list[str] = []
    for t in raw_tools:
        if not isinstance(t, dict):
            continue
        n = _extract_openai_tool_function_name(t)
        if n:
            names.append(n)
    c = Counter(_normalize_function_name_key(n) for n in names)
    dups = [k for k, v in c.items() if v > 1]
    logger.bind(tag=TAG).error(
        "Chat Completions 请求被拒绝: tools 条数=%d, 解析到的 function.name 数=%d, "
        "按 NFKC 归一后重复键=%s, 展开名称=%s, 异常=%s",
        len(raw_tools),
        len(names),
        dups,
        names,
        str(exc)[:800],
    )


# 需要禁用思考模式的平台域名及其对应参数（默认关闭思考模式）
# DeepSeek：V4 默认开启 thinking，若发生 tool_calls 则后续轮必须在 messages 中原样带回
# reasoning_content（见 https://api-docs.deepseek.com/guides/thinking_mode#tool-calls ）。
# 主流程当前未拼接 reasoning_content，故对 api.deepseek.com 默认关闭 thinking，
# 与官方「Non-thinking Mode」Tool Calls 示例一致，避免 400。
THINKING_DISABLED_DOMAINS = {
    "aliyuncs.com": {"enable_thinking": False},
    "bigmodel.cn": {"thinking": {"type": "disabled"}},
    "moonshot.cn": {"thinking": {"type": "disabled"}},
    "volces.com": {"thinking": {"type": "disabled"}},
    "deepseek.com": {"thinking": {"type": "disabled"}},
}


class LLMProvider(LLMProviderBase):
    def __init__(self, config):
        self.model_name = config.get("model_name")
        self.api_key = config.get("api_key")
        if "base_url" in config:
            self.base_url = config.get("base_url")
        else:
            self.base_url = config.get("url")
        
        timeout_config = config.get("timeout")
        if isinstance(timeout_config, dict):
            # 细粒度超时配置
            custom_timeout = httpx.Timeout(
                pool=timeout_config.get("pool", 2.0),
                connect=timeout_config.get("connect", 3.0),
                write=timeout_config.get("write", 5.0),
                read=timeout_config.get("read", 60.0)
            )
        elif isinstance(timeout_config, (int, float)) and timeout_config > 0:
            # 兼容旧的单一超时配置（整数或浮点数）
            custom_timeout = httpx.Timeout(timeout_config)
        else:
            # 未配置或配置无效，使用默认值
            custom_timeout = httpx.Timeout(300)

        param_defaults = {
            "max_tokens": int,
            "temperature": lambda x: round(float(x), 1),
            "top_p": lambda x: round(float(x), 1),
            "frequency_penalty": lambda x: round(float(x), 1),
        }

        for param, converter in param_defaults.items():
            value = config.get(param)
            try:
                setattr(
                    self,
                    param,
                    converter(value) if value not in (None, "") else None,
                )
            except (ValueError, TypeError):
                setattr(self, param, None)

        logger.debug(
            f"意图识别参数初始化: {self.temperature}, {self.max_tokens}, {self.top_p}, {self.frequency_penalty}"
        )

        model_key_msg = check_model_key("LLM", self.api_key)
        if model_key_msg:
            logger.bind(tag=TAG).error(model_key_msg)
        self.client = openai.OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=custom_timeout)

        # messages 正文截断长度（Chat Completions 请求每次都会在 INFO 打 JSON 摘要）
        self._log_max_msg_chars = int(config.get("log_chat_requests_max_content_chars", 2000))
        if config.get("log_chat_requests"):
            self._log_max_msg_chars = max(self._log_max_msg_chars, 12000)

    @staticmethod
    def normalize_dialogue(dialogue):
        """自动修复 dialogue 中缺失 content 的消息"""
        for msg in dialogue:
            if "role" in msg and "content" not in msg:
                msg["content"] = ""
        return dialogue

    def _chat_completion_request_log_payload(self, request_params: dict) -> dict:
        """构造可 json.dumps 的请求视图（messages 截断；不含 api_key）。"""
        max_len = self._log_max_msg_chars
        payload: dict = {}
        for key, value in request_params.items():
            if key == "messages":
                summarized = []
                for m in value or []:
                    if not isinstance(m, dict):
                        summarized.append(str(m)[:max_len])
                        continue
                    entry = {
                        "role": m.get("role"),
                        "name": m.get("name"),
                        "tool_call_id": m.get("tool_call_id"),
                    }
                    c = m.get("content")
                    if c is not None:
                        if isinstance(c, str):
                            entry["content_len"] = len(c)
                            entry["content"] = (
                                c if len(c) <= max_len else c[:max_len] + "…[截断]"
                            )
                        else:
                            entry["content"] = str(c)[:max_len]
                    tc = m.get("tool_calls")
                    if tc:
                        entry["tool_calls"] = tc
                    summarized.append({k: v for k, v in entry.items() if v is not None})
                payload["messages"] = summarized
            else:
                payload[key] = value
        return payload

    def _emit_chat_completion_request_log(self, request_params: dict, with_tools: bool) -> None:
        """每次发往 Chat Completions 前写入 INFO（Docker logs 可见），不依赖 log_chat_requests。"""
        payload = self._chat_completion_request_log_payload(request_params)
        kind = "with_tools" if with_tools else "plain"
        line = json.dumps(payload, ensure_ascii=False)
        logger.bind(tag=TAG).info(
            "[ChatCompletions请求:%s] model=%s stream=%s payload=%s",
            kind,
            payload.get("model"),
            payload.get("stream"),
            line,
        )
        if with_tools:
            raw_tools = request_params.get("tools") or []
            names: list[str] = []
            for t in raw_tools:
                if isinstance(t, dict):
                    n = _extract_openai_tool_function_name(t)
                    if n:
                        names.append(n)
            ck = [_normalize_function_name_key(n) for n in names]
            dup_nfkc = [k for k, v in Counter(ck).items() if v > 1]
            logger.bind(tag=TAG).info(
                "[ChatCompletions请求:tools摘要] count=%d parsed_names=%d nfkc_dup_keys=%s names=%s",
                len(raw_tools),
                len(names),
                dup_nfkc,
                names,
            )

    def _apply_thinking_disabled(self, request_params: dict):
        """根据域名自动禁用思考模式"""
        parsed_url = urlparse(self.base_url)
        domain = parsed_url.netloc
        for disabled_domain, params in THINKING_DISABLED_DOMAINS.items():
            if disabled_domain in domain:
                request_params.setdefault("extra_body", {}).update(params)
                logger.bind(tag=TAG).info(f"为域名 {domain} 禁用思考模式，参数: {params}")
                break

    def response(self, session_id, dialogue, **kwargs):
        dialogue = self.normalize_dialogue(dialogue)

        request_params = {
            "model": self.model_name,
            "messages": dialogue,
            "stream": True,
        }

        # 添加可选参数,只有当参数不为None时才添加
        optional_params = {
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
            "temperature": kwargs.get("temperature", self.temperature),
            "top_p": kwargs.get("top_p", self.top_p),
            "frequency_penalty": kwargs.get("frequency_penalty", self.frequency_penalty),
        }

        for key, value in optional_params.items():
            if value is not None:
                request_params[key] = value

        # 禁用思考模式
        self._apply_thinking_disabled(request_params)

        self._emit_chat_completion_request_log(request_params, with_tools=False)

        responses = self.client.chat.completions.create(**request_params)

        is_active = True
        try:            
            for chunk in responses:
                try:
                    delta = chunk.choices[0].delta if getattr(chunk, "choices", None) else None
                    content = getattr(delta, "content", "") if delta else ""
                except IndexError:
                    content = ""
                if content:
                    if "<think>" in content:
                        is_active = False
                        content = content.split("<think>")[0]
                    if "</think>" in content:
                        is_active = True
                        content = content.split("</think>")[-1]
                    if is_active:
                        yield content
        finally:
            responses.close()

    def response_with_functions(self, session_id, dialogue, functions=None, **kwargs):
        dialogue = self.normalize_dialogue(dialogue)

        functions = dedupe_chat_completion_tools(functions)

        request_params = {
            "model": self.model_name,
            "messages": dialogue,
            "stream": True,
            "tools": functions,
            # 部分 OpenAI 兼容网关（含 DeepSeek）在并行工具调用开关下校验更严，显式关闭以降低异常 400
            "parallel_tool_calls": False,
        }

        optional_params = {
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
            "temperature": kwargs.get("temperature", self.temperature),
            "top_p": kwargs.get("top_p", self.top_p),
            "frequency_penalty": kwargs.get("frequency_penalty", self.frequency_penalty),
        }

        for key, value in optional_params.items():
            if value is not None:
                request_params[key] = value

        # 禁用思考模式
        self._apply_thinking_disabled(request_params)

        self._emit_chat_completion_request_log(request_params, with_tools=True)

        try:
            stream = self.client.chat.completions.create(**request_params)
        except Exception as e:
            log_chat_completion_tools_rejection(request_params, e)
            raise

        try:
            for chunk in stream:
                if getattr(chunk, "choices", None):
                    delta = chunk.choices[0].delta
                    content = getattr(delta, "content", "")
                    tool_calls = getattr(delta, "tool_calls", None)
                    yield content, tool_calls
                elif isinstance(getattr(chunk, "usage", None), CompletionUsage):
                    usage_info = getattr(chunk, "usage", None)
                    logger.bind(tag=TAG).info(
                        f"Token 消耗：输入 {getattr(usage_info, 'prompt_tokens', '未知')}，"
                        f"输出 {getattr(usage_info, 'completion_tokens', '未知')}，"
                        f"共计 {getattr(usage_info, 'total_tokens', '未知')}"
                    )
        except Exception as e:
            log_chat_completion_tools_rejection(request_params, e)
            raise
        finally:
            stream.close()
