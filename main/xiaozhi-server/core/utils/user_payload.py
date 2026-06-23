"""用户上行文本规范化：设备 listen.detect / FunASR 可能上报 JSON 字符串或 dict，仅 content 应进入 LLM。"""

from __future__ import annotations

import ast
import json
import unicodedata
from typing import Any, Dict, Tuple

__all__ = ["extract_plain_text_and_meta"]


def _fold_key(k: Any) -> str:
    return unicodedata.normalize("NFKC", str(k)).strip().casefold()


def _dict_get_ci(d: Dict[Any, Any], *aliases: str):
    """大小写/全半角不敏感取键（解决 Content/content、全角冒号键名等）。"""
    folded = {_fold_key(k): v for k, v in d.items()}
    for a in aliases:
        fa = _fold_key(a)
        if fa in folded:
            return folded[fa]
    return None


def extract_plain_text_and_meta(payload: Any) -> Tuple[str, Dict[str, Any]]:
    """
    返回 (发给 LLM 的纯用户句, 可选元数据)。
    元数据含 speaker / language / emotion（原始 emotion，可由上游再映射为 ASCII）。
    """
    meta: Dict[str, Any] = {}
    if isinstance(payload, dict):
        raw_content = _dict_get_ci(payload, "content", "text", "msg", "message")
        if raw_content is not None:
            for k in ("speaker", "language", "emotion"):
                v = _dict_get_ci(payload, k)
                if v is not None:
                    meta[str(k)] = v
            return str(raw_content), meta
        return json.dumps(payload, ensure_ascii=False), meta
    if payload is None:
        return "", meta
    if not isinstance(payload, str):
        return str(payload), meta

    s = unicodedata.normalize("NFKC", payload.lstrip("\ufeff")).strip()
    if "{" not in s:
        return payload, meta

    data = None
    # 整段即 JSON 时优先整段解析（避免 content 内含 { } 时「首 { 末 }」切片弄坏结构）
    if s.startswith("{") and s.endswith("}"):
        try:
            parsed = json.loads(s)
            data = parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            try:
                lit = ast.literal_eval(s)
                data = lit if isinstance(lit, dict) else None
            except (SyntaxError, ValueError, TypeError):
                data = None
    if data is None:
        i = s.find("{")
        j = s.rfind("}")
        if i < 0 or j <= i:
            return payload, meta
        chunk = s[i : j + 1]
        try:
            parsed = json.loads(chunk)
            data = parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            try:
                lit = ast.literal_eval(chunk)
                data = lit if isinstance(lit, dict) else None
            except (SyntaxError, ValueError, TypeError):
                return payload, meta

    if isinstance(data, dict):
        raw_content = _dict_get_ci(data, "content", "text", "msg", "message")
        if raw_content is not None:
            for k in ("speaker", "language", "emotion"):
                v = _dict_get_ci(data, k)
                if v is not None:
                    meta[str(k)] = v
            return str(raw_content), meta
    return payload, meta
