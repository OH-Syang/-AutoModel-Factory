"""可选外部 LLM 客户端封装，未配置 API Key 时自动优雅降级为离线模式。"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, Optional


class OptionalLLMClient:
    """支持 OpenAI 兼容接口的轻量客户端，缺省时无缝降级。"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: float = 30.0,
    ) -> None:
        self.api_key = (api_key or os.getenv("OPENAI_API_KEY") or "").strip()
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL") or "").strip() or None
        self.model = (model or os.getenv("OPENAI_MODEL") or "gpt-4o-mini").strip()
        self.timeout = timeout
        self._client: Any = None

        if self.api_key:
            try:
                from openai import OpenAI

                kwargs: Dict[str, Any] = {"api_key": self.api_key, "timeout": self.timeout}
                if self.base_url:
                    kwargs["base_url"] = self.base_url
                self._client = OpenAI(**kwargs)
            except Exception:
                self._client = None

    @property
    def is_available(self) -> bool:
        """当前是否具备可用的外部 LLM 接口。"""
        return self._client is not None

    def chat_json(
        self, system_prompt: str, user_prompt: str, temperature: float = 0.2
    ) -> Optional[Dict[str, Any]]:
        """请求外部 LLM 返回 JSON 对象；失败或离线时返回 None。"""
        if not self._client:
            return None
        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                temperature=temperature,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            text = (resp.choices[0].message.content or "").strip()
            return self._extract_json(text)
        except Exception:
            return None

    @staticmethod
    def _extract_json(text: str) -> Optional[Dict[str, Any]]:
        """从模型输出中稳健提取 JSON 对象。"""
        if not text:
            return None
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
        match = re.search(r"\{[\s\S]*\}", text)
        if not match:
            return None
        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
