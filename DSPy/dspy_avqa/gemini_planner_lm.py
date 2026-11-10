"""DSPy planner adapter for the repository's legacy Gemini generateContent API."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import dspy

from .deepseek_dspy_lm import append_planner_call_trace
from .gemini_api import call_gemini_messages


@dataclass
class _Message:
    content: str


@dataclass
class _Choice:
    message: _Message


class _Response:
    def __init__(self, text: str, model: str, usage: dict[str, Any]):
        self.choices = [_Choice(_Message(text))]
        self.model = model
        self.usage = {
            "prompt_tokens": usage.get("promptTokenCount", 0),
            "completion_tokens": usage.get("candidatesTokenCount", 0),
            "total_tokens": usage.get("totalTokenCount", 0),
        }


class GeminiPlannerLM(dspy.BaseLM):
    """Pass text-only ReAct planner messages through the existing Gemini client."""

    def __init__(self, context: Any):
        super().__init__(
            model=context.planner_model,
            model_type="chat",
            temperature=context.planner_temperature,
            max_tokens=context.planner_max_tokens,
            top_p=context.planner_top_p,
        )
        self.context = context

    def forward(
        self,
        prompt: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> _Response:
        params = {**self.kwargs, **kwargs}
        source = messages if messages is not None else [{"role": "user", "content": prompt or ""}]
        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []
        for message in source:
            role = str(message.get("role") or "user").lower()
            content = message.get("content") or ""
            if not isinstance(content, str):
                raise TypeError("Gemini planner expects text-only messages")
            if role == "system":
                system_parts.append(content)
            else:
                contents.append({
                    "role": "model" if role == "assistant" else "user",
                    "parts": [{"text": content}],
                })
        if not contents:
            contents.append({"role": "user", "parts": [{"text": prompt or ""}]})
        record: dict[str, Any] = {
            "model": self.model,
            "messages": source,
            "params": {
                "temperature": None,
                "top_p": None,
                "max_tokens": params.get("max_tokens"),
            },
        }
        try:
            response, usage = call_gemini_messages(
                contents,
                system_prompt="\n\n".join(system_parts),
                model=self.context.planner_model,
                api_key=self.context.planner_api_key,
                base_url=self.context.planner_api_base,
                timeout=self.context.planner_timeout,
                max_retries=self.context.planner_max_retries,
                retry_delay_s=self.context.planner_retry_delay_s,
                temperature=None,
                top_p=None,
                top_k=None,
                max_tokens=int(params.get("max_tokens", self.context.planner_max_tokens)),
            )
        except Exception as exc:
            record["error"] = str(exc)
            append_planner_call_trace(record)
            raise
        record["response_text"] = response
        record["usage"] = usage
        append_planner_call_trace(record)
        return _Response(response, self.model, usage)
