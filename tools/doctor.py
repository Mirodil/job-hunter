"""Capability checks for the configured llama.cpp server."""

import json
from collections.abc import Callable
from typing import Literal, cast

import httpx
from pydantic import BaseModel

from core.config import Settings


class StructuredProbe(BaseModel):
    """Schema requested from llama.cpp during the structured-output check."""

    status: Literal["ok"]


class CapabilityCheck(BaseModel):
    """Result of one server capability check."""

    name: str
    passed: bool
    detail: str


class DoctorReport(BaseModel):
    """Complete llama.cpp capability report."""

    server_url: str
    model: str
    checks: list[CapabilityCheck]

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)


def _authorization_headers(settings: Settings) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if settings.llama_cpp_api_key:
        headers["Authorization"] = f"Bearer {settings.llama_cpp_api_key}"
    return headers


def _message(payload: object) -> dict[str, object]:
    if not isinstance(payload, dict):
        raise ValueError("response body is not a JSON object")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("response does not contain choices")
    choice = choices[0]
    if not isinstance(choice, dict) or not isinstance(choice.get("message"), dict):
        raise ValueError("response does not contain a chat message")
    return cast(dict[str, object], choice["message"])


def _run_check(name: str, check: Callable[[], str]) -> CapabilityCheck:
    try:
        return CapabilityCheck(name=name, passed=True, detail=check())
    except Exception as error:
        return CapabilityCheck(name=name, passed=False, detail=str(error))


def run_doctor(
    settings: Settings,
    *,
    transport: httpx.BaseTransport | None = None,
) -> DoctorReport:
    """Check the API features required by the framework implementations."""
    headers = _authorization_headers(settings)

    with httpx.Client(
        headers=headers,
        timeout=settings.llm_timeout_seconds,
        transport=transport,
    ) as client:

        def check_health() -> str:
            response = client.get(f"{settings.server_base_url}/health")
            response.raise_for_status()
            return "server is ready"

        def check_model() -> str:
            response = client.get(f"{settings.api_base_url}/models")
            response.raise_for_status()
            payload = response.json()
            models = payload.get("data") if isinstance(payload, dict) else None
            if not isinstance(models, list):
                raise ValueError("models response does not contain a data list")
            model_ids = {
                model["id"]
                for model in models
                if isinstance(model, dict) and isinstance(model.get("id"), str)
            }
            if settings.llama_cpp_model not in model_ids:
                available = ", ".join(sorted(model_ids)) or "none"
                raise ValueError(f"configured model is not visible; server reports: {available}")
            return f"model is visible: {settings.llama_cpp_model}"

        def post_chat(extra: dict[str, object] | None = None) -> dict[str, object]:
            body: dict[str, object] = {
                "model": settings.llama_cpp_model,
                "messages": [{"role": "user", "content": "Reply with exactly OK."}],
                "temperature": settings.llm_temperature,
                "seed": settings.llm_seed,
                "max_tokens": min(settings.llm_max_tokens, 256),
                "chat_template_kwargs": {"enable_thinking": settings.llm_enable_thinking},
            }
            if extra:
                body.update(extra)
            response = client.post(f"{settings.api_base_url}/chat/completions", json=body)
            response.raise_for_status()
            return _message(response.json())

        def check_chat() -> str:
            message = post_chat()
            if not isinstance(message.get("content"), str):
                raise ValueError("chat response does not contain text content")
            return "chat completions work"

        def check_structured_output() -> str:
            message = post_chat(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": 'Return JSON with one field: {"status": "ok"}.',
                        }
                    ],
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "structured_probe",
                            "strict": True,
                            "schema": StructuredProbe.model_json_schema(),
                        },
                    },
                }
            )
            content = message.get("content")
            if not isinstance(content, str):
                raise ValueError("structured response does not contain text content")
            StructuredProbe.model_validate_json(content)
            return "schema-constrained JSON works"

        def check_tool_calling() -> str:
            message = post_chat(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": "Call report_status with status set to ok.",
                        }
                    ],
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "report_status",
                                "description": "Report the requested status.",
                                "parameters": {
                                    "type": "object",
                                    "properties": {"status": {"type": "string"}},
                                    "required": ["status"],
                                    "additionalProperties": False,
                                },
                            },
                        }
                    ],
                    "tool_choice": "required",
                }
            )
            tool_calls = message.get("tool_calls")
            if not isinstance(tool_calls, list) or not tool_calls:
                raise ValueError("chat response does not contain a tool call")
            first_call = tool_calls[0]
            if not isinstance(first_call, dict):
                raise ValueError("tool call has an invalid shape")
            function = first_call.get("function")
            if not isinstance(function, dict) or function.get("name") != "report_status":
                raise ValueError("model called an unexpected tool")
            arguments = function.get("arguments")
            parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
            if not isinstance(parsed, dict) or parsed.get("status") != "ok":
                raise ValueError("tool call has invalid arguments")
            return "required tool calling works"

        checks = [
            _run_check("health", check_health),
            _run_check("model visibility", check_model),
            _run_check("chat completions", check_chat),
            _run_check("structured output", check_structured_output),
            _run_check("tool calling", check_tool_calling),
        ]

    return DoctorReport(
        server_url=settings.server_base_url,
        model=settings.llama_cpp_model,
        checks=checks,
    )
