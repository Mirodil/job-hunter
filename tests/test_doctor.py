"""Tests for llama.cpp capability checks."""

import json

import httpx

from core.config import Settings
from tools.doctor import run_doctor

MODEL = "local-test-model"


def successful_llama_cpp(request: httpx.Request) -> httpx.Response:
    """Return representative llama.cpp responses for every doctor probe."""
    if request.url.path == "/health":
        return httpx.Response(200, json={"status": "ok"})
    if request.url.path == "/v1/models":
        return httpx.Response(200, json={"data": [{"id": MODEL}]})
    if request.url.path != "/v1/chat/completions":
        return httpx.Response(404)

    body = json.loads(request.content)
    if "tools" in body:
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "report_status",
                        "arguments": '{"status":"ok"}',
                    },
                }
            ],
        }
    elif "response_format" in body:
        message = {"role": "assistant", "content": '{"status":"ok"}'}
    else:
        message = {"role": "assistant", "content": "OK"}

    return httpx.Response(200, json={"choices": [{"message": message}]})


def test_doctor_passes_when_all_capabilities_are_available() -> None:
    settings = Settings.model_validate(
        {
            "llama_cpp_base_url": "http://local.test",
            "llama_cpp_model": MODEL,
        }
    )

    report = run_doctor(
        settings,
        transport=httpx.MockTransport(successful_llama_cpp),
    )

    assert report.passed
    assert len(report.checks) == 5
    assert all(check.passed for check in report.checks)


def test_doctor_reports_failures_without_stopping_other_checks() -> None:
    def failing_health(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(503, json={"status": "loading"})
        return successful_llama_cpp(request)

    settings = Settings.model_validate(
        {
            "llama_cpp_base_url": "http://local.test",
            "llama_cpp_model": MODEL,
        }
    )

    report = run_doctor(
        settings,
        transport=httpx.MockTransport(failing_health),
    )

    assert not report.passed
    assert report.checks[0].name == "health"
    assert not report.checks[0].passed
    assert all(check.passed for check in report.checks[1:])
