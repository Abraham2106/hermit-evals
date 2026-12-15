"""One OpenAI-compatible chat completion. The API key stays in the environment."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

from hermit_evals.score import classify_text


def api_key() -> str | None:
    return os.environ.get("HERMIT_EVALS_API_KEY") or os.environ.get("OPENAI_API_KEY") or None


def redact(text: str) -> str:
    redacted = text
    for name in ("HERMIT_EVALS_API_KEY", "OPENAI_API_KEY"):
        value = os.environ.get(name)
        if value:
            redacted = redacted.replace(value, "[REDACTED]")
    return redacted


def completions_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if not base.endswith("/v1"):
        base += "/v1"
    return base + "/chat/completions"


def tool_payload(menu: dict) -> list[dict[str, Any]]:
    tools = []
    for skill in menu["skills"]:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": skill["name"],
                    "description": skill["description"],
                    "parameters": skill["parameters"],
                },
            }
        )
    return tools


def system_prompt(menu: dict, prompt_line: str) -> str:
    lines = [
        "You are Hermit, a personal assistant that runs entirely on the user's phone.",
        "Use a tool when one fits the request. If something needed is missing, ask the user one short question. Otherwise answer briefly in plain text.",
        "Write tool arguments in the user's language. Answer in the language the user writes in.",
        f"Now: {prompt_line}. Resolve relative times against this.",
        "",
        "Menu:",
    ]
    for skill in menu["skills"]:
        lines.append(f"- {skill['name']}: {skill['menuLabel']}")
    for choice in menu.get("alsoChoices") or []:
        lines.append(f"- {choice['name']}: {choice['menuLabel']}")
    return "\n".join(lines)


def _parse_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        if isinstance(parsed, dict):
            return parsed
    return {}


def interpret(message: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
    calls = message.get("tool_calls") or []
    if calls:
        function = (calls[0] or {}).get("function") or {}
        name = function.get("name") or "respond"
        return str(name), _parse_args(function.get("arguments"))
    content = message.get("content") or ""
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return classify_text(str(content)), None


def complete(
    *,
    base_url: str,
    model: str,
    system: str,
    user: str,
    tools: list[dict[str, Any]],
    temperature: float,
    seed: int,
    max_tokens: int,
    timeout: float = 180,
) -> dict[str, Any]:
    body = {
        "model": model,
        "temperature": temperature,
        "seed": seed,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "tools": tools,
        "tool_choice": "auto",
    }
    payload = json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    key = api_key()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(completions_url(base_url), data=payload, headers=headers, method="POST")
    last_error: Exception | None = None
    for attempt in range(2):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = json.loads(response.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as exc:
            detail = redact(exc.read().decode("utf-8", errors="replace")[:500])
            raise SystemExit(f"model HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt == 0:
                time.sleep(1)
                continue
            raise SystemExit(f"model request failed: {redact(str(exc))}") from exc
    else:
        raise SystemExit(f"model request failed: {redact(str(last_error))}")
    message = ((raw.get("choices") or [{}])[0].get("message") or {})
    choice, args = interpret(message)
    return {"raw": raw, "choice": choice, "args": args}
