"""Smoke test for the Mistral 5 Nano container.

Checks arithmetic, code, a tool call, an image and the thinking-token cap
(``thinking_token_budget`` 64 must bound the reasoning to 64 tokens) against
a running server.

Usage: python3 scripts/smoke.py http://127.0.0.1:8000
"""

import base64
import json
import struct
import sys
import urllib.request
import zlib

MODEL = "mistral-5-nano"


def request(url, messages, **options):
    payload = {"model": MODEL, "messages": messages, "temperature": 0}
    payload.update(options)
    query = urllib.request.Request(
        url + "/v1/chat/completions",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(query, timeout=180)


def message(content):
    return [{"role": "user", "content": content}]


def smoke_case(url, label, content, **options):
    with request(url, message(content), max_tokens=384, **options) as response:
        result = json.load(response)
    choice = result["choices"][0]["message"]
    print(json.dumps({"case": label, "message": choice, "usage": result["usage"]}), flush=True)
    return choice


def math(url):
    result = smoke_case(url, "math", "What is 17 times 19? Explain briefly.", reasoning_effort="low")
    assert "323" in result.get("content", "") and result.get("reasoning")


def code(url):
    result = smoke_case(url, "code", "Write a Python function that returns the greater of two numbers.")
    assert "def " in result.get("content", "")


def tool(url):
    result = smoke_case(
        url,
        "tool",
        "Use lookup_weather to find today's weather in Paris.",
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "lookup_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ],
        tool_choice="auto",
    )
    assert any(
        call["function"]["name"] == "lookup_weather" for call in result.get("tool_calls", [])
    )


def red_image():
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    raw = (b"\x00" + b"\xff\x00\x00" * 224) * 224
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 224, 224, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


def image(url):
    result = smoke_case(
        url,
        "image",
        [
            {"type": "text", "text": "What is the dominant color of this image?"},
            {"type": "image_url", "image_url": {"url": red_image()}},
        ],
    )
    assert "red" in result.get("content", "").lower()


def thinking_cap(url, budget=64):
    # Without the reasoning fix (vllm-project/vllm#64372) the budget is
    # ignored and the reasoning runs past 1,200 tokens; with it, 64 -> 64.
    with request(
        url,
        message("Explain why the sky is blue, briefly."),
        max_tokens=384,
        reasoning_effort="low",
        thinking_token_budget=budget,
    ) as response:
        result = json.load(response)
    usage = result["usage"]
    details = usage.get("completion_tokens_details") or {}
    reasoning_tokens = details.get("reasoning_tokens")
    print(
        json.dumps(
            {"case": "thinking-cap", "budget": budget, "reasoning_tokens": reasoning_tokens, "usage": usage}
        ),
        flush=True,
    )
    assert reasoning_tokens is not None, (
        "the server did not report completion_tokens_details.reasoning_tokens; "
        "cannot verify the cap"
    )
    assert reasoning_tokens <= budget, (
        f"reasoning_tokens {reasoning_tokens} exceeds the thinking_token_budget {budget}"
    )
    assert result["choices"][0]["message"].get("reasoning"), "expected reasoning with reasoning_effort=low"


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(f"usage: {sys.argv[0]} <base-url>   e.g. {sys.argv[0]} http://127.0.0.1:8000")
    url = sys.argv[1].rstrip("/")
    math(url)
    code(url)
    tool(url)
    image(url)
    thinking_cap(url)
    print("SMOKE-OK", flush=True)


if __name__ == "__main__":
    main()