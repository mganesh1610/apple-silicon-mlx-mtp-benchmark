#!/usr/bin/env python3
"""End-to-end verification suite for an OpenAI-compatible local VLM/LLM runtime.

Verifies:
1. Optional unauthenticated request rejection (401/403)
2. Deterministic text completion ("READY")
3. Native structured function/tool calling
4. Multimodal vision recognition (synthesized PNG + optional RGB bands WebP)
5. Optional llama.cpp /props context & single-slot assertions

Uses only the Python standard library.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib


def load_api_key(api_key: str | None, api_key_env: str, key_file: str | None) -> str:
    if api_key:
        return api_key.strip()
    if os.environ.get(api_key_env):
        return os.environ[api_key_env].strip()
    if key_file:
        return Path(key_file).expanduser().read_text(encoding="utf-8").strip()
    return ""


def http_json(
    url: str,
    api_key: str,
    body: dict | None = None,
    timeout: int = 180,
) -> dict:
    headers: dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def check_auth_rejected(base_url: str) -> bool:
    req = urllib.request.Request(f"{base_url.rstrip('/')}/v1/models")
    try:
        with urllib.request.urlopen(req, timeout=10):
            return False
    except urllib.error.HTTPError as err:
        return err.code in (401, 403)


def make_rgb_png_data_uri() -> str:
    width, height = 384, 128
    row = b"".join(bytes(color) * 128 for color in [(255, 0, 0), (0, 255, 0), (0, 0, 255)])
    raw = b"".join(b"\x00" + row for _ in range(height))

    def chunk(kind: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(kind + payload) & 0xFFFFFFFF
        return struct.pack("!I", len(payload)) + kind + payload + struct.pack("!I", crc)

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def make_webp_data_uri(webp_path: Path) -> str:
    return "data:image/webp;base64," + base64.b64encode(webp_path.read_bytes()).decode("ascii")


def complete(
    base_url: str,
    api_key: str,
    model: str,
    content: str | list[dict],
    **extra: object,
) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": 80,
        "chat_template_kwargs": {"enable_thinking": False},
        **extra,
    }
    resp = http_json(f"{base_url.rstrip('/')}/v1/chat/completions", api_key, body=body)
    return resp["choices"][0]["message"]


def main() -> int:
    default_webp = Path(__file__).resolve().parent.parent / "fixtures" / "test-bands.webp"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18436", help="Server root URL (without /v1)")
    parser.add_argument("--model", required=True, help="Model ID served by the endpoint")
    parser.add_argument("--api-key", default=None, help="Bearer token (overrides env/file)")
    parser.add_argument("--api-key-env", default="LOCAL_LLM_API_KEY", help="Env var holding the API key")
    parser.add_argument("--key-file", default=None, help="Path to file containing the API key")
    parser.add_argument("--webp-fixture", type=Path, default=default_webp, help="Path to RGB bands WebP fixture")
    parser.add_argument("--skip-vision", action="store_true", help="Skip PNG/WebP vision probes")
    parser.add_argument("--check-auth", action="store_true", help="Assert unauthenticated /v1/models fails with 401/403")
    parser.add_argument("--check-llamacpp-props", action="store_true", help="Verify llama.cpp /props single-slot metadata")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    api_key = load_api_key(args.api_key, args.api_key_env, args.key_file)
    started = time.monotonic()
    summary: dict[str, object] = {"base_url": args.base_url, "model": args.model}

    if args.check_auth:
        rejected = check_auth_rejected(args.base_url)
        assert rejected, "Expected unauthenticated /v1/models request to be rejected with 401/403"
        summary["auth_rejection"] = "passed"
        print(json.dumps({"test": "auth_rejection", "result": "passed"}), flush=True)

    text_msg = complete(args.base_url, api_key, args.model, "Reply with exactly READY.")
    assert text_msg.get("content", "").strip() == "READY", text_msg
    summary["text"] = "passed"
    print(json.dumps({"test": "text", "result": "READY", "seconds": round(time.monotonic() - started, 2)}), flush=True)

    tools = [
        {
            "type": "function",
            "function": {
                "name": "return_probe_result",
                "description": "Return a harmless local probe result.",
                "parameters": {
                    "type": "object",
                    "properties": {"status": {"type": "string", "enum": ["ok"]}},
                    "required": ["status"],
                },
            },
        }
    ]
    tool_msg = complete(args.base_url, api_key, args.model, "Call return_probe_result with status ok.", tools=tools)
    calls = tool_msg.get("tool_calls") or []
    assert calls and calls[0]["function"]["name"] == "return_probe_result", tool_msg
    assert json.loads(calls[0]["function"]["arguments"])["status"] == "ok", calls[0]
    summary["tool_calling"] = "passed"
    print(json.dumps({"test": "structured_tool_call", "result": "passed"}), flush=True)

    if not args.skip_vision:
        image_tests = [("png", make_rgb_png_data_uri())]
        if args.webp_fixture.exists():
            image_tests.append(("webp", make_webp_data_uri(args.webp_fixture)))
        for fmt, uri in image_tests:
            vision_msg = complete(
                args.base_url,
                api_key,
                args.model,
                [
                    {
                        "type": "text",
                        "text": "Name the three large colored bands from left to right. Reply with only their color names.",
                    },
                    {"type": "image_url", "image_url": {"url": uri}},
                ],
            )
            colors = (vision_msg.get("content") or "").lower()
            assert all(c in colors for c in ("red", "green", "blue")), vision_msg
            assert colors.index("red") < colors.index("green") < colors.index("blue"), vision_msg
            summary[f"vision_{fmt}"] = "passed"
            print(json.dumps({"test": f"vision_{fmt}", "result": colors.strip()}), flush=True)

    if args.check_llamacpp_props:
        props = http_json(
            f"{args.base_url.rstrip('/')}/props?model={urllib.parse.quote(args.model)}&autoload=false",
            api_key,
        )
        summary["slots"] = props["total_slots"]
        summary["context_length"] = props["default_generation_settings"]["n_ctx"]
        summary["vision_modality"] = props["modalities"]["vision"]
        assert summary["slots"] == 1, summary

    summary["duration_seconds"] = round(time.monotonic() - started, 2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
