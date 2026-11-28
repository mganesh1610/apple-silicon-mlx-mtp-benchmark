#!/usr/bin/env python3
"""Manage a persistent macOS launchd local inference service via stdlib Python."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import urllib.error
import urllib.request


def load_key(api_key_env: str, key_file: Path | None) -> str:
    if os.environ.get(api_key_env):
        return os.environ[api_key_env].strip()
    if key_file and key_file.exists():
        return key_file.read_text(encoding="utf-8").strip()
    return ""


def check_status(target: str, endpoint: str, api_key: str) -> int:
    proc = subprocess.run(["/bin/launchctl", "print", target], capture_output=True, text=True)
    match = re.search(r"^\s+pid = (\d+)", proc.stdout, re.MULTILINE)
    result: dict[str, object] = {
        "launch_agent_loaded": proc.returncode == 0,
        "pid": int(match.group(1)) if match else None,
        "endpoint": endpoint,
    }
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        req = urllib.request.Request(endpoint.rstrip("/") + "/models", headers=headers)
        with urllib.request.urlopen(req, timeout=5) as resp:
            models = json.load(resp).get("data", [])
        result.update(healthy=True, models=[m.get("id") for m in models])
    except (urllib.error.URLError, TimeoutError) as err:
        result.update(healthy=False, error=str(err))
    print(json.dumps(result, indent=2))
    return 0 if result.get("healthy") else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", default="status", choices=["status", "start", "stop", "restart"])
    parser.add_argument("--label", default=os.environ.get("LOCAL_LLM_LABEL", "com.example.local-mlx-runtime"))
    parser.add_argument("--endpoint", default=os.environ.get("LOCAL_LLM_ENDPOINT", "http://127.0.0.1:18436/v1"))
    parser.add_argument("--plist", type=Path, default=None, help="Override LaunchAgent plist path")
    parser.add_argument("--api-key-env", default="LOCAL_LLM_API_KEY")
    parser.add_argument("--key-file", type=Path, default=None)
    args = parser.parse_args()

    uid = os.getuid()
    target = f"gui/{uid}/{args.label}"
    plist = args.plist or (Path.home() / "Library/LaunchAgents" / f"{args.label}.plist")

    if args.action == "status":
        api_key = load_key(args.api_key_env, args.key_file)
        return check_status(target, args.endpoint, api_key)
    if args.action == "start":
        loaded = subprocess.run(["/bin/launchctl", "print", target], capture_output=True).returncode == 0
        cmd = ["/bin/launchctl", "kickstart", target] if loaded else ["/bin/launchctl", "bootstrap", f"gui/{uid}", str(plist)]
    elif args.action == "stop":
        cmd = ["/bin/launchctl", "bootout", target]
    else:
        cmd = ["/bin/launchctl", "kickstart", "-k", target]
    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    raise SystemExit(main())
