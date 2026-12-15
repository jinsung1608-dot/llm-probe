"""CLI entry point for llm-probe."""

from __future__ import annotations

import argparse
import json
import os
import sys

from .client import probe_endpoint


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-probe",
        description="Health-check and benchmark OpenAI-compatible LLM endpoints.",
    )
    parser.add_argument(
        "--base-url",
        default="http://localhost:11434/v1",
        help="Base URL of the OpenAI-compatible API (default: http://localhost:11434/v1)",
    )
    parser.add_argument("--model", help="Model ID to test with chat completions")
    parser.add_argument("--prompt", help="Optional prompt to measure completion latency")
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OPENAI_API_KEY"),
        help="Optional Bearer token (defaults to OPENAI_API_KEY)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=10.0,
        help="Request timeout in seconds (default: 10.0)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print result as JSON",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    res = probe_endpoint(
        args.base_url,
        model=args.model,
        prompt=args.prompt,
        api_key=args.api_key,
        timeout=args.timeout,
    )

    if args.as_json:
        print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
    else:
        status = "OK" if res.models_ok else "FAIL"
        print(f"[{status}] {res.base_url} (models: {len(res.models)}, {res.models_latency_ms} ms)")
        if res.models:
            print("Models:", ", ".join(res.models[:10]))
        if res.chat_ok is not None:
            chat_status = "OK" if res.chat_ok else "FAIL"
            print(f"Chat [{chat_status}]: {res.chat_latency_ms} ms, {res.tokens_per_sec} tok/s")
        if res.error:
            print(f"Error: {res.error}", file=sys.stderr)

    return 0 if res.models_ok and (res.chat_ok is not False) else 1


if __name__ == "__main__":
    raise SystemExit(main())
