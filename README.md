# llm-probe

Zero-dependency Python CLI to health-check and benchmark local or remote OpenAI-compatible LLM endpoints (Ollama, vLLM, llama.cpp, LM Studio, etc.).

## Features

- Checks `/v1/models` availability and lists served model IDs
- Measures chat completion latency (TTFB/total time) and approximate tokens/sec
- Supports custom API base URLs, API keys via `--api-key` or `OPENAI_API_KEY`, and JSON output for scripts/CI

## Installation

```bash
pip install -e .
```

## Usage

```bash
# Check local Ollama / vLLM endpoint
llm-probe --base-url http://localhost:11434/v1

# Run a quick completion latency check on a specific model
llm-probe --base-url http://localhost:8000/v1 --model qwen2.5:7b --prompt "Say hi in one word."

# Machine-readable JSON output
llm-probe --base-url http://localhost:11434/v1 --json
```

## Development

```bash
python -m unittest discover -s tests
```

## License

MIT
