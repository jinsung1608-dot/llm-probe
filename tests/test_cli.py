import json
import unittest
from unittest.mock import MagicMock, patch

from llm_probe.cli import main
from llm_probe.client import probe_endpoint


class FakeResponse:
    def __init__(self, payload: dict):
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class ProbeTests(unittest.TestCase):
    @patch("urllib.request.urlopen")
    def test_models_and_chat_probe(self, mock_urlopen: MagicMock) -> None:
        mock_urlopen.side_effect = [
            FakeResponse({"data": [{"id": "qwen2.5:7b"}]}),
            FakeResponse({"usage": {"completion_tokens": 12}}),
        ]
        res = probe_endpoint(
            "http://localhost:11434/v1/",
            model="qwen2.5:7b",
            prompt="hello",
        )
        self.assertTrue(res.models_ok)
        self.assertEqual(res.models, ["qwen2.5:7b"])
        self.assertTrue(res.chat_ok)
        self.assertEqual(res.completion_tokens, 12)
        self.assertIsNotNone(res.tokens_per_sec)

    @patch("urllib.request.urlopen")
    def test_cli_json_output(self, mock_urlopen: MagicMock) -> None:
        mock_urlopen.return_value = FakeResponse({"data": [{"id": "llama3"}]})
        code = main(["--base-url", "http://localhost:11434/v1", "--json"])
        self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
