"""The CLI end to end on the fake substrate, against a local OpenAI-compatible stub."""

import http.server
import json
import threading

import pytest

from examples.experimental.cua_synth.runner import main
from examples.experimental.cua_synth.splits import SplitFile

_GOOD_VERIFIER = """
def verify(state, initial):
    return 1.0 if state == {**initial, "flag": 1} else 0.0
"""


def _candidate(verifier: str) -> str:
    return json.dumps(
        {
            "instruction": "Set the flag to 1.",
            "verifier": {"lang": "python", "source": verifier},
            "oracle": {"lang": "python", "source": "state['flag'] = 1"},
            "probes": [
                {"name": "two", "kind": "wrong_value", "script": {"lang": "python", "source": "state['flag'] = 2"}},
                {
                    "name": "other",
                    "kind": "wrong_entity",
                    "script": {"lang": "python", "source": "state['other'] = 1"},
                },
            ],
        }
    )


REPLIES = [
    _candidate(_GOOD_VERIFIER),
    "I cannot do that.",
    _candidate("def verify(state, initial):\n    return 1.0\n"),
    _candidate(_GOOD_VERIFIER),
    _candidate("def verify(state, initial):\n    return 1.0 if state != initial else 0.0\n"),
    f"```json\n{_candidate(_GOOD_VERIFIER)}\n```",
]


@pytest.fixture
def endpoint():
    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, self.headers.get("Authorization"), body))
            reply = {
                "choices": [{"message": {"content": REPLIES[len(seen) - 1]}}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 100},
            }
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1", seen
    server.shutdown()


def _jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_cli_writes_admitted_rejected_invalid_and_a_costed_summary(tmp_path, endpoint, monkeypatch):
    base_url, seen = endpoint
    monkeypatch.setenv("TEST_SYNTH_KEY", "sk-secret")
    out = tmp_path / "run"
    summary = main(
        [
            "--substrate",
            "fake",
            "--count",
            "6",
            "--out",
            str(out),
            "--split-file",
            str(tmp_path / "splits.json"),
            "--base-url",
            base_url,
            "--model",
            "m",
            "--api-key-env",
            "TEST_SYNTH_KEY",
            "--price",
            "m=1,10",
        ]
    )

    assert {(path, auth, body["model"]) for path, auth, body in seen} == {
        ("/v1/chat/completions", "Bearer sk-secret", "m")
    }
    assert (summary["admitted"], summary["rejected"], summary["invalid"], summary["aborted"]) == (3, 2, 1, 0)
    assert summary["rejection_causes"] == {"invalid_candidate": 1, "untouched_not_zero": 1, "probe_accepted": 1}
    assert summary["yield"] == pytest.approx(0.5)
    assert summary["total_usd"] == pytest.approx(6 * (1000 * 1 + 100 * 10) / 1e6)
    assert summary["usd_per_admitted"] == pytest.approx(summary["total_usd"] / 3)
    assert json.loads((out / "summary.json").read_text()) == summary

    splits = SplitFile.model_validate_json((tmp_path / "splits.json").read_text())
    admitted = _jsonl(out / "admitted.jsonl")
    assert len({r["world_id"] for r in admitted}) == 3
    for r in admitted:
        assert r["gate"]["status"] == "admitted" and r["native"]["task_id"] == r["id"]
        assert r["split"] == splits.split_of(r["world_id"]) and r["world_family"] == splits.worlds[r["world_id"]]
        assert r["provenance"]["generator_model"] == "m" and len(r["provenance"]["prompt_hash"]) == 16
    assert sorted(r["gate"]["reason"] for r in _jsonl(out / "rejected.jsonl")) == [
        "probe_accepted:two",
        "untouched_not_zero",
    ]
    assert _jsonl(out / "invalid.jsonl")[0]["raw"] == "I cannot do that."
    assert not any("sk-secret" in p.read_text() for p in out.iterdir())

    with pytest.raises(FileExistsError):
        main(
            [
                "--substrate",
                "fake",
                "--count",
                "1",
                "--out",
                str(out),
                "--split-file",
                str(tmp_path / "splits.json"),
                "--base-url",
                base_url,
                "--model",
                "m",
            ]
        )
