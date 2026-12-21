"""1.0.3: an MCP client on Windows sends UTF-8, whatever the console code page is."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from exomind.mcp_server import _read_utf8_bytes

ROOT = Path(__file__).resolve().parents[1]
TEXT = "Ödemeleri iyzico ile alacağız, SMS hatırlatması bir gün önce gidecek. 日本語"


def _run(args: list[str], cwd: Path, payload: str = "") -> str:
    # No PYTHONUTF8 or PYTHONIOENCODING: Codex starts the server with a clean environment.
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONUTF8", "PYTHONIOENCODING", "EXOMIND_SESSION_ID")}
    env["PYTHONPATH"] = str(ROOT / "src")
    if sys.platform != "win32":
        env.update(PYTHONUTF8="0", PYTHONCOERCECLOCALE="0", LC_ALL="en_US.ISO-8859-1", PYTHONIOENCODING="latin-1")
    done = subprocess.run(
        [sys.executable, "-m", "exomind", *args], cwd=cwd, env=env, input=payload.encode("utf-8"),
        capture_output=True, timeout=90,
    )
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    return done.stdout.decode("utf-8")


@pytest.mark.parametrize("framed", [False, True])
def test_non_ascii_text_survives_the_stdio_server(tmp_path: Path, framed: bool) -> None:
    _run(["init"], tmp_path)
    call = {"name": "exomind_remember", "arguments": {"text": TEXT}}
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": call}, ensure_ascii=False)
    after = json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    if framed:
        payload = f"Content-Length: {len(body.encode('utf-8'))}\r\n\r\n{body}\n{after}\n"
    else:
        payload = f"{body}\n{after}\n"
    out = _run(["mcp"], tmp_path, payload)
    assert '"id": 2' in out  # the next message is still in sync
    cards = [p.read_text(encoding="utf-8") for p in (tmp_path / ".exomind").rglob("cards/**/*.md")]
    assert any(TEXT in card for card in cards), cards


def test_content_length_counts_bytes_not_characters() -> None:
    stream = io.StringIO(TEXT + "NEXT")
    assert _read_utf8_bytes(stream, len(TEXT.encode("utf-8"))) == TEXT
    assert stream.read() == "NEXT"
