"""End-to-end smoke test of an INSTALLED `exomind` (stdlib only): python scripts/smoke_install.py

CI installs the built wheel with core dependencies only and runs this outside the source tree.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> int:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        home = Path(tmp)
        root = home / "My Project ğü"
        root.mkdir()
        env = {k: v for k, v in os.environ.items() if not k.startswith(("EXOMIND", "PYTHONPATH"))}
        env.update(HOME=str(home), USERPROFILE=str(home))

        def run(*args: str, stdin: str = "") -> str:
            res = subprocess.run(
                [sys.executable, "-m", "exomind", *args],
                cwd=root, env=env, input=stdin.encode("utf-8"), capture_output=True, timeout=120,
            )
            out = res.stdout.decode("utf-8", "replace")
            if res.returncode != 0:
                raise SystemExit(f"FAIL {args} rc={res.returncode}\n{out}\n{res.stderr.decode('utf-8', 'replace')}")
            return out

        def check(name: str, ok: bool, detail: object = "") -> None:
            if not ok:
                raise SystemExit(f"FAIL {name}\n{detail}")
            print(f"ok   {name}")

        print(run("--version").strip())
        run("init")
        run("remember", "Always use PostgreSQL in production.", "--rule")
        run("remember", "Stripe webhook idempotency keys use a 72-hour TTL.")
        out = run("recall", "stripe webhook ttl")
        check("remember + recall", "72-hour" in out and "PostgreSQL" in out, out)

        run("hooks", "install", "--agent", "claude", "--mcp")
        payload = json.dumps({"session_id": "s1", "cwd": str(root), "source": "startup"})
        out = run("hook", "session-start", "--harness", "claude", stdin=payload)
        check("session-start hook", "PostgreSQL" in out, out)
        run("hook", "session-end", "--summary", "Shipped billing retries", "--thread", "Billing: live")
        check("threads", "Billing" in run("threads"))

        msgs = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {
                "jsonrpc": "2.0", "id": 3, "method": "tools/call",
                "params": {"name": "exomind_recall", "arguments": {"query": "stripe webhook"}},
            },
        ]
        out = run("mcp", stdin="".join(json.dumps(m) + "\n" for m in msgs))
        replies = [json.loads(line) for line in out.splitlines() if line.strip()]
        check("MCP handshake + 13 tools", len(replies) == 3 and len(replies[1]["result"]["tools"]) == 13, out)
        check("MCP recall", "72-hour" in out, out)

        run("export", "--out", "bundle.md")
        check("export", "PostgreSQL" in (root / "bundle.md").read_text(encoding="utf-8"))
        for db in (root / ".exomind").glob("*/memory.sqlite*"):
            db.unlink()
        run("sync")
        check("index rebuilt from Markdown", "72-hour" in run("recall", "stripe webhook ttl"))
        run("hooks", "uninstall", "--agent", "claude", "--mcp")
        out = run("doctor")
        check("doctor", "HEALTHY" in out, out)
    print("smoke test passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
