"""Real card runner: bridges Moatgate image generation/edit routes to persistent Qwen-Image 2.1 HTTP server."""

from __future__ import annotations

import os
import sys
from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parent.parent


def main() -> None:
    if os.environ.get("MOATGATE_FAKE", "").lower() in ("1", "true", "yes"):
        from adapter import fake_runner

        fake_runner.main()
        return

    from moatgate_runner import Runner
    from moatgate_runner.bridge import HttpBridgeAdapter

    r = Runner("qwen-image-21", close_marker=os.environ.get("MOATGATE_CLOSE_MARKER_TEXT", "MOATGATE_CLOSED"))
    bridge = HttpBridgeAdapter(
        r,
        cmd_env_var="MOATGATE_QWEN_IMAGE_21_CMD",
        script_candidates=[
            PLUGIN_DIR / "serve.sh",
            Path("/opt/qwen-image-21/serve.sh"),
        ],
        health_paths=("/health",),
        routes=("/v1/images/generations", "/v1/images/edits"),
        startup_timeout_s=600.0,
    )
    try:
        r.run(bridge.load)
    except Exception as exc:  # noqa: BLE001
        sys.stderr.write(f"qwen-image-21 bridge error: {exc}\n")
        sys.exit(2)


if __name__ == "__main__":
    main()
