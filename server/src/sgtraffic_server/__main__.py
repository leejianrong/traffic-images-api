"""``uv run sgtraffic-server`` — serve the API and run the poller."""

from __future__ import annotations

import os


def main() -> None:
    import uvicorn

    uvicorn.run(
        "sgtraffic_server.app:create_app",
        factory=True,
        host=os.environ.get("SGT_HOST", "127.0.0.1"),
        port=int(os.environ.get("SGT_PORT", "8000")),
    )


if __name__ == "__main__":
    main()
