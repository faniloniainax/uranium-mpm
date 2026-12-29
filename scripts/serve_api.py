#!/usr/bin/env python3
"""Run the FastAPI Heatmap Server."""

import argparse
import sys
from pathlib import Path

src_dir = Path(__file__).resolve().parent.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve Uranium MPM FastAPI Application")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host IP")
    parser.add_argument("--port", type=int, default=8000, help="Port number")
    parser.add_argument("--reload", action="store_true", help="Enable live reload")
    args = parser.parse_args()

    uvicorn.run("uranium_mpm.api.app:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
