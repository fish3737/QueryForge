#!/usr/bin/env python3
"""Small, lazy-loading entry point; check needs only the standard library."""
import importlib
import sys

COMMANDS = {
    "check": "check",
    "prepare": "prepare",
    "index": "index",
    "evaluate": "evaluate",
    "generate": "generate",
    "train": "train",
}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print("Usage: python run.py {" + ",".join(COMMANDS) + "} [options]")
        sys.exit(0 if len(sys.argv) == 2 and sys.argv[1] in ("-h", "--help") else 2)
    module = importlib.import_module("rec_r1." + COMMANDS[sys.argv[1]])
    sys.exit(module.main(sys.argv[2:]) or 0)
