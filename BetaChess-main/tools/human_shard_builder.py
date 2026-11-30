#!/usr/bin/env python3
"""Generalized human shard builder (no training).

Builds the compact uint8 memmap shard cache for a human JSONL.gz row file so a
training driver can memmap it and restart in seconds.

Usage:
    python tools/human_shard_builder.py \
        --source datasets/.../train.jsonl.gz \
        --out datasets/.../train_shards_u8 \
        [--cap N] [--lambda-h 0.035] [--manifest-hash <sha256>]

Numerical choices: see BetaChess-main/docs/NUMERICAL_DECISIONS.md.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP_ROOT))

from beta_chess.human_shards import build_shards  # noqa: E402


def parse_args(argv):
    p = argparse.ArgumentParser(description="Build uint8 human shard cache")
    p.add_argument("--source", required=True, help="input human JSONL.gz row file")
    p.add_argument("--out", required=True, help="output shard directory")
    p.add_argument("--cap", type=int, default=None, help="optional row cap")
    p.add_argument("--lambda-h", type=float, default=0.035, help="value-loss lambda_h")
    p.add_argument("--manifest-hash", default=None, help="BETACHESS_SOURCE_INPUT_MANIFEST_HASH")
    return p.parse_args(argv)


def main(argv) -> int:
    args = parse_args(argv)
    if args.manifest_hash:
        os.environ["BETACHESS_SOURCE_INPUT_MANIFEST_HASH"] = args.manifest_hash
    source = Path(args.source).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    print(f"[build] source={source} out={out} cap={args.cap} lambda_h={args.lambda_h}", flush=True)
    manifest = build_shards([source], out, cap=args.cap, lambda_h=args.lambda_h)
    print(f"[build] manifest={manifest}", flush=True)
    print("[build] done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
