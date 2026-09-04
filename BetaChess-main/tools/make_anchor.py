#!/usr/bin/env python
"""Content-address an existing checkpoint as an immutable anchor (copy + verify).

Position-sampling A/B uses this to freeze the verified resume point
(``model_data/current_net_b8c128_iter236.pth.tar``) before either branch runs.
Identity is by sha256, never filename: the iter38 overwrite incident showed a
same-named retrain can silently replace the "pinned" file.

The anchored file is a COPY stored under ``model_data/anchors/{name}_{sha12}.pth.tar``
(reusing the incident-hardened anchor store in ``beta_chess/checkpoint.py``);
the copy's hash is verified against the source before the manifest entry is
written, and re-anchoring identical content is idempotent.

Usage:
  python -m tools.make_anchor --source model_data/current_net_b8c128_iter236.pth.tar \
      --name possampling_ab_base_iter236
  python -m tools.make_anchor --source ... --name ... --role position_sampling_ab_common_anchor
"""

import argparse
import contextlib
import hashlib
import json
import os
import sys
from datetime import datetime, timezone

for _stream in (sys.stdout, sys.stderr):
    with contextlib.suppress(Exception):
        _stream.reconfigure(encoding="utf-8", errors="replace")


def _git_sha(root: str) -> str | None:
    import subprocess

    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=10
        )
        return out.stdout.strip() if out.returncode == 0 else None
    except Exception:
        return None


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None) -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if root not in sys.path:
        sys.path.insert(0, root)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True, help="existing .pth.tar checkpoint file")
    ap.add_argument("--name", required=True, help="anchor manifest name (must be unique per experiment)")
    ap.add_argument("--role", default="anchor", help="anchor role tag")
    ap.add_argument("--json-out", default=None, help="optional path to write the anchor entry JSON")
    args = ap.parse_args(argv)

    if not os.path.isabs(args.source):
        args.source = os.path.normpath(os.path.join(os.getcwd(), args.source))
    if not os.path.exists(args.source):
        print(f"[anchor] ERROR: source checkpoint not found: {args.source}")
        sys.exit(1)

    from beta_chess.checkpoint import anchor_existing_checkpoint

    entry = anchor_existing_checkpoint(args.source, args.name, role=args.role, verify=True)

    # Re-verify immediately after anchoring: the manifest hash must match the
    # bytes on disk before anything else trusts this anchor.
    from beta_chess.checkpoint import verify_checkpoint_sha256

    if not verify_checkpoint_sha256(entry["path"], entry["sha256"], tag="anchor_copy"):
        print("[anchor] ERROR: post-write verification failed — refusing to proceed")
        sys.exit(1)

    record = {
        "name": args.name,
        "role": args.role,
        "source_checkpoint_path": args.source.replace("\\", "/"),
        "source_checkpoint_sha256": _file_sha256(args.source),
        "anchor_checkpoint_path": entry["path"],
        "anchor_checkpoint_sha256": entry["sha256"],
        "size_bytes": entry.get("size_bytes"),
        "git_sha": _git_sha(root),
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    print(json.dumps(record, indent=2, sort_keys=True))
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2, sort_keys=True)
        print(f"[anchor] record -> {args.json_out}")


if __name__ == "__main__":
    main()
