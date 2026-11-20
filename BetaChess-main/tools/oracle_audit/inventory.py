#!/usr/bin/env python3
"""Inventory Watkins proof, book, KNOWN, and LCTB artifacts.

Read-only.  Produces inventory.json and a short stdout summary.  It does not
extract training rows and does not run training.
"""

from __future__ import annotations

import glob
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path("/home/youpiter/work/betachess/BetaChess-main")
sys.path.insert(0, str(REPO))
from tools.watkins_book import open_book, win_tree_header  # noqa: E402

WATKINS = Path("/home/youpiter/work/watkins")
PROOF_DIR = REPO / "datasets" / "opening_book"
OUT = Path(__file__).resolve().parent / "inventory.json"

PROOF_HASHES = {
    "e3c6.done": ("f989cdf020da9ca98084af24ceb74fc12cc8111c528125607f9cb7906dc58eeb", "VERIFIED"),
    "e3b5.done": ("eba92bb34e734b5caef9bce2f9274d6a83ac5feb58d3c7900afeadcb9e1649bc", "UNVERIFIED"),
    "e3e6.done": ("af443192909c6c62ce3875f55b85fe72a001d59ca1efd7203ba6652fd33fb21b", "UNVERIFIED"),
    "e3g5.done": ("83e3514dccfad1b8b85a022d0b77451bb8511bf79b35125ba9444465450dfdec", "UNVERIFIED"),
    "e3c5.done": ("1c0e12c65fc4855f96be872227ae1046ede30fdfbb7b708a938235814e00adb5", "UNVERIFIED"),
    "f3d5_new.proof": ("7b7f0d97440dc4379ebfc96d1bafe6d40de2380c377a06ecfcd505f9ebd8c80c", "UNVERIFIED"),
    "e3Nc6.done": ("959823cb693597f2f64c2c992b8b011f2defe6576e4a18e27e292ff6a2fe2c9e", "UNVERIFIED"),
    "c3e5.rev": ("89e83b0adee2ff69916ada903002759a02ec9d24d1946cec12c806010499fe01", "UNVERIFIED"),
    "easy12.done": ("4b36c1fed6baf3ba6b4c81876349766d09f8bca3c3ba60b1d871e2c2872822f8", "FAILED"),
    "TEMP.proof": ("ea6e0e9048bab3f2ed862833c6c9eb9c85c91c559d2100c656409d8a88cc97c7", "FAILED"),
}

PROOF_PATHS = {name: PROOF_DIR / name for name in PROOF_HASHES}
PROOF_PATHS["TEMP.proof"] = WATKINS / "LOSINGv1" / "PROOFS" / "TEMP.proof"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def book_counts(path: Path) -> dict:
    mm, size = open_book(str(path))
    out = Counter()
    chunk = 1_000_000
    for start in range(1, size, chunk):
        end = min(size, start + chunk)
        a = mm[start:end]
        g = a["good"]
        b = a["bad"]
        idx = np.arange(start, end)
        out["nodes"] += end - start
        out["draw"] += int(((g == 0) & (b == 0)).sum())
        out["won"] += int(((b == 0) & (g != 0)).sum())
        out["lost"] += int(((g == 0) & (b != 0)).sum())
        out["unproven"] += int(((g != 0) & (b != 0)).sum())
        out["trans"] += int((a["trans"] != idx).sum())
        out["loop"] += int((a["loop"] != 0).sum())
        out["child"] += int((a["child"] != 0).sum())
        out["sibling"] += int((a["sibling"] != 0).sum())
    return dict(out)


def book_inventory() -> list[dict]:
    rows = []
    for raw in sorted(glob.glob(str(WATKINS / "LOSINGv1" / "BOOKS" / "**" / "*.book"), recursive=True)):
        p = Path(raw)
        try:
            counts = book_counts(p)
            rows.append(
                {
                    "path": str(p),
                    "relpath": str(p.relative_to(WATKINS)),
                    "size_bytes": p.stat().st_size,
                    "sha256": sha256(p),
                    "format": "book",
                    "status": "CANDIDATE_BOOK",
                    "counts": counts,
                    "solved_claims": counts["won"] + counts["lost"] + counts["draw"],
                    "certified": 0,
                    "note": "side-to-move success/failure under White-must-win; not a decisive 3-class WDL",
                }
            )
        except Exception as exc:
            rows.append({"path": str(p), "status": "ERROR", "error": str(exc)})
    return rows


def proof_inventory() -> list[dict]:
    rows = []
    for name, (expected_sha, status) in PROOF_HASHES.items():
        p = PROOF_PATHS[name]
        if not p.exists():
            rows.append({"name": name, "status": "MISSING"})
            continue
        size, prolog, pc = win_tree_header(str(p))
        actual = sha256(p)
        rows.append(
            {
                "name": name,
                "path": str(p),
                "size_bytes": p.stat().st_size,
                "sha256": actual,
                "sha256_matches": actual == expected_sha,
                "format": "wintree",
                "status": status,
                "parsed_nodes": size - 1,
                "prolog_count": pc,
                "certified": 1 if status == "VERIFIED" else 0,
                "note": "full tree verifier only" if status == "VERIFIED" else status.lower(),
            }
        )
    return rows


def derived_inventory() -> dict:
    p = PROOF_DIR / "book_positions.jsonl"
    counts = Counter()
    classes = Counter()
    promo_rows = 0
    total = 0
    for line in p.open():
        if not line.strip():
            continue
        row = json.loads(line)
        total += 1
        counts[row.get("source")] += 1
        classes[row.get("classification")] += 1
        moves = row.get("moves") or []
        if any(
            isinstance(m, str)
            and len(m) == 5
            and m[4] in "nbrqk"
            for m in moves
        ):
            promo_rows += 1
    return {
        "path": str(p),
        "sha256": sha256(p),
        "rows": total,
        "source_counts": dict(counts),
        "class_counts": dict(classes),
        "promotion_rows_with_old_decoder": promo_rows,
        "manifest_present": (PROOF_DIR / "manifest.json").exists(),
        "missing_sources": ["e3b6.proof"],
        "out_of_dir_sources": ["g3_a5.book"],
        "status": "DERIVED_NOT_CERTIFIED",
    }


def known_inventory() -> dict:
    root = WATKINS / "LOSINGv1" / "KNOWN"
    payload = list(root.glob("KNOWN0x*"))
    index = list(root.glob("iKNOWN0x*"))
    return {
        "payload_files": len(payload),
        "payload_bytes": sum(p.stat().st_size for p in payload),
        "index_files": len(index),
        "index_bytes": sum(p.stat().st_size for p in index),
        "total_files": len(payload) + len(index),
        "total_bytes": sum(p.stat().st_size for p in payload) + sum(p.stat().st_size for p in index),
        "format": "4,096 hash-indexed KNOWN payload shards plus 4,096 index files; not a proof file",
        "certified": 0,
        "note": "requires knownutil verify/repair; no revision field",
    }


def lctb_inventory() -> dict:
    base = WATKINS / "LOSINGv1" / "LCTBv1"
    rows = []
    for sub in ("LCTB", "FLAT"):
        for d in ("2", "3"):
            files = list((base / sub / d).glob("*"))
            rows.append({"dir": f"LCTBv1/{sub}/{d}", "files": len(files), "bytes": sum(p.stat().st_size for p in files)})
    return {
        "dirs": rows,
        "has_4_or_5_piece": any((base / sub / d).exists() for sub in ("LCTB", "FLAT") for d in ("4", "5")),
        "status": "UNVERIFIED_2_3_PIECE_ONLY",
    }


def main() -> int:
    books = book_inventory()
    proofs = proof_inventory()
    payload = {
        "generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "proof_dir": str(PROOF_DIR),
        "books_root": str(WATKINS / "LOSINGv1" / "BOOKS"),
        "books": books,
        "proofs": proofs,
        "derived": derived_inventory(),
        "known": known_inventory(),
        "lctb": lctb_inventory(),
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    b = [r for r in books if r.get("status") == "CANDIDATE_BOOK"]
    print("books", len(b), "bytes", sum(r["size_bytes"] for r in b))
    print("nodes", sum(r["counts"]["nodes"] for r in b))
    print("won", sum(r["counts"]["won"] for r in b), "lost", sum(r["counts"]["lost"] for r in b), "unproven", sum(r["counts"]["unproven"] for r in b))
    print("proofs", {r["name"]: r["status"] for r in proofs})
    print("derived", payload["derived"]["rows"], payload["derived"]["source_counts"])
    print("out", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
