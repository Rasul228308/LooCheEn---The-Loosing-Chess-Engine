# Sync spec (allowlist, non-destructive)
- No automatic sync; explicit CLI only.
- Allowlist: selected model weights, frozen evaluation suite, curated research outputs, manifests.
- Never auto-delete; treat existing different-hash as conflict.
- Copy to temp then rename; verify size/hash.
- Exclude .git, .venv, caches, temp logs, incomplete files, junctions.
- Disconnected F: must not delete C: source; only F-dependent ops fail.
