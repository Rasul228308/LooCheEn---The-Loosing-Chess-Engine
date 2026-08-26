"""Batched NPZ shard writer in the human-games schema.

Schema (matches what ``beta_chess._rows_from_npz`` consumes):
    states (N, 8, 8, 16) float32, moves (N,) int32 move indices,
    values (N,) float32 outcomes, sources (N,) object, policy_weights (N,),
    value_weights (N,).

``np.savez`` (uncompressed) on purpose — float32 board planes are
effectively incompressible, per plan B3.
"""

import os

import numpy as np


class ShardWriter:
    """Accumulate rows and flush whole shards at ``shard_size`` rows."""

    def __init__(self, out_dir, shard_size=10000, source="human", prefix="human_shard"):
        self.out_dir = out_dir
        self.shard_size = max(1, int(shard_size))
        self.source = source
        self.prefix = prefix
        self.batch = []
        self.shard_index = 0
        self.total_rows = 0
        os.makedirs(out_dir, exist_ok=True)

    def add(self, row):
        self.batch.append(row)
        self.total_rows += 1
        if len(self.batch) >= self.shard_size:
            self.flush()

    def add_rows(self, rows):
        for row in rows:
            self.add(row)

    def _next_path(self):
        path = os.path.join(self.out_dir, f"{self.prefix}_{self.shard_index:06d}.npz")
        self.shard_index += 1
        return path

    def flush(self):
        if not self.batch:
            return
        path = self._next_path()
        write_shard(path, self.batch, self.source)
        n = len(self.batch)
        self.batch = []
        print(f"[writer] wrote {n} rows -> {path} (total {self.total_rows})")

    def close(self):
        self.flush()
        print(f"[writer] done: {self.total_rows} rows across {self.shard_index} shards in {self.out_dir}")


def write_shard(path, rows, source="human"):
    """Write one NPZ shard from a list of row dicts.

    Required keys: state (8,8,16), move_index (int), value (float).
    Optional: source (str), policy_weight (float), value_weight (float).
    """
    states = np.stack([np.asarray(r["state"], dtype=np.float32) for r in rows])
    moves = np.array([int(r["move_index"]) for r in rows], dtype=np.int32)
    values = np.array([float(r["value"]) for r in rows], dtype=np.float32)
    sources = np.array([str(r.get("source", source)) for r in rows], dtype=object)
    policy_weights = np.array([float(r.get("policy_weight", 1.0)) for r in rows], dtype=np.float32)
    value_weights = np.array([float(r.get("value_weight", 1.0)) for r in rows], dtype=np.float32)
    np.savez(
        path,
        states=states,
        moves=moves,
        values=values,
        sources=sources,
        policy_weights=policy_weights,
        value_weights=value_weights,
    )
    return path
