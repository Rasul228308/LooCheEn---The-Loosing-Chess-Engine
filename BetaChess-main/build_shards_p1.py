"""One-time P1 shard build (no training).

Writes the compact uint8 shard cache under the project datasets dir so the
training driver can memmap it and restart in seconds. Logs go to logs/.
"""
import os

os.environ.setdefault(
    "BETACHESS_SOURCE_INPUT_MANIFEST_HASH",
    "1936376385e5d85a9244587ae4ce23053a2e5191a699ba363d56bc71999439db",
)

from beta_chess.human_run_config import HumanRunConfig
from beta_chess.human_shards import build_shards

BASE = "datasets/human_antichess_preflight/prepared/monthly_p1_2026-10_optionB"
TRAIN = f"{BASE}/train.jsonl.gz"
SHARDS = f"{BASE}/train_shards_u8"

hr = HumanRunConfig()
print(f"[build] train={TRAIN} shards={SHARDS} lambda_h={hr.lambda_h}", flush=True)
manifest = build_shards([TRAIN], SHARDS, cap=None, lambda_h=hr.lambda_h)
print(f"[build] manifest={manifest}", flush=True)
print("[build] done", flush=True)
