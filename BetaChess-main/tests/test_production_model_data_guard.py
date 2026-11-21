"""D15: human-only checkpoints never leak into production model_data/."""
from __future__ import annotations

from pathlib import Path

APP = Path(__file__).resolve().parent.parent
PROD = APP / "model_data"
HUMAN = APP / "diagnostics" / "human_only_run" / "model_data"


def _checkpoint_names(root: Path) -> set[str]:
    if not root.is_dir():
        return set()
    return {p.name for p in root.glob("*.pth.tar") if p.is_file()}


def test_human_checkpoint_names_never_appear_in_production_model_data():
    human = _checkpoint_names(HUMAN)
    production = _checkpoint_names(PROD)
    leaked = human & production
    assert not leaked, f"human checkpoint names present in production model_data: {sorted(leaked)}"


def test_human_outputs_stay_under_diagnostics_human_only_run():
    if not HUMAN.is_dir():
        return
    resolved = HUMAN.resolve()
    human_root = (APP / "diagnostics" / "human_only_run").resolve()
    assert resolved.is_relative_to(human_root)
