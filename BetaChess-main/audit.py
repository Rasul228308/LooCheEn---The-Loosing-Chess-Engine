#!/usr/bin/env python
"""
BetaChess Pre-Flight Audit Module

Standalone audit that checks the training pipeline environment before
launching long-running jobs.  Does NOT import from beta_chess.py or
pipeline.py at module level -- imports are done inside each function to
avoid import side-effects.

Usage:
    python audit.py          # quick audit
    python audit.py --full   # full audit (includes slower disk checks)

    from audit import run_audit
    exit_code = run_audit()
"""

import json
import os
import shutil as _shutil_mod
import sys
import time
import traceback


# ---------------------------------------------------------------------------
# 1.  Module imports
# ---------------------------------------------------------------------------

def _audit_imports():
    """
    Try importing every module the full pipeline depends on.
    Returns (ok: bool, warnings: list[str]).
    """
    errors = []
    warnings = []

    modules_to_test = [
        ("json",             None),
        ("os",               None),
        ("pickle",           None),
        ("random",           None),
        ("shutil",           None),
        ("signal",           None),
        ("sys",              None),
        ("time",             None),
        ("gc",               None),
        ("collections",      None),
        ("numpy",            None),
        ("torch",            None),
        ("torch.nn",         None),
        ("torch.nn.functional", None),
        ("torch.optim",      None),
        ("torch.cuda.amp",   None),
        ("torch.utils.data", None),
        ("matplotlib",       None),
        ("matplotlib.pyplot", None),
    ]

    optional = [
        ("psutil",        "psutil not installed -- memory estimation disabled"),
        ("python_chess",  "python-chess not installed -- board validation disabled"),
        ("zstandard",     "zstandard not installed -- compressed PGN support disabled"),
    ]

    for mod_name, _hint in modules_to_test:
        try:
            __import__(mod_name)
            print(f"  [import] {mod_name} PASS")
        except ImportError as e:
            msg = f"FAILED to import {mod_name}: {e}"
            print(f"  [import] {mod_name} FAIL -- {e}")
            errors.append(msg)

    for mod_name, warn_msg in optional:
        try:
            __import__(mod_name)
            print(f"  [import] {mod_name} (optional) PASS")
        except ImportError:
            print(f"  [import] {mod_name} (optional) WARN -- {warn_msg}")
            warnings.append(warn_msg)

    # Print environment info
    try:
        import torch
        ver = torch.__version__
        cuda_available = torch.cuda.is_available()
        print(f"  Python version: {sys.version.split()[0]}")
        print(f"  torch version: {ver}")
        print(f"  CUDA available: {cuda_available}")
        if cuda_available:
            print(f"  GPU count: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"  GPU[{i}]: {torch.cuda.get_device_name(i)}")
    except Exception:
        pass

    return (len(errors) == 0, errors + warnings)


# ---------------------------------------------------------------------------
# 2.  Settings validation
# ---------------------------------------------------------------------------

_TYPE_CHECKS = {
    "general.num_processes":           (int,   1,      64),
    "general.num_iterations":          (int,   1,      10000),
    "general.device":                  (str,),
    "general.skip_mcts_until_iter":    (int,   0,      1000),
    "mcts.num_games":                  (int,   1,      100000),
    "mcts.num_reads":                  (int,   1,      10000),
    "mcts.c_puct":                     (float, 0.1,    10.0),
    "mcts.dirichlet_alpha":            (float, 0.0,    1.0),
    "mcts.dirichlet_epsilon":          (float, 0.0,    1.0),
    "mcts.selfplay_value_weight_initial":      (float, 0.05,   1.0),
    "mcts.selfplay_value_weight_ramp_per_iter": (float, 0.0,    0.2),
    "mcts.selfplay_value_weight_max":           (float, 0.1,    1.0),
    "training.num_epochs":             (int,   1,      10000),
    "training.learning_rate":          (float, 1e-6,   1.0),
    "training.batch_size":             (int,   1,      4096),
    "training.num_residual_blocks":    (int,   1,      80),
    "training.conv_channels":          (int,   16,     1024),
    "training.se_channels":            (int,   1,      512),
    "training.policy_channels":        (int,   1,      256),
    "training.value_fc_size":          (int,   1,      512),
    "training.grad_clip_norm":         (float, 0.01,   100.0),
    "training.weight_decay":           (float, 0.0,    1.0),
    "data.augment_symmetry":           (bool,),
    "data.curriculum_enabled":         (bool,),
    "data.max_external_positions":     (int,   0,      10_000_000),
    "data.lichess_exhausted_floor":    (float, 0.0,    1.0),
    "data.max_lichess_shards_per_iter": (int, 1, 500),
    "data.lichess_window_ram_aware":   (bool,),
    "evaluation.enabled":              (bool,),
    "evaluation.sprt_alpha":           (float, 0.001,  0.5),
    "evaluation.sprt_beta":            (float, 0.001,  0.5),
    "evaluation.endgame_validation_enabled":     (bool,),
    "evaluation.endgame_regression_threshold":  (float, 0.0, 1.0),
    "evaluation.endgame_val_sample_size":        (int,   100, 500000),
    "stockfish_generation.enabled":    (bool,),
    "stockfish_generation.depth":      (int,   1,      20),
    "stockfish_generation.max_depth":       (int,   1,      30),
    "stockfish_generation.depth_ramp_step": (int,   1,      30),
    "stockfish_generation.depth_penalty_factor": (float, 0.0, 1.0),
    "stockfish_generation.engine_threads":  (int,   1,      32),
    "stockfish_generation.engine_hash_mb":  (int,   1,      8192),
    "stockfish_generation.num_workers":(int,   1,      16),
    "stockfish_generation.initial_games": (int, 0,     100000),
    "stockfish_generation.decay_per_iteration": (float, 0.0, 1.0),
    "stockfish_generation.min_games":  (int,   0,      10000),
    "stockfish_generation.total_games_target": (int, 100, 100000),
}

_SETTINGS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "settings.json")


def _audit_settings():
    """
    Load settings.json, validate every key in _TYPE_CHECKS, cross-validate
    curriculum phases, source batch quotas, and warn about missing data dirs.

    Returns (ok: bool, warnings: list[str]).
    """
    warnings = []
    pass_count = 0
    fail_count = 0

    # ---- load settings.json ----
    try:
        with open(_SETTINGS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        print(f"  Loaded settings.json ({_SETTINGS_PATH})")
    except FileNotFoundError:
        msg = f"settings.json not found at {_SETTINGS_PATH}"
        print(f"  FAIL {msg}")
        return (False, [msg])
    except json.JSONDecodeError as e:
        msg = f"settings.json is not valid JSON: {e}"
        print(f"  FAIL {msg}")
        return (False, [msg])
    except Exception as e:
        msg = f"Failed to read settings.json: {type(e).__name__}: {e}"
        print(f"  FAIL {msg}")
        return (False, [msg])

    # ---- validate dotted-path keys ----
    for path, spec in _TYPE_CHECKS.items():
        expected_type = spec[0]
        has_range = len(spec) >= 3
        lo = spec[1] if has_range else None
        hi = spec[2] if has_range else None

        try:
            value = _resolve_dotted(data, path)
        except (KeyError, TypeError) as e:
            print(f"  FAIL [{path}] missing or not traversable: {e}")
            fail_count += 1
            continue

        # type check
        if expected_type is bool:
            if not isinstance(value, bool):
                print(f"  FAIL [{path}] expected bool, got {type(value).__name__} (value={value!r})")
                fail_count += 1
                continue
        elif expected_type is int:
            if isinstance(value, bool):
                print(f"  FAIL [{path}] expected int, got bool (value={value!r})")
                fail_count += 1
                continue
            if not isinstance(value, int):
                try:
                    value = int(value)
                except (TypeError, ValueError):
                    print(f"  FAIL [{path}] expected int, got {type(value).__name__} (value={value!r})")
                    fail_count += 1
                    continue
        elif expected_type is float:
            if isinstance(value, bool):
                print(f"  FAIL [{path}] expected float, got bool (value={value!r})")
                fail_count += 1
                continue
            if not isinstance(value, (int, float)):
                print(f"  FAIL [{path}] expected float, got {type(value).__name__} (value={value!r})")
                fail_count += 1
                continue
            value = float(value)
        elif expected_type is str:
            if not isinstance(value, str):
                print(f"  FAIL [{path}] expected str, got {type(value).__name__} (value={value!r})")
                fail_count += 1
                continue

        # range check
        if has_range and lo is not None and hi is not None:
            if value < lo or value > hi:
                print(f"  FAIL [{path}] value {value} out of range [{lo}, {hi}]")
                fail_count += 1
                continue

        print(f"  PASS [{path}] = {value!r}")
        pass_count += 1

    # ---- cross-validation: curriculum_phases ----
    try:
        phases = data.get("data", {}).get("curriculum_phases", [])
    except Exception:
        phases = []
    if phases:
        try:
            prev_end = -1
            sorted_phases = sorted(phases, key=lambda p: p.get("start_iter", 0))
            for i, p in enumerate(sorted_phases):
                si = p.get("start_iter", 0)
                ei = p.get("end_iter", 0)
                if not isinstance(si, int) or not isinstance(ei, int):
                    print(f"  FAIL [curriculum_phases] phase {i}: start_iter/end_iter must be ints")
                    fail_count += 1
                    continue
                if si >= ei:
                    print(f"  FAIL [curriculum_phases] phase {i}: start_iter({si}) >= end_iter({ei})")
                    fail_count += 1
                if si < prev_end:
                    print(f"  FAIL [curriculum_phases] phase {i}: overlaps previous phase (end={prev_end})")
                    fail_count += 1
                prev_end = ei
                print(f"  PASS [curriculum_phases] phase {i}: [{si}, {ei})")
        except Exception as e:
            msg = f"curriculum_phases validation error: {type(e).__name__}: {e}"
            print(f"  WARN {msg}")
            warnings.append(msg)
    else:
        print(f"  [curriculum_phases] no phases defined")

    # ---- cross-validation: source_batch_quotas sum ----
    try:
        quotas = data.get("data", {}).get("source_batch_quotas", {})
    except Exception:
        quotas = {}
    if quotas:
        try:
            total = sum(float(v) for v in quotas.values())
            if total > 1.0 + 1e-9:
                print(f"  FAIL [source_batch_quotas] sum {total:.4f} exceeds 1.0")
                fail_count += 1
            else:
                print(f"  PASS [source_batch_quotas] sum = {total:.4f} (<= 1.0)")
        except Exception as e:
            msg = f"source_batch_quotas validation error: {type(e).__name__}: {e}"
            print(f"  WARN {msg}")
            warnings.append(msg)
    else:
        print(f"  [source_batch_quotas] no quotas defined")

    # ---- directory existence warnings ----
    for dir_key, label in [
        ("solved_val_dir",  "solved validation data"),
        ("human_data_dir",   "human data"),
        ("book_data_dir",    "book data"),
        ("solved_data_dir",  "solved data"),
        ("legacy_data_dir",  "legacy data"),
        ("stockfish_data_dir", "stockfish data"),
    ]:
        try:
            dir_path = data.get("data", {}).get(dir_key, "")
        except Exception:
            dir_path = ""
        if dir_path:
            base_dir = os.path.dirname(_SETTINGS_PATH)
            full_path = os.path.join(base_dir, dir_path) if not os.path.isabs(dir_path) else dir_path
            if not os.path.exists(full_path):
                msg = f"Directory not found: {full_path} ({label})"
                print(f"  WARN {msg}")
                warnings.append(msg)
            else:
                print(f"  PASS [{dir_key}] {full_path} exists")

    # ---- stockfish engine path check ----
    try:
        sf_cfg = data.get("stockfish_generation", {})
        sf_enabled = sf_cfg.get("enabled", False)
        if sf_enabled:
            engine_path = sf_cfg.get("engine_path", "")
            if engine_path:
                base_dir = os.path.dirname(_SETTINGS_PATH)
                full_engine = os.path.join(base_dir, engine_path) if not os.path.isabs(engine_path) else engine_path
                if not os.path.exists(full_engine):
                    msg = f"Stockfish engine not found: {full_engine}"
                    print(f"  WARN {msg}")
                    warnings.append(msg)
                else:
                    print(f"  PASS [stockfish_generation.engine_path] {full_engine} exists")
    except Exception as e:
        print(f"  WARN stockfish_generation engine check: {e}")

    ok = fail_count == 0
    print(f"  Settings: {pass_count} checked, {fail_count} failed, {len(warnings)} warnings")
    return (ok, warnings)


def _resolve_dotted(data, path):
    """Traverse a JSON dict with a dotted path like 'general.num_processes'."""
    parts = path.split(".")
    current = data
    for part in parts:
        current = current[part]
    return current


# ---------------------------------------------------------------------------
# 3.  System resources
# ---------------------------------------------------------------------------

def _audit_system():
    """
    Report CPU, RAM, GPU VRAM, and disk usage for key directories.
    Returns (ok: bool, warnings: list[str]).
    """
    warnings = []

    # ---- CPU ----
    try:
        import os as _os
        print(f"  CPU logical cores: {_os.cpu_count()}")
    except Exception as e:
        warnings.append(f"cpu_count failed: {e}")

    # ---- RAM via psutil ----
    try:
        import psutil
        mem = psutil.virtual_memory()
        total_gb = mem.total / (1024 ** 3)
        avail_gb = mem.available / (1024 ** 3)
        avail_pct = mem.available / mem.total * 100
        print(f"  RAM total:        {total_gb:.1f} GB")
        print(f"  RAM available:    {avail_gb:.1f} GB ({avail_pct:.0f}%)")

        # Safe position capacity estimate
        safe_capacity = int(mem.available * 0.35 / (80 * 1024))
        print(f"  Estimated safe capacity: ~{safe_capacity} positions total")
    except ImportError:
        warnings.append("psutil not installed -- memory estimation skipped")
    except Exception as e:
        warnings.append(f"psutil memory query failed: {type(e).__name__}: {e}")

    # ---- GPU via torch ----
    try:
        import torch
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                try:
                    name = torch.cuda.get_device_name(i)
                    total_vram_mb = torch.cuda.get_device_properties(i).total_memory / (1024 ** 2)
                    reserved_mb = torch.cuda.memory_reserved(i) / (1024 ** 2)
                    free_mb = total_vram_mb - reserved_mb
                    print(f"  GPU[{i}] {name}")
                    print(f"    Total VRAM: {total_vram_mb:.0f} MB")
                    print(f"    Free VRAM (approx): {free_mb:.0f} MB")
                except Exception as e:
                    warnings.append(f"GPU[{i}] info query failed: {e}")
        else:
            print("  CUDA not available -- GPU checks skipped")
    except ImportError:
        warnings.append("torch not installed -- GPU checks skipped")
    except Exception as e:
        warnings.append(f"GPU checks failed: {type(e).__name__}: {e}")

    # ---- disk usage ----
    base_dir = os.path.dirname(_SETTINGS_PATH)
    for dir_name in ["datasets", "model_data"]:
        try:
            path = os.path.join(base_dir, dir_name)
            if os.path.exists(path):
                usage = _shutil_mod.disk_usage(path)
                total_gb = usage.total / (1024 ** 3)
                free_gb = usage.free / (1024 ** 3)
                print(f"  Disk [{dir_name}] total: {total_gb:.1f} GB, free: {free_gb:.1f} GB")
            else:
                warnings.append(f"Directory does not exist: {path}")
        except Exception as e:
            warnings.append(f"Disk usage for {dir_name} failed: {type(e).__name__}: {e}")

    return (True, warnings)


# ---------------------------------------------------------------------------
# 4.  Model architecture
# ---------------------------------------------------------------------------

def _audit_model():
    """
    Create ChessNet, run a forward pass with dummy data, verify output
    shapes, test torch.compile, GradScaler, and optimizer instantiation.

    Returns (ok: bool, errors: list[str]).
    """
    errors = []

    try:
        from beta_chess import ChessNet, INPUT_CHANNELS, MOVE_REPRESENTATION_SIZE, load_settings
    except ImportError as e:
        msg = f"Cannot import from beta_chess: {e}"
        print(f"  FAIL {msg}")
        return (False, [msg])
    except Exception as e:
        msg = f"Unexpected error importing beta_chess: {type(e).__name__}: {e}"
        print(f"  FAIL {msg}")
        return (False, [msg])

    # Load settings
    try:
        load_settings()
        print("  load_settings() completed")
    except Exception as e:
        msg = f"load_settings() failed: {type(e).__name__}: {e}"
        print(f"  FAIL {msg}")
        errors.append(msg)
        return (False, errors)

    # Create model
    try:
        net = ChessNet()
        print("  ChessNet() instantiated PASS")
    except Exception as e:
        msg = f"ChessNet() creation failed: {type(e).__name__}: {e}"
        print(f"  FAIL {msg}")
        errors.append(msg)
        return (False, errors)

    # Count parameters
    try:
        n_params = sum(p.numel() for p in net.parameters())
        print(f"  Parameter count: {n_params:,}")
    except Exception as e:
        msg = f"Parameter counting failed: {type(e).__name__}: {e}"
        print(f"  FAIL {msg}")
        errors.append(msg)

    # Determine device
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        net = net.to(device)
    except Exception as e:
        msg = f"Moving model to device failed: {type(e).__name__}: {e}"
        print(f"  FAIL {msg}")
        errors.append(msg)
        device = "cpu"

    # Forward pass with dummy data
    try:
        import torch
        dummy = torch.randn(2, INPUT_CHANNELS, 8, 8, device=device)
        with torch.no_grad():
            policy, value, moves_left = net(dummy)
        print(f"  Forward pass PASS")
        if policy.shape != (2, MOVE_REPRESENTATION_SIZE):
            msg = f"Policy shape mismatch: expected (2, {MOVE_REPRESENTATION_SIZE}), got {policy.shape}"
            print(f"  FAIL {msg}")
            errors.append(msg)
        else:
            print(f"  Policy shape OK: {policy.shape}")
        if value.shape != (2, 3):
            msg = f"Value shape mismatch: expected (2, 3), got {value.shape}"
            print(f"  FAIL {msg}")
            errors.append(msg)
        else:
            print(f"  Value shape OK: {value.shape}")
        if moves_left.shape != (2, 1):
            msg = f"Moves_left shape mismatch: expected (2, 1), got {moves_left.shape}"
            print(f"  FAIL {msg}")
            errors.append(msg)
        else:
            print(f"  Moves_left shape OK: {moves_left.shape}")
    except Exception as e:
        msg = f"Forward pass failed: {type(e).__name__}: {e}"
        print(f"  FAIL {msg}")
        errors.append(msg)

    # Test torch.compile (torch >= 2.0)
    try:
        import torch
        if hasattr(torch, "compile"):
            try:
                compiled = torch.compile(net)
                _ = compiled(dummy)
                print("  torch.compile() PASS")
            except Exception as e:
                msg = f"torch.compile() failed: {type(e).__name__}: {e}"
                print(f"  WARN {msg}")
                # not an error, just a warning -- capture in errors list as non-fatal
        else:
            print("  torch.compile not available (torch < 2.0)")
    except Exception as e:
        print(f"  WARN torch.compile check crashed: {type(e).__name__}: {e}")

    # Test GradScaler
    try:
        import torch
        if torch.cuda.is_available():
            try:
                scaler = torch.amp.GradScaler("cuda")
                print("  torch.amp.GradScaler('cuda') PASS")
            except Exception as e:
                msg = f"GradScaler('cuda') failed: {type(e).__name__}: {e}"
                print(f"  FAIL {msg}")
                errors.append(msg)
        else:
            print("  GradScaler skipped (CUDA not available)")
    except Exception as e:
        msg = f"GradScaler check crashed: {type(e).__name__}: {e}"
        print(f"  FAIL {msg}")
        errors.append(msg)

    # Test optimizer instantiation
    try:
        import torch
        optim = torch.optim.AdamW(net.parameters(), lr=0.001)
        print("  AdamW optimizer PASS")
    except Exception as e:
        msg = f"Optimizer creation failed: {type(e).__name__}: {e}"
        print(f"  FAIL {msg}")
        errors.append(msg)

    return (len(errors) == 0, errors)


# ---------------------------------------------------------------------------
# 5.  DataLoader sanity
# ---------------------------------------------------------------------------

def _audit_dataloader():
    """
    Create synthetic BoardData, test DataLoader with num_workers=0,1,2.
    Returns (ok: bool, errors: list[str]).
    """
    warnings = []

    try:
        from beta_chess import BoardData, ChessNet, load_settings, INPUT_CHANNELS, MOVE_REPRESENTATION_SIZE
        import numpy as np
        from torch.utils.data import DataLoader
    except ImportError as e:
        msg = f"Cannot import DataLoader dependencies: {e}"
        print(f"  FAIL {msg}")
        return (False, [msg])
    except Exception as e:
        msg = f"Unexpected import error: {type(e).__name__}: {e}"
        print(f"  FAIL {msg}")
        return (False, [msg])

    # Load settings
    try:
        load_settings()
    except Exception as e:
        msg = f"load_settings() failed: {type(e).__name__}: {e}"
        print(f"  FAIL {msg}")
        return (False, [msg])

    # Create synthetic rows
    try:
        synthetic_rows = []
        for i in range(10):
            state = np.random.randn(8, 8, INPUT_CHANNELS).astype(np.float32)
            policy = np.zeros(MOVE_REPRESENTATION_SIZE, dtype=np.float32)
            policy[i % MOVE_REPRESENTATION_SIZE] = 1.0
            synthetic_rows.append([state, policy, 0.5, 0.5, 1.0, 1.0, "selfplay", 40.0])

        dataset = np.array(synthetic_rows, dtype=object)
        bd = BoardData(dataset)
        print(f"  BoardData created with {len(bd)} samples PASS")
    except Exception as e:
        msg = f"Synthetic BoardData creation failed: {type(e).__name__}: {e}"
        print(f"  FAIL {msg}")
        return (False, [msg])

    # Test num_workers=0
    try:
        loader0 = DataLoader(bd, batch_size=4, num_workers=0)
        batch0 = next(iter(loader0))
        if len(batch0) != 8:
            msg = f"Expected 8 elements in batch, got {len(batch0)}"
            print(f"  FAIL {msg}")
            return (False, [msg])
        state_batch, pol_batch, val_batch, _, _, _, _, _ = batch0
        assert state_batch.shape == (4, INPUT_CHANNELS, 8, 8), f"State shape {state_batch.shape}"
        assert pol_batch.shape == (4, MOVE_REPRESENTATION_SIZE), f"Policy shape {pol_batch.shape}"
        assert val_batch.shape == (4,), f"Value shape {val_batch.shape}"
        print(f"  DataLoader num_workers=0 OK PASS")
        print(f"    state: {state_batch.shape}, policy: {pol_batch.shape}, value: {val_batch.shape}")
    except Exception as e:
        msg = f"DataLoader num_workers=0 failed: {type(e).__name__}: {e}"
        print(f"  FAIL {msg}")
        return (False, [msg])

    # Test num_workers=1 (catches Windows spawn pickle issues)
    try:
        loader1 = DataLoader(bd, batch_size=4, num_workers=1)
        batch1 = next(iter(loader1))
        assert len(batch1) == 8
        print("  DataLoader num_workers=1 OK (pickle path verified) PASS")
    except MemoryError as e:
        warn = f"DataLoader num_workers=1 failed with MemoryError: {e}"
        print(f"  WARN {warn}")
        print("  This confirms the DataLoader spawn pickle issue. num_workers=0 will be used.")
        warnings.append(warn)
    except Exception as e:
        warn = f"DataLoader num_workers=1 failed: {type(e).__name__}: {e}"
        print(f"  WARN {warn}")
        warnings.append(warn)

    # Test num_workers=2
    try:
        loader2 = DataLoader(bd, batch_size=4, num_workers=2)
        batch2 = next(iter(loader2))
        print("  DataLoader num_workers=2 OK PASS")
    except MemoryError as e:
        warn = f"DataLoader num_workers=2 failed with MemoryError: {e}"
        print(f"  WARN {warn}")
        warnings.append(warn)
    except Exception as e:
        warn = f"DataLoader num_workers=2 failed: {type(e).__name__}: {e}"
        print(f"  WARN {warn}")
        warnings.append(warn)

    return (True, warnings)


# ---------------------------------------------------------------------------
# 6.  Existing data integrity (full audit)
# ---------------------------------------------------------------------------

def _audit_existing_data():
    """
    Check key data dirs exist, validate NPZ files can be opened, check
    checkpoint files are loadable.

    Returns (ok: bool, warnings: list[str]).
    """
    import numpy as np
    warnings = []
    base_dir = os.path.dirname(_SETTINGS_PATH)

    data_dirs = [
        ("iter0", os.path.join(base_dir, "datasets", "iter0")),
        ("human_antichess_strict", os.path.join(base_dir, "datasets", "human_antichess_strict")),
        ("legacy_selfplay", os.path.join(base_dir, "datasets", "legacy_selfplay")),
    ]

    for label, dpath in data_dirs:
        try:
            if not os.path.exists(dpath):
                warnings.append(f"Data dir missing: {dpath} ({label})")
                print(f"  WARN [{label}] directory not found: {dpath}")
                continue

            if not os.path.isdir(dpath):
                warnings.append(f"Data dir is not a directory: {dpath}")
                print(f"  WARN [{label}] not a directory: {dpath}")
                continue

            npz_files = sorted([
                f for f in os.listdir(dpath)
                if f.endswith(".npz")
            ])
            print(f"  [{label}] {len(npz_files)} NPZ files")

            if npz_files:
                # Try opening the last one (random-like, but deterministic)
                test_file = os.path.join(dpath, npz_files[-1])
                try:
                    data = np.load(test_file, allow_pickle=True)
                    keys = list(data.keys())
                    print(f"  [{label}] Sample NPZ keys: {keys}")
                    if "states" not in keys and "rows" not in keys:
                        warnings.append(
                            f"[{label}] NPZ {npz_files[-1]} missing expected keys "
                            f"('states' or 'rows'), got {keys}"
                        )
                        print(f"  WARN [{label}] unexpected NPZ keys: {keys}")
                    else:
                        print(f"  [{label}] NPZ structure OK PASS")
                    data.close()
                except Exception as e:
                    warnings.append(f"[{label}] Failed to read NPZ {npz_files[-1]}: {e}")
                    print(f"  WARN [{label}] NPZ read failed: {type(e).__name__}: {e}")
            else:
                warnings.append(f"[{label}] No NPZ files found in {dpath}")
        except Exception as e:
            warnings.append(f"[{label}] Unexpected error: {type(e).__name__}: {e}")
            print(f"  WARN [{label}] error: {e}")

    # ---- _shard_state.json in human_antichess_strict ----
    shard_state_path = os.path.join(base_dir, "datasets", "human_antichess_strict", "_shard_state.json")
    try:
        if os.path.exists(shard_state_path):
            with open(shard_state_path, "r", encoding="utf-8") as f:
                shard_data = json.load(f)
            total = shard_data.get("total_shards", -1)
            consumed = shard_data.get("consumed_shards", -1)
            order_len = len(shard_data.get("shard_order", []))
            print(f"  [_shard_state.json] total_shards={total}, consumed_shards={consumed}, shard_order length={order_len}")
            if not isinstance(total, int) or total < 1:
                warnings.append(f"_shard_state.json: invalid total_shards={total}")
            if not isinstance(consumed, int) or consumed < 0:
                warnings.append(f"_shard_state.json: invalid consumed_shards={consumed}")
            print(f"  [_shard_state.json] structure OK PASS")
        else:
            print(f"  [_shard_state.json] not found (skipping)")
    except json.JSONDecodeError as e:
        warnings.append(f"_shard_state.json is not valid JSON: {e}")
        print(f"  WARN [_shard_state.json] invalid JSON: {e}")
    except Exception as e:
        warnings.append(f"_shard_state.json check failed: {type(e).__name__}: {e}")
        print(f"  WARN [_shard_state.json] error: {e}")

    # ---- model_data checkpoints ----
    model_dir = os.path.join(base_dir, "model_data")
    try:
        if os.path.exists(model_dir) and os.path.isdir(model_dir):
            pth_files = sorted([
                f for f in os.listdir(model_dir)
                if f.endswith(".pth.tar")
            ])
            print(f"  [model_data] {len(pth_files)} checkpoint files")

            if pth_files:
                test_file = os.path.join(model_dir, pth_files[-1])
                try:
                    import torch
                    checkpoint = torch.load(test_file, map_location="cpu")
                    if isinstance(checkpoint, dict):
                        print(f"  [model_data] Checkpoint keys: {list(checkpoint.keys())[:6]}...")
                        print(f"  [model_data] Checkpoint loadable PASS")
                    else:
                        warnings.append(f"Checkpoint {pth_files[-1]} is not a dict: {type(checkpoint).__name__}")
                        print(f"  WARN [model_data] unexpected checkpoint type: {type(checkpoint).__name__}")
                except Exception as e:
                    warnings.append(f"Failed to load checkpoint {pth_files[-1]}: {e}")
                    print(f"  WARN [model_data] checkpoint load failed: {type(e).__name__}: {e}")
            else:
                print(f"  [model_data] no .pth.tar files found")
        else:
            warnings.append(f"model_data directory not found: {model_dir}")
            print(f"  WARN [model_data] directory not found")
    except Exception as e:
        warnings.append(f"model_data check failed: {type(e).__name__}: {e}")
        print(f"  WARN [model_data] error: {e}")

    return (True, warnings)


# ---------------------------------------------------------------------------
# 7.  Main orchestrator
# ---------------------------------------------------------------------------

def run_audit(full=False):
    """Run all pre-flight checks.  full=True also does slower checks (shard integrity).

    Returns exit code: 0 = pass, 1 = fail.
    """
    import sys as _sys
    import time as _time

    print("=" * 70)
    print("  BetaChess Pre-Flight Audit")
    print("=" * 70)
    t_start = _time.time()

    stages = [
        ("Module Imports",         _audit_imports),
        ("Settings Validation",    _audit_settings),
        ("System Resources",       _audit_system),
        ("Model Architecture",     _audit_model),
        ("DataLoader Sanity",      _audit_dataloader),
    ]
    if full:
        stages.append(("Existing Data Integrity", _audit_existing_data))

    total_pass = 0
    total_fail = 0
    all_warnings = []

    for stage_name, stage_fn in stages:
        print(f"\n{'-' * 50}")
        print(f"  [{stage_name}]")
        try:
            result = stage_fn()
            ok = result[0] if isinstance(result, tuple) else result
            warnings_list = result[1] if isinstance(result, tuple) and len(result) > 1 else []

            if ok:
                print(f"  [{stage_name}] PASS PASS")
                total_pass += 1
            else:
                print(f"  [{stage_name}] FAIL FAIL")
                total_fail += 1

            for w in (warnings_list if isinstance(warnings_list, list) else []):
                print(f"    WARN {w}")
                all_warnings.append(f"[{stage_name}] {w}")
        except Exception as e:
            print(f"  [{stage_name}] FAIL CRASH: {type(e).__name__}: {e}")
            traceback.print_exc()
            total_fail += 1

    elapsed = _time.time() - t_start
    print(f"\n{'=' * 70}")
    print(f"  Audit Summary: {total_pass} passed, {total_fail} failed, {len(all_warnings)} warnings")
    print(f"  Completed in {elapsed:.1f}s")
    print(f"{'=' * 70}")

    return 0 if total_fail == 0 else 1


if __name__ == "__main__":
    import sys as _sys
    _sys.exit(run_audit(full="--full" in _sys.argv))
