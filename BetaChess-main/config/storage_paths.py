# Centralized storage path configuration (minimal, conservative)
import os
from dataclasses import dataclass

@dataclass(frozen=True)
class StorageRoots:
    project_root: str
    asset_root: str
    run_root: str
    scratch_root: str
    research_root: str

def _env(k, default):
    v = os.environ.get(k)
    return v if v else default

def get_storage_roots():
    project_root = _env('PROJECT_ROOT', os.getcwd())
    asset_root = _env('ASSET_ROOT', 'F:/BetaChess-assets')
    run_root = _env('RUN_ROOT', os.path.join(project_root, 'runs'))
    scratch_root = _env('SCRATCH_ROOT', os.path.join(project_root, 'scratch'))
    research_root = _env('RESEARCH_ROOT', os.path.join(asset_root, 'research'))
    return StorageRoots(project_root, asset_root, run_root, scratch_root, research_root)

def require_asset(path_rel):
    roots = get_storage_roots()
    full = os.path.join(roots.asset_root, path_rel)
    if not os.path.exists(full):
        raise FileNotFoundError(f'Required asset missing: {full}')
    return full
