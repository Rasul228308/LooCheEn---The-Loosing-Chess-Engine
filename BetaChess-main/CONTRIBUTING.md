# Contributing to BetaChess

## Development Environment

### Prerequisites

- Python 3.10+
- Git
- [Fairy-Stockfish](https://github.com/fairy-stockfish/Fairy-Stockfish/releases) — place the binary at `engines/fairy-stockfish.exe`

### Setup

```bash
# 1. Clone
git clone <repo-url>
cd BetaChess-main

# 2. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1     # Windows
source .venv/bin/activate      # Linux/macOS

# 3. Install project + all dev tools
pip install -e ".[dev]"

# 4. Install pre-commit hooks (auto-runs lint/format on commit)
pre-commit install
```

### Optional Extras

```bash
pip install -e ".[dev,onnx,profiling]"  # everything: dev tools + ONNX + CPU/GPU profilers
```

---

## Toolchain Overview

BetaChess uses a multi-layered code quality system. Tools are divided into three categories.

| Tool | Layer | Blocks Commit? | Purpose |
|------|-------|---------------|---------|
| **ruff** | pre-commit + VS Code | Yes | Lint + auto-fix + format |
| **mypy** | pre-commit + VS Code | No | Static type checking (advisory) |
| **pylint** | pre-commit + VS Code | No | Deep code quality — smells, complexity |
| **bandit** | pre-commit | No | Security vulnerability scanning (advisory) |
| **pytest** | CI/CD + manual | N/A | Test runner |
| **radon** | manual | N/A | Cyclomatic complexity metrics |
| **vulture** | manual | N/A | Dead code detection |
| **hypothesis** | manual | N/A | Property-based testing |

### Why "Advisory"?

Some tools produce valuable warnings but enforcing them on every commit would slow development. Advisory hooks (`tools/advisory_hook.py`) run the tool, print any issues, and **always return exit code 0** — you see the feedback but the commit proceeds. This allows iterative development where design choices or temporary issues shouldn't halt progress.

The same advisory tools are **blocking in CI/CD** — code merged to main must pass all checks.

---

## Pre-commit Hooks

Pre-commit runs automatically before every `git commit`. Configuration: `.pre-commit-config.yaml`.

### Blocking Hooks (commit rejected on failure)

| Hook | What it Does |
|------|-------------|
| `ruff` | Lint with auto-fix (rules: E, F, I, N, W, UP, B, C4, SIM) |
| `ruff-format` | Formatter (120-char lines, double quotes, spaces) |
| `trailing-whitespace` | Removes trailing whitespace |
| `end-of-file-fixer` | Ensures files end with a newline |
| `check-yaml` / `check-toml` / `check-json` | Syntax validation |
| `detect-private-key` | Prevents accidental credential leaks |
| `check-added-large-files` | Rejects files >5MB |

### Advisory Hooks (commit always proceeds)

| Hook | What it Scans | Typical Findings |
|------|--------------|-----------------|
| `mypy` | Type mismatches, missing annotations | `None` access, wrong arg types |
| `pylint` | Code smells, complexity, style | Missing docstrings, deep nesting, broad exceptions |
| `bandit` | Security vulnerabilities | Unsafe subprocess calls, hardcoded paths, unpickling |

---

## Running Tools Manually

```bash
# Lint + format (auto-fix where possible)
ruff check --fix .
ruff format .

# Type checking
mypy . --config-file=pyproject.toml

# Code quality deep-dive
pylint beta_chess.py MCTS.py pipeline.py --rcfile=.pylintrc

# Security scan
bandit -c pyproject.toml -r .

# Run all pre-commit hooks on demand (bypasses git commit)
pre-commit run --all-files

# Cyclomatic complexity report
radon cc . --min B --show-complexity --total-average

# Dead code detection
vulture .

# Complexity threshold enforcement
xenon --max-absolute B --max-modules A --max-average A .
```

---

## Testing

```bash
# Full suite
pytest tests/ -v

# Single file
pytest tests/test_core.py -v

# With coverage
pip install pytest-cov
pytest tests/ --cov=. --cov-report=term

# Property-based testing
pytest tests/ --hypothesis-show-statistics
```

---

## CI/CD

The workflow at `.github/workflows/ci.yml` runs automatically on every push and PR:

| Job | What it Checks | Blocks? |
|-----|---------------|---------|
| **lint** | ruff lint + format check | Yes |
| **typecheck** | mypy static analysis | Yes |
| **security** | bandit vulnerability scan | Yes |
| **test** | pytest full test suite | Yes |
| **code-quality** | pylint + radon complexity | No (PRs only, report-only) |

---

## VS Code Integration

The `.vscode/settings.json` is pre-configured. Opening this project in VS Code auto-activates:

| Extension | Behavior |
|-----------|----------|
| **Ruff** (`charliermarsh.ruff`) | Format on save, organize imports, fix-all |
| **Mypy** (`ms-python.mypy-type-checker`) | Inline type errors |
| **Pylint** (`ms-python.pylint`) | Code quality warnings inline |
| **Pylance** (`ms-python.vscode-pylance`) | Intellisense, basic type checking |
| **Black Formatter** | Disabled — ruff format is used instead |

All extensions require their corresponding pip packages installed in the venv (`pip install -e ".[dev]"`).

---

## Tool Configuration Files

| File | Configures |
|------|-----------|
| `pyproject.toml` | ruff, mypy, bandit, pytest, radon, project metadata |
| `.pylintrc` | pylint (generous limits for monolithic files) |
| `.pre-commit-config.yaml` | pre-commit hooks |
| `.editorconfig` | Editor-agnostic settings (indentation, charset, line endings) |
| `.github/workflows/ci.yml` | CI/CD pipeline |
| `.vscode/settings.json` | VS Code extensions, formatter, test runner |

---

## Code Style

- **Line length**: 120 characters (set in ruff + pylint)
- **Quotes**: Double quotes (ruff format)
- **Indentation**: 4 spaces (`.editorconfig`)
- **Imports**: Sorted by ruff (stdlib → third-party → local)
- **Naming**: snake_case for functions/variables, PascalCase for classes (ruff enforces)

### Known Exception

mypy cannot process the project at the top level because the directory is named `BetaChess-main` (hyphens are invalid in Python package names). The advisory pre-commit hook silently passes. mypy will produce real output after the directory is renamed as part of package restructuring (see `DEVELOPMENT_PLAN.md`).

---

## Pull Request Checklist

- [ ] Tests pass locally (`pytest tests/ -v`)
- [ ] ruff passes (`ruff check . && ruff format --check .`)
- [ ] Pre-commit hooks pass (they run automatically on commit)
- [ ] New code follows existing patterns in the file
- [ ] No commented-out code unless it documents a known issue
- [ ] Settings changes are reflected in `settings.json` with comments
