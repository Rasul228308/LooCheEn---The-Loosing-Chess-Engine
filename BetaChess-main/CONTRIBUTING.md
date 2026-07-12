# Contributing to BetaChess

## Setup

```bash
git clone https://github.com/your-org/betachess
cd betachess
pip install -e ".[dev]"
pre-commit install
```

## Running Tests

```bash
# All tests
python -m unittest discover -s tests -v

# Core tests only
python -m unittest tests.test_core -v

# Model quality tests only
python -m unittest tests.test_models -v
```

Test output is written to `test_results/` (JSON + PGN logs).

## Code Style

We use [ruff](https://docs.astral.sh/ruff/) for linting and formatting.

```bash
pip install ruff
ruff check --fix      # auto-fix linting issues
ruff format           # auto-format code
ruff check .          # check without fixing
ruff format --check   # verify formatting without changing files
```

Pre-commit hooks run these automatically before every commit.

## Pull Request Process

1. Fork the repository and create a feature branch from `main`.
2. Add tests for any new functionality.
3. Ensure all existing tests pass: `python -m unittest discover -s tests -v`
4. Run lint checks: `ruff check . && ruff format --check .`
5. Open a PR with a clear description of the change and why it is needed.
6. Keep PRs focused — one concern per PR.

## Architecture

See `DEVELOPMENT_PLAN.md` for the restructuring roadmap and design rationale.
The current architecture is documented in `README.md`.

Key modules:

| Module | Responsibility |
|---|---|
| `beta_chess.py` | Neural network architecture + training loop |
| `MCTS.py` | PUCT Monte Carlo Tree Search |
| `pipeline.py` | Main training pipeline orchestrator |
| `encoding.py` | Board/action encoding (AlphaZero convention) |
| `transposition.py` | Transposition table + eval cache |
| `evaluation.py` | SPRT promotion gate + model evaluation |
| `config.py` | Single settings.json loader (typed) |
| `utils.py` | Shared utilities (paths, result values) |

## Configuration

All hyperparameters live in `settings.json`. The file is loaded once by
`config.py` and validated at startup. If you add a new setting, update:
1. The corresponding dataclass in `config.py`
2. The `validate_config()` function in `config.py`
3. The documentation in `README.md`
