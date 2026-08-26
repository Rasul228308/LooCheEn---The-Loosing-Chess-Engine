"""CLI shim — benchmark moved to ``evaluation/benchmark``."""
from evaluation.benchmark import *  # noqa: F401,F403

if __name__ == "__main__":
    from evaluation.benchmark import main

    main()
