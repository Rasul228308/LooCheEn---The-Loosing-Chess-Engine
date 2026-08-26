"""CLI shim — play moved to ``tools/play``."""
from tools.play import *  # noqa: F401,F403

if __name__ == "__main__":
    from tools.play import main

    main()
