"""CLI shim — activation_analysis moved to ``tools/activation_analysis``."""
from tools.activation_analysis import *  # noqa: F401,F403

if __name__ == "__main__":
    from tools.activation_analysis import main

    main()
