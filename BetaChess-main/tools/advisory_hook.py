"""Non-blocking pre-commit advisory hook.

Runs any tool and ALWAYS returns exit code 0.
Issues are printed to stderr for visibility but never block commits.
"""

import subprocess
import sys


def main() -> None:
    if len(sys.argv) < 2:
        print("[ADVISORY] No tool specified, skipping.", file=sys.stderr)
        sys.exit(0)

    tool = sys.argv[1]
    args = sys.argv[2:]

    result = subprocess.run([tool] + args, capture_output=False)

    if result.returncode != 0:
        print(
            f"\n>>> [ADVISORY] '{tool}' found issues above. Commit is NOT blocked — review at your discretion.\n",
            file=sys.stderr,
        )

    sys.exit(0)


if __name__ == "__main__":
    main()
